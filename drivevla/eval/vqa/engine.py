"""Batched VLM answering with lmdeploy (TurboMind / PyTorch) or native HuggingFace Transformers.

One worker process runs per visible GPU, each on its own shard. A sample is a dict with `id`, `prompt`
(text with one `<image>` per image) and `images` (paths or PIL images). Shards append one JSON line per
answer, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from PIL import Image

SAMPLING = dict(do_sample=True, temperature=0.01, top_p=0.001, top_k=1)


def detect_model_family(model: str) -> str:
    """Inspect model config (or path fallback) to classify Qwen-VL vs InternVL checkpoints."""
    blob_parts = [str(model)]
    cfg_path = Path(str(model)).expanduser() / "config.json"
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            blob_parts.append(str(data.get("model_type") or ""))
            blob_parts.extend(str(arch) for arch in (data.get("architectures") or []))
        except (OSError, ValueError):
            pass
    else:
        try:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(model, trust_remote_code=True)
            blob_parts.append(str(getattr(cfg, "model_type", "") or ""))
            blob_parts.extend(str(arch) for arch in (getattr(cfg, "architectures", None) or []))
        except Exception:
            pass
    blob = " ".join(blob_parts).lower()
    if "qwen3" in blob:
        return "qwen3_vl"
    if "qwen2_5" in blob or "qwen2.5" in blob:
        return "qwen2_5_vl"
    if "qwen2" in blob or "qwen" in blob:
        return "qwen2_vl"
    return "internvl"


def resolve_lmdeploy_template(model: str) -> Optional[str]:
    """Choose the matching lmdeploy chat template name instead of hardcoding InternVL2.5."""
    family = detect_model_family(model)
    if family == "internvl":
        return "internvl2_5"
    if family == "qwen2_5_vl":
        return "qwen2d5"
    return None


def resolve_backend(backend: str, model: str) -> str:
    """Resolve `auto` to `turbomind` for InternVL when lmdeploy is installed, otherwise native `hf`."""
    if backend != "auto":
        return backend
    if importlib.util.find_spec("lmdeploy") is not None and detect_model_family(model) == "internvl":
        return "turbomind"
    return "hf"


def _load_pil_images(raw_images: List) -> List[Image.Image]:
    loaded: List[Image.Image] = []
    for image in raw_images:
        try:
            if isinstance(image, Image.Image):
                loaded.append(image.convert("RGB"))
            else:
                with Image.open(image) as img:
                    loaded.append(img.convert("RGB"))
        except OSError as exc:
            print(f"skipping unreadable image {image}: {exc}", flush=True)
    return loaded


def _split_prompt_for_qwen(prompt: str, images: List[Image.Image]) -> List[dict]:
    """Interleave text segments and PIL images at each `<image>` placeholder for Qwen-VL chat templates."""
    parts = prompt.split("<image>")
    content: List[dict] = []
    img_idx = 0
    for idx, part in enumerate(parts):
        if part:
            content.append({"type": "text", "text": part})
        if idx < len(parts) - 1 and img_idx < len(images):
            content.append({"type": "image", "image": images[img_idx]})
            img_idx += 1
    if img_idx < len(images):
        extras = [{"type": "image", "image": img} for img in images[img_idx:]]
        content = extras + content
    return content


def _answer_lmdeploy(
    model: str,
    samples: List[dict],
    system_prompt: str,
    max_new_tokens: int,
    min_new_tokens: int,
    batch_size: int,
    session_len: int,
    backend: str,
) -> Iterator[Tuple[str, Optional[str]]]:
    from lmdeploy import ChatTemplateConfig, GenerationConfig, PytorchEngineConfig, TurbomindEngineConfig, pipeline
    from lmdeploy.vl import load_image

    engine = TurbomindEngineConfig if backend == "turbomind" else PytorchEngineConfig
    template_name = resolve_lmdeploy_template(model)
    chat_cfg = ChatTemplateConfig(model_name=template_name, meta_instruction=system_prompt)
    pipe = pipeline(
        model,
        backend_config=engine(session_len=session_len),
        chat_template_config=chat_cfg,
    )
    generation = GenerationConfig(max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens, **SAMPLING)
    for start in range(0, len(samples), batch_size):
        ids, prompts = [], []
        for sample in samples[start:start + batch_size]:
            images = []
            for image in sample["images"]:
                try:
                    images.append(load_image(image) if isinstance(image, str) else image)
                except OSError as exc:
                    print(f"skipping unreadable image {image}: {exc}", flush=True)
            if images:
                ids.append(sample["id"])
                prompts.append((sample["prompt"], images))
            else:
                yield sample["id"], None
        if prompts:
            for sample_id, response in zip(ids, pipe(prompts, gen_config=generation)):
                yield sample_id, response.text


def _answer_hf(
    model: str,
    samples: List[dict],
    system_prompt: str,
    max_new_tokens: int,
    min_new_tokens: int,
    batch_size: int,
) -> Iterator[Tuple[str, Optional[str]]]:
    """Native PyTorch / HuggingFace generation supporting both Qwen-VL and InternVL without lmdeploy."""
    import torch
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    from drivevla.models.recogdrive.backbone import IMG_CONTEXT_TOKEN, resolve_qwen_model_class

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    family = detect_model_family(model)

    if family.startswith("qwen"):
        model_cls = resolve_qwen_model_class(model)
        vlm = model_cls.from_pretrained(
            model,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).eval().to(device)
        processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        tokenizer = getattr(processor, "tokenizer", processor)
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = "left"
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)

        with torch.inference_mode():
            for start in range(0, len(samples), batch_size):
                ids: List[str] = []
                texts: List[str] = []
                batch_images: List[Image.Image] = []
                for sample in samples[start:start + batch_size]:
                    images = _load_pil_images(sample["images"])
                    if not images:
                        yield sample["id"], None
                        continue
                    messages = []
                    if system_prompt:
                        messages.append({"role": "system", "content": system_prompt})
                    messages.append({"role": "user", "content": _split_prompt_for_qwen(sample["prompt"], images)})
                    texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
                    batch_images.extend(images)
                    ids.append(sample["id"])
                if not ids:
                    continue
                inputs = processor(
                    text=texts,
                    images=batch_images or None,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = {
                    k: v.to(device, non_blocking=(device.type == "cuda")) if torch.is_tensor(v) else v
                    for k, v in inputs.items()
                }
                prompt_len = int(inputs["input_ids"].shape[1])
                gen_kwargs = dict(
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=min_new_tokens,
                    do_sample=False,
                )
                if pad_id is not None:
                    gen_kwargs["pad_token_id"] = pad_id
                generated = vlm.generate(**inputs, **gen_kwargs)
                decoded = processor.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)
                del inputs, generated
                for sample_id, text in zip(ids, decoded):
                    yield sample_id, text.strip()
        return

    from drivevla.models.recogdrive.utils.internvl_preprocess import load_image as load_internvl_image

    vlm = AutoModel.from_pretrained(
        model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        use_flash_attn=False,
    ).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, use_fast=False)
    vlm.system_message = system_prompt
    vlm.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    gen_config = dict(
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        do_sample=False,
    )
    if tokenizer.eos_token_id is not None:
        gen_config["pad_token_id"] = tokenizer.eos_token_id

    has_batch_chat = batch_size > 1 and callable(getattr(vlm, "batch_chat", None))
    with torch.inference_mode():
        for start in range(0, len(samples), max(1, batch_size)):
            chunk = samples[start:start + max(1, batch_size)]
            prepared: List[Tuple[str, str, List[torch.Tensor], List[int]]] = []
            for sample in chunk:
                images = _load_pil_images(sample["images"])
                if not images:
                    yield sample["id"], None
                    continue
                tiles = [load_internvl_image(img) for img in images]
                prepared.append((sample["id"], sample["prompt"], tiles, [int(t.shape[0]) for t in tiles]))
            if not prepared:
                continue
            if has_batch_chat and len(prepared) > 1 and all(len(item[2]) == 1 for item in prepared):
                pixel_values = torch.cat([item[2][0] for item in prepared], dim=0).to(
                    device=device, dtype=dtype, non_blocking=(device.type == "cuda")
                )
                questions = [item[1] for item in prepared]
                num_patches_list = [item[3][0] for item in prepared]
                responses = vlm.batch_chat(
                    tokenizer,
                    pixel_values,
                    num_patches_list=num_patches_list,
                    questions=questions,
                    generation_config=gen_config,
                )
                for (sample_id, _, _, _), response in zip(prepared, responses):
                    yield sample_id, str(response).strip()
            else:
                for sample_id, prompt, tiles, num_patches_list in prepared:
                    pixel_values = torch.cat(tiles, dim=0).to(
                        device=device, dtype=dtype, non_blocking=(device.type == "cuda")
                    )
                    response = vlm.chat(
                        tokenizer,
                        pixel_values,
                        prompt,
                        generation_config=gen_config,
                        num_patches_list=num_patches_list,
                    )
                    yield sample_id, str(response).strip()


def answer(
    model: str,
    samples: List[dict],
    system_prompt: str,
    max_new_tokens: int,
    min_new_tokens: int,
    batch_size: int,
    session_len: int,
    backend: str = "auto",
) -> Iterator[Tuple[str, Optional[str]]]:
    chosen = resolve_backend(backend, model)
    if chosen == "hf":
        yield from _answer_hf(
            model=model,
            samples=samples,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            batch_size=batch_size,
        )
        return
    if chosen not in ("turbomind", "pytorch"):
        raise ValueError(f"Unsupported VQA backend {backend!r}; expected 'auto', 'turbomind', 'pytorch', or 'hf'")
    yield from _answer_lmdeploy(
        model=model,
        samples=samples,
        system_prompt=system_prompt,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        batch_size=batch_size,
        session_len=session_len,
        backend=chosen,
    )


def shard_path(out_dir: Path, index: int) -> Path:
    return out_dir / f"answers.shard{index}.jsonl"


def answered(out_dir: Path) -> Dict[str, Optional[str]]:
    """Answers from every shard file, including those of an earlier run with another GPU count."""
    out: Dict[str, Optional[str]] = {}
    for path in sorted(out_dir.glob("answers.shard*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # a line another shard is still writing
                continue
            out[row["id"]] = row["answer"]
    return out


def run_shard(out_dir: Path, index: int, samples: List[dict], **engine) -> None:
    done = answered(out_dir)
    todo = [s for s in samples if s["id"] not in done]
    if not todo:
        return
    with shard_path(out_dir, index).open("a", encoding="utf-8") as f:
        for sample_id, text in answer(samples=todo, **engine):
            f.write(json.dumps({"id": sample_id, "answer": text}, ensure_ascii=False) + "\n")
            f.flush()


def visible_gpus() -> List[str]:
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        return [g.strip() for g in env.split(",") if g.strip()]
    listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()
    return [str(i) for i in range(len(listed))] or ["0"]


def run_all(argv: List[str], gpus: List[str], out_dir: Path) -> Tuple[Dict[str, Optional[str]], List[int]]:
    """Runs `python -m drivevla.eval.vqa <argv> --shard i/n` on every GPU; returns the merged answers and
    the shards' exit codes. Completeness is judged from the answers: engines can crash while tearing down."""
    procs = [
        subprocess.Popen(
            [sys.executable, "-m", "drivevla.eval.vqa", *argv, "--shard", f"{index}/{len(gpus)}"],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
        )
        for index, gpu in enumerate(gpus)
    ]
    codes = [proc.wait() for proc in procs]
    return answered(out_dir), codes
