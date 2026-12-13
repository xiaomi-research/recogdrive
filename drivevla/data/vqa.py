"""Local JSONL VQA records; VLM tokenization and image preprocessing live with the model."""

import json
from pathlib import Path

from omegaconf import OmegaConf
from torch.utils.data import Dataset

from drivevla.data.registry import TransformedDataset, register


class VQADataset(Dataset):
    task = "vqa"

    def __init__(self, jsonl, image_root):
        paths_in = [jsonl] if isinstance(jsonl, (str, Path)) else list(jsonl)
        self.paths = [Path(p).expanduser().resolve() for p in paths_in]
        self.path = self.paths[0]
        self.image_root = Path(image_root).expanduser().resolve() if image_root is not None else None
        self.samples = []
        for path in self.paths:
            with path.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid VQA JSONL at {path}:{line_number}: {exc}") from exc
                    if not isinstance(row, dict):
                        raise ValueError(f"VQA JSONL row {line_number} must be an object")
                    images = row.get("images", row.get("image_paths", row.get("image", row.get("image_path"))))
                    if isinstance(images, dict):
                        images = list(images.values())
                    if isinstance(images, str):
                        images = [images]
                    if not isinstance(images, list) or not images or not all(isinstance(p, str) and p for p in images):
                        raise ValueError(f"VQA JSONL row {line_number} needs image, image_path, images, or image_paths")
                    pairs = [(row.get("question"), row.get("answer"))]
                    conversations = row.get("conversations")
                    use_conversations = "question" not in row and "answer" not in row and conversations is not None
                    if use_conversations:
                        if not isinstance(conversations, list) or not conversations or len(conversations) % 2:
                            raise ValueError(f"VQA JSONL row {line_number} needs complete human/gpt conversation pairs")
                        pairs = []
                        for index in range(0, len(conversations), 2):
                            human, assistant = conversations[index:index + 2]
                            if not isinstance(human, dict) or not isinstance(assistant, dict):
                                raise ValueError(f"VQA JSONL row {line_number} needs alternating human/gpt turns")
                            h_role = human.get("from", human.get("role"))
                            a_role = assistant.get("from", assistant.get("role"))
                            if h_role not in ("human", "user") or a_role not in ("gpt", "assistant"):
                                raise ValueError(f"VQA JSONL row {line_number} needs alternating human/gpt turns")
                            question = human.get("value", human.get("content"))
                            if isinstance(question, str):
                                question = question.replace("<image>", "").strip()
                            pairs.append((question, assistant.get("value", assistant.get("content"))))
                    for question, answer in pairs:
                        if not isinstance(question, str) or not question.strip() or not isinstance(answer, str) or not answer.strip():
                            raise ValueError(f"VQA JSONL row {line_number} needs non-empty string question and answer")
                    img_root = self.image_root or path.parent
                    paths = []
                    for image in images:
                        image_path = Path(image).expanduser()
                        image_path = (image_path if image_path.is_absolute() else img_root / image_path).resolve()
                        if self.image_root is not None:
                            try:
                                image_path.relative_to(self.image_root)
                            except ValueError as exc:
                                raise ValueError(f"VQA image path escapes vqa.image_root: {image_path}") from exc
                        paths.append(str(image_path))
                    token = str(row.get("id", line_number))
                    for index, (question, answer) in enumerate(pairs):
                        # Cognitive turns are self-contained questions sharing the scene's images.
                        turn_token = f"{token}:{index}" if use_conversations else token
                        self.samples.append((turn_token, paths, question, answer))
        if not self.samples:
            raise ValueError(f"No VQA examples found in {self.paths}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        token, image_paths, question, answer = self.samples[index]
        return {"task": "vqa", "image_paths": image_paths, "question": question, "answer": answer}, {"answer": answer}, token


@register("vqa")
def vqa_loader(cfg, agent, split: str):
    if split not in ("train", "val"):
        raise ValueError(f"VQA loader supports train/val splits, got {split!r}")
    transform = getattr(agent, "vqa_worker_transform", None)
    if not callable(transform):
        raise TypeError("the policy adapter must provide vqa_worker_transform() for VQA data")
    jsonl = (
        OmegaConf.select(cfg, f"vqa.{split}_jsonl")
        or OmegaConf.select(cfg, "vqa.jsonl")
        or OmegaConf.select(cfg, "vqa.jsonl_paths")
    )
    if not jsonl:
        raise ValueError(f"Set vqa.{split}_jsonl, vqa.jsonl, or vqa.jsonl_paths to local JSONL file(s)")
    first_jsonl = jsonl[0] if isinstance(jsonl, (list, tuple)) else jsonl
    image_root = OmegaConf.select(cfg, "vqa.image_root") or Path(first_jsonl).expanduser().resolve().parent
    max_length = OmegaConf.select(cfg, "vqa.max_length")
    return TransformedDataset(VQADataset(jsonl, image_root), transform(max_length))
