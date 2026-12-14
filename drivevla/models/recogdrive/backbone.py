from __future__ import annotations

import math
import os
from typing import List, Optional, Union
import types
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer

try:
    from transformers import Qwen3VLForConditionalGeneration
except ImportError:
    Qwen3VLForConditionalGeneration = None

try:
    from transformers import AutoModelForMultimodalLM
except ImportError:
    AutoModelForMultimodalLM = None

try:
    from transformers import Qwen2_5_VLForConditionalGeneration
except ImportError:
    Qwen2_5_VLForConditionalGeneration = None

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]  # Qwen2 / Qwen3 LLMs
FLEX_OWN_COMPILE = "flex_attention_own_compile"

IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
IMG_START_TOKEN = '<img>'
IMG_END_TOKEN = '</img>'

def _flex_attention_mask_torch26(batch_size, cache_position, kv_length, kv_offset=0,
                                 mask_function=None, attention_mask=None, **kwargs):
    from torch.nn.attention.flex_attention import create_block_mask
    from transformers.masking_utils import (
        TransformGetItemToIndex, add_offsets_to_mask_function, and_masks,
        causal_mask_function, padding_mask_function, prepare_padding_mask,
    )

    predicate = mask_function or causal_mask_function
    if attention_mask is not None:
        padding = prepare_padding_mask(attention_mask, kv_length, kv_offset, _slice=False)
        predicate = and_masks(predicate, padding_mask_function(padding))
    predicate = add_offsets_to_mask_function(predicate, cache_position[0], kv_offset)
    # Compiling mask construction produces symbolic sparse indices that Torch 2.6 cannot autotune.
    with TransformGetItemToIndex():
        return create_block_mask(predicate, B=batch_size, H=None, Q_LEN=cache_position.shape[0],
                                 KV_LEN=kv_length, device=cache_position.device, _compile=False)


def qwen_image_content(paths, short_sides=None):
    """Explicit per-view resizing understood by the installed qwen_vl_utils processor."""
    if short_sides is not None and len(short_sides) != len(paths):
        raise ValueError("Qwen needs one image size per camera")
    content = []
    for index, path in enumerate(paths):
        item = {"type": "image", "image": path}
        side = short_sides[index] if short_sides is not None else None
        if side is not None:
            if type(side) is not int or side < 1:
                raise ValueError("Qwen image short sides must be positive integers or null")
            if isinstance(path, Image.Image):
                width, height = path.size
            else:
                with Image.open(path) as image:
                    width, height = image.size
            scale = side / min(width, height)
            item.update(resized_width=round(width * scale), resized_height=round(height * scale))
        content.append(item)
    return content


def prepare_qwen_sample(
    processor,
    image_paths,
    question: str,
    system_prompt: str,
    image_short_sides=None,
    max_input_tokens: Optional[int] = None,
    image_augment=None,
) -> dict:
    """Run Qwen image decoding, resizing, vision processing and tokenization in a DataLoader worker."""
    if process_vision_info is None:
        raise ImportError("qwen_vl_utils is required for Qwen-VL preprocessing.")
    paths = [image_paths] if isinstance(image_paths, (str, Image.Image)) else list(image_paths)
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                *qwen_image_content(paths, image_short_sides),
                {"type": "text", "text": question.replace("<image>\n", "").replace("<image>", "")},
            ],
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    if image_augment is not None and image_inputs:
        image_inputs = [image_augment(img) for img in image_inputs]
    model_inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs or None,
        padding=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    if max_input_tokens is not None and model_inputs["input_ids"].shape[-1] > max_input_tokens:
        raise ValueError(
            f"Qwen prompt exceeds qwen_max_input_tokens={max_input_tokens}; reduce the image sizes or camera count"
        )
    tok = getattr(processor, "tokenizer", processor)
    pad_token_id = getattr(tok, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tok, "eos_token_id", None)
    if pad_token_id is None:
        pad_token_id = 0
    padding_side = str(getattr(tok, "padding_side", "right") or "right")
    out = {
        "qwen_pad_token_id": int(pad_token_id),
        "qwen_padding_side": padding_side,
    }
    for key, value in model_inputs.items():
        if not torch.is_tensor(value):
            continue
        if key in ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"):
            out[f"qwen_{key}"] = value.squeeze(0) if value.ndim == 2 and value.shape[0] == 1 else value
        else:
            out[f"qwen_{key}"] = value
    return out

system_message = """
You are a vehicle trajectory prediction model for autonomous driving. Your task is to predict the ego vehicle's 4-second trajectory based on the following inputs: multi-view images from 8 cameras, ego vehicle states (position), and discrete navigation commands. The input provides a 2-second history, and your output should ensure a safe trajectory for the next 4 seconds. Your predictions must adhere to the following metrics:
1. **No at-fault Collisions (NC)**: Avoid collisions with other objects/vehicles.
2. **Drivable Area Compliance (DAC)**: Stay within the drivable area.
3. **Time to Collision (TTC)**: Maintain a safe distance from other vehicles.
4. **Ego Progress (EP)**: Ensure the ego vehicle moves forward without being stuck.
5. **Comfort (C)**: Avoid sharp turns and sudden decelerations.
6. **Driving Direction Compliance (DDC)**: Align with the intended driving direction.
For evaluation, use the **PDM Score**, which combines these metrics: **PDM Score** = NC * DAC * (5*TTC + 5*EP + 2*C + 0*DDC) / 12.
Your predictions will be evaluated through a non-reactive 4-second simulation with an LQR controller and background actors following their recorded trajectories. The better your predictions, the higher your score.
"""


def planning_system_prompt(horizon_s=4.0, interval_s=0.5):
    seconds = float(horizon_s)
    interval = float(interval_s)
    if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(interval) or interval <= 0:
        raise ValueError("planning horizon and interval must be finite and positive")
    if seconds == 4.0 and interval == 0.5:
        return system_message
    return (
        f"You are a vehicle trajectory prediction model for autonomous driving. Predict the ego vehicle's "
        f"{seconds:g}-second trajectory using the camera images, ego motion history and navigation command. "
        f"Output future poses at {interval:g}-second intervals in the current ego frame (x forward, y left, heading in "
        "radians). Follow the trajectory format requested by the user."
    )


def hidden_size_from_vlm_config(config):
    for nested_name in ("text_config", "llm_config"):
        nested = getattr(config, nested_name, None)
        hidden_size = getattr(nested, "hidden_size", None)
        if hidden_size is not None:
            return int(hidden_size)
    hidden_size = getattr(config, "hidden_size", None)
    return int(hidden_size) if hidden_size is not None else None


def resolve_qwen_model_class(checkpoint_path: str, config: object = None):
    """Choose Qwen3-VL vs Qwen2.5-VL from config, not the folder name."""
    loaded = config
    if loaded is None:
        try:
            loaded = AutoConfig.from_pretrained(checkpoint_path, trust_remote_code=True)
        except Exception:
            loaded = None
    blob = " ".join(
        [
            str(checkpoint_path),
            str(getattr(loaded, "model_type", "") or "") if loaded is not None else "",
            " ".join(getattr(loaded, "architectures", None) or []) if loaded is not None else "",
        ]
    ).lower()
    if "qwen3" in blob:
        if Qwen3VLForConditionalGeneration is not None:
            return Qwen3VLForConditionalGeneration
        if AutoModelForMultimodalLM is None:
            raise ImportError(
                "Qwen3-VL is unavailable. Install a transformers build with Qwen3VL "
                "or copy UniDriveVLA qwenvl3/transformers_replace."
            )
        return AutoModelForMultimodalLM
    if Qwen2_5_VLForConditionalGeneration is None:
        raise ImportError(
            "Qwen2.5-VL is unavailable. Use a Qwen3-VL / UniDriveVLA checkpoint."
        )
    return Qwen2_5_VLForConditionalGeneration


class RecogDriveBackbone(nn.Module):
    """
    A simplified vision-language model backbone with direct loading logic
    for different model architectures (InternVL, Qwen-VL).
    """
    system_prompt = system_message
    qwen_max_input_tokens = None

    def __init__(self,
                 model_type: str,
                 checkpoint_path: str,
                 device: str = "cuda",
                 max_length: int = 2800,
                 planning_horizon_s: float = 4.0,
                 planning_interval_s: float = 0.5,
                 qwen_max_input_tokens: Optional[int] = None,
                 use_flex_attention: bool = True):
        """
        Initializes and loads the specified model and its preprocessor/tokenizer.

        Args:
            model_type (str): The type of model to load. Supported: 'internvl', 'qwen'.
            checkpoint_path (str): The path to the model checkpoint.
            device (str): The device to load the model onto ('cuda', 'cpu').
            max_length (int): Padded prompt length; multi-view prompts need more than the single-view 2800.
        """
        super().__init__()

        self.model = None
        self.tokenizer = None  
        self.model_type = model_type.lower()
        self.device = device
        self.max_length = max_length
        self.system_prompt = planning_system_prompt(planning_horizon_s, planning_interval_s)
        if qwen_max_input_tokens is not None and (type(qwen_max_input_tokens) is not int or qwen_max_input_tokens < 1):
            raise ValueError("qwen_max_input_tokens must be a positive integer or null")
        self.qwen_max_input_tokens = qwen_max_input_tokens
        self.use_flex_attention = bool(use_flex_attention)

        print(f"Initializing backbone of type: '{self.model_type}' from path: '{checkpoint_path}'")

        if self.model_type == 'internvl':
            # --- Load InternVL Model and Tokenizer ---
            self.model = AutoModel.from_pretrained(
                checkpoint_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                use_flash_attn=False,
                device_map=self.device
            ).eval()
            self.set_attention()
            self.tokenizer = AutoTokenizer.from_pretrained(
                checkpoint_path,
                trust_remote_code=True,
                use_fast=False
            )
            # Load model-specific configuration
            self.configure_internvl()
            self.num_image_token = 256

        elif self.model_type == 'qwen':
            if torch.device(self.device).type == "cuda":
                torch.backends.cuda.enable_flash_sdp(True)
                torch.backends.cuda.enable_mem_efficient_sdp(True)
            qwen_model_cls = resolve_qwen_model_class(checkpoint_path)
            self.model = qwen_model_cls.from_pretrained(
                checkpoint_path,
                torch_dtype=torch.bfloat16,
                device_map=self.device,
                trust_remote_code=True
            ).eval()
            self.tokenizer = AutoProcessor.from_pretrained(
                checkpoint_path,
                trust_remote_code=True
            )
            
        else:
            raise ValueError(f"Unsupported model_type: '{self.model_type}'. Please choose 'internvl' or 'qwen'.")


        print(f"Backbone '{self.model_type}' loaded successfully on device '{self.device}'.")

    def set_attention(self):
        # Vision: SDPA (the official InternVL flash-attn path: 1487ms vs SDPA 715ms on 3090, same tokens).
        # Language: flex attention. The left-padded prompts need a causal + padding mask, which puts SDPA on a kernel
        # whose backward costs 8x its forward on a 3090; flex skips the masked blocks, with the same outputs up to
        # bf16 rounding (padding rows identical). It runs outside the compiled decoder blocks, compiled by
        # transformers itself: inside a block graph torch 2.6 finds no flex backward kernel that fits a 3090.
        on_cuda = torch.device(self.device).type == "cuda"
        if on_cuda:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        language_attention = None
        language_model = getattr(self.model, "language_model", None)
        if language_model is not None and hasattr(language_model, "set_attn_implementation"):
            candidates = ("sdpa",)
            if on_cuda and self.use_flex_attention and os.environ.get("TORCH_COMPILE_DISABLE") != "1":
                try:
                    from transformers import AttentionInterface, AttentionMaskInterface
                    from transformers.integrations.flex_attention import flex_attention_forward
                    from transformers.masking_utils import flex_attention_mask

                    AttentionInterface.register(FLEX_OWN_COMPILE, torch.compiler.disable(flex_attention_forward))
                    mask_factory = (_flex_attention_mask_torch26 if torch.__version__.startswith("2.6.")
                                    else flex_attention_mask)
                    AttentionMaskInterface.register(FLEX_OWN_COMPILE, mask_factory)
                    candidates = (FLEX_OWN_COMPILE, "sdpa")
                except ImportError:
                    pass
            for language_attention in candidates:
                try:
                    language_model.set_attn_implementation(language_attention)
                    break
                except (ImportError, ValueError):
                    continue

        def sdpa_attn(module, x):
            bsz, seqlen, width = x.shape
            qkv = module.qkv(x).reshape(bsz, seqlen, 3, module.num_heads, width // module.num_heads)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            query, key, value = qkv.unbind(0)
            if module.qk_normalization:
                heads, dim = query.shape[1], query.shape[-1]
                query = module.q_norm(query.transpose(1, 2).flatten(-2, -1)).view(bsz, seqlen, heads, dim).transpose(1, 2)
                key = module.k_norm(key.transpose(1, 2).flatten(-2, -1)).view(bsz, seqlen, heads, dim).transpose(1, 2)
            context = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, scale=module.scale)
            context = context.transpose(1, 2).reshape(bsz, seqlen, width)
            return module.proj_drop(module.proj(context))

        for module in self.model.modules():
            if module.__class__.__name__ == "InternAttention":
                module._naive_attn = types.MethodType(sdpa_attn, module)
        print(f"Backbone attention: vision sdpa, language {language_attention}")

    def add_lora(self, rank: int, alpha: float, dropout: float, targets: Optional[List[str]] = None) -> None:
        """LoRA adapters (peft) on the VLM's linear layers named in `targets`, by default the language model's
        attention and MLP projections (the vision towers name theirs differently). Base weights stay as loaded."""
        from peft import LoraConfig, inject_adapter_in_model

        config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=list(targets or LORA_TARGETS))
        inject_adapter_in_model(config, self.model)

    @torch.no_grad()
    def merge_lora_for_export(self):
        """Merge injected PEFT tuner layers and restore the base HF module layout for export."""
        try:
            from peft.tuners.tuners_utils import BaseTunerLayer
        except ImportError as exc:
            raise ImportError("PEFT is required to merge LoRA weights for VQA export") from exc

        merged = 0

        def merge_children(parent):
            nonlocal merged
            for name, child in list(parent.named_children()):
                merge_children(child)
                if isinstance(child, BaseTunerLayer):
                    if not callable(getattr(child, "merge", None)) or not callable(getattr(child, "get_base_layer", None)):
                        raise TypeError(f"PEFT layer {type(child).__name__} cannot be merged and unwrapped")
                    if not getattr(child, "active_adapters", None):
                        raise ValueError(f"PEFT layer {type(child).__name__} has no active adapter to merge")
                    child.merge(safe_merge=True)
                    if not getattr(child, "merged_adapters", None):
                        raise RuntimeError(f"PEFT layer {type(child).__name__} did not merge an adapter")
                    setattr(parent, name, child.get_base_layer())
                    merged += 1

        merge_children(self.model)
        if not merged:
            raise ValueError("No injected PEFT tuner layers found to merge")
        return self.model

    def configure_internvl(self):
        """Applies specific configurations required for the InternVL model."""
        self.model.system_message = self.system_prompt
        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.model.img_context_token_id = self.img_context_token_id
        print("InternVL model configured.")

    def forward(self, pixel_values: Union[torch.Tensor, List[str]], questions: List[str],
                num_patches_list: Optional[List[int]] = None, image_short_sides=None,
                return_attention_mask: bool = False) -> Union[torch.Tensor, tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """The language model's final hidden states (B, tokens, hidden), the same values as `hidden_states[-1]` of
        the chat model's forward. When requested, also return the valid-token mask for planning.
        A missing mask means every position is valid."""
        if not self.model:
            raise RuntimeError("Backbone model has not been initialized. Call initialize() on the agent first.")
        if self.model_type == "qwen":
            return self.forward_qwen(pixel_values, questions, image_short_sides, return_attention_mask=return_attention_mask)
        
        model_dtype = next(self.model.parameters()).dtype

        # one entry of num_patches_list per <image> placeholder, in prompt order
        counts = iter(num_patches_list)
        queries = []
        for question in questions:
            if pixel_values is not None and '<image>' not in question:
                question = '<image>\n' + question
            
            # InternVL2.5's chat template (FastChat-style conversation "internvl2_5")
            query = (f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n"
                     "<|im_start|>assistant\n")

            for _ in range(query.count('<image>')):
                image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * next(counts) + IMG_END_TOKEN
                query = query.replace('<image>', image_tokens, 1)
            queries.append(query)
        self.tokenizer.padding_side = 'left'
        model_inputs = self.tokenizer(queries, padding='max_length', max_length=self.max_length)
        longest = max(map(len, model_inputs['input_ids']))
        if longest > self.max_length:
            raise ValueError(f"VLM prompt has {longest} tokens > max_length {self.max_length} "
                             f"(images tiled into up to {max(num_patches_list)} patches)")
        device = torch.device(self.device)
        pin = device.type == "cuda"
        input_ids = torch.tensor(model_inputs['input_ids'], pin_memory=pin).to(device, non_blocking=True)
        attention_mask = torch.tensor(model_inputs['attention_mask'], pin_memory=pin).to(device, non_blocking=True)

        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)

        # InternVLChatModel.forward without the LM head: image features replace the <IMG_CONTEXT> embeddings in
        # prompt order (masked_scatter instead of its boolean-index assignment, which syncs with the host)
        language_model = self.model.language_model
        embeds = language_model.get_input_embeddings()(input_ids)
        vit_embeds = self.model.extract_feature(pixel_values.to(model_dtype))
        selected = (input_ids == self.img_context_token_id).unsqueeze(-1)
        embeds = embeds.masked_scatter(selected, vit_embeds.reshape(-1, embeds.shape[-1]).to(embeds.dtype))
        hidden = language_model.get_decoder()(
            inputs_embeds=embeds, attention_mask=attention_mask, position_ids=position_ids, use_cache=False,
        ).last_hidden_state
        return (hidden, attention_mask.bool()) if return_attention_mask else hidden

    def forward_qwen(self, image_paths: List, questions: List[str], image_short_sides=None,
                     return_attention_mask: bool = False):
        if process_vision_info is None:
            raise ImportError("qwen_vl_utils is required for Qwen-VL preprocessing.")
        if not isinstance(image_paths, list):
            raise TypeError("Qwen-VL backbone expects a list of samples containing paths or PIL images.")
        if len(image_paths) != len(questions) or (image_short_sides is not None and len(image_short_sides) != len(questions)):
            raise ValueError("Qwen image batches, questions and per-view sizes must have equal lengths")

        messages_batch = []
        for index, (image_path, question) in enumerate(zip(image_paths, questions)):
            paths = [image_path] if isinstance(image_path, (str, Image.Image)) else list(image_path)
            messages_batch.append([
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": [
                        *qwen_image_content(paths, image_short_sides[index] if image_short_sides is not None else None),
                        {"type": "text", "text": question.replace("<image>\n", "").replace("<image>", "")},
                    ],
                },
            ])

        texts = [
            self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            for messages in messages_batch
        ]
        image_inputs = []
        video_inputs = []
        for messages in messages_batch:
            image_input, video_input = process_vision_info(messages)
            image_inputs.extend(image_input or [])
            video_inputs.extend(video_input or [])

        model_inputs = self.tokenizer(
            text=texts,
            images=image_inputs,
            videos=video_inputs or None,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        limit = self.qwen_max_input_tokens
        if limit is not None and model_inputs["input_ids"].shape[-1] > limit:
            raise ValueError(f"Qwen prompt exceeds qwen_max_input_tokens={limit}; reduce the image sizes or camera count")
        # The processor is on the CPU. Uniform-length batches can use the planner's unmasked attention kernel.
        has_padding = return_attention_mask and not model_inputs["attention_mask"].all().item()
        device = torch.device(self.device)
        if device.type == "cuda":
            model_inputs = {
                key: (
                    value.pin_memory().to(device, non_blocking=True)
                    if torch.is_tensor(value) and value.device.type == "cpu"
                    else value.to(device, non_blocking=True)
                    if torch.is_tensor(value)
                    else value
                )
                for key, value in model_inputs.items()
            }
        else:
            model_inputs = model_inputs.to(device)

        # The generation model's own hidden_states[-1]: for Qwen3-VL it is the last decoder layer before the final
        # norm, unlike self.model.model's. logits_to_keep=1 leaves the LM head one position instead of every token.
        hidden = self.model(**model_inputs, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states[-1]
        if return_attention_mask:
            return hidden, model_inputs["attention_mask"].bool() if has_padding else None
        return hidden

    def forward_qwen_prepared(self, features: dict, return_attention_mask: bool = False):
        """Forward pass on Qwen tensors pre-processed by DataLoader workers and prefetched to device."""
        device = torch.device(self.device)
        model_inputs = {}
        for key, value in features.items():
            if not key.startswith("qwen_") or not torch.is_tensor(value):
                continue
            name = key[len("qwen_"):]
            if value.device != device:
                if device.type == "cuda" and value.device.type == "cpu":
                    value = value.pin_memory().to(device, non_blocking=True)
                else:
                    value = value.to(device, non_blocking=(device.type == "cuda"))
            model_inputs[name] = value
        limit = self.qwen_max_input_tokens
        if limit is not None and model_inputs["input_ids"].shape[-1] > limit:
            raise ValueError(f"Qwen prompt exceeds qwen_max_input_tokens={limit}; reduce the image sizes or camera count")
        has_padding = features.get("qwen_has_padding")
        if return_attention_mask and has_padding is None:
            has_padding = not model_inputs["attention_mask"].all().item()
        hidden = self.model(**model_inputs, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states[-1]
        if return_attention_mask:
            return hidden, model_inputs["attention_mask"].bool() if has_padding else None
        return hidden

    def forward_vqa(self, features: dict) -> torch.Tensor:
        """Answer-only causal LM loss over the same VLM used by planning."""
        labels = features["labels"]
        answer_lengths = features["answer_lengths"]
        answer_tokens = max(int(length) for length in answer_lengths)
        if answer_tokens < 1:
            raise ValueError("VQA batch has no supervised answer tokens")
        targets = labels[:, -answer_tokens:]

        if self.model_type == "qwen":
            inputs = {key: features[key] for key in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
                      if key in features}
            # Answers are right-aligned, so keep only the answer predictors and one preceding position.
            logits = self.model(**inputs, use_cache=False, logits_to_keep=answer_tokens + 1).logits[:, :-1]
            return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)

        input_ids, attention_mask = features["input_ids"], features["attention_mask"]
        language_model = self.model.language_model
        embeds = language_model.get_input_embeddings()(input_ids)
        pixel_values = features["pixel_values"]
        if pixel_values is not None and "num_patches" in features:
            vit_embeds = self.model.extract_feature(pixel_values.to(next(self.model.parameters()).dtype))
            selected = (input_ids == self.img_context_token_id).unsqueeze(-1)
            embeds = embeds.masked_scatter(selected, vit_embeds.reshape(-1, embeds.shape[-1]).to(embeds.dtype))
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        hidden = language_model.get_decoder()(
            inputs_embeds=embeds, attention_mask=attention_mask, position_ids=position_ids, use_cache=False,
        ).last_hidden_state
        head = language_model.get_output_embeddings()
        if head is None:
            raise RuntimeError("InternVL language model has no output embedding / LM head")
        predictors = hidden[:, -answer_tokens - 1:-1]
        logits = head(predictors)
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
    
