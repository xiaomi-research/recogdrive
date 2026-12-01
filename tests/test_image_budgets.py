import pytest
import hashlib
import torch
from PIL import Image
from types import SimpleNamespace
from transformers.feature_extraction_utils import BatchFeature

from recogdrive.adapters.navsim.agent import prepare_vlm_inputs
from recogdrive.models.recogdrive.backbone import RecogDriveBackbone, planning_system_prompt, qwen_image_content
from recogdrive.models.recogdrive.backbone import _flex_attention_mask_torch26
from recogdrive.models.recogdrive.utils.internvl_preprocess import load_image
from recogdrive.models.recogdrive.utils.vqa_preprocess import prepare_vqa_features


@pytest.mark.parametrize("q_offset,kv_offset,query_length,kv_length", [(0, 0, 4, 4), (3, 0, 4, 7), (4, 2, 3, 5)])
def test_eager_flex_mask_keeps_causality_padding_and_cache_offsets(q_offset, kv_offset, query_length, kv_length):
    padding = torch.ones(2, kv_offset + kv_length, dtype=torch.bool)
    padding[0, :2] = False
    padding[1, -1] = False
    previous_suppression = torch._dynamo.config.suppress_errors
    mask = _flex_attention_mask_torch26(2, torch.arange(q_offset, q_offset + query_length), kv_length,
                                       kv_offset=kv_offset, attention_mask=padding)
    for batch in range(2):
        for query in range(query_length):
            for key in range(kv_length):
                actual = mask.mask_mod(torch.tensor(batch), torch.tensor(0), torch.tensor(query), torch.tensor(key))
                expected = key + kv_offset <= query + q_offset and bool(padding[batch, key + kv_offset])
                assert bool(actual) == expected
    assert torch._dynamo.config.suppress_errors == previous_suppression


def test_planning_prompt_keeps_main_text_and_matches_extended_horizon():
    assert hashlib.sha256(planning_system_prompt(4).encode()).hexdigest() == (
        "0283b83f6f2c9a4eeba82b38c0682e96e99ebd93f09811a5deac28da762c0ce2"
    )
    extended = planning_system_prompt(5)
    assert "5-second trajectory" in extended and "0.5-second intervals" in extended
    assert "4-second" not in extended and "PDM" not in extended


@pytest.mark.parametrize("horizon", [0, float("nan")])
def test_invalid_planning_horizon_is_rejected(horizon):
    with pytest.raises(ValueError, match="finite and positive"):
        planning_system_prompt(horizon)


@pytest.mark.parametrize("size,default_tiles", [((1600, 900), 9), ((900, 1600), 9), ((640, 640), 5)])
def test_actual_tiles_obey_exact_budget_and_keep_default_layout(size, default_tiles):
    image = Image.new("RGB", size, "orange")
    front = load_image(image, short_side=960, num_patches=3)
    side = load_image(image, short_side=480, num_patches=1)
    assert front.shape == (3, 3, 448, 448)
    assert side.shape == (1, 3, 448, 448)
    assert load_image(image).shape == (default_tiles, 3, 448, 448)


@pytest.mark.parametrize("count", [0, -1, 2, 3.5, True])
def test_invalid_exact_budget_is_rejected(count):
    with pytest.raises(ValueError, match="num_patches"):
        load_image(Image.new("RGB", (16, 9)), num_patches=count)


def test_planning_and_vqa_use_same_fixed_tiles(tmp_path):
    paths = [tmp_path / f"view{i}.jpg" for i in range(3)]
    for path in paths:
        Image.new("RGB", (1600, 900)).save(path)
    features = {"history_trajectory": torch.zeros(4, 3), "high_command_one_hot": torch.tensor([0., 1., 0., 0.]),
                "camera_paths": list(zip(["front", "left", "right"], map(str, paths)))}
    cameras = ["front", "left", "right"]
    planned = prepare_vlm_inputs(features, True, cameras=cameras, short_sides=(960, 480), patch_counts=(3, 1))
    assert planned["num_patches"].tolist() == [3, 1, 1]

    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": list(range(len(text.split())))}

    vqa = prepare_vqa_features({"image_paths": list(map(str, paths)), "question": "Q?", "answer": "A."},
                               Tokenizer(), "internvl", 200, num_image_token=2,
                               short_sides=(960, 480), patch_counts=(3, 1))
    assert vqa["num_patches"].tolist() == [3, 1, 1]
    with pytest.raises(ValueError, match="rebuild"):
        prepare_vlm_inputs({**features, "camera_paths": [("front", str(paths[0]))]}, True,
                           cameras=cameras, patch_counts=(3, 1))
    with pytest.raises(ValueError, match="rebuild"):
        prepare_vlm_inputs({**features, "camera_paths": []}, True, cameras=cameras, patch_counts=(3, 1))


def test_qwen_sizes_are_explicit_and_carry_actual_camera_order(tmp_path):
    image = tmp_path / "front.jpg"
    Image.new("RGB", (1600, 900)).save(image)
    paths = [str(image)] * 2
    content = qwen_image_content(paths, [480, 960])
    assert [(item["resized_width"], item["resized_height"]) for item in content] == [(853, 480), (1707, 960)]
    assert qwen_image_content(paths)[0] == {"type": "image", "image": str(image)}
    memory = Image.new("RGB", (1600, 900))
    assert qwen_image_content([memory], [480])[0]["resized_height"] == 480
    with pytest.raises(ValueError, match="one image size"):
        qwen_image_content(paths, [960])
    features = {"history_trajectory": torch.zeros(4, 3), "high_command_one_hot": torch.tensor([0., 1., 0., 0.]),
                "camera_paths": [("left", str(image)), ("front", str(image))]}
    result = prepare_vlm_inputs(features, False, cameras=["left", "front"], short_sides=(960, 480))
    assert result["image_short_sides"] == [480, 960]


@pytest.mark.parametrize("kind", ["single_path", "paths", "single_image", "images", "mixed"])
def test_qwen_forward_passes_sizes_and_rejects_over_budget_prompts(monkeypatch, tmp_path, kind):
    from recogdrive.models.recogdrive import backbone as module

    image = tmp_path / "view.jpg"
    Image.new("RGB", (1600, 900)).save(image)
    memory = Image.new("RGB", (1600, 900))
    payload = {"single_path": str(image), "paths": [str(image)], "single_image": memory,
               "images": [memory], "mixed": [str(image), memory]}[kind]
    sizes = [480, 960] if kind == "mixed" else [480]
    messages = []

    def vision_info(value):
        messages.append(value)
        return [], []

    class Processor:
        def apply_chat_template(self, *args, **kwargs):
            return "question"

        def __call__(self, **kwargs):
            return BatchFeature({"input_ids": torch.ones(1, 4, dtype=torch.long)})

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, **kwargs):
            self.calls += 1
            return SimpleNamespace(hidden_states=[torch.zeros(1, 4, 8)])

    monkeypatch.setattr(module, "process_vision_info", vision_info)
    model = RecogDriveBackbone.__new__(RecogDriveBackbone)
    torch.nn.Module.__init__(model)
    model.model_type, model.model, model.tokenizer = "qwen", Model(), Processor()
    model.device, model.max_length = "cpu", 4
    model.system_prompt = planning_system_prompt(5)
    assert model([payload], ["Q?"], image_short_sides=[sizes]).shape == (1, 4, 8)
    assert messages[0][0]["content"] == planning_system_prompt(5)
    assert messages[0][1]["content"][0]["resized_height"] == 480
    assert len(messages[0][1]["content"]) == len(sizes) + 1
    if kind in ("single_image", "images"):
        assert messages[0][1]["content"][0]["image"] is memory
    elif kind == "mixed":
        assert messages[0][1]["content"][1]["image"] is memory
        assert messages[0][1]["content"][1]["resized_height"] == 960
    model.qwen_max_input_tokens = 3
    with pytest.raises(ValueError, match="qwen_max_input_tokens"):
        model([payload], ["Q?"], image_short_sides=[sizes])
    assert model.model.calls == 1
