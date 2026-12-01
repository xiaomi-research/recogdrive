# ReCogDrive October 17 experiment recipes

Run these examples from the repository root with Bash. They use the launchers shipped on `update-cache`, with online image encoding, waypoint targets, Muon, and EMA.

| EXP | VLM | Views | IL epochs | Sampling |
| --- | --- | --- | --- | --- |
| 1 | frozen InternVL | front | 100 | DDIM |
| 2 | frozen InternVL | front | 100 | Flow |
| 3 | InternVL LoRA rank 128 | front | 30 | explicitly selected DDIM/Flow |
| 4 | InternVL LoRA rank 128 | surround | 30 | same selected method |
| 5 | Qwen-VL LoRA rank 128 | surround | 30 | same selected method |

The commands set EMA decay to 0.999 and LoRA alpha to 16. They use 30 IL epochs for Exp3–5 and the launcher default of 10 epochs for RL. When `MAX_EPOCHS < 100` (such as 30-epoch Exp3–5 IL) and `LR_SCHEDULE` is unset, the training launcher automatically selects `LR_SCHEDULE=step` so cosine decay finishes at `min_lr` by epoch 30 (default 100-epoch IL and 10-epoch RL keep `LR_SCHEDULE=main`). Save each run's resolved Hydra configuration together with its checkpoint.

## NAVSIM 1.1: start with Exp1/2

Set the dataset and output paths for your environment. Point `NUPLAN_MAPS_ROOT` to the extracted nuPlan maps before building the image-path cache. NAVSIM RL uses a metric cache covering the same training scene tokens. Keep the arrays below in the same Bash session for the following NAVSIM examples. [Training setup](Train_Eval.md)

```bash
export NAVSIM_TREE=1.1 GPUS=4 CACHE_HIDDEN_STATE=False OPTIMIZER_TYPE=muon
export VLM_PATH=/path/to/matching_internvl
export CACHE_PATH=/path/to/navsim_front_image_cache
bash scripts/cache_dataset/run_caching_recogdrive_no_hidden_state.sh

FROZEN=(agent.lora_rank=0 train.ema_decay=0.999)
LORA128=(agent.lora_rank=128 agent.lora_alpha=16 train.ema_decay=0.999 'train.replicate_frozen=[]')
MULTI=(agent.cam_type=multi agent.vlm_max_length=8704)

SAMPLING_METHOD=ddim MAX_EPOCHS=100 EXPERIMENT_NAME=exp1_navsim11_il LOG_FILE=exp1_navsim11_il.log \
bash scripts/train/run_recogdrive_internvl3_waypoint_il_muon.sh "${FROZEN[@]}"
SAMPLING_METHOD=flow MAX_EPOCHS=100 EXPERIMENT_NAME=exp2_navsim11_il LOG_FILE=exp2_navsim11_il.log \
bash scripts/train/run_recogdrive_internvl3_waypoint_il_muon.sh "${FROZEN[@]}"

# Set this to the method selected from Exp1/2.
SAMPLE=ddim
SAMPLING_METHOD="$SAMPLE" MAX_EPOCHS=30 EXPERIMENT_NAME=exp3_navsim11_il LOG_FILE=exp3_navsim11_il.log \
bash scripts/train/run_recogdrive_internvl3_waypoint_il_muon.sh "${LORA128[@]}"
```

Use the same initialization, split, and budget for Exp1 and Exp2. Set `SAMPLE` to the selected `ddim` or `flow` for Exp3–5. Prefix an individual training command with `MAX_STEPS=1 SKIP_VALIDATION=True` for a one-step smoke check. To produce `last.ckpt` for a follow-up stage, use a one-batch cache and set `MAX_EPOCHS=1` on the training command so the run reaches epoch export.

## Exp4: exact InternVL image budgets

```bash
export CACHE_PATH=/path/to/navsim_multi_image_cache
bash scripts/cache_dataset/run_caching_recogdrive_no_hidden_state.sh agent.cam_type=multi
EXP4=("${LORA128[@]}" "${MULTI[@]}" agent.front_short_side=960 agent.side_short_side=480
      agent.front_num_patches=3 agent.side_num_patches=1)

GPUS=1 BATCH_SIZE=1 SAMPLING_METHOD="$SAMPLE" MAX_EPOCHS=30 \
EXPERIMENT_NAME=exp4_navsim11_il LOG_FILE=exp4_navsim11_il.log \
bash scripts/train/run_recogdrive_internvl3_waypoint_il_muon.sh "${EXP4[@]}" \
  train.strategy=ddp train.precision=bf16 train.compile=false \
  'train.activation_checkpointing=[Qwen2DecoderLayer]'
```

`agent.front_num_patches=3` means two aspect-ratio-selected 448×448 crops plus one global thumbnail. `agent.side_num_patches=1` means the whole view resized to one 448×448 image. Counts include the global thumbnail. The defaults are null and continue using dynamic tiling. Explicit budgets reject missing selected cameras rather than silently training a front-only cache as Exp4.

The example uses the single-3090 settings verified for one IL update and reload. Both NAVSIM trees expose the tile fields and training evaluators inherit the agent config. Use the saved config for evaluation where supported, or pass the same model, camera, tile, LoRA, and sampling settings to the standalone evaluator. [Exp4 settings and memory check](Exp4_Navhard.md)

## Exp5: Qwen visual tokenization

```bash
QWEN_INPUT=('agent.qwen_image_short_sides=[960,480]' agent.qwen_max_input_tokens=8704)
OPTIMIZER_TYPE=muon SAMPLING_METHOD="$SAMPLE" MAX_EPOCHS=30 EXPERIMENT_NAME=exp5_navsim11_il LOG_FILE=exp5_navsim11_il.log \
VLM_PATH=/path/to/UniDriveVLA_Nusc_Base_Stage1 \
CACHE_PATH=/path/to/navsim_multi_image_cache \
bash scripts/train/run_recogdrive_qwenvl3_unidrive_il.sh "${LORA128[@]}" "${MULTI[@]}" "${QWEN_INPUT[@]}"
```

`run_recogdrive_qwenvl3_unidrive_il.sh` defaults `OPTIMIZER_TYPE=muon` even when invoked standalone (override `OPTIMIZER_TYPE=adamw` if desired). Exp5 passes target short sides of 960 for the front view and 480 for the other views to the Qwen processor, which aligns dimensions to its visual patch grid. The planning prompt is limited to 8704 tokens, including image tokens. Qwen uses its processor defaults when the two Qwen overrides are unset.

The plain Qwen3-VL-2B-Instruct weights available on the server are sufficient for a smoke check, but are not a substitute for the requested UniDriveVLA Stage1 weights in the final Exp5 comparison.

## RL and other datasets

```bash
# Exp4 RL. Use the same sampler, weights, and image cache as the matching IL run.
SAMPLING_METHOD="$SAMPLE" CHECKPOINT=/path/to/exp4_il.ckpt \
METRIC_CACHE_PATH=/path/to/navtrain_metric_cache CACHE_PATH=/path/to/navsim_multi_image_cache \
EXPERIMENT_NAME=exp4_navsim11_rl LOG_FILE=exp4_navsim11_rl.log \
bash scripts/train/run_recogdrive_internvl3_waypoint_rl.sh "${EXP4[@]}"

# NAVSIM 2.0 cache and Exp4 IL. Use the matching 2.0 data and map paths.
NAVSIM_TREE=2.0 GPUS=1 CACHE_PATH=/path/to/navsim20_multi_image_cache \
bash scripts/cache_dataset/run_caching_recogdrive_no_hidden_state.sh agent.cam_type=multi
NAVSIM_TREE=2.0 CACHE_PATH=/path/to/navsim20_multi_image_cache \
SAMPLING_METHOD="$SAMPLE" MAX_EPOCHS=30 EXPERIMENT_NAME=exp4_navsim20_il LOG_FILE=exp4_navsim20_il.log \
bash scripts/train/run_recogdrive_internvl3_waypoint_il_muon.sh "${EXP4[@]}"

# PhysicalAI multi-view cache and 5-second IL.
PYTHONPATH=navsim1.1:. python -m recogdrive.data.physicalai \
  --src /path/to/physicalai_download --out /path/to/physicalai_cache --views all
PAI_VIEWS=multi MODEL_FAMILY=qwenvl3 SAMPLING_METHOD="$SAMPLE" MAX_EPOCHS=30 \
PHYSICALAI_ROOT=/path/to/physicalai_cache VLM_PATH=/path/to/UniDriveVLA_Nusc_Base_Stage1 \
EXPERIMENT_NAME=exp5_physicalai_il LOG_FILE=exp5_physicalai_il.log \
bash scripts/train/run_recogdrive_physicalai_il.sh "${LORA128[@]}" "${QWEN_INPUT[@]}"
```

For Exp1/2 RL use `FROZEN`, the front cache, and that experiment's sampler. For Exp3 RL use `LORA128` with the front cache. For Exp4/5 online multi-view/LoRA RL, the launchers automatically default to `BATCH_SIZE=1` per GPU and enable decoder activation checkpointing (`Qwen2DecoderLayer` / `Qwen3VLTextDecoderLayer`, with `train.compile=false`) to prevent OOM even on 8-GPU nodes; on 80 GB GPUs you can raise `BATCH_SIZE` or pass `ACTIVATION_CHECKPOINTING=none` / `train.activation_checkpointing=[]`. In each case supply the corresponding IL checkpoint and a distinct experiment name and log.

For NAVSIM 1.1 PDMS or NAVSIM 2.0 one-stage EPDMS scoring, pass `TRAINING_CONFIG=/path/to/run/code/hydra/config.yaml CHECKPOINT=/path/to/run/last.ckpt OUTPUT_DIR=/path/to/new_eval` to `scripts/evaluation/run_recogdrive_agent_pdm_score_evaluation_2b.sh` (1.1) or `scripts/evaluation/run_recogdrive_agent_epdms_navsim20.sh` (2.0) to inherit the exact trained model, camera, tile, LoRA and sampler settings. For 2.0 one-stage scoring, include at least two adjacent frames from the same log, with the requested camera files for both frames, so the evaluator can calculate extended comfort.

Waymo and PhysicalAI use 5-second targets with online image encoding (`CACHE_HIDDEN_STATE=False`). When `action_norm_min`/`action_norm_max` are unset on >4-second horizons, the planner automatically uses highway-safe 5-second bounds (`[-5, -40, -π]` to `[150, 40, π]`) rather than clipping to NAVSIM's 4-second 65 m limit. To fit tighter dataset-exact bounds, run `PYTHONPATH=navsim1.1:. python -m recogdrive.data.action_norm --cache /path/to/cache --split training` and pass the printed `agent.action_norm_min`/`agent.action_norm_max` overrides for training and inherit them via `TRAINING_CONFIG` for evaluation. For Waymo, the paired multi-view IL and `WAYMO_DEV_RFS_RL=1` commands share the same model settings. RFS on the same official val used for RL is a development-set result. [Waymo IL and RL](Waymo_RL.md)

Run HUGSIM with the matching saved Hydra config and trained checkpoint, the official simulator environment, and scene assets. [Closed-loop evaluation](Closedloop_Evaluation.md)

## NAVSIM 2.0 Navhard: evaluate the selected trained checkpoint

Use the saved Hydra config from the run that produced the checkpoint. The evaluator inherits the complete agent config, including the model family, cameras, patch budgets, LoRA, sampling method and action normalization. It switches off training-only modes and runs the official two-stage scorer.

```bash
TRAINING_CONFIG=/path/to/train/run/code/hydra/config.yaml \
CHECKPOINT=/path/to/train/run/last.ckpt \
CACHE_PATH=/path/to/navhard_two_stage_metric_cache \
OUTPUT_DIR=/path/to/new/navhard_eval \
bash scripts/evaluation/run_recogdrive_agent_epdms_navsim20_two_stage.sh
```

Use the NAVSIM 2.0 test logs, matching sensor blobs/maps and the two-stage metric cache. Inspect `standalone_result.json` and `eval/standalone/eval.log`; a failed scorer or missing official score is a non-zero launcher exit. Legacy runs without `TRAINING_CONFIG` still accept explicit Hydra arguments, but their defaults are single-view InternVL and DDIM.

## Cognitive VQA records and caches

`recogdrive.data.vqa` now accepts both flat `{images, question, answer}` JSONL and the cognitive generator's `{image, conversations}` records. Alternating human/gpt pairs become independent training examples sharing the scene's images, with IDs `<scene-id>:<turn>`. Questions must be self-contained; full conversational-history supervision is not implemented. Image placeholders are supplied by preprocessing, so existing `<image>` placeholders are removed from conversation questions.

Caches are namespaced by resolved data-source configuration, split, view and prompt settings; output timestamps do not invalidate annotations. VLM answers additionally include the question, image bytes, endpoint and model ID in their cache identity. Legacy token-only VLM caches are not reused. If an endpoint replaces weights under the same model ID, use a new model ID or a new output/cache directory. Run one generation job per shared cache/output directory; parallel jobs need separate directories.

Generation writes a unique `.partial` file and atomically replaces the final JSONL only after a successful nonempty run. On failure the previous dataset is preserved; the logged partial path remains for diagnosis. Real automatic annotation still requires a working VLM endpoint; mocked API checks are not real annotations.

For generated single/multi_5 records, set `VQA_IMAGE_ROOT` (or `vqa.image_root`) to the dataset directory containing the referenced raw images. The default root is the JSONL directory and deliberately rejects paths outside it. Stitched multi_3 records reference generated cache images, so use their output directory as the image root. Generate train/val into separate JSONL files; the VQA/planning launcher requires both files and preserves their split boundaries.
