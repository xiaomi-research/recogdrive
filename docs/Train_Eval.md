# ReCogDrive Training and Evaluation

For the October 17 Exp1–5 matrix, exact InternVL 3/1 image budgets, Qwen input differences and cognitive VQA ingestion, see [Experiment Recipes](Experiment_Recipes.md).

Functional checks can use generic local VLM weights without driving pretraining. See [the October 25 acceptance report](Framework_Acceptance_20261025.md) for current CPU/GPU/official HUGSIM evidence, exact source versions and the 2027 private matched-loader requirement. Earlier functional-test reports remain historical evidence.

## Unified CLI: Training, Evaluation, Replay & Contracts

All training, evaluation, inference, closed-loop serving, and cache-building workflows can be launched through the unified top-level CLI (`python -m drivevla` or the installed `recogdrive` entrypoint) without duplicating shell arguments:

```bash
# Dry-run static contract checks or inspect the resolved Hydra/YAML config
python -m drivevla train --check-only agent=recogdrive_agent waymoe2e=true \
  agent.vlm_path=/path/to/qwen cache_path=/path/to/waymo_cache

# Launch distributed training from YAML/Hydra config + overrides (writes atomic config.yaml beside checkpoints)
torchrun --nproc_per_node=8 -m drivevla train \
  agent=recogdrive_agent data_loader=physicalai \
  agent.vlm_path=/path/to/qwen physicalai.root=/path/to/pai_cache

# Evaluate one or multiple checkpoints across multiple benchmarks (auto-discovers config.yaml)
python -m drivevla eval \
  --checkpoint /exp/seed0/best-EMA.ckpt /exp/seed1/best-EMA.ckpt \
  --benchmarks navsim,physicalai,drivelm \
  --output-dir /exp/eval_summary \
  evaluator.metric_cache_path=/path/to/metric_cache \
  evaluator.vqa.data=/path/to/drivelm.json
```

- **Automatic Checkpoint Replay (`drivevla/config/replay.py`)**: Every run saves a resolved `config.yaml` in `output_dir` (and falls back to legacy `code/hydra/config.yaml` automatically). Architectural and normalization fields (`vlm_type`, `dit_type`, `lora_rank`, `cam_type`, `sampling_method`, `trajectory_sampling`, `action_norm_min/max`, image budgets) are locked at evaluation time; only inference-only fields (`agent.vlm_path`, `evaluator.*`, dataset overrides) are accepted unless explicitly unlocked via `--allow-agent-override`.
- **Multi-Seed & Ensemble**: Passing multiple `--checkpoint` paths runs each seed and writes `summary.json` + `summary.md` with per-benchmark `mean ± std`; passing `--ensemble` averages `(x, y)` and circular-mean `heading` across checkpoints for open-loop / NAVSIM benchmarks.
- **Fail-Fast Contracts & Sealed Cache Manifests**: `verify_training_contract` and `verify_eval_contract` (`drivevla/contract.py`) run before loading model weights (pass `contract.strict=false` or `--no-strict-contract` to downgrade errors to warnings). Cache builders (`waymoe2e`, `physicalai`, `navsim` 1.1/2.0) unseal `manifest.yaml` before building and atomically seal it upon completion; legacy caches without `manifest.yaml` warn unless `contract.require_cache_manifest=true` / `--require-cache-manifest` is passed.
- **Anti-Leakage, Camera Rectification & Sharded LMDB**:
  - `python -m drivevla.data.physicalai` accepts `--nurec-root` / `--exclude-clips-file` to strip NuRec/AlpaSim evaluation clips from PhysicalAI-AV training caches (recorded in `manifest.yaml`), `--rectify` / `--rectify-config` for unified f-theta fisheye & pinhole virtual camera reprojection (also supported in AlpaSim via `--rectify-config` or `ALPASIM_RECTIFY_CONFIG`), and `--format lmdb` for sharded LMDB caches with embedded JPEG bytes (zero small `.gz`/`.jpg` files).
  - Existing `.gz` caches can be losslessly packed into sharded LMDB via `python -m drivevla cache pack-lmdb --src <gz_cache> --dst <lmdb_cache>`. Set `local_cache_dir=/tmp/recogdrive_ssd` (or `RECOGDRIVE_LOCAL_CACHE_DIR`) to lazily stage LMDB shards onto node-local SSD on first read.
- **Training Runtime Hardening, Evaluation Sharding, Visualization & Parity Tools**:
  - `drivevla/train/runtime_ops.py` adds `faulthandler`, cgroup `available_cpu_count()`, and opt-in `train.step_watchdog_timeout_s`; `drivevla/adapters/__init__.py` provides `isolated_evaluation_state` (zero RNG/mode bleed during in-training eval) and `compute_parameter_dtypes` mixed-precision checkpoint restoration; `train.keep_last_n_resume`, `train.keep_last_n_epoch_ckpts`, and `train.global_batch` remain opt-in (defaults preserve exact legacy behavior).
  - `drivevla/eval/sharding.py` provides lock-free Parquet/JSONL sharded trajectory export and zero-tolerance coverage merging; `drivevla/eval/navsim.py` pins `PYTHONHASHSEED` and records `navsim_coverage.json`; `tools/soup_checkpoints.py` performs architecture-verified Model Soup averaging; `tools/verify.py` consolidates 4-gate zero-drift parity checks.
  - `drivevla/data/local_mirror.py` (cross-process `flock` NFS→NVMe Copy-on-Read), `drivevla/data/plausibility.py` (physical plausibility filter), and `drivevla/vis/report.py` (Day-0 calibration back-projection check, headless Worst-K HTML failure dashboard, and optional Rerun `.rrd` export) extend the existing `data/` and `vis/` packages without adding heavy dependencies.
  - Both `navsim1.1` and `navsim2.0` `default_training.yaml` inherit shared defaults from `drivevla/config/hydra/drivevla_base.yaml`; version-pinned closed-loop templates live in `configs/eval/{odyssey,navsafe}_template.yaml`, and structured multi-seed ablation records follow [docs/research_logs.md](research_logs.md).
- **Backward Compatibility**: All existing `scripts/train/*.sh`, `scripts/evaluation/*.sh`, and `scripts/verify/{navsim_eval,closedloop_eval}.py` workflows remain intact (`--training-config` is now optional when `config.yaml` or `code/hydra/config.yaml` exists next to the checkpoint).

## Stage 1: Vision-Language Models Driving Pretraining

First, you need to download **13 QA datasets** (e.g., *DriveLM*, *LingoQA*, etc.) as mentioned in the paper.  
Due to dataset privacy policies, we are currently unable to release the JSON files. These files may be released later if permission is granted by the dataset authors. Once obtained, you should configure the corresponding JSON files under `./internvl_chat/shell/data_info`.

You can also generate the **ReCogDrive dataset on NAVSIM** following the steps below:

```bash
cd ./scripts
sh generate_dataset/generate_internvl_dataset.sh              # trajectory dataset
sh generate_dataset/generate_internvl_dataset_pipeline.sh     # auto-labeled dataset with pipeline
```
Note: Before running the pipeline script, you need to deploy the corresponding VLM using vllm or Sglang for automatic generation.

Next, download the pretrained VLM weights from HuggingFace. ReCogDrive supports InternVL checkpoints up to InternVL3, including earlier InternVL versions, and QwenVL3 checkpoints. For InternVL3, examples include:
👉 [InternVL3-2B Weights](https://huggingface.co/OpenGVLab/InternVL3-2B)
👉 [InternVL3-8B Weights](https://huggingface.co/OpenGVLab/InternVL3-8B)

For QwenVL3, set `agent.vlm_type=qwen` and point `agent.vlm_path` to the QwenVL3 checkpoint. QwenVL3 requires a Transformers version with Qwen3-VL support and `qwen-vl-utils`. ReCogDrive will infer the Qwen hidden size from the checkpoint config when possible; if you use precomputed hidden-state caches from a custom model, set `agent.vlm_hidden_size` to match the cached feature dimension.

After downloading, go to `./internvl_chat/shell/internvl3.0/2nd_finetune` and configure the training script.  
You can launch the pretraining process with the following commands:

```bash
cd /path/to/internvl_chat
sh ./shell/internvl3.0/2nd_finetune/internvl3_8b_dynamic_res_2nd_finetune_recogdrive_pretrain.sh
```

### Driving VQA evaluation (DriveLM, LingoQA, DriveBench)

`drivevla/eval/vqa` answers the questions with lmdeploy (one worker per visible GPU, resumable) and writes the benchmark's prediction files plus `score.json`. It needs `pip install lmdeploy`; DriveBench language metrics also need `language-evaluation`, and `--gpt` reads `OPENAI_API_KEY`. The default TurboMind engine matches the reported numbers; `--backend pytorch` runs lmdeploy's PyTorch engine where the TurboMind build does not match the installed torch.

```bash
# DriveLM: output.json and submission.json for the DriveLM server
python -m drivevla.eval.vqa drivelm --model /path/to/vlm --data v1_1_val_nus_q_only.json --image-root /path/to/nuscenes --out out/drivelm
# LingoQA: Lingo-Judge accuracy
python -m drivevla.eval.vqa lingoqa --model /path/to/vlm --data /path/to/LingoQA/val.parquet --image-root /path/to/LingoQA/images/val --out out/lingoqa
# DriveBench: clean or --corruption Fog / NoImage / ...
python -m drivevla.eval.vqa drivebench --model /path/to/vlm --data drivebench-test-final.json --image-root /path/to/toolkit --out out/drivebench
```

The same benchmarks run as training evaluators, e.g. `evaluator.name=lingoqa evaluator.vqa.data=... evaluator.vqa.image_root=...`; they score the `*_vlm` export when the backbone is trained, otherwise `agent.vlm_path`.


## Stage 2: Diffusion Planner Imitation Learning

You can download our pretrained **ReCogDrive VLM** from [ReCogDrive VLM](https://huggingface.co/collections/owl10/recogdrive-68bafa143de172bab8de5752).  

Run these commands from the repository root. The default main-compatible recipe uses cached VLM hidden states and waypoint labels. Rebuilding hidden states requires the exact VLM weights, view configuration and prediction horizon. Online encoding is explicit: set `CACHE_HIDDEN_STATE=False`, build the image-path cache, and use that cache for LoRA, full VLM tuning or mixed VQA/planning.


### Step 1: Cache inputs and labels
```bash
# cache dataset for training
VLM_PATH=/path/to/ReCogDrive_2b GPUS=4 bash scripts/cache_dataset/run_caching_recogdrive_hidden_state.sh
```

### Step 2: Configure and run training

Set the paths (`VLM_PATH`, `CACHE_PATH`, `GPUS`, ...) and start training:

```bash
bash scripts/train/run_recogdrive_internvl3_waypoint_il.sh
```

By default, the diffusion planner trains with waypoint targets. You can also train with delta targets:

```bash
bash scripts/train/run_recogdrive_internvl3_delta_il.sh
```

The training cache always stores waypoint targets. In delta mode, targets are converted after loading the cache, so waypoint and delta training can share the same `CACHE_PATH`. Delta targets are per-step trajectory velocities computed from NAVSIM waypoints. The delta normalization constants (`DELTA_NORM_MIN` / `DELTA_NORM_MAX`) are built into the planner and were recomputed from `Navsim_Traj/dataset_navsim_traj.jsonl` in [ReCogDrive_Pretraining](https://huggingface.co/datasets/owl10/ReCogDrive_Pretraining/tree/main/Navsim_Traj), so nothing needs to be passed.

The `recogdrive` trainer (FSDP2 or DDP, torchrun, one or several nodes) is launched by `scripts/train/run_recogdrive_train.sh`; wrapper scripts fix the pretrained VLM family, target type, sampler and stage, the main ones being:

| VLM | Target | Stage | Script |
| :---: | :---: | :---: | :--- |
| InternVL3 | waypoint | IL | `scripts/train/run_recogdrive_internvl3_waypoint_il.sh` |
| InternVL3 | waypoint | RL | `scripts/train/run_recogdrive_internvl3_waypoint_rl.sh` |
| InternVL3 | delta | IL | `scripts/train/run_recogdrive_internvl3_delta_il.sh` |
| InternVL3 | delta | RL | `scripts/train/run_recogdrive_internvl3_delta_rl.sh` |
| QwenVL3 | waypoint | IL | `scripts/train/run_recogdrive_qwenvl3_waypoint_il.sh` |
| QwenVL3 | waypoint | RL | `scripts/train/run_recogdrive_qwenvl3_waypoint_rl.sh` |
| QwenVL3 | delta | IL | `scripts/train/run_recogdrive_qwenvl3_delta_il.sh` |
| QwenVL3 | delta | RL | `scripts/train/run_recogdrive_qwenvl3_delta_rl.sh` |

Others in `scripts/train/` cover DDPM and flow sampling, Muon, NAVSIM 2.0, UniDriveVLA's Qwen-VL and WOD-E2E. These wrappers call `scripts/train/run_recogdrive_train.sh`. Override paths with environment variables such as `VLM_PATH`, `CACHE_PATH`, `CHECKPOINT`, and `METRIC_CACHE_PATH`; any extra arguments are passed to Hydra, for example:

```bash
bash scripts/train/run_recogdrive_internvl3_waypoint_il.sh \
  train.activation_checkpointing=[LightningDiTBlock] \
  evaluator.name=navsim evaluator.metric_cache_path=/path/to/metric_cache
```

The `train.*` block of `default_training.yaml` sets parallelism and precision (`strategy`, `precision`, `reshard_after_forward`, `hsdp_shard_size`, `replicate_frozen`, `compile`, `activation_checkpointing`, `activation_checkpointing_layers`, `resume`). `data_loader` picks a registered dataset loader (`navsim`, `waymoe2e`, `nuscenes`, `physicalai`, `mixture`); a new dataset registers a loader (see below) and returns `(features, targets, token)` samples. The ReCogDrive model has one implementation in `drivevla/models/recogdrive/` + `drivevla/adapters/navsim/`. Both NAVSIM trees retain compatibility imports under `navsim/agents/recogdrive/`, so training and evaluation use the same code and checkpoint layout. The agent's `worker_transform()` (prompt, image path, InternVL tiles) runs in the dataloader workers for every data loader. The VLM backbone returns the same final hidden states as before without the LM head's logits over the whole prompt, which nothing used: InternVL runs only its language model's decoder, Qwen-VL keeps the logits of one position (InternVL3-2B, 4 samples per RTX 3090: about 7% faster steps and 3.8 GiB less memory). InternVL's language model attends with flex attention: the left-padded prompts need a causal + padding mask, which puts SDPA on a kernel whose backward costs 8x its forward, while flex skips the masked blocks (outputs equal up to bf16 rounding, as close to fp32 as SDPA's). On an RTX 3090 planner-only steps are 13% faster (1.06 s instead of 1.22 s) and LoRA steps 33% faster (2.47 s instead of 3.68 s). `evaluator.*` scores checkpoints with the NAVSIM tree's own PDMS/EPDMS entry. Periodic evaluation (`evaluator.every_n_epochs`) generates the trajectories with the training model on the training GPUs and runs the official scoring on CPU in the background, so it never competes with training for GPUs; `evaluator.split_overrides` can restrict it to a scene subset. The final evaluation runs the trained agent after training has released the GPUs. Other GPU evaluators (VQA) wait for the end of training unless `evaluator.gpus` names GPUs training does not use. `optimizer_type=muon` works with FSDP2: each matrix is orthogonalized once, by one rank. Its orthogonalized updates are scaled by `0.2 * sqrt(max(rows, cols))` to AdamW's update RMS (Moonlight's calibration, used by DMuon / WALL-OSS), so Muon runs with the learning rate and weight decay tuned for AdamW. Muon does not need fp32 parameters: as in DMuon (WALL-OSS), a parameter kept in bf16 gets an fp32 master copy in the optimizer, which takes the momentum, weight decay and update and is written back to the bf16 weight. So `train.strategy=ddp train.precision=bf16` trains Muon with bf16 weights (gradients are averaged in fp32, the EMA is kept in fp32); optimizers without master copies are refused there, and FSDP keeps fp32 master shards for every optimizer. The training log reports `step_ms`, `data_wait_ms`, and `samples/s`. The default `agent.lr_schedule=main` keeps the original epoch schedule (IL: 3 warmup epochs over a 200-epoch cosine, minimum 1e-6; RL: 10 epochs without warmup, minimum 0). `agent.lr_schedule=step` explicitly schedules over the configured number of optimizer steps.

### Mixed VQA and planning training

For VQA with planning IL, use `scripts/train/run_recogdrive_vqa_planning_il.sh`; for VQA mixed with NAVSIM PDM-GRPO planning, continue from a stage-2 checkpoint with `scripts/train/run_recogdrive_vqa_planning_rl.sh`:

```bash
CHECKPOINT=/path/to/stage2.ckpt \
METRIC_CACHE_PATH=/path/to/navtrain_metric_cache \
CACHE_PATH=/path/to/navsim_image_path_cache \
VLM_PATH=/path/to/matching_vlm \
VQA_TRAIN_JSONL=/path/to/vqa/train.jsonl \
VQA_VAL_JSONL=/path/to/vqa/val.jsonl \
GPUS=4 bash scripts/train/run_recogdrive_vqa_planning_rl.sh
```

This alternates task batches through one trainable VLM. The PDM metric cache must match the NAVSIM planning training split. Keep `MODEL_FAMILY`, VLM weights, sampler, prediction horizon and LoRA settings aligned with the checkpoint; set `PLANNING_WEIGHT` and `VQA_WEIGHT` to change the task ratio. For the accepted scope and evidence, see [Repo Completion](Repo_Completion.md).

### Adapters, data sources, benchmarks, monitoring and inference

**Adapters.** A model plugs in as a policy adapter (contract in `drivevla/adapters/__init__.py`): `trajectory_sampling`, `forward` (training: an object with `.loss`; eval: `{"pred_traj": (B, poses, 3)}`), `compute_loss`, `get_optimizers`, `get_target_builders`, and optionally `worker_transform(image_augment=None)`. Data sources and benchmarks only see this contract, so adding either leaves the model alone. `drivevla/adapters/template.py` (`agent=recogdrive_template`) is a minimal ego-state MLP planner to copy for a new model; it trains on every data source and every open-loop benchmark scores it.

**Data sources.** Samples follow the contract in `drivevla/data/registry.py`: 4 history poses at 0.5 s, the 8-dim ego status, `camera_paths` (every camera the source has, front first) and the future trajectory at the model's horizon, all in the current ego frame. A new source is a function decorated with `@register("name")`, in a module listed in `plugins=[my_pkg.my_source]` when it lives outside this repository. Several sources train together with per-source weights (each source's share of the draws follows its weight; validation concatenates the sources):

```bash
... data_loader=mixture \
  'mixture=[{loader: navsim, weight: 1.0}, {loader: waymoe2e, weight: 0.5, overrides: {cache_path: /path/to/wod_cache}}]'
```

On several GPUs a step waits for its slowest rank, and a source's images tile differently (NAVSIM's front view makes 9 InternVL tiles, WOD-E2E's 3). When the sources' tile counts differ, each step's samples are dealt to the ranks costliest first, so their vision work evens out; the draws themselves do not change. For a half-and-half 9-/3-tile mixture with 4 samples per GPU, the slowest rank of a step goes from 27.3 to 25.7 tiles on 2 GPUs, 30.0 to 26.3 on 4 and 32.1 to 26.5 on 8 (mean 24); a nuScenes + WOD-E2E mixture on 4 RTX 3090s steps in 1.00 s instead of 1.02 s.

PhysicalAI-AV (`nvidia/PhysicalAI-Autonomous-Vehicles`) is gated by the NVIDIA AV dataset license, which forbids distributing derived data, so its cache is built where it is used: download a subset in the Hugging Face layout (`clip_index.parquet`, `labels/egomotion/egomotion.chunk_*.zip`, `camera/<camera>/<camera>.chunk_*.zip`), then `python -m drivevla.data.physicalai --src /path/to/download --out /path/to/pai_cache [--views all]` and train with `data_loader=physicalai physicalai.root=/path/to/pai_cache` (or as a mixture source). It writes 2 Hz keyframes from the 30 fps videos, the egomotion resampled to the 0.5 s history and 5 s target in the current rig frame (rear axle on the ground), and the clip's split from `clip_index.parquet`. The data has no route, so the command is the turn of the 4 s future path, as for nuScenes. The six cameras map to front (`front_wide_120fov`), left / right (`cross_*_120fov`), back_left / back_right (`rear_*_70fov`) and back (`rear_tele_30fov`); `front_tele_30fov` has no canonical view and is skipped.

Training-split augmentation is off by default: `augment.history_dropout` and `augment.ego_status_dropout` zero the ego history / velocity and acceleration with the given probability (before the prompt is built), and `augment.color_jitter.p` (with `brightness`, `contrast`, `saturation`, `hue`), `augment.grayscale_p` and `augment.blur_p` are photometric image augmentations; geometric ones would move the scene against the labels.

**Horizon and camera views.** `agent.trajectory_sampling.time_horizon` sets the prediction horizon (4 s = 8 poses by default, 5 s for WOD-E2E). For a horizon or interval other than eight 0.5 s poses, set `CACHE_HIDDEN_STATE=False` and use online image encoding. For 5 s waypoint training, derive `agent.action_norm_min` and `agent.action_norm_max` from the training split and use the same bounds in stages 2 and 3. The planner's default forward range is 65 m. `agent.cam_type=multi` feeds the available surround views, with optional selection by `agent.cameras`. InternVL resizes the front view's short side to 960 pixels and the others to 480 by default. Its padded prompt length defaults to 8704 for multi-view and 2800 for single-view. Qwen uses its native processor sizing by default. Set `agent.qwen_image_short_sides=[960,480]` for per-view target sizes in planning and VQA. Set `agent.qwen_max_input_tokens=8704` to reject longer planning prompts before the model forward. `vqa.max_length` separately bounds the tokenized prompt plus answer during VQA training. To train from a multi-view cache, rebuild the NAVSIM cache with `agent.cam_type=multi` or convert the WOD-E2E cache with `--views all`.

**Benchmarks.** `evaluator.name` takes one benchmark or a list, `evaluator.<name>.*` overrides the shared keys for one of them, and results go to `eval/<benchmark>/<tag>/` and into the metrics as `eval/<benchmark>/<metric>`.

| `evaluator.name` | Metrics | How it runs |
| :--- | :--- | :--- |
| `navsim` | PDMS (NAVSIM 1.1), EPDMS (2.0) on `evaluator.split`: `navtest`, or on 2.0 `navhard_two_stage` / `navsafe_two_stage` with the official two-stage entry | periodic: trajectories from the training model, official scoring on CPU; final: the trained agent |
| `nuscenes` | L2 and collision rate at 1 / 2 / 3 s, ST-P3 (average up to t) and UniAD (at t) conventions | in the training process |
| `waymoe2e` | Rater Feedback Score, ADE at 3 / 5 s (needs a 5 s horizon) | in the training process, on the rater-labelled frames |
| `physicalai` | L2 at 1 / 2 / 3 s, ADE / FDE over the horizon | in the training process, on the converted val keyframes |
| `drivelm`, `lingoqa`, `drivebench` | VQA scores | child process |
| `alpasim`, `hugsim`, `neuroncap`, `navsafe` | Closed-loop driving & safety metrics | isolated official simulator subprocess |
| `odyssey` | RouteDS, SDC, PLCA, PLCS, Efficiency, Comfort | official Odyssey subprocess (NAVSIM Agent YAML) |

Two-stage splits read the synthetic second-stage scenes, and their metric cache must be built for the split. Point both the trajectory generation and the scoring entry at them; Hydra list elements containing `=` or `/` need quotes:

```bash
S="'synthetic_scenes_path=/data/navhard_two_stage/synthetic_scene_pickles','synthetic_sensor_path=/data/navhard_two_stage/sensor_blobs'"
... evaluator.name=navsim evaluator.split=navhard_two_stage evaluator.metric_cache_path=/path/to/navhard_metric_cache \
  "evaluator.split_overrides=[$S]" "evaluator.overrides=[$S]"
```

**Monitoring.** Every run writes `metrics.csv` (step, epoch, key, value: training loss, gradient norm, learning rate, step time, data wait, throughput, validation loss, benchmark metrics) and redraws `loss_curve.png` after each epoch. `monitor.wandb=online` or `offline` also logs to Weights & Biases (`pip install wandb`; a resumed run continues the same W&B run); without the package the run goes on with the CSV.

**Inference.** `scripts/infer/run_recogdrive_infer.sh` runs a checkpoint on any registered planning data source and split and writes `predictions.json` (token to ego-frame poses) plus `vis/<token>.png` (front camera and bird's-eye view of history, ground truth and prediction) for the first `VISUALIZE` samples; `SPLIT=test` with the NAVSIM loader runs every scene of `train_test_split`:

```bash
CHECKPOINT=/path/to/epoch_0010.ckpt VLM_PATH=/path/to/vlm GPUS=2 \
  bash scripts/infer/run_recogdrive_infer.sh data_loader=nuscenes nuscenes.root=/path/to/nuscenes nuscenes.version=v1.0-trainval
```

### Visualize one NAVSIM scene

Copy a scene token from a scoring CSV or the `navtest` scene filter and use the model settings for your checkpoint. This runs inference for that token and writes `predictions.json` and `vis/<token>.png` under `OUTPUT_DIR`. The image shows the front camera, ego history and predicted path for that frame.

```bash
SCENE=your_scene_token
CHECKPOINT=/path/to/last.ckpt VLM_PATH=/path/to/vlm SPLIT=test TRAIN_TEST_SPLIT=navtest \
  GPUS=1 VISUALIZE=1 OUTPUT_DIR=/path/to/one_scene \
  bash scripts/infer/run_recogdrive_infer.sh "train_test_split.scene_filter.tokens=[$SCENE]"
```

Use `NAVSIM_TREE=2.0` for the 2.0 dataset. If you know the log name, add `"train_test_split.scene_filter.log_names=[$LOG]"` with `LOG` set to the filename stem so the loader opens only that log.

### Check NAVSIM inputs before running

Add `+preflight=check` to the end of the training or inference command, or to the standalone NAVSIM 1.1 PDMS or 2.0 one-stage EPDMS scoring command. Keep the dataset, agent and checkpoint overrides from the run you want to check. The check uses the CPU and exits after printing JSON. Remove the override to start the run.

```bash
GPUS=1 CACHE_PATH=/path/to/navsim_feature_cache LOG_FILE=/tmp/navsim-preflight.log \
  bash scripts/train/run_recogdrive_train.sh +preflight=check \
  preflight.cache_config=/path/to/cache_build/code/hydra/config.yaml
```

The report identifies logs absent from the selected split and counts installed logs outside that split. It lists missing scene tokens, selected camera files or metric-cache entries as applicable. For feature caches it checks the inventory of complete feature/target pairs and reads one sample to verify the cache mode and its camera paths or hidden width. Missing scenes in cache-only training are warnings if usable scenes remain. Confirmed model or camera mismatches, missing required inputs and partial metric-cache coverage cause a nonzero exit.

Supply `preflight.cache_config` with the original cache build's Hydra config. It is also discovered at `<cache_path>/metadata/hydra/config.yaml` if you saved it there. Checkpoint settings come from `code/hydra/config.yaml` beside the `.ckpt`. Use `preflight.checkpoint_config=/path/to/original/config.yaml` if you moved the weights. When a saved config is unavailable, the report marks the artifact's model and view settings as unknown. Use trusted NAVSIM logs and caches, which use pickle.

**Closed loop.** `scripts/infer/run_recogdrive_closedloop.sh` serves a checkpoint to a closed-loop simulator (`SERVE=alpasim | hugsim | neuroncap`, with `PORT`, and `HOST=0.0.0.0` to accept other machines). `drivevla/closedloop` turns the simulator's stream into the sample contract: it keeps the episode's ego poses by timestamp, interpolates the 0.5 s history (continuing the first pose at the reported speed before there is one), takes velocity and acceleration from the simulator or from the history, and feeds the camera images from memory, so every policy adapter drives every simulator.

- **NeuroNCAP** (`SERVE=neuroncap`, port 9000): the HTTP API of its reference UniAD server (`GET /alive`, `POST /reset`, `POST /infer`). Each 0.5 s step it gets the six nuScenes cameras, `ego2world`, the CAN bus and the command and returns the first 6 poses (t + 0.5 .. 3 s) as (x, y) in the rear-axle frame, which its LQR controller tracks; the model needs at least a 3 s horizon. In neuro-ncap's run scripts, start this server in place of `inference/server.py` and point `--engine.model.port` at it.
- **HUGSIM**: HUGSIM starts its agent once per episode as `zsh <script> <cuda id> <episode dir>` and exchanges pickles over the `obs_pipe` / `plan_pipe` FIFOs there. Point `ltf_path` in its `configs/sim/<dataset>_base.yaml` at `scripts/infer/run_recogdrive_hugsim.sh`, export `CHECKPOINT` and `VLM_PATH`, and run `closed_loop.py ... --ad ltf`. Every 0.25 s the agent takes the six rendered cameras (dropping the black back views of Waymo and KITTI-360), the ego box, speed, acceleration and command, and returns the predicted (x, y) every 0.5 s in HUGSIM's lidar frame (x right, y forward), as its LTF client does; `eval.json` in the episode directory holds the HD-Score.
- **AlpaSim** (`SERVE=alpasim`, port 6789 or `ALPASIM_DRIVER_PORT`): the `egodriver.EgodriverService` gRPC driver. It needs AlpaSim's `alpasim_grpc` stubs: `pip install` the repo's `src/grpc` on python >= 3.11, or `bash scripts/infer/build_alpasim_grpc.sh /path/to/alpasim /path/to/stubs` and add that directory to `PYTHONPATH` on python 3.9. Each control step it reads the latest JPEG per camera (PhysicalAI-AV logical ids), the estimated ego poses and rig-frame dynamics, and the route, whose turn at the distance covered over the horizon (at least 10 m) gives the command; it answers with the current pose and the predicted poses as local-frame poses at absolute timestamps. Concurrent rollouts keep separate histories. `docker/alpasim/Dockerfile` packs the driver with its weights for the AlpaSim end-to-end challenge (image <= 40 GiB, <= 16 GiB GPU memory, offline).

### WaymoE2E Stage 2 / Stage 3 Training

Build the cache from the raw WOD-E2E TFRecords (front camera center-cropped to NAVSIM's 16:9 so the VLM prompt keeps its 9-patch budget, 0.5 s history spacing and targets up to 5 s in the current ego frame, intent as the driving command). `--views all` also writes the other seven cameras for multi-view training, and the rater-labelled validation frames get an `eval.gz` with the rater trajectories the Rater Feedback Score needs:

```bash
PYTHONPATH=navsim1.1:. python -m drivevla.data.waymoe2e --out ${WAYMOE2E_CACHE_PATH} --split training /path/to/wod_e2e/training_*.tfrecord-*
PYTHONPATH=navsim1.1:. python -m drivevla.data.waymoe2e --out ${WAYMOE2E_CACHE_PATH} --split val /path/to/wod_e2e/val_*.tfrecord-*
```

The resulting layout (RAP-style caches with the same keys also work):

```text
${WAYMOE2E_CACHE_PATH}/training/<token>/features.gz
${WAYMOE2E_CACHE_PATH}/training/<token>/targets.gz
${WAYMOE2E_CACHE_PATH}/val/<token>/features.gz
${WAYMOE2E_CACHE_PATH}/val/<token>/targets.gz
${WAYMOE2E_CACHE_PATH}/val/<token>/eval.gz      # rater-labelled frames only
```

Run WaymoE2E stage 2 imitation learning:

```bash
WAYMOE2E_CACHE_PATH=/path/to/waymoe2e_recogdrive_cache \
VLM_PATH=/path/to/internvl3_or_qwenvl3 \
bash scripts/train/run_recogdrive_waymoe2e_stage2_il.sh agent.trajectory_sampling.time_horizon=5
```

WaymoE2E supports 5-second stage-2 IL and stage-3 GRPO from a matching IL checkpoint. The default `waymo_ade` reward uses negative mean XY waypoint error over the logged training future. Separate rater-labelled training data enables `waymo_rfs` on that training split. For the development experiment, set `WAYMO_DEV_RFS_RL=1` to train with official `val` RFS and report the same split as a development-set result. Open-loop evaluation reports frame-level RFS/ADE. The official scenario-cluster `average_score` requires official category metadata or the evaluation server. [Waymo IL and RL commands](Waymo_RL.md)

```bash
STAGE2_CHECKPOINT=/path/to/waymo_stage2_5s.ckpt \
WAYMOE2E_CACHE_PATH=/path/to/waymoe2e_recogdrive_cache \
WAYMO_GRPO_REWARD=waymo_ade \
bash scripts/train/run_recogdrive_waymoe2e_stage3_rl.sh
```

You can also enable **EMA (Exponential Moving Average)** during training for faster convergence. Note that this may lead to very slight performance degradation. Validation then runs on the averaged weights, every checkpoint gets an `*-EMA.ckpt` twin, evaluators score the EMA twin, and the average is part of the resume state. `train.ema_decay` is the per-step decay at global batch `train.ema_reference_batch` (default 128); other batch sizes use `decay ** (batch / reference)`, which keeps the averaging horizon the same number of samples.

```bash
bash scripts/train/run_recogdrive_internvl3_waypoint_il.sh train.ema_decay=0.999
```

**LoRA on the VLM.** `agent.lora_rank` (with `agent.lora_alpha`, `agent.lora_dropout`, `agent.lora_targets`) adds peft LoRA adapters to the VLM's language model, by default its attention and MLP projections, and trains them together with the planner while the VLM's own weights stay frozen. `agent.train_backbone=true` fine-tunes the whole VLM instead; the two are exclusive. The VLM now back-propagates, so checkpoint its decoder layers' activations (`Qwen2DecoderLayer` for InternVL3). Each checkpointed layer runs its forward again in backward; `train.activation_checkpointing_layers=N` recomputes only the first N of the matched layers and keeps the others' activations. With 4 samples of 2800 tokens per RTX 3090, every InternVL3-2B decoder layer left out saves about 14 ms per step and costs about 1 GiB: all 28 layers take 2468 ms and 7.6 GiB, 16 layers 2297 ms and 19.7 GiB. Set the smallest count that still leaves memory to spare; larger GPUs can drop checkpointing altogether. The adapters are saved in the planner checkpoint (no `_vlm` export) and re-injected when an agent with the same `lora_*` settings loads it, so NAVSIM evaluation and inference need nothing else; the VQA benchmarks load a HuggingFace VLM and refuse LoRA runs until the adapters are merged.

```bash
CACHE_HIDDEN_STATE=False bash scripts/train/run_recogdrive_internvl3_waypoint_il.sh agent.lora_rank=16 'train.activation_checkpointing=[Qwen2DecoderLayer]'
```

### Step 3: Configure and Run Evaluation

After training is complete, you can configure the evaluation script and launch evaluation:

```bash
bash scripts/evaluation/run_recogdrive_agent_pdm_score_evaluation_2b.sh
```

This will evaluate your trained agent using **PDM scores** on the navtest.




## Stage 3: Diffusion Planner Reinforcement Learning Training

In this stage, we perform **reinforcement learning (RL) training** on the Diffusion Planner  to further improve planning performance.

### Step 1: Metric Caching

First, you need to cache metrics for the training and test sets, which will be used for evaluation during RL training.

> ⚠️ **Note:** As mentioned in [Issue #10](https://github.com/xiaomi-research/recogdrive/issues/10#issuecomment-3344730681), you **must use NumPy version 1.26.4 or above** to avoid potential errors during metric caching.

```bash
# cache metrics for navtrain
bash scripts/cache_dataset/run_metric_caching_train.sh

# cache metrics for navtest
bash scripts/cache_dataset/run_metric_caching.sh
```


### Step 2: Configure and Launch RL Training

After caching metrics, configure the RL training script and launch training:

```bash
CHECKPOINT=/path/to/il.ckpt METRIC_CACHE_PATH=/path/to/navtrain_metric_cache \
  bash scripts/train/run_recogdrive_internvl3_waypoint_rl.sh
```

Append `agent.grpo_reverse_gate=true` to a NAVSIM RL command to enable the reverse gate adapted from AUGUstus. A longitudinal step backwards by more than 1 cm zeros that trajectory's training reward, including the step from the ego origin to the first waypoint. The gate also applies to intentional reversing. [AUGUstus (Ye et al., 2026)](https://arxiv.org/abs/2610.16985) · [Reference implementation](https://github.com/haha-yuki-haha/AUGUstus/blob/edf3422304e4b2987e839a9212cf1176782e7380/AUGUstus_GRPO/recipe/transfusion/transfusion_reward.py#L418-L442)

For flow-matching RL, use the flow sampler:

```bash
bash scripts/train/run_recogdrive_internvl3_flow_waypoint_rl.sh
```

This uses a Flow-GRPO-style SDE rollout to obtain per-step log-probabilities. `agent.grpo_objective=main` uses the original direct log-probability objective; `agent.grpo_objective=ppo` explicitly enables a clipped ratio. The historical main branch did not provide a working Flow RL path, so this sampler is an extension. The main tunable parameters are `agent.flow_noise_level` and `agent.flow_sde_type` (`sde` or `cps`).

Before running, modify the script parameters as needed  according to your hardware and training requirements. This command will start RL training immediately after configuration.

The PDM reward of the sampled trajectories is computed on the CPU. `agent.grpo_reward_workers` processes per rank do it (default: half the CPU cores per rank, at most 16; 0 computes it in the training process): they load the batch's metric caches while the VLM runs and score its trajectories in parallel, with the same scores. A scene's trajectories are simulated and scored in one pass with the PDM reference (on NAVSIM 2.0 when the background traffic is the default log replay, which does not react to the ego), bitwise equal to scoring each trajectory on its own: per scene of 8 trajectories on one CPU core, 76 ms instead of 203 ms on NAVSIM 1.1 (with a bounding-box prefilter of the drivable-area polygons) and 121 ms instead of 358 ms on NAVSIM 2.0. The planner projects a sample's VLM features into cross-attention keys and values once for all its sampled trajectories at each denoising step, so RL memory barely grows with the group size: on an RTX 3090 a batch of 4 samples x 8 trajectories peaks at 5.8 GiB (21 GiB before) and 8 samples fit in 7.1 GiB. The RL passes of the small planner are many small kernels, and FSDP2's per-block hooks cost more there than sharding saves, so RL launchers use `train.strategy=ddp` (`train.precision=fp32` for AdamW, `train.precision=bf16` for Muon, which keeps fp32 master copies): such a batch takes 2.19 s instead of 2.69 s on an RTX 3090.


### Step 3: Configure and Run Evaluation

After training is complete, you can configure the evaluation script and launch evaluation:

```bash
bash scripts/evaluation/run_recogdrive_agent_pdm_score_evaluation_2b.sh
```
This will evaluate your trained agent using **PDM scores** on the navtest.



See [Refactor iteration and VQA/planning training](Refactor_Iteration.md) for the shared implementation, main-compatible defaults, alternating VQA/planning batches, checkpoint guarantees and verification commands.

Current source-bound framework, dataset and simulator acceptance status: [2026-10-23 layered acceptance](Framework_Acceptance_20261023.md).
