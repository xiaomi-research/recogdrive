#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
NAVSIM_TREE="${NAVSIM_TREE:-1.1}"
case "${NAVSIM_TREE}" in
  1.1|2.0) ;;
  *) echo "NAVSIM_TREE must be 1.1 or 2.0, got ${NAVSIM_TREE}" >&2; exit 1 ;;
esac

export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-/path/to/NAVSIM/dataset/maps}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-/path/to/NAVSIM/exp}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-${REPO_ROOT}/navsim${NAVSIM_TREE}}"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/path/to/NAVSIM/dataset}"

TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"
MODEL_FAMILY="${MODEL_FAMILY:-internvl3}"       # internvl3 | qwenvl3
TRAINING_TARGET="${TRAINING_TARGET:-waypoint}"  # waypoint | delta
TRAIN_STAGE="${TRAIN_STAGE:-il}"                # il | rl
SAMPLING_METHOD="${SAMPLING_METHOD:-ddim}"      # ddim | ddpm | flow
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-adamw}"       # adamw | muon
GRPO_OBJECTIVE="${GRPO_OBJECTIVE:-main}"        # main | ppo; ppo is an explicit algorithm change
if [[ -z "${LR_SCHEDULE:-}" ]]; then
  _LR_SCHEDULE_UNSET=1
  LR_SCHEDULE="main"
fi
WAYMOE2E="${WAYMOE2E:-False}"
if [[ "${WAYMOE2E,,}" == "true" ]]; then
  CACHE_HIDDEN_STATE="${CACHE_HIDDEN_STATE:-False}"
else
  CACHE_HIDDEN_STATE="${CACHE_HIDDEN_STATE:-True}"
fi
case "${CACHE_HIDDEN_STATE,,}" in
  true|false) ;;
  *) echo "CACHE_HIDDEN_STATE must be True or False" >&2; exit 1 ;;
esac
WAYMOE2E_TRAIN_SPLIT="${WAYMOE2E_TRAIN_SPLIT:-training}"
WAYMOE2E_VAL_SPLIT="${WAYMOE2E_VAL_SPLIT:-val}"

case "${MODEL_FAMILY}" in
  internvl3)
    VLM_TYPE="${VLM_TYPE:-internvl}"
    VLM_PATH="${VLM_PATH:-/path/to/internvl3_pretrain_model}"
    VLM_HIDDEN_SIZE="${VLM_HIDDEN_SIZE:-null}"
    ;;
  qwenvl3)
    VLM_TYPE="${VLM_TYPE:-qwen}"
    VLM_PATH="${VLM_PATH:-/path/to/qwenvl3_pretrain_model}"
    VLM_HIDDEN_SIZE="${VLM_HIDDEN_SIZE:-null}"
    ;;
  *)
    echo "Unsupported MODEL_FAMILY=${MODEL_FAMILY}. Use internvl3 or qwenvl3." >&2
    exit 1
    ;;
esac

case "${TRAINING_TARGET}" in
  waypoint|delta) ;;
  *) echo "TRAINING_TARGET must be waypoint or delta, got ${TRAINING_TARGET}" >&2; exit 1 ;;
esac
case "${SAMPLING_METHOD}" in
  ddim|ddpm|flow) ;;
  *) echo "SAMPLING_METHOD must be ddim, ddpm, or flow, got ${SAMPLING_METHOD}" >&2; exit 1 ;;
esac
case "${OPTIMIZER_TYPE}" in
  adamw|muon) ;;
  *) echo "OPTIMIZER_TYPE must be adamw or muon, got ${OPTIMIZER_TYPE}" >&2; exit 1 ;;
esac

case "${TRAIN_STAGE}" in
  il)
    GRPO="False"
    MAX_EPOCHS="${MAX_EPOCHS:-100}"
    if [[ "${_LR_SCHEDULE_UNSET:-0}" == "1" ]] && (( MAX_EPOCHS < 100 )); then
      LR_SCHEDULE="step"
      echo "MAX_EPOCHS=${MAX_EPOCHS} (< 100) with unset LR_SCHEDULE; using LR_SCHEDULE=step so cosine decay finishes at epoch ${MAX_EPOCHS}. Set LR_SCHEDULE=main to keep the 200-epoch legacy curve."
    fi
    BATCH_SIZE="${BATCH_SIZE:-4}"
    CHECKPOINT_ARGS=()
    ;;
  rl)
    GRPO="True"
    MAX_EPOCHS="${MAX_EPOCHS:-10}"
    if [[ -z "${BATCH_SIZE:-}" ]]; then
      _RL_BATCH_DEFAULT=1
      BATCH_SIZE=16
    fi
    GRPO_NUM_ITERATIONS="${GRPO_NUM_ITERATIONS:-1}"
    CHECKPOINT="${CHECKPOINT:-/path/to/${MODEL_FAMILY}_${TRAINING_TARGET}_il.ckpt}"
    METRIC_CACHE_PATH="${METRIC_CACHE_PATH:-/path/to/metric_cache_train}"
    # DDP: FSDP2's per-block hooks cost the small planner's RL passes more than sharding saves (2.19 s vs 2.69 s
    # a batch on a 3090). Muon keeps fp32 master copies so DDP bf16 keeps the VLM in bf16; AdamW needs fp32.
    if [[ "${OPTIMIZER_TYPE}" == "muon" ]]; then
      RL_PRECISION="${RL_PRECISION:-bf16}"
    else
      RL_PRECISION="${RL_PRECISION:-fp32}"
    fi
    CHECKPOINT_ARGS=(
      "agent.checkpoint_path=${CHECKPOINT}"
      "agent.metric_cache_path=${METRIC_CACHE_PATH}"
      "agent.reference_policy_checkpoint=${CHECKPOINT}"
      train.strategy=ddp
      "train.precision=${RL_PRECISION}"
    )
    ;;
  *)
    echo "Unsupported TRAIN_STAGE=${TRAIN_STAGE}. Use il or rl." >&2
    exit 1
    ;;
esac

export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-0}"
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_AVOID_RECORD_STREAMS="${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}"

GPUS="${GPUS:-8}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
if (( GPUS < GPUS_PER_NODE )); then
  GPUS_PER_NODE="${GPUS}"
fi
NNODES="${NNODES:-$(( (GPUS + GPUS_PER_NODE - 1) / GPUS_PER_NODE ))}"
NODE_RANK="${NODE_RANK:-${MLP_ROLE_INDEX:-0}}"
MASTER_ADDR="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-127.0.0.1}}"
MASTER_PORT="${MASTER_PORT:-${MLP_WORKER_0_PORT:-63669}}"

FLOW_NOISE_LEVEL="${FLOW_NOISE_LEVEL:-0.7}"
FLOW_SDE_TYPE="${FLOW_SDE_TYPE:-sde}"
DIT_TYPE="${DIT_TYPE:-small}"
VLM_SIZE="${VLM_SIZE:-small}"
LR="${LR:-1e-4}"
GRPO_NUM_ITERATIONS="${GRPO_NUM_ITERATIONS:-1}"
MAX_STEPS="${MAX_STEPS:-0}"
SKIP_VALIDATION="${SKIP_VALIDATION:-False}"
CACHE_ROOT="${CACHE_ROOT:-${NAVSIM_EXP_ROOT}/recogdrive_agent_cache}"
if [[ "${WAYMOE2E,,}" == "true" ]]; then
  CACHE_PATH="${CACHE_PATH:-${WAYMOE2E_CACHE_PATH:-/path/to/waymoe2e_recogdrive_cache}}"
else
  if [[ "${CACHE_HIDDEN_STATE,,}" == "true" ]]; then
    CACHE_PATH="${CACHE_PATH:-${CACHE_ROOT}_${MODEL_FAMILY}}"
  else
    CACHE_PATH="${CACHE_PATH:-${CACHE_ROOT}_${MODEL_FAMILY}_no_hidden_state}"
  fi
fi
EXPERIMENT_NAME="${EXPERIMENT_NAME:-training_recogdrive_${MODEL_FAMILY}_${SAMPLING_METHOD}_${TRAINING_TARGET}_${OPTIMIZER_TYPE}_${TRAIN_STAGE}_navsim${NAVSIM_TREE}}"
EXPERIMENT_UID="${EXPERIMENT_UID:-$(date +%Y.%m.%d.%H.%M.%S)}"
LOG_FILE="${LOG_FILE:-train_recogdrive_${MODEL_FAMILY}_${SAMPLING_METHOD}_${TRAINING_TARGET}_${OPTIMIZER_TYPE}_${TRAIN_STAGE}_navsim${NAVSIM_TREE}.txt}"

echo "MODEL_FAMILY=${MODEL_FAMILY}"
echo "SAMPLING_METHOD=${SAMPLING_METHOD}"
echo "TRAINING_TARGET=${TRAINING_TARGET}"
echo "OPTIMIZER_TYPE=${OPTIMIZER_TYPE}"
echo "TRAIN_STAGE=${TRAIN_STAGE}"
echo "NAVSIM_TREE=${NAVSIM_TREE}"
echo "VLM_TYPE=${VLM_TYPE}"
echo "VLM_PATH=${VLM_PATH}"
echo "CACHE_PATH=${CACHE_PATH}"
echo "CACHE_HIDDEN_STATE=${CACHE_HIDDEN_STATE}"
echo "WAYMOE2E=${WAYMOE2E}"
echo "NAVSIM_DEVKIT_ROOT=${NAVSIM_DEVKIT_ROOT}"
_HEAVY_ONLINE_RL=0
_HAS_AC_OVERRIDE=0
_HAS_COMPILE_OVERRIDE=0
for _arg in "$@"; do
  case "${_arg}" in
    train.activation_checkpointing=*|+train.activation_checkpointing=*)
      _HAS_AC_OVERRIDE=1
      ;;
    train.compile=*|+train.compile=*)
      _HAS_COMPILE_OVERRIDE=1
      ;;
  esac
done
if [[ "${CACHE_HIDDEN_STATE,,}" == "false" ]]; then
  for _arg in "$@"; do
    case "${_arg}" in
      agent.cam_type=multi|agent.train_backbone=true|agent.train_backbone=True)
        _HEAVY_ONLINE_RL=1
        ;;
      agent.lora_rank=*)
        if [[ "${_arg#agent.lora_rank=}" != "0" ]]; then
          _HEAVY_ONLINE_RL=1
        fi
        ;;
    esac
  done
fi
if [[ "${_RL_BATCH_DEFAULT:-}" == "1" ]]; then
  if [[ "${_HEAVY_ONLINE_RL}" == "1" ]]; then
    BATCH_SIZE=1
    echo "Online multi-view/LoRA RL defaults to BATCH_SIZE=1 per GPU to prevent OOM; set BATCH_SIZE explicitly to override."
  elif (( GPUS < 8 )); then
    BATCH_SIZE=1
    echo "RL default BATCH_SIZE=16 is for 8 GPUs; using 1 on GPUS=${GPUS}. Set BATCH_SIZE to override."
  fi
fi
if [[ "${TRAIN_STAGE}" == "rl" && "${_HEAVY_ONLINE_RL}" == "1" && "${_HAS_AC_OVERRIDE}" == "0" && "${ACTIVATION_CHECKPOINTING:-auto}" != "none" ]]; then
  if [[ "${VLM_TYPE}" == "qwen" ]]; then
    CHECKPOINT_ARGS+=('train.activation_checkpointing=[Qwen3VLTextDecoderLayer]')
  else
    CHECKPOINT_ARGS+=('train.activation_checkpointing=[Qwen2DecoderLayer]')
  fi
  if [[ "${_HAS_COMPILE_OVERRIDE}" == "0" ]]; then
    CHECKPOINT_ARGS+=('train.compile=false')
  fi
  echo "Online multi-view/LoRA RL enables decoder activation checkpointing (with train.compile=false) by default; pass ACTIVATION_CHECKPOINTING=none or train.activation_checkpointing=[] to disable."
fi
echo "GPUS=${GPUS}"
echo "BATCH_SIZE=${BATCH_SIZE}"

SMOKE_ARGS=()
if [[ "${MAX_STEPS}" != "0" ]]; then
  SMOKE_ARGS+=("max_steps=${MAX_STEPS}")
fi
if [[ "${SKIP_VALIDATION,,}" == "true" ]]; then
  SMOKE_ARGS+=("skip_validation=True")
fi

torchrun \
  --nnodes="${NNODES}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --nproc_per_node="${GPUS_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_recogdrive_train.py" \
  agent=recogdrive_agent \
  agent._target_=recogdrive.adapters.navsim.ReCogDriveAgent \
  agent.lr="${LR}" \
  agent.grpo="${GRPO}" \
  agent.vlm_path="${VLM_PATH}" \
  agent.cam_type=single \
  agent.cache_hidden_state="${CACHE_HIDDEN_STATE}" \
  agent.vlm_type="${VLM_TYPE}" \
  agent.dit_type="${DIT_TYPE}" \
  agent.vlm_size="${VLM_SIZE}" \
  agent.vlm_hidden_size="${VLM_HIDDEN_SIZE}" \
  agent.sampling_method="${SAMPLING_METHOD}" \
  agent.training_target="${TRAINING_TARGET}" \
  agent.flow_noise_level="${FLOW_NOISE_LEVEL}" \
  agent.flow_sde_type="${FLOW_SDE_TYPE}" \
  agent.optimizer_type="${OPTIMIZER_TYPE}" \
  agent.grpo_num_iterations="${GRPO_NUM_ITERATIONS}" \
  agent.grpo_objective="${GRPO_OBJECTIVE}" \
  agent.lr_schedule="${LR_SCHEDULE}" \
  agent.train_backbone=False \
  "${CHECKPOINT_ARGS[@]}" \
  trainer.params.max_epochs="${MAX_EPOCHS}" \
  dataloader.params.batch_size="${BATCH_SIZE}" \
  trainer.params.num_nodes="${NNODES}" \
  trainer.params.devices="${GPUS_PER_NODE}" \
  "${SMOKE_ARGS[@]}" \
  experiment_name="${EXPERIMENT_NAME}" \
  experiment_uid="${EXPERIMENT_UID}" \
  train_test_split="${TRAIN_TEST_SPLIT}" \
  cache_path="${CACHE_PATH}" \
  waymoe2e="${WAYMOE2E}" \
  waymoe2e_train_split="${WAYMOE2E_TRAIN_SPLIT}" \
  waymoe2e_val_split="${WAYMOE2E_VAL_SPLIT}" \
  use_cache_without_dataset=True \
  force_cache_computation=False \
  "$@" > "${LOG_FILE}" 2>&1
