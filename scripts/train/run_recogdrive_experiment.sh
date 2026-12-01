#!/usr/bin/env bash
# October 17 experiment recipes. Exp3+ require an explicitly selected DDIM/Flow method.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="${EXP:-1}"
DATASET="${DATASET:-navsim}"
export TRAIN_STAGE="${TRAIN_STAGE:-il}"
case "${EXP}" in
  1) METHOD=ddim ;;
  2) METHOD=flow ;;
  3|4|5)
    : "${SAMPLING_METHOD:?Exp3+ require SAMPLING_METHOD=ddim or flow, selected from Exp1/2 results}"
    METHOD="${SAMPLING_METHOD}"
    ;;
  *) echo "EXP must be 1, 2, 3, 4, or 5" >&2; exit 2 ;;
esac
case "${METHOD}" in ddim|flow) ;; *) echo "SAMPLING_METHOD must be ddim or flow" >&2; exit 2 ;; esac
if [[ -n "${SAMPLING_METHOD:-}" && "${SAMPLING_METHOD}" != "${METHOD}" ]]; then
  echo "Exp${EXP} requires SAMPLING_METHOD=${METHOD}" >&2; exit 2
fi
case "${TRAIN_STAGE}" in il|rl) ;; *) echo "TRAIN_STAGE must be il or rl" >&2; exit 2 ;; esac
if [[ "${DATASET}" != navsim && "${EXP}" != 5 ]]; then
  echo "Waymo/PhysicalAI recipes use EXP=5" >&2; exit 2
fi
: "${VLM_PATH:?set VLM_PATH to the matching local VLM weights}"
export SAMPLING_METHOD="${METHOD}"
export CACHE_HIDDEN_STATE=False
export OPTIMIZER_TYPE=muon
export TRAINING_TARGET=waypoint
export MODEL_FAMILY=internvl3
if [[ "${EXP}" == 5 ]]; then export MODEL_FAMILY=qwenvl3; fi
if [[ "${TRAIN_STAGE}" == il ]]; then
  if (( EXP <= 2 )); then
    export MAX_EPOCHS="${MAX_EPOCHS:-100}"
    export LR_SCHEDULE="${LR_SCHEDULE:-main}"
  else
    export MAX_EPOCHS="${MAX_EPOCHS:-30}"
    export LR_SCHEDULE="${LR_SCHEDULE:-step}"
  fi
else
  export MAX_EPOCHS="${MAX_EPOCHS:-10}"
  export LR_SCHEDULE="${LR_SCHEDULE:-main}"
  : "${CHECKPOINT:?set CHECKPOINT to the matching IL checkpoint for this experiment}"
fi
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-recogdrive_exp${EXP}_${SAMPLING_METHOD}_${TRAIN_STAGE}_${DATASET}_navsim${NAVSIM_TREE:-1.1}}"
export LOG_FILE="${LOG_FILE:-${EXPERIMENT_NAME}.log}"
ARGS=("train.ema_decay=${EMA_DECAY:-0.999}" agent.train_backbone=false)
if (( EXP >= 3 )); then
  ARGS+=(agent.lora_rank=128 "agent.lora_alpha=${LORA_ALPHA:-16}" 'train.replicate_frozen=[]')
else
  ARGS+=(agent.lora_rank=0)
fi
if (( EXP >= 4 )); then
  ARGS+=(agent.cam_type=multi "agent.vlm_max_length=${VLM_MAX_LENGTH:-8704}")
fi
if [[ "${EXP}" == 4 ]]; then
  ARGS+=("agent.front_short_side=${FRONT_SHORT_SIDE:-960}"
         "agent.side_short_side=${SIDE_SHORT_SIDE:-480}"
         agent.front_num_patches=3 agent.side_num_patches=1)
elif [[ "${EXP}" == 5 ]]; then
  ARGS+=("agent.qwen_image_short_sides=[${FRONT_SHORT_SIDE:-960},${SIDE_SHORT_SIDE:-480}]"
         "agent.qwen_max_input_tokens=${VLM_MAX_LENGTH:-8704}")
fi
if (( EXP >= 4 )) && [[ "${TRAIN_STAGE}" == rl ]]; then
  export BATCH_SIZE="${BATCH_SIZE:-1}"
  _HAS_AC_OVERRIDE=0
  _HAS_COMPILE_OVERRIDE=0
  for _arg in "$@"; do
    case "${_arg}" in
      train.activation_checkpointing=*|+train.activation_checkpointing=*) _HAS_AC_OVERRIDE=1 ;;
      train.compile=*|+train.compile=*) _HAS_COMPILE_OVERRIDE=1 ;;
    esac
  done
  if [[ "${_HAS_AC_OVERRIDE}" == "0" && "${ACTIVATION_CHECKPOINTING:-auto}" != "none" ]]; then
    if [[ "${EXP}" == 4 ]]; then
      ARGS+=('train.activation_checkpointing=[Qwen2DecoderLayer]')
    else
      ARGS+=('train.activation_checkpointing=[Qwen3VLTextDecoderLayer]')
    fi
    if [[ "${_HAS_COMPILE_OVERRIDE}" == "0" ]]; then
      ARGS+=('train.compile=false')
    fi
  fi
fi
case "${DATASET}" in
  navsim)
    : "${CACHE_PATH:?set CACHE_PATH to the matching online image-path cache; Exp4/5 need multi-view}"
    ENTRY=run_recogdrive_train.sh
    if [[ "${TRAIN_STAGE}" == rl ]]; then : "${METRIC_CACHE_PATH:?set METRIC_CACHE_PATH to training PDM cache}"; fi
    ;;
  waymoe2e)
    : "${CACHE_PATH:?set CACHE_PATH to the converted Waymo cache}"
    ARGS+=(agent.trajectory_sampling.time_horizon=5)
    if [[ "${TRAIN_STAGE}" == il ]]; then ENTRY=run_recogdrive_waymoe2e_stage2_il.sh
    else ENTRY=run_recogdrive_waymoe2e_stage3_rl.sh; fi
    ;;
  physicalai)
    if [[ "${TRAIN_STAGE}" != il ]]; then echo "PhysicalAI recipe supports IL only" >&2; exit 2; fi
    export PAI_VIEWS=multi
    ENTRY=run_recogdrive_physicalai_il.sh
    ;;
  *) echo "DATASET must be navsim, waymoe2e, or physicalai" >&2; exit 2 ;;
esac
bash "${SCRIPT_DIR}/${ENTRY}" "${ARGS[@]}" "$@"
