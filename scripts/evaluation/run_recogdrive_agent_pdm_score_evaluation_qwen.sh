#!/usr/bin/env bash
set -euo pipefail

# NAVSIM 1.1 PDMS evaluation for a Qwen3-VL / UniDriveVLA-backed ReCogDrive checkpoint.
# Multi-view by default (Exp5 layout); override CAM_TYPE=single for a single-view model.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export NAVSIM_TREE="${NAVSIM_TREE:-1.1}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-${REPO_ROOT}/navsim${NAVSIM_TREE}}"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-/path/to/NAVSIM/dataset/maps}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-/path/to/NAVSIM/exp}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/path/to/NAVSIM/dataset}"

TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtest}"
CHECKPOINT="${CHECKPOINT:-/path/to/recogdrive_qwen.ckpt}"
VLM_PATH="${VLM_PATH:-/path/to/UniDriveVLA_Nusc_Base_Stage1}"
METRIC_CACHE_PATH="${METRIC_CACHE_PATH:-${CACHE_PATH:-${NAVSIM_EXP_ROOT}/metric_cache}}"

GPUS="${GPUS:-8}"
GPUS_PER_NODE="${GPUS_PER_NODE:-${GPUS}}"
if (( GPUS < GPUS_PER_NODE )); then
  GPUS_PER_NODE="${GPUS}"
fi
MASTER_PORT="${MASTER_PORT:-63669}"
export MASTER_PORT
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-0}"

if [[ -n "${TRAINING_CONFIG:-}" ]]; then
  : "${OUTPUT_DIR:?set OUTPUT_DIR to a fresh evaluation directory}"
  exec python "${REPO_ROOT}/scripts/verify/navsim_eval.py" \
    --training-config "${TRAINING_CONFIG}" --checkpoint "${CHECKPOINT}" \
    --split "${TRAIN_TEST_SPLIT}" --metric-cache "${METRIC_CACHE_PATH}" \
    --output-dir "${OUTPUT_DIR}" --nproc "${GPUS_PER_NODE}" -- "$@"
fi

CAM_TYPE="${CAM_TYPE:-multi}"
FRONT_SHORT_SIDE="${FRONT_SHORT_SIDE:-960}"
SIDE_SHORT_SIDE="${SIDE_SHORT_SIDE:-480}"
VLM_MAX_LENGTH="${VLM_MAX_LENGTH:-8704}"
SAMPLING_METHOD="${SAMPLING_METHOD:-ddim}"

AGENT_OVERRIDES=(
  "agent.cam_type=${CAM_TYPE}"
)
if [[ "${CAM_TYPE}" == "multi" ]]; then
  AGENT_OVERRIDES+=(
    "agent.qwen_image_short_sides=[${FRONT_SHORT_SIDE},${SIDE_SHORT_SIDE}]"
    "agent.qwen_max_input_tokens=${VLM_MAX_LENGTH}"
  )
fi

echo "GPUS: ${GPUS}"

torchrun \
  --nproc_per_node="${GPUS_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_recogdrive.py" \
  train_test_split="${TRAIN_TEST_SPLIT}" \
  agent=recogdrive_agent \
  "agent.checkpoint_path=${CHECKPOINT}" \
  "agent.vlm_path=${VLM_PATH}" \
  agent.vlm_type=qwen \
  agent.grpo=False \
  agent.cache_hidden_state=False \
  agent.dit_type=small \
  agent.vlm_size=small \
  "agent.sampling_method=${SAMPLING_METHOD}" \
  "experiment_name=recogdrive_qwen_agent_eval_${TRAIN_TEST_SPLIT}" \
  "metric_cache_path=${METRIC_CACHE_PATH}" \
  "${AGENT_OVERRIDES[@]}" \
  "$@"
