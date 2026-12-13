#!/usr/bin/env bash
# Serves a trained checkpoint to a closed-loop simulator (drivevla.closedloop): SERVE=alpasim | hugsim | neuroncap.
# The agent config is the training one; overrides go after the script, e.g.
#   CHECKPOINT=.../epoch_0010.ckpt SERVE=neuroncap PORT=9000 bash scripts/infer/run_recogdrive_closedloop.sh agent.cameras=null
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
NAVSIM_TREE="${NAVSIM_TREE:-1.1}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-/path/to/NAVSIM/dataset/maps}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-/path/to/NAVSIM/exp}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-${REPO_ROOT}/navsim${NAVSIM_TREE}}"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/path/to/NAVSIM/dataset}"

CHECKPOINT="${CHECKPOINT:?set CHECKPOINT to a trained .ckpt}"
SERVE="${SERVE:?set SERVE to alpasim, hugsim or neuroncap}"
VLM_PATH="${VLM_PATH:-/path/to/internvl3_pretrain_model}"
PORT="${PORT:-null}"
HOST="${HOST:-127.0.0.1}"
OUTPUT_DIR="${OUTPUT_DIR:-${NAVSIM_EXP_ROOT}/closedloop/${SERVE}}"  # hugsim: the episode directory holding its pipes
PYTHON_BIN="${DRIVEVLA_PYTHON:-${RECOGDRIVE_PYTHON:-python}}"
AGENT_ARGS=(
  agent=recogdrive_agent
  agent._target_=drivevla.adapters.navsim.ReCogDriveAgent
  "agent.vlm_path=${VLM_PATH}"
  agent.cache_hidden_state=False
)
if [[ -n "${AGENT_CONFIG_DIR:-}" ]]; then
  if [[ ! -f "${AGENT_CONFIG_DIR}/agent/trained_agent.yaml" ]]; then
    echo "AGENT_CONFIG_DIR must contain agent/trained_agent.yaml" >&2
    exit 2
  fi
  # The evaluator serializes the training agent, including model family, LoRA and horizon.
  AGENT_ARGS=(
    "hydra.searchpath=[pkg://navsim.planning.script.config.common,pkg://drivevla.config.hydra,file://${AGENT_CONFIG_DIR}]"
    agent=trained_agent
  )
fi

"${PYTHON_BIN}" "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_recogdrive_infer.py" \
  "${AGENT_ARGS[@]}" \
  "train_test_split=${TRAIN_TEST_SPLIT:-mini}" \
  infer.checkpoint="${CHECKPOINT}" \
  infer.serve="${SERVE}" \
  infer.port="${PORT}" \
  infer.host="${HOST}" \
  output_dir="${OUTPUT_DIR}" \
  "$@"
