#!/usr/bin/env bash
# Runs every experiment of the paper in a row: first the main experiments (AgentRCA, the direct LLM
# baseline and the supervised baselines), then the ablations. Each agent configuration is run once.
#
# Usage:
#   export RCP_API_KEY=...        # DeepSeek-V4.1-Flash configurations (or edit endpoint_url / api_key)
#   export OPENAI_API_KEY=...     # GPT-5.6 configurations (optional)
#   # Qwen3-30B configurations (optional): a vLLM server on http://localhost:11434/v1 (see README)
#   bash run_all_experiments.sh
#
# Options (environment variables):
#   WORKERS=5        parallel agent workers per run
#   LOG_DIR=logs     where the agent logs (<name>.log and <name>_windows.csv) are written
#   STAGES="main ablations"   which stages to run
#   DRY_RUN=0        1 = print the commands without running them
#
# A step that finished successfully is not run again when the script is restarted (markers in
# ${LOG_DIR}/.done/). A run whose endpoint is not usable (API key not set, local server not reachable)
# is skipped and reported at the end; the other runs still go ahead.
set -uo pipefail

cd "$(dirname "$0")"

WORKERS="${WORKERS:-5}"
LOG_DIR="${LOG_DIR:-logs}"
STAGES="${STAGES:-main ablations}"
DRY_RUN="${DRY_RUN:-0}"

CFG="agentic_rca/configs/zeroshot"
DONE_DIR="${LOG_DIR}/.done"
mkdir -p "${LOG_DIR}" "${DONE_DIR}"

COMPLETED=()
SKIPPED=()
FAILED=()

section() {
  printf '\n\033[1;34m==== %s ====\033[0m\n' "$1"
}

# run_step <name> <command...>: runs a command once; a marker records its success.
run_step() {
  local name="$1"
  shift
  if [[ -e "${DONE_DIR}/${name}" ]]; then
    echo "[done]    ${name}"
    COMPLETED+=("${name} (earlier run)")
    return 0
  fi
  echo "[run]     ${name}: $*"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  if "$@"; then
    touch "${DONE_DIR}/${name}"
    COMPLETED+=("${name}")
  else
    echo "[failed]  ${name} (exit code $?)" >&2
    FAILED+=("${name}")
  fi
}

# endpoint_problem <config> [model]: prints why the endpoint of a configuration cannot be used, or nothing.
# Checks the API key the same way as the runners; a local endpoint must also answer on /models.
endpoint_problem() {
  uv run --quiet python - "$@" <<'EOF'
import sys
from urllib.parse import urlparse

import yaml
from openai import OpenAI

from agentic_rca.agent.agent import MissingAPIKeyError, resolve_api_key
from agentic_rca.agent.config import AgentConfig

config = AgentConfig(**yaml.safe_load(open(sys.argv[1])))
try:
    api_key = resolve_api_key(config)
except MissingAPIKeyError:
    print(f"environment variable {config.api_key} is not set")
    sys.exit(0)
if urlparse(config.endpoint_url).hostname in {"localhost", "127.0.0.1", "::1"}:
    try:
        OpenAI(api_key=api_key, base_url=config.endpoint_url, timeout=10, max_retries=0).models.list()
    except Exception as error:
        print(f"no server answers at {config.endpoint_url} ({type(error).__name__})")
EOF
}

# agent_run <log name> <config> [--model <model>]: one evaluation run of an agent configuration.
agent_run() {
  local name="$1" config="$2"
  shift 2
  local log_file="${LOG_DIR}/${name}.log"
  if [[ ! -e "${DONE_DIR}/${name}" && "${DRY_RUN}" != "1" ]]; then
    local problem
    problem="$(endpoint_problem "${config}")"
    if [[ -n "${problem}" ]]; then
      echo "[skipped] ${name}: ${problem}"
      SKIPPED+=("${name}: ${problem}")
      return 0
    fi
  fi
  # --allow-overwrite only replaces the log of an earlier attempt that did not finish.
  run_step "${name}" uv run run-rca-batch "${config}" --workers "${WORKERS}" "$@" \
    --log-file "${log_file}" --allow-overwrite
}

# evidence_swap <dataset prefix> <config> <condition> <tool key> <short tool name>
evidence_swap() {
  local dataset="$1" config="$2" condition="$3" tool="$4" short="$5"
  local name="${dataset}_${condition}-${short}_deepseek41_run0"
  local reference="${LOG_DIR}/${dataset}_hypothesis_deepseek41_run0.log"
  if [[ ! -e "${DONE_DIR}/${dataset}_hypothesis_deepseek41_run0" && "${DRY_RUN}" != "1" ]]; then
    echo "[skipped] ${name}: the reference run ${reference} did not complete"
    SKIPPED+=("${name}: reference run ${reference} missing")
    return 0
  fi
  run_step "${name}" uv run run-evidence-swap "${config}" --tool "${tool}" --condition "${condition}" \
    --reference-logs "${reference}" --workers "${WORKERS}" --log-file "${LOG_DIR}/${name}.log" --allow-overwrite
}

# ---------------------------------------------------------------------------------------------------------
section "Setup"
if [[ "${DRY_RUN}" != "1" ]]; then
  uv sync --quiet || exit 1
fi
for file in TEP_FaultFree_Testing TEP_FaultFree_Training TEP_Faulty_Testing TEP_Faulty_Training; do
  if [[ ! -e "data/TEP/${file}.RData" ]]; then
    echo "Missing data/TEP/${file}.RData: download the TEP dataset first (see README)." >&2
    exit 1
  fi
done
if [[ ! -e data/TEP/preprocessed/w20_s20/windows.h5 ]]; then
  run_step preprocess-tep uv run preprocess-tep --window-size 20 --window-stride 20
fi

# ---------------------------------------------------------------------------------------------------------
if [[ " ${STAGES} " == *" main "* ]]; then
  section "Main: AgentRCA (DeepSeek-V4.1-Flash)"
  agent_run pronto_hypothesis_deepseek41_run0 "${CFG}/pronto_hypothesis.yaml"
  agent_run tep_hypothesis_deepseek41_run0 "${CFG}/tep-nogroup_hypothesis.yaml"

  section "Main: direct LLM baseline"
  agent_run pronto_naive_deepseek41_run0 "${CFG}/ablations_strategy/pronto_naive.yaml"
  agent_run tep_naive_deepseek41_run0 "${CFG}/ablations_strategy/tep-nogroup_naive.yaml"

  # The sensitivity grid includes the full training set (size 0): one call per method and dataset gives
  # both the full-data comparison and the sample-efficiency curves, over five seeds.
  section "Main: supervised baselines"
  for dataset in PRONTO TEP; do
    run_step "lightgbm-${dataset}" uv run train-lightgbm --dataset "${dataset}" --run-sensitivity --repeats 5
    run_step "minirocket-${dataset}" uv run train-minirocket --dataset "${dataset}" --run-sensitivity --repeats 5
    run_step "ae-classifier-${dataset}" uv run train-ae-classifier --dataset "${dataset}" --run-sensitivity --repeats 5
  done
fi

# ---------------------------------------------------------------------------------------------------------
if [[ " ${STAGES} " == *" ablations "* ]]; then
  section "Ablation: evidence sources"
  for variant in noae noregime nostats; do
    agent_run "pronto_${variant}_deepseek41_run0" "${CFG}/ablations_evidence/pronto_${variant}.yaml"
  done
  for variant in noae nostats notemporal; do
    agent_run "tep_${variant}_deepseek41_run0" "${CFG}/ablations_evidence/tep-nogroup_${variant}.yaml"
  done

  # Recipients are the windows the main run diagnosed correctly (up to six per state).
  section "Ablation: evidence swap"
  for spec in "pronto|${CFG}/pronto_hypothesis.yaml" "tep|${CFG}/tep-nogroup_hypothesis.yaml"; do
    dataset="${spec%%|*}"
    config="${spec#*|}"
    evidence_swap "${dataset}" "${config}" control tool_statistics statistics
    evidence_swap "${dataset}" "${config}" swap tool_statistics statistics
    evidence_swap "${dataset}" "${config}" swap tool_residuals residuals
  done

  section "Ablation: language model"
  agent_run pronto_hypothesis_gpt56luna_run0 "${CFG}/ablations_model/pronto_hypothesis_openai.yaml" --model gpt-5.6-luna
  agent_run tep_hypothesis_gpt56luna_run0 "${CFG}/ablations_model/tep-nogroup_hypothesis_openai.yaml" --model gpt-5.6-luna
  agent_run pronto_hypothesis_gpt56terra_run0 "${CFG}/ablations_model/pronto_hypothesis_openai.yaml" --model gpt-5.6-terra
  agent_run tep_hypothesis_gpt56terra_run0 "${CFG}/ablations_model/tep-nogroup_hypothesis_openai.yaml" --model gpt-5.6-terra
  agent_run pronto_hypothesis_qwen3-30b_run0 "${CFG}/ablations_model/pronto_hypothesis_vllm.yaml"
  agent_run tep_hypothesis_qwen3-30b_run0 "${CFG}/ablations_model/tep-nogroup_hypothesis_vllm.yaml"

  section "Ablation: reasoning protocol"
  for protocol in react nostructure singlepass; do
    agent_run "pronto_${protocol}_deepseek41_run0" "${CFG}/ablations_strategy/pronto_${protocol}.yaml"
    agent_run "tep_${protocol}_deepseek41_run0" "${CFG}/ablations_strategy/tep-nogroup_${protocol}.yaml"
    agent_run "pronto_${protocol}_qwen3-30b_run0" "${CFG}/ablations_strategy/pronto_${protocol}_vllm.yaml"
    agent_run "tep_${protocol}_qwen3-30b_run0" "${CFG}/ablations_strategy/tep-nogroup_${protocol}_vllm.yaml"
  done

  section "Ablation: engineering knowledge in the prompt"
  for variant in noguidance errorguided; do
    agent_run "pronto_${variant}_deepseek41_run0" "${CFG}/ablations_knowledge/pronto_${variant}.yaml"
    agent_run "tep_${variant}_deepseek41_run0" "${CFG}/ablations_knowledge/tep-nogroup_${variant}.yaml"
  done

  section "Ablation: technical documentation"
  agent_run pronto_report_deepseek41_run0 "${CFG}/ablations_knowledge/pronto_report_rcp.yaml"
  agent_run tep_report_deepseek41_run0 "${CFG}/ablations_knowledge/tep-nogroup_report_rcp.yaml"
  agent_run pronto_report_qwen3-30b_run0 "${CFG}/ablations_knowledge/pronto_report_vllm.yaml"
  agent_run tep_report_qwen3-30b_run0 "${CFG}/ablations_knowledge/tep-nogroup_report_vllm.yaml"

  section "Supplementary: all known TEP faults"
  agent_run tep-nogroup-known_deepseek41_run0 "${CFG}/ablations_data/tep-nogroup-known_hypothesis.yaml"
fi

# ---------------------------------------------------------------------------------------------------------
section "Summary"
echo "Completed: ${#COMPLETED[@]}   Skipped: ${#SKIPPED[@]}   Failed: ${#FAILED[@]}"
if (( ${#SKIPPED[@]} )); then
  echo "Skipped:"
  printf '  - %s\n' "${SKIPPED[@]}"
fi
if (( ${#FAILED[@]} )); then
  echo "Failed:"
  printf '  - %s\n' "${FAILED[@]}"
fi
echo "Agent logs: ${LOG_DIR}/   Supervised baselines: results/baselines/"
(( ${#FAILED[@]} == 0 ))
