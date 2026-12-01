#!/usr/bin/env bash
# Evidence-swap ablation (Fig. evidence B): 3 conditions x 2 datasets, DeepSeek-V4.1-Flash on the RCP endpoint.
#
#   control  / statistics : statistics tool sees another window of the same state
#   swap     / statistics : statistics tool sees a window of a different fault
#   swap     / residuals  : autoencoder-residual tool sees a window of a different fault
#
# Recipients are the windows correctly diagnosed in every reference run (the main hypothesis-table runs), so
# REF_LOG_DIR must contain the logs of the main runs, named <dataset>_hypothesis_deepseek41_run*.log (see README).
# Logs are written as <dataset>_<condition>-<tool>_deepseek41_run0.log (+ _windows.csv). Existing logs are skipped.
#
# Usage: RCP_API_KEY=... bash jobs/run_evidence_swap.sh
#        REF_LOG_DIR=logs LOG_DIR=logs WORKERS=8 bash jobs/run_evidence_swap.sh
#        DRY_RUN=1 bash jobs/run_evidence_swap.sh   # only print the selected windows and donors
set -euo pipefail

REF_LOG_DIR="${REF_LOG_DIR:-logs}"
LOG_DIR="${LOG_DIR:-logs}"
WORKERS="${WORKERS:-5}"
DRY_RUN="${DRY_RUN:-0}"
CONFIG_DIR="agentic_rca/configs/zeroshot"

# dataset prefix | config
DATASETS=(
  "pronto|${CONFIG_DIR}/pronto_hypothesis.yaml"
  "tep|${CONFIG_DIR}/tep-nogroup_hypothesis.yaml"
)
# condition | tool YAML key | short tool name used in the log file name
RUNS=(
  "control|tool_statistics|statistics"
  "swap|tool_statistics|statistics"
  "swap|tool_residuals|residuals"
)

mkdir -p "${LOG_DIR}"
for dataset_spec in "${DATASETS[@]}"; do
  IFS="|" read -r dataset config <<< "${dataset_spec}"
  reference_logs="${REF_LOG_DIR}/${dataset}_hypothesis_deepseek41_run*.log"
  if ! compgen -G "${reference_logs}" > /dev/null; then
    echo "No reference logs match ${reference_logs}" >&2
    exit 1
  fi
  for run_spec in "${RUNS[@]}"; do
    IFS="|" read -r condition tool short <<< "${run_spec}"
    log_file="${LOG_DIR}/${dataset}_${condition}-${short}_deepseek41_run0.log"
    args=(
      "${config}"
      --tool "${tool}"
      --condition "${condition}"
      --reference-logs "${reference_logs}"
      --workers "${WORKERS}"
    )
    if [[ "${DRY_RUN}" == "1" ]]; then
      uv run run-evidence-swap "${args[@]}" --dry-run
      continue
    fi
    if [[ -e "${log_file}" ]]; then
      echo "Skipping ${log_file} (exists)"
      continue
    fi
    echo "=== ${dataset}: ${condition} ${short} -> ${log_file}"
    uv run run-evidence-swap "${args[@]}" --log-file "${log_file}"
  done
done
