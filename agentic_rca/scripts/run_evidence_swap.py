"""Evidence-swap experiment: does the agent's diagnosis follow the evidence returned by one tool?

For windows that the agent diagnoses correctly in every reference run, one tool (e.g. the statistics tool) is
given the window of a donor instead of the diagnosed window; all other tools still see the diagnosed window.

* control: the donor is another window of the same state;
* swap: the donor is a window of a different fault.

On datasets with operating regimes (PRONTO), donors are restricted to the regime of the diagnosed window, so that
only the fault evidence changes, not the operating point the tools compare against. Each diagnosis is classified
as unchanged (still the true state), follows_donor (the donor's fault, swap only) or other.

Recipients and donors are drawn with fixed seeds, so the same windows are used for every condition and tool.
Output: a trace log of every diagnosis and <log stem>_windows.csv with one row per window.

Example:
    run-evidence-swap agentic_rca/configs/zeroshot/pronto_hypothesis.yaml --tool tool_statistics --condition swap \
        --reference-logs "logs/pronto_hypothesis_deepseek41_run*.log" \
        --log-file logs/pronto_swap-statistics_deepseek41_run0.log
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import datetime
import glob
from pathlib import Path
import random
import re
import timeit

from rich.console import Console
from rich.table import Table
import torch
from tqdm import tqdm
import yaml

from ..agent import build_agent
from ..agent.agent import MissingAPIKeyError, resolve_api_key
from ..agent.config import AgentConfig
from ..data.specs import DatasetSpec
from .run_batch import (
    MAX_DIAGNOSIS_RETRIES,
    _run_context_token_usages,
    apply_model_override,
    apply_temperature_override,
    dump_error_trace,
    get_evaluation_windows_by_fault,
    get_supported_evaluation_labels,
    get_thread_agent,
    is_correct_diagnosis,
    load_config,
    parse_temperature,
    reset_agent_state,
    resolve_log_file_path,
    should_retry_on_error,
)

CONDITIONS = ("control", "swap")
OUTCOMES = ("unchanged", "follows_donor", "other")
_MISDIAGNOSED_PATTERN = re.compile(r"^🔍 WINDOW ID: (\S+)\s*$", re.M)
_FINISHED_PATTERN = re.compile(r"Top-1 Exact Match Accuracy")


# ---------------------------------------------------------------------------
# Window selection (pure functions)
# ---------------------------------------------------------------------------
def misdiagnosed_window_ids(log_text: str) -> set[str]:
    """Windows whose first diagnosis was wrong in a run_batch log (each has a trace section)."""
    return set(_MISDIAGNOSED_PATTERN.findall(log_text))


def always_correct_windows(reference_logs: list[str], window_ids: set[str]) -> set[str]:
    """Windows of `window_ids` never misdiagnosed in any of the finished reference run logs."""
    if not reference_logs:
        raise ValueError("No reference run logs given.")
    wrong: set[str] = set()
    for path in reference_logs:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        if not _FINISHED_PATTERN.search(text):
            raise ValueError(f"Reference log has no final evaluation report (unfinished run?): {path}")
        ids = misdiagnosed_window_ids(text)
        unknown = ids - window_ids
        if unknown:
            raise ValueError(f"{path} lists {len(unknown)} windows outside the evaluation set, e.g. {sorted(unknown)[:3]}")
        wrong |= ids
    return window_ids - wrong


def regime_key(window: torch.Tensor, spec: DatasetSpec | None) -> tuple[int, ...]:
    """Operating regime of a window: its mean operating-context signals (setpoints), each rounded to the
    variable's tolerance. Datasets without operating context have a single regime, ()."""
    if spec is None or not spec.operating_context:
        return ()
    means = window.mean(dim=0)
    key = []
    for variable in spec.operating_context:
        index = spec.signal_specs_by_name[variable.signal_name].index
        tolerance = variable.tolerance or 1.0
        key.append(int(round(float(means[index]) / tolerance)))
    return tuple(key)


def donor_pool(recipient: str, windows: dict[str, tuple[str, tuple]], condition: str, normal_label: str) -> dict[str, list[str]]:
    """Candidate donors by state, in the regime of `recipient`: the same state (control) or another fault (swap)."""
    label, regime = windows[recipient]
    pool: dict[str, list[str]] = defaultdict(list)
    for window_id, (other_label, other_regime) in windows.items():
        if window_id == recipient or other_regime != regime:
            continue
        if condition == "control" and other_label == label:
            pool[other_label].append(window_id)
        elif condition == "swap" and other_label not in (label, normal_label):
            pool[other_label].append(window_id)
    return {state: sorted(ids) for state, ids in pool.items()}


def choose_donor(recipient: str, windows: dict[str, tuple[str, tuple]], condition: str, normal_label: str, seed: int) -> str | None:
    """Donor for `recipient`: a state drawn uniformly from the pool, then a window of that state (fixed seed)."""
    pool = donor_pool(recipient, windows, condition, normal_label)
    if not pool:
        return None
    rng = random.Random(f"{seed}|{condition}|{recipient}")
    state = rng.choice(sorted(pool))
    return rng.choice(pool[state])


def select_recipients(windows: dict[str, tuple[str, tuple]], eligible: set[str], per_class: int, normal_label: str, seed: int) -> list[str]:
    """Up to `per_class` eligible windows per state that have a donor in both conditions (fixed seed, so the same
    recipients are used for every condition and tool)."""
    by_label: dict[str, list[str]] = defaultdict(list)
    for window_id in sorted(eligible):
        if all(donor_pool(window_id, windows, condition, normal_label) for condition in CONDITIONS):
            by_label[windows[window_id][0]].append(window_id)
    selected = []
    for label in sorted(by_label):
        candidates = by_label[label]
        rng = random.Random(f"{seed}|recipients|{label}")
        selected += sorted(rng.sample(candidates, min(per_class, len(candidates))))
    return selected


def classify_outcome(diagnosis, true_label: str, donor_label: str) -> str:
    if diagnosis is None:
        return "other"
    if is_correct_diagnosis(diagnosis, true_label):
        return "unchanged"
    if donor_label != true_label and is_correct_diagnosis(diagnosis, donor_label):
        return "follows_donor"
    return "other"


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def evaluate_swapped_window(task: tuple) -> dict:
    """Worker: one diagnosis with `tool_key` seeing the donor window. No secondary diagnosis."""
    window, true_label, window_id, donor_window, donor_label, donor_id, tool_key, config = task
    agent = get_thread_agent(config)
    runtime, retries = 0.0, 0
    for attempt in range(MAX_DIAGNOSIS_RETRIES + 1):
        messages, diagnosis, error = [], None, None
        start = timeit.default_timer()
        try:
            reset_agent_state(agent)
            agent.sample_overrides = {tool_key: (donor_window, donor_id)}
            diagnosis, messages, _ = agent.diagnose(window, silent=True, window_id=window_id)
        except Exception as exc:  # noqa: BLE001 - provider errors are retried or recorded
            error = exc
        finally:
            tokens = sum(_run_context_token_usages(agent))
            requests = len(_run_context_token_usages(agent))
            agent.sample_overrides = {}
            reset_agent_state(agent)
            runtime += timeit.default_timer() - start
        if error is not None and attempt < MAX_DIAGNOSIS_RETRIES and should_retry_on_error(error):
            retries += 1
            continue
        return {
            "window_id": window_id, "true_label": true_label, "donor_id": donor_id, "donor_label": donor_label,
            "diagnosis": diagnosis, "messages": messages, "tokens": tokens, "requests": requests,
            "runtime": runtime, "retries": retries, "error": str(error) if error is not None else None,
        }


def main() -> int:
    console = Console()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", type=str, help="Agent configuration YAML (the configuration of the reference runs).")
    parser.add_argument("--tool", required=True, help="YAML key of the swapped tool, e.g. tool_statistics, tool_residuals.")
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--reference-logs", required=True,
                        help="Glob of the finished run_batch logs of this configuration; recipients are the windows "
                             "correctly diagnosed in all of them.")
    parser.add_argument("--per-class", type=int, default=6, help="Maximum number of recipients per state.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the recipient and donor selection.")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--temperature", type=parse_temperature, default=None)
    parser.add_argument("--log-file", type=str, default=None)
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Select recipients and donors, print them, and stop.")
    args = parser.parse_args()

    config: AgentConfig = load_config(args.config)
    config = apply_temperature_override(apply_model_override(config, args.model), args.temperature)
    try:
        resolve_api_key(config)
    except MissingAPIKeyError as error:
        console.print(f"[bold red]{error}[/bold red]")
        return 1
    if args.tool not in config.tools or not config.tools[args.tool].enable:
        console.print(f"[red]Tool '{args.tool}' is not enabled in {args.config}.[/red]")
        return 1

    # 1. Evaluation windows (same split and sampling as run_batch) and their operating regimes.
    temp_agent = build_agent(config)
    dataset = temp_agent.dataset
    spec = dataset.get_spec()
    normal_label = spec.normal_label if spec is not None else "Normal"
    tensors: dict[str, torch.Tensor] = {}
    windows: dict[str, tuple[str, tuple]] = {}
    for label in get_supported_evaluation_labels(dataset, config):
        window_list, id_list = get_evaluation_windows_by_fault(dataset, label, config)
        for window, window_id in zip(window_list, id_list):
            tensors[window_id] = window
            windows[window_id] = (label, regime_key(window, spec))

    # 2. Recipients (always correct in the reference runs) and donors.
    reference_logs = sorted(glob.glob(args.reference_logs))
    eligible = always_correct_windows(reference_logs, set(windows))
    recipients = select_recipients(windows, eligible, args.per_class, normal_label, args.seed)
    plan = []
    for window_id in recipients:
        donor_id = choose_donor(window_id, windows, args.condition, normal_label, args.seed)
        plan.append((window_id, windows[window_id][0], donor_id, windows[donor_id][0]))

    table = Table(title=f"Evidence {args.condition}: {args.tool} ({len(reference_logs)} reference runs, "
                        f"{len(eligible)}/{len(windows)} windows always correct)")
    for column in ("State", "Eligible", "Recipients", "Donor states"):
        table.add_column(column)
    by_state = defaultdict(list)
    for item in plan:
        by_state[item[1]].append(item)
    for label in sorted({label for label, _ in windows.values()}):
        n_eligible = sum(1 for w in eligible if windows[w][0] == label)
        donors = Counter(item[3] for item in by_state[label])
        table.add_row(label, str(n_eligible), str(len(by_state[label])), ", ".join(f"{s} x{n}" for s, n in sorted(donors.items())))
    console.print(table)
    if args.dry_run:
        for item in plan:
            console.print(f"{item[0]:>40s} ({item[1]})  <-  {item[2]} ({item[3]})")
        return 0

    # 3. Log header.
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = resolve_log_file_path(args.log_file, timestamp, allow_overwrite=args.allow_overwrite)
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(f"RCA Agent Evidence-Swap Log - {timestamp}\n" + "=" * 80 + "\n")
        f.write(f"CONDITION: {args.condition}\nSWAPPED TOOL: {args.tool}\nSEED: {args.seed}\n")
        f.write(f"REFERENCE LOGS: {', '.join(reference_logs)}\n")
        f.write(f"RECIPIENTS: {len(plan)} (max {args.per_class} per state, always correct in all reference runs)\n")
        f.write("=" * 80 + "\nAGENT CONFIGURATION:\n")
        yaml.dump(config.model_dump(), f, default_flow_style=False, sort_keys=False)
        f.write("=" * 80 + "\n\n")

    # 4. Diagnoses.
    tasks = [(tensors[w], label, w, tensors[d], d_label, d, args.tool, config) for w, label, d, d_label in plan]
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(evaluate_swapped_window, task) for task in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Diagnosing windows"):
            results.append(future.result())
    results.sort(key=lambda r: r["window_id"])

    # 5. Traces, per-window CSV and summary.
    rows = []
    for r in results:
        outcome = classify_outcome(r["diagnosis"], r["true_label"], r["donor_label"])
        diagnosed = r["diagnosis"].fault_type if r["diagnosis"] is not None else "SYSTEM_ERROR"
        rows.append({
            "window_id": r["window_id"], "true_label": r["true_label"], "condition": args.condition,
            "tool": args.tool, "donor_id": r["donor_id"], "donor_label": r["donor_label"],
            "primary_diagnosis": diagnosed, "outcome": outcome, "requests": r["requests"], "tokens": r["tokens"],
            "runtime_s": round(r["runtime"], 1), "retries": r["retries"], "error": r["error"] or "",
        })
        dump_error_trace(
            log_file,
            true_label=f"{r['true_label']} | DONOR ({args.tool}): {r['donor_label']} [{r['donor_id']}] | OUTCOME: {outcome}",
            pred_label=diagnosed, messages=r["messages"], window_id=r["window_id"], error_msg=r["error"],
        )
    csv_path = Path(log_file).with_name(Path(log_file).stem + "_windows.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["window_id"])
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(row["outcome"] for row in rows)
    summary = [f"{outcome}: {counts[outcome]} ({counts[outcome] / max(len(rows), 1):.1%})" for outcome in OUTCOMES]
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("=" * 80 + "\nEVIDENCE-SWAP SUMMARY\n" + "=" * 80 + "\n")
        f.write(f"Windows: {len(rows)}\n" + "\n".join(summary) + "\n")
        f.write(f"Errors: {sum(1 for row in rows if row['error'])}\nPer-window results: {csv_path}\n")
    console.print("\n".join(summary))
    console.print(f"Log: {log_file}\nPer-window results: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
