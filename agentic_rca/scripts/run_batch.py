"""Top-level script to evaluate the Root Cause Analysis (RCA) agent in parallel."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import json
import os
from pathlib import Path
import random
import sys
import textwrap
import timeit
import threading
import yaml

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from sklearn.metrics import classification_report
from tqdm import tqdm

from ..agent.agent import MissingAPIKeyError, resolve_api_key, summarize_context_usage
from ..agent.config import AgentConfig
from ..agent import build_agent
from ..data.base import WindowDataset, get_configured_diagnosis_labels


# Thread-local storage to ensure each worker thread has its own isolated agent
thread_local = threading.local()
MAX_DIAGNOSIS_RETRIES = 1


def _message_text(content: object) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") in {"output_text", "input_text", "text", "reasoning_text"}:
                text = item.get("text")
                if text:
                    parts.append(str(text))
        return "".join(parts)

    if content is None:
        return ""

    return str(content)


def _tool_name_map(messages: list[dict]) -> dict[str, str]:
    names: dict[str, str] = {}

    for msg in messages:
        if msg.get("type") == "function_call":
            call_id = msg.get("call_id") or msg.get("id")
            if call_id:
                names[str(call_id)] = str(msg.get("name", "unknown_tool"))

        for tc in msg.get("tool_calls") or []:
            tool_id = tc.get("id")
            if tool_id:
                names[str(tool_id)] = str(
                    tc.get("function", {}).get("name", "unknown_tool")
                )

    return names


def get_evaluation_windows_by_fault(
    dataset: WindowDataset,
    fault_type: str,
    config: AgentConfig,
) -> tuple[list, list[str]]:
    max_windows = int(config.dataset_options.get("validation_windows_per_label", 0))
    seed = int(config.dataset_options.get("validation_sampling_seed", 0))
    strategy = str(
        config.dataset_options.get("validation_sampling_strategy", "run_balanced")
    )
    return dataset.get_sampled_windows_by_fault(
        fault_type=fault_type,
        split="validation",
        max_windows=max_windows,
        seed=seed,
        strategy=strategy,
    )


def get_supported_evaluation_labels(
    dataset: WindowDataset,
    config: AgentConfig,
) -> list[str]:
    return get_configured_diagnosis_labels(dataset, config.dataset_options)


def should_use_tqdm_progress() -> bool:
    """Use tqdm on Linux instead of Rich progress."""
    return sys.platform.startswith("linux")


def _run_context_token_usages(agent: object) -> list[int]:
    return [int(value) for value in getattr(agent, "run_context_token_usages", [])]


def get_thread_agent(config: AgentConfig):
    """Instantiates a unique agent for the current thread to prevent state collisions."""
    if not hasattr(thread_local, "agent"):
        thread_local.agent = build_agent(config)
    return thread_local.agent


def load_config(config_path: str) -> AgentConfig:
    """Loads the YAML configuration into the Pydantic model."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r") as f:
        config_dict = yaml.safe_load(f) or {}

    return AgentConfig(**config_dict)


def apply_model_override(config: AgentConfig, model_override: str | None) -> AgentConfig:
    """Apply an optional CLI model override to the loaded config."""
    if model_override:
        config.model = model_override
    return config


def parse_temperature(value: str) -> float:
    """Parse a CLI temperature override constrained to the supported LLM range."""
    try:
        temperature = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("temperature must be a float") from exc

    if not 0.0 <= temperature <= 1.0:
        raise argparse.ArgumentTypeError(
            "temperature must be between 0.0 and 1.0 inclusive"
        )

    return temperature


def apply_temperature_override(
    config: AgentConfig, temperature_override: float | None
) -> AgentConfig:
    """Apply an optional CLI temperature override to the loaded config."""
    if temperature_override is not None:
        config.temperature = temperature_override
    return config


def is_correct_diagnosis(
    diagnosis,
    label: str,
    dataset: WindowDataset | None = None,
    enable_fault_grouping: bool = False,
) -> bool:
    """Checks whether a diagnosis exactly matches the ground-truth label."""
    expected_label = (
        dataset.map_fault_label(label, enable_fault_grouping=enable_fault_grouping)
        if dataset is not None
        else label
    )
    is_actually_faulty = expected_label.lower() != "normal"
    return (diagnosis.is_faulty == is_actually_faulty) and (
        diagnosis.fault_type.lower() == expected_label.lower()
    )


def should_retry_on_error(error: Exception) -> bool:
    """Retries transient provider-side failures that surface through the SDK."""
    error_text = str(error).upper()
    return (
        "SYSTEM_ERROR" in error_text
        or "SERVER_ERROR" in error_text
        or "CONNECTION ERROR" in error_text
        or "TIMED OUT" in error_text
        or "INTERNAL SERVER ERROR" in error_text
        or "ERROR CODE: 400" in error_text
        or "ERROR CODE: 500" in error_text
        or "litellm.ServiceUnavailableError" in error_text
        or "PEER CLOSED CONNECTION WITHOUT SENDING COMPLETE MESSAGE BODY" in error_text
        or "INCOMPLETE CHUNKED READ" in error_text
        or "COULD NOT PARSE THE JSON BODY OF YOUR REQUEST" in error_text
        or ("HOSTED_VLLMEXCEPTION" in error_text and "EXPECTING VALUE:" in error_text)
        or ("INVALID_REQUEST_ERROR" in error_text and "JSON BODY" in error_text)
    )


def is_insufficient_quota_error(error: Exception | str) -> bool:
    """Detects fatal quota exhaustion errors that should stop the batch immediately."""
    error_text = str(error).upper()
    return "INSUFFICIENT_QUOTA" in error_text or "EXCEEDED YOUR CURRENT QUOTA" in error_text


def reset_agent_state(agent) -> None:
    """Best-effort reset so a reused thread-local agent starts fresh."""
    try:
        agent.reset()
    except Exception:
        return


def resolve_log_file_path(
    custom_log_file: str | None,
    timestamp: str,
    *,
    allow_overwrite: bool = False,
) -> str:
    """Resolve the output log path, optionally allowing an existing file to be reused."""
    if custom_log_file:
        log_path = Path(custom_log_file).expanduser().resolve()
    else:
        log_path = (Path("logs") / f"misdiagnoses_{timestamp}.txt").resolve()

    if log_path.exists() and not allow_overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing log file: {log_path}"
        )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    return str(log_path)


def evaluate_single_window(task_data: tuple):
    """Worker function executed by the ThreadPoolExecutor."""
    window, true_label, config, window_id = task_data

    agent = get_thread_agent(config)
    total_cost = 0.0
    total_runtime = 0.0
    total_context_token_usages: list[int] = []
    primary_token_usages: list[int] = []
    retry_count = 0

    for attempt in range(MAX_DIAGNOSIS_RETRIES + 1):
        messages = []
        primary_diagnosis = None
        secondary_diagnosis = None

        start_time = timeit.default_timer()
        try:
            reset_agent_state(agent)
            primary_diagnosis, messages, primary_cost = agent.diagnose(
                window, silent=True, window_id=window_id
            )
            total_cost += primary_cost
            # Snapshot before the alternative diagnosis, which appends to the same per-run usage list.
            primary_token_usages = _run_context_token_usages(agent)

            if not is_correct_diagnosis(primary_diagnosis, true_label):
                secondary_diagnosis, messages, secondary_cost = (
                    agent.diagnose_alternative(
                        window,
                        previous_messages=messages,
                        excluded_faults=[primary_diagnosis.fault_type],
                        silent=True,
                        window_id=window_id,
                    )
                )
                total_cost += secondary_cost

            total_context_token_usages.extend(_run_context_token_usages(agent))
            total_runtime += timeit.default_timer() - start_time
            reset_agent_state(agent)
            return {
                "true_label": true_label,
                "primary_diagnosis": primary_diagnosis,
                "secondary_diagnosis": secondary_diagnosis,
                "messages": messages,
                "cost": total_cost,
                "runtime": total_runtime,
                "context_token_usages": total_context_token_usages,
                "primary_token_usages": primary_token_usages,
                "error_msg": None,
                "window_id": window_id,
                "retry_count": retry_count,
            }
        except Exception as exc:
            total_runtime += timeit.default_timer() - start_time
            total_context_token_usages.extend(_run_context_token_usages(agent))
            reset_agent_state(agent)

            if attempt < MAX_DIAGNOSIS_RETRIES and should_retry_on_error(exc):
                retry_count += 1
                continue

            return {
                "true_label": true_label,
                "primary_diagnosis": primary_diagnosis,
                "secondary_diagnosis": secondary_diagnosis,
                "messages": messages,
                "cost": total_cost,
                "runtime": total_runtime,
                "context_token_usages": total_context_token_usages,
                "primary_token_usages": [],
                "error_msg": str(exc),
                "window_id": window_id,
                "retry_count": retry_count,
            }


def dump_error_trace(
    filepath: str,
    true_label: str,
    pred_label: str,
    messages: list,
    window_id: str,
    error_msg: str | None = None,
    secondary_pred_label: str | None = None,
    correct: bool = False,
):
    """Formats the LLM message trace into a readable string and appends it to the log file."""
    tool_names = _tool_name_map(messages)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write(f"🔍 WINDOW ID: {window_id}\n")
        f.write(f"{'✅' if correct else '❌'} TRUE STATE: {true_label} | AGENT DIAGNOSIS: {pred_label}\n")
        if secondary_pred_label:
            f.write(f"🔁 SECONDARY DIAGNOSIS: {secondary_pred_label}\n")
        f.write("=" * 80 + "\n")

        if error_msg:
            f.write(f"\n[SYSTEM CRASH]\n{error_msg}\n")

        for msg in messages:
            role = str(msg.get("role", "unknown")).upper()
            msg_type = msg.get("type")
            content = _message_text(msg.get("content", ""))

            # Format Tool Calls (Actions)
            if msg_type == "function_call":
                f.write("\n[ASSISTANT - ACTION]\n")
                f.write(f"Tool Called: {msg.get('name', 'unknown_tool')}\n")

                raw_args = str(msg.get("arguments", "{}"))
                try:
                    parsed_args = json.loads(raw_args)
                    thought = parsed_args.pop("thought", None)
                    evidence = parsed_args.pop("evidence", None)

                    if thought:
                        wrapped_thought = textwrap.fill(
                            thought,
                            width=100,
                            initial_indent="  ",
                            subsequent_indent="  ",
                        )
                        f.write(f"Thought:\n{wrapped_thought}\n")

                    if evidence:
                        f.write("Evidence:\n")
                        for line in evidence.split("\n"):
                            if line.strip() == "":
                                f.write("\n")
                            else:
                                wrapped_line = textwrap.fill(
                                    line,
                                    width=100,
                                    initial_indent="  ",
                                    subsequent_indent="    ",
                                )
                                f.write(f"{wrapped_line}\n")

                    if parsed_args:
                        pretty_args = json.dumps(parsed_args, indent=4)
                        f.write(f"Arguments:\n{pretty_args}\n")
                    else:
                        f.write("Arguments: {}\n")
                except json.JSONDecodeError:
                    f.write(f"Raw Arguments:\n{raw_args}\n")

            elif "tool_calls" in msg and msg["tool_calls"]:
                f.write(f"\n[{role} - ACTION]\n")
                if content:
                    f.write(f"Thought: {content}\n")
                for tc in msg["tool_calls"]:
                    func_name = tc.get("function", {}).get("name", "unknown_tool")
                    raw_args = tc.get("function", {}).get("arguments", "{}")

                    f.write(f"Tool Called: {func_name}\n")

                    try:
                        parsed_args = json.loads(raw_args)

                        # 1. Extract the long text fields
                        thought = parsed_args.pop("thought", None)
                        evidence = parsed_args.pop("evidence", None)

                        # Wrap 'thought'
                        if thought:
                            wrapped_thought = textwrap.fill(
                                thought,
                                width=100,
                                initial_indent="  ",
                                subsequent_indent="  ",
                            )
                            f.write(f"Thought:\n{wrapped_thought}\n")

                        # Wrap 'evidence' while preserving the LLM's bullet points (\n)
                        if evidence:
                            f.write("Evidence:\n")
                            for line in evidence.split("\n"):
                                if line.strip() == "":
                                    f.write("\n")  # Preserve empty lines
                                else:
                                    wrapped_line = textwrap.fill(
                                        line,
                                        width=100,
                                        initial_indent="  ",
                                        subsequent_indent="    ",
                                    )
                                    f.write(f"{wrapped_line}\n")

                        # 2. Print the remaining arguments (e.g., setpoints, fault_type, severity) as JSON
                        if parsed_args:
                            pretty_args = json.dumps(parsed_args, indent=4)
                            f.write(f"Arguments:\n{pretty_args}\n")
                        else:
                            f.write("Arguments: {}\n")

                    except json.JSONDecodeError:
                        # Fallback if the LLM hallucinated bad JSON
                        f.write(f"Raw Arguments:\n{raw_args}\n")

            # Format Tool Responses (Observations)
            elif msg_type == "function_call_output":
                tool_name = tool_names.get(str(msg.get("call_id", "")), "unknown_tool")
                f.write(f"\n[OBSERVATION from {tool_name}]\n")
                f.write(f"{msg.get('output', '')}\n")

            elif role == "TOOL":
                tool_name = msg.get("name", "unknown_tool")
                f.write(f"\n[OBSERVATION from {tool_name}]\n")
                f.write(f"{content}\n")

            # Format Standard Messages (System/User/Assistant)
            else:
                if content and role.lower() != "system" and msg_type != "reasoning":
                    f.write(f"\n[{role}]\n{content}\n")

        f.write("\n\n")


def main() -> int:
    console = Console()

    # 1. Setup the CLI arguments
    parser = argparse.ArgumentParser(
        description="Run parallel evaluation of the RCA Agent."
    )
    parser.add_argument(
        "config", type=str, help="Path to the agent configuration YAML file."
    )
    parser.add_argument(
        "--workers", type=int, default=5, help="Number of parallel agent workers."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for task ordering."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the model configured in the YAML file.",
    )
    parser.add_argument(
        "--temperature",
        type=parse_temperature,
        default=None,
        help="Override the LLM temperature configured in the YAML file (0.0 to 1.0).",
    )
    parser.add_argument(
        "--log-file",
        "--log-dir",
        dest="log_file",
        type=str,
        default=None,
        help=(
            "Custom path for the TXT log file. If omitted, a timestamped file is "
            "created under ./logs/. Existing files are never overwritten unless "
            "--allow-overwrite is set."
        ),
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Allow an existing log file to be replaced.",
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        default=None,
        metavar="WINDOW_ID",
        help="Only evaluate these evaluation windows (by window ID).",
    )
    parser.add_argument(
        "--log-all-traces",
        action="store_true",
        help=(
            "Also write the traces of correctly diagnosed windows, to <log>_correct_traces.txt "
            "(the main log keeps only misdiagnoses)."
        ),
    )
    args = parser.parse_args()

    random.seed(args.seed)

    # 2. Load Configuration
    console.print(f"[bold blue]Loading configuration: {args.config}[/bold blue]")
    config = load_config(args.config)
    config = apply_model_override(config, args.model)
    config = apply_temperature_override(config, args.temperature)
    try:
        resolve_api_key(config)
    except MissingAPIKeyError as error:
        console.print(f"[bold red]{error}[/bold red]")
        return 1
    if args.model:
        console.print(
            f"[bold blue]Overriding configured model:[/bold blue] [cyan]{config.model}[/cyan]"
        )
    if args.temperature is not None:
        console.print(
            f"[bold blue]Overriding configured temperature:[/bold blue] [cyan]{config.temperature}[/cyan]"
        )

    # 3. Instantiate a temporary agent just to extract the dataset
    console.print("[dim]Initializing dataset and loading validation windows...[/dim]")
    temp_agent = build_agent(config)
    enable_fault_grouping = bool(
        config.dataset_options.get("enable_fault_grouping", False)
    )
    supported_diagnosis_labels = get_supported_evaluation_labels(
        temp_agent.dataset, config
    )
    all_classes = supported_diagnosis_labels

    # 4. Extract the validation split exposed by the dataset.
    class_counts = {}
    tasks = []
    for cls in all_classes:
        windows_list, ids_list = get_evaluation_windows_by_fault(
            temp_agent.dataset, cls, config
        )
        class_counts[cls] = len(windows_list)
        for window_tensor, window_id in zip(windows_list, ids_list):
            tasks.append((window_tensor, cls, config, window_id))

    if args.windows:
        missing = set(args.windows) - {task[3] for task in tasks}
        if missing:
            console.print(f"[bold red]Unknown evaluation windows:[/bold red] {sorted(missing)}")
            return 1
        tasks = [task for task in tasks if task[3] in set(args.windows)]
        class_counts = dict(Counter(task[1] for task in tasks))

    random.shuffle(tasks)
    total_tasks = len(tasks)

    # 5. Trackers for Metrics
    total_cost = 0.0
    total_runtime = 0.0
    misdiagnoses = defaultdict(lambda: defaultdict(int))
    top2_recovery_breakdown = Counter()
    top2_unrecovered_breakdown = Counter()
    top1_correct = 0
    top2_correct = 0
    secondary_attempts = 0
    secondary_recoveries = 0
    retried_samples = 0
    final_system_errors = 0
    context_token_usages: list[int] = []
    window_rows: list[dict] = []  # per-window record, written to <log>_windows.csv

    # Sklearn lists
    y_true = []
    y_pred = []

    # Error Log File Setup
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        log_file = resolve_log_file_path(
            args.log_file,
            timestamp,
            allow_overwrite=args.allow_overwrite,
        )
    except FileExistsError as exc:
        console.print(
            Panel(
                str(exc),
                title="[bold red]Log File Error[/bold red]",
                border_style="red",
                expand=False,
            )
        )
        return 1

    with open(log_file, "w", encoding="utf-8") as f:
        f.write(f"RCA Agent Error Analysis Log - {timestamp}\n")
        f.write("=" * 80 + "\n")
        f.write("AGENT CONFIGURATION:\n")

        # Safely convert Pydantic model to dictionary (handles v1 vs v2)
        config_dict = (
            config.model_dump() if hasattr(config, "model_dump") else config.dict()
        )
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

        f.write("=" * 80 + "\n\n")
    # Correct traces go to their own file, so that parsers of the misdiagnosis log are unaffected.
    correct_traces_file = str(Path(log_file).with_name(Path(log_file).stem + "_correct_traces.txt"))
    if args.log_all_traces:
        Path(correct_traces_file).write_text(f"RCA Agent Correct Diagnosis Traces - {timestamp}\n", encoding="utf-8")

    console.print(
        Panel(
            f"Classes detected: {len(all_classes)}\n"
            f"Validation windows per class: {dict(class_counts)}\n"
            f"Total windows to process: {total_tasks}\n"
            f"Parallel Workers: {args.workers}\n"
            f"Model: {config.model}\n"
            f"Temperature: {config.temperature}\n"
            f"Error Log File: {log_file}",
            title="[bold blue]Evaluation Setup[/bold blue]",
            border_style="blue",
            width=100,
        )
    )

    # 6. Run Parallel Evaluation with Progress Bar
    use_tqdm_progress = should_use_tqdm_progress()
    if use_tqdm_progress:
        progress = tqdm(
            total=total_tasks,
            desc="Diagnosing windows",
            unit="window",
            file=sys.stdout,
            disable=False,
            leave=True,
            dynamic_ncols=False,
            ncols=100,
        )
    else:
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        )

    diagnosis_start = timeit.default_timer()
    with progress:
        eval_task = None
        if not use_tqdm_progress:
            eval_task = progress.add_task("[cyan]Diagnosing windows...", total=total_tasks)
        abort_due_to_quota = False
        executor = ThreadPoolExecutor(max_workers=args.workers)
        try:
            future_to_task = {
                executor.submit(evaluate_single_window, task): task for task in tasks
            }

            for future in as_completed(future_to_task):
                result = future.result()
                true_label = result["true_label"]
                diagnosis = result["primary_diagnosis"]
                secondary_diagnosis = result["secondary_diagnosis"]
                messages = result["messages"]
                cost = result["cost"]
                runtime = result["runtime"]
                result_context_token_usages = result["context_token_usages"]
                error_msg = result["error_msg"]
                window_id = result["window_id"]
                retry_count = result["retry_count"]

                total_cost += cost
                total_runtime += runtime
                context_token_usages.extend(result_context_token_usages)
                if retry_count > 0:
                    retried_samples += 1

                # Append to true labels
                mapped_true_label = temp_agent.dataset.map_fault_label(
                    true_label, enable_fault_grouping=enable_fault_grouping
                )
                y_true.append(mapped_true_label)

                if error_msg:
                    if is_insufficient_quota_error(error_msg):
                        abort_due_to_quota = True
                        console.print(
                            Panel(
                                error_msg,
                                title="[bold red]SYSTEM CRASH[/bold red]",
                                border_style="red",
                                expand=False,
                            )
                        )
                        return 1

                    # Handle System Crash
                    final_system_errors += 1
                    y_pred.append("SYSTEM_ERROR")
                    misdiagnoses[mapped_true_label]["SYSTEM_ERROR"] += 1
                    dump_error_trace(
                        filepath=log_file,
                        true_label=mapped_true_label,
                        pred_label="SYSTEM_ERROR",
                        messages=messages,
                        window_id=window_id,
                        error_msg=error_msg,
                    )
                else:
                    predicted_label = diagnosis.fault_type
                    primary_is_correct = is_correct_diagnosis(
                        diagnosis,
                        true_label,
                        dataset=temp_agent.dataset,
                        enable_fault_grouping=enable_fault_grouping,
                    )
                    secondary_is_correct = False

                    if primary_is_correct:
                        top1_correct += 1

                    if secondary_diagnosis is not None:
                        secondary_attempts += 1
                        secondary_label = secondary_diagnosis.fault_type
                        secondary_is_correct = is_correct_diagnosis(
                            secondary_diagnosis,
                            true_label,
                            dataset=temp_agent.dataset,
                            enable_fault_grouping=enable_fault_grouping,
                        )
                        if secondary_is_correct:
                            secondary_recoveries += 1
                            top2_recovery_breakdown[
                                (mapped_true_label, predicted_label, secondary_label)
                            ] += 1
                        else:
                            top2_unrecovered_breakdown[
                                (mapped_true_label, predicted_label, secondary_label)
                            ] += 1

                    if primary_is_correct or secondary_is_correct:
                        top2_correct += 1

                    y_pred.append(predicted_label)

                    if mapped_true_label.lower() != predicted_label.lower():
                        # Handle AI Misdiagnosis
                        misdiagnoses[mapped_true_label][predicted_label] += 1
                        dump_error_trace(
                            filepath=log_file,
                            true_label=mapped_true_label,
                            pred_label=predicted_label,
                            messages=messages,
                            window_id=window_id,
                            secondary_pred_label=(
                                secondary_diagnosis.fault_type
                                if secondary_diagnosis is not None
                                else None
                            ),
                        )
                    elif args.log_all_traces:
                        dump_error_trace(
                            filepath=correct_traces_file,
                            true_label=mapped_true_label,
                            pred_label=predicted_label,
                            messages=messages,
                            window_id=window_id,
                            correct=True,
                        )

                window_rows.append(
                    {
                        "window_id": window_id,
                        "true_label": mapped_true_label,
                        "primary_diagnosis": "SYSTEM_ERROR" if error_msg else diagnosis.fault_type,
                        "secondary_diagnosis": (
                            secondary_diagnosis.fault_type if secondary_diagnosis is not None else ""
                        ),
                        "primary_requests": len(result["primary_token_usages"]),
                        "primary_tokens": sum(result["primary_token_usages"]),
                        "total_requests": len(result_context_token_usages),
                        "total_tokens": sum(result_context_token_usages),
                        "runtime_s": round(runtime, 2),
                        "retries": retry_count,
                        "error": error_msg or "",
                    }
                )

                if use_tqdm_progress:
                    progress.update(1)
                else:
                    progress.advance(eval_task)
        finally:
            executor.shutdown(
                wait=not abort_due_to_quota, cancel_futures=abort_due_to_quota
            )

    diagnosis_end = timeit.default_timer()

    # 7. Print Final Metrics
    console.print("\n[bold underline]🚀 Evaluation Complete[/bold underline]\n")

    # Sklearn Classification Report
    console.print("[bold magenta]Multi-Class Classification Report[/bold magenta]")
    report = classification_report(
        y_true,
        y_pred,
        labels=[*supported_diagnosis_labels, "SYSTEM_ERROR"],
        digits=3,
        zero_division=0,
    )
    console.print(Panel(report, border_style="magenta", expand=False))

    # Accuracy Summary
    accuracy_table = Table(
        title="Accuracy Summary", show_header=True, header_style="bold cyan"
    )
    accuracy_table.add_column("Metric", style="dim")
    accuracy_table.add_column("Value", justify="right")

    top1_accuracy = top1_correct / total_tasks if total_tasks > 0 else 0.0
    top2_accuracy = top2_correct / total_tasks if total_tasks > 0 else 0.0
    recovery_rate = (
        secondary_recoveries / secondary_attempts if secondary_attempts > 0 else 0.0
    )

    accuracy_table.add_row("Top-1 Exact Match Accuracy", f"{top1_accuracy:.3%}")
    accuracy_table.add_row("Top-2 Exact Match Accuracy", f"{top2_accuracy:.3%}")
    accuracy_table.add_row("Secondary Diagnoses Run", str(secondary_attempts))
    accuracy_table.add_row("Top-2 Recoveries", str(secondary_recoveries))
    accuracy_table.add_row("Recovery Rate", f"{recovery_rate:.3%}")
    accuracy_table.add_row("Retried Samples", str(retried_samples))
    accuracy_table.add_row("Final SYSTEM_ERROR Samples", str(final_system_errors))
    console.print(accuracy_table)
    console.print("")

    if top2_recovery_breakdown:
        recovery_table = Table(
            title="Top-2 Recoveries Breakdown",
            show_header=True,
            header_style="bold green",
        )
        recovery_table.add_column("True State (Label)", style="bold")
        recovery_table.add_column("Primary Diagnosis", style="italic")
        recovery_table.add_column("Recovered By Top-2", style="green")
        recovery_table.add_column("Count", justify="right")

        for (true_lbl, primary_lbl, secondary_lbl), count in sorted(
            top2_recovery_breakdown.items(),
            key=lambda item: (item[0][0], -item[1], item[0][1], item[0][2]),
        ):
            recovery_table.add_row(
                true_lbl, primary_lbl, secondary_lbl, str(count)
            )

        console.print(recovery_table)
        console.print("")
    else:
        console.print("[bold green]No top-2 recoveries recorded.[/bold green]")
        console.print("")

    if top2_unrecovered_breakdown:
        unrecovered_table = Table(
            title="Top-2 Unrecovered Breakdown",
            show_header=True,
            header_style="bold yellow",
        )
        unrecovered_table.add_column("True State (Label)", style="bold")
        unrecovered_table.add_column("Primary Diagnosis", style="italic")
        unrecovered_table.add_column("Secondary Diagnosis", style="yellow")
        unrecovered_table.add_column("Count", justify="right")

        for (true_lbl, primary_lbl, secondary_lbl), count in sorted(
            top2_unrecovered_breakdown.items(),
            key=lambda item: (item[0][0], -item[1], item[0][1], item[0][2]),
        ):
            unrecovered_table.add_row(
                true_lbl, primary_lbl, secondary_lbl, str(count)
            )

        console.print(unrecovered_table)
        console.print("")

    # Misdiagnosis Tracking (Confusion Breakdown)
    if misdiagnoses:
        mis_table = Table(
            title="Misdiagnosis Breakdown", show_header=True, header_style="bold red"
        )
        mis_table.add_column("True State (Label)", style="bold")
        mis_table.add_column("Agent Predicted", style="italic")
        mis_table.add_column("Count", justify="right")

        for true_lbl, preds in sorted(misdiagnoses.items()):
            for pred_lbl, count in sorted(
                preds.items(), key=lambda item: item[1], reverse=True
            ):
                mis_table.add_row(true_lbl, pred_lbl, str(count))

        console.print(mis_table)
        console.print(
            f"[bold yellow]Detailed misdiagnosis traces saved to:[/bold yellow] {log_file}"
        )
    else:
        console.print("[bold green]🎉 Zero misdiagnoses recorded![/bold green]")

    # Performance Metrics
    perf_table = Table(
        title="Performance & Cost", show_header=True, header_style="bold green"
    )
    perf_table.add_column("Metric", style="dim")
    perf_table.add_column("Total", justify="right")
    perf_table.add_column("Average per Diagnosis", justify="right")

    avg_cost = total_cost / total_tasks if total_tasks > 0 else 0.0
    avg_runtime = total_runtime / total_tasks if total_tasks > 0 else 0.0
    total_time_elapsed = diagnosis_end - diagnosis_start
    context_usage_p50, context_usage_p99 = summarize_context_usage(
        context_token_usages
    )
    # Tokens per diagnosis: input + output tokens summed over all model requests of the primary diagnosis
    # (the alternative diagnosis used for Top-2 and failed attempts are excluded); windows ending in a
    # system error are skipped.
    primary_tokens = [row["primary_tokens"] for row in window_rows if not row["error"]]
    primary_requests = [row["primary_requests"] for row in window_rows if not row["error"]]
    avg_primary_tokens = sum(primary_tokens) / len(primary_tokens) if primary_tokens else 0.0
    avg_primary_requests = sum(primary_requests) / len(primary_requests) if primary_requests else 0.0
    window_csv = str(Path(log_file).with_name(Path(log_file).stem + "_windows.csv"))
    if window_rows:
        with open(window_csv, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(window_rows[0]))
            writer.writeheader()
            writer.writerows(sorted(window_rows, key=lambda row: row["window_id"]))

    perf_table.add_row("Cost", f"${total_cost:.4f}", f"${avg_cost:.4f}")
    perf_table.add_row("Runtime", f"{total_time_elapsed:.2f}s", f"{avg_runtime:.2f}s")

    console.print("")
    console.print(perf_table)

    context_table = Table(
        title="Context Usage", show_header=True, header_style="bold green"
    )
    context_table.add_column("Metric", style="dim")
    context_table.add_column("Value", justify="right")
    context_table.add_row("Model Requests", str(len(context_token_usages)))
    context_table.add_row("Context Usage (p50)", f"{context_usage_p50:,} tokens")
    context_table.add_row("Context Usage (p99)", f"{context_usage_p99:,} tokens")
    context_table.add_row("Requests per Diagnosis (mean)", f"{avg_primary_requests:.1f}")
    context_table.add_row("Tokens per Diagnosis (mean)", f"{avg_primary_tokens:,.0f} tokens")

    console.print("")
    console.print(context_table)

    # ==========================================
    # Dump Final Report to Log File
    # ==========================================
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 80 + "\n")
        f.write("🚀 FINAL EVALUATION REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write("Multi-Class Classification Report:\n")
        f.write("-" * 80 + "\n")
        f.write(f"{report}\n\n")

        f.write("Accuracy Summary:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Top-1 Exact Match Accuracy: {top1_accuracy:.3%}\n")
        f.write(f"Top-2 Exact Match Accuracy: {top2_accuracy:.3%}\n")
        f.write(f"Secondary Diagnoses Run:   {secondary_attempts}\n")
        f.write(f"Top-2 Recoveries:         {secondary_recoveries}\n")
        f.write(f"Recovery Rate:            {recovery_rate:.3%}\n")
        f.write(f"Retried Samples:          {retried_samples}\n")
        f.write(f"Final SYSTEM_ERRORs:      {final_system_errors}\n\n")

        f.write("Top-2 Recoveries Breakdown:\n")
        f.write("-" * 90 + "\n")
        if top2_recovery_breakdown:
            f.write(
                f"{'True State (Label)':<25} | {'Primary Diagnosis':<25} | "
                f"{'Recovered By Top-2':<25} | Count\n"
            )
            f.write("-" * 90 + "\n")
            for (true_lbl, primary_lbl, secondary_lbl), count in sorted(
                top2_recovery_breakdown.items(),
                key=lambda item: (item[0][0], -item[1], item[0][1], item[0][2]),
            ):
                f.write(
                    f"{true_lbl:<25} | {primary_lbl:<25} | {secondary_lbl:<25} | {count}\n"
                )
        else:
            f.write("No top-2 recoveries recorded.\n")
        f.write("\n")

        f.write("Top-2 Unrecovered Breakdown:\n")
        f.write("-" * 90 + "\n")
        if top2_unrecovered_breakdown:
            f.write(
                f"{'True State (Label)':<25} | {'Primary Diagnosis':<25} | "
                f"{'Secondary Diagnosis':<25} | Count\n"
            )
            f.write("-" * 90 + "\n")
            for (true_lbl, primary_lbl, secondary_lbl), count in sorted(
                top2_unrecovered_breakdown.items(),
                key=lambda item: (item[0][0], -item[1], item[0][1], item[0][2]),
            ):
                f.write(
                    f"{true_lbl:<25} | {primary_lbl:<25} | {secondary_lbl:<25} | {count}\n"
                )
        else:
            f.write("All secondary diagnoses were recovered.\n")
        f.write("\n")

        f.write("Misdiagnosis Breakdown:\n")
        f.write("-" * 80 + "\n")
        if misdiagnoses:
            f.write(
                f"{'True State (Label)':<25} | {'Agent Predicted':<25} | {'Count'}\n"
            )
            f.write("-" * 80 + "\n")
            for true_lbl, preds in sorted(misdiagnoses.items()):
                for pred_lbl, count in sorted(
                    preds.items(), key=lambda item: item[1], reverse=True
                ):
                    f.write(f"{true_lbl:<25} | {pred_lbl:<25} | {count}\n")
        else:
            f.write("🎉 Zero misdiagnoses recorded!\n")

        f.write("\nPerformance & Cost:\n")
        f.write("-" * 80 + "\n")
        f.write(
            f"Total Cost:    ${total_cost:.4f} (Avg: ${avg_cost:.4f} per diagnosis)\n"
        )
        f.write(
            f"Total Runtime: {total_time_elapsed:.2f}s (Avg: {avg_runtime:.2f}s per diagnosis)\n"
        )
        f.write("\nContext Usage:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Model Requests:      {len(context_token_usages)}\n")
        f.write(f"Context Usage (p50): {context_usage_p50:,} tokens\n")
        f.write(f"Context Usage (p99): {context_usage_p99:,} tokens\n")
        f.write(f"Requests per Diagnosis (mean): {avg_primary_requests:.1f}\n")
        f.write(f"Tokens per Diagnosis (mean):   {avg_primary_tokens:,.0f} tokens\n")
        f.write(f"Per-window usage: {window_csv}\n")

        f.write("\n" + "=" * 80 + "\n")

    return 0


if __name__ == "__main__":
    exit(main())
