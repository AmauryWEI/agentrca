"""Top-level script to run a Root Cause Analysis (RCA) agent"""

import argparse
import yaml
from pathlib import Path
import random
import timeit

from rich.console import Console
from rich.panel import Panel
from rich.pretty import Pretty

from ..agent.config import AgentConfig
from ..agent.agent import MissingAPIKeyError, resolve_api_key, summarize_context_usage
from ..agent.diagnosis import FaultDiagnosis
from ..agent import build_agent
from ..data.base import WindowDataset, get_configured_diagnosis_labels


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
                names[str(call_id)] = str(msg.get("name", "Unknown Tool"))

        for tc in msg.get("tool_calls") or []:
            tool_id = tc.get("id")
            if tool_id:
                names[str(tool_id)] = str(
                    tc.get("function", {}).get("name", "Unknown Tool")
                )

    return names


def _run_context_token_usages(agent: object) -> list[int]:
    return [int(value) for value in getattr(agent, "run_context_token_usages", [])]


def load_config(config_path: str) -> AgentConfig:
    """Loads the YAML configuration into the Pydantic model."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r") as f:
        config_dict = yaml.safe_load(f) or {}

    return AgentConfig(**config_dict)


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
    diagnosis: FaultDiagnosis,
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


def main() -> int:
    console = Console()

    # 1. Setup the CLI arguments
    parser = argparse.ArgumentParser(
        description="Run the RCA Agent on a specific fault."
    )
    parser.add_argument(
        "config",
        type=str,
        help="Path to the agent configuration YAML file.",
    )
    parser.add_argument(
        "--fault",
        type=str,
        default="Normal",
        help="The type of window to diagnose.",
    )
    parser.add_argument(
        "--window_id",
        type=str,
        default=None,
        help="Diagnose a specific window by ID (e.g., Day3_T10900). Overrides --fault.",
    )
    parser.add_argument("--seed", type=int, default="42")
    parser.add_argument(
        "--temperature",
        type=parse_temperature,
        default=None,
        help="Override the LLM temperature configured in the YAML file (0.0 to 1.0).",
    )
    parser.add_argument(
        "--stream-reasoning",
        action="store_true",
        help="Stream the model's reasoning to the console (disabled by default).",
    )
    args = parser.parse_args()

    # 2. Load Configuration
    console.print(f"[bold blue]Loading configuration: {args.config}[/bold blue]")
    config = load_config(args.config)
    config = apply_temperature_override(config, args.temperature)
    try:
        resolve_api_key(config)
    except MissingAPIKeyError as error:
        console.print(f"[bold red]{error}[/bold red]")
        return 1
    if args.temperature is not None:
        console.print(
            f"[bold blue]Overriding configured temperature:[/bold blue] [cyan]{config.temperature}[/cyan]"
        )
    console.print(
        Panel(
            Pretty(config, expand_all=True),
            title="[bold blue]Active Agent Configuration[/bold blue]",
            border_style="blue",
        )
    )

    # 3. Instantiate the Agent
    agent = build_agent(config)
    agent.stream_reasoning = args.stream_reasoning

    dataset_name = agent.dataset.__class__.__name__
    supported_labels = get_supported_evaluation_labels(agent.dataset, config)
    faults_type = [label for label in supported_labels if label.lower() != "normal"]
    normal_windows_count = len(
        get_evaluation_windows_by_fault(agent.dataset, "Normal", config)[0]
    )
    fault_description_str = ""
    for fault in faults_type:
        faults_count = len(get_evaluation_windows_by_fault(agent.dataset, fault, config)[0])
        fault_description_str += f"Windows {fault}\t: {faults_count}\n"
    console.print(
        Panel(
            f"Faults types: {faults_type}\n"
            f"Windows Normal\t\t: {normal_windows_count}\n"
            f"{fault_description_str}",
            title=f"[bold blue]{dataset_name} Overview[/bold blue]",
            border_style="blue",
        )
    )

    # 4. Grab the data
    if args.window_id:
        # If the user provided a specific ID, fetch exactly that window
        console.print(
            f"[bold blue]Extracting specific window:[/bold blue] [bold cyan]{args.window_id}[/bold cyan]"
        )
        window_tensor, label = agent.dataset.get_window_by_id(args.window_id)
        window_id = args.window_id
    else:
        # Otherwise, fall back to randomly picking one based on the --fault argument
        if args.fault not in supported_labels:
            raise RuntimeError(f"Unknown requested fault: {args.fault}")

        console.print(
            f"[bold blue]Extracting random {args.fault} window from dataset...[/bold blue]"
        )
        faulty_windows, faulty_ids = get_evaluation_windows_by_fault(
            agent.dataset, args.fault, config
        )
        label = args.fault

        random.seed(args.seed)
        window_tensor, window_id = random.choice(list(zip(faulty_windows, faulty_ids)))
        console.print(f"[bold cyan]🔍 Target Window ID: {window_id}[/bold cyan]")

    # 5. Run the Diagnosis
    start_time = timeit.default_timer()
    primary_diagnosis, messages, primary_cost = agent.diagnose(
        window_tensor,
        window_id=window_id,
    )
    primary_runtime = timeit.default_timer() - start_time

    enable_fault_grouping = bool(
        config.dataset_options.get("enable_fault_grouping", False)
    )
    primary_is_correct = is_correct_diagnosis(
        primary_diagnosis,
        label,
        dataset=agent.dataset,
        enable_fault_grouping=enable_fault_grouping,
    )
    secondary_diagnosis = None
    secondary_messages = None
    secondary_cost = 0.0
    secondary_runtime = 0.0

    if not primary_is_correct:
        console.print(
            "[bold yellow]Primary diagnosis was incorrect. Requesting the most probable remaining diagnosis...[/bold yellow]"
        )
        alt_start_time = timeit.default_timer()
        secondary_diagnosis, secondary_messages, secondary_cost = (
            agent.diagnose_alternative(
                window_tensor,
                previous_messages=messages,
                excluded_faults=[primary_diagnosis.fault_type],
                window_id=window_id,
            )
        )
        secondary_runtime = timeit.default_timer() - alt_start_time

    run_context_token_usages = _run_context_token_usages(agent)
    context_usage_p50, context_usage_p99 = summarize_context_usage(
        run_context_token_usages
    )
    secondary_is_correct = (
        is_correct_diagnosis(
            secondary_diagnosis,
            label,
            dataset=agent.dataset,
            enable_fault_grouping=enable_fault_grouping,
        )
        if secondary_diagnosis is not None
        else False
    )
    top_2_is_correct = primary_is_correct or secondary_is_correct
    displayed_messages = (
        secondary_messages if secondary_messages is not None else messages
    )

    total_cost = primary_cost + secondary_cost
    total_runtime = primary_runtime + secondary_runtime

    is_actually_faulty = label.lower() != "normal"
    primary_faulty_color = (
        "green" if (primary_diagnosis.is_faulty == is_actually_faulty) else "red"
    )
    primary_fault_color = "green" if primary_is_correct else "red"

    if primary_is_correct:
        color = "green"
        icon = "✅ Top-1 Correct Diagnosis"
    elif secondary_is_correct:
        color = "yellow"
        icon = "🟡 Top-2 Correct Diagnosis"
    else:
        color = "red"
        icon = "❌ Incorrect Diagnosis"

    # 6. Format the Final Result
    summary_lines = [
        f"[bold]Window ID:[/bold] [cyan]{window_id}[/cyan]",
        f"[bold]Ground Truth Label:[/bold] {label}",
        f"[bold]Primary Predicted Faulty:[/bold] [{primary_faulty_color}]{primary_diagnosis.is_faulty}[/{primary_faulty_color}]",
        f"[bold]Primary Predicted Fault:[/bold] [{primary_fault_color}]{primary_diagnosis.fault_type}[/{primary_fault_color}]",
        f"[bold]Primary Severity:[/bold] {primary_diagnosis.fault_severity}",
    ]

    if secondary_diagnosis is not None:
        secondary_faulty_color = (
            "green" if (secondary_diagnosis.is_faulty == is_actually_faulty) else "red"
        )
        secondary_fault_color = "green" if secondary_is_correct else "red"
        summary_lines.extend(
            [
                f"[bold]Secondary Predicted Faulty:[/bold] [{secondary_faulty_color}]{secondary_diagnosis.is_faulty}[/{secondary_faulty_color}]",
                f"[bold]Secondary Predicted Fault:[/bold] [{secondary_fault_color}]{secondary_diagnosis.fault_type}[/{secondary_fault_color}]",
                f"[bold]Secondary Severity:[/bold] {secondary_diagnosis.fault_severity}",
                f"[bold]Top-2 Correct:[/bold] {top_2_is_correct}",
            ]
        )

    summary_lines.extend(
        [
            f"[bold]Model Requests:[/bold] {len(run_context_token_usages)}",
            f"[bold]Context Usage (p50):[/bold] {context_usage_p50:,} tokens",
            f"[bold]Context Usage (p99):[/bold] {context_usage_p99:,} tokens",
            f"[bold]Cost (USD):[/bold] {total_cost:.6f}",
            f"[bold]Runtime (sec):[/bold] {total_runtime:.2f}",
        ]
    )

    console.print(
        Panel(
            "\n".join(summary_lines),
            title=f"[bold {color}]{icon}[/bold {color}]",
            border_style=color,
        )
    )
    console.print(
        f"\n[bold]Primary Diagnosis Evidence:[/bold]\n{primary_diagnosis.evidence}"
    )
    if secondary_diagnosis is not None:
        console.print(
            f"\n[bold]Secondary Diagnosis Evidence:[/bold]\n{secondary_diagnosis.evidence}"
        )

    # 7. Print the Complete Message History ---
    console.print("\n[bold underline]📜 Complete Conversation Trace[/bold underline]\n")
    tool_names = _tool_name_map(displayed_messages)

    for msg in displayed_messages:
        role = msg.get("role")
        msg_type = msg.get("type")

        # The system prompt is long and static, so it is not printed.
        if role == "system":
            continue

        elif msg_type == "reasoning":
            continue

        elif msg_type == "function_call":
            tool_name = str(msg.get("name", "Unknown Tool"))
            tool_args = str(msg.get("arguments", "{}"))
            console.print(
                Panel(
                    f"🛠️ [italic]Called tool:[/italic] [bold]{tool_name}[/bold] with args: {tool_args}",
                    title="[bold blue]🤖 Assistant[/bold blue]",
                    border_style="blue",
                )
            )

        elif msg_type == "function_call_output":
            call_id = str(msg.get("call_id", ""))
            tool_name = tool_names.get(call_id, "Unknown Tool")
            tool_result = str(msg.get("output", ""))
            console.print(
                Panel(
                    tool_result,
                    title=f"[bold magenta]🔧 Tool Result ({tool_name})[/bold magenta]",
                    border_style="magenta",
                )
            )

        elif role == "user":
            console.print(
                Panel(
                    _message_text(msg.get("content")),
                    title="[bold green]👤 User[/bold green]",
                    border_style="green",
                )
            )

        elif role == "assistant":
            # The assistant message might have text content, tool calls, or both
            content_text = _message_text(msg.get("content"))

            # Add the tool calls to the text
            if "tool_calls" in msg and msg["tool_calls"]:
                tool_lines = []
                for tc in msg["tool_calls"]:
                    name = tc["function"]["name"]
                    args = tc["function"]["arguments"]
                    tool_lines.append(
                        f"🛠️ [italic]Called tool:[/italic] [bold]{name}[/bold] with args: {args}"
                    )

                # Append the tool calls to the text body
                if content_text:
                    content_text += "\n\n" + "\n".join(tool_lines)
                else:
                    content_text = "\n".join(tool_lines)

            # We don't print the raw reasoning block here to save space, just the content/actions
            console.print(
                Panel(
                    content_text.strip(),
                    title="[bold blue]🤖 Assistant[/bold blue]",
                    border_style="blue",
                )
            )

        elif role == "tool":
            tool_name = msg.get("name", "Unknown Tool")
            tool_result = str(msg.get("content"))

            console.print(
                Panel(
                    tool_result,
                    title=f"[bold magenta]🔧 Tool Result ({tool_name})[/bold magenta]",
                    border_style="magenta",
                )
            )

    return 0


if __name__ == "__main__":
    ret = main()
    exit(ret)
