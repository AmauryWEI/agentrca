from abc import ABC, abstractmethod
import json
import math
import os
from pathlib import Path
import re
from typing import Any

from openai import OpenAI
from rich.console import Console
import torch

from .config import AgentConfig
from .diagnosis import FaultDiagnosis
from .strategies import AgentStrategies
from ..data.base import WindowDataset, get_configured_diagnosis_labels, get_diagnosis_names
from ..data import build_dataset_from_options
from ..tools import TOOL_REGISTRY

TranscriptMessage = dict[str, Any]
Transcript = list[TranscriptMessage]
ToolCall = dict[str, Any]
ResponseItem = dict[str, Any]

# A configured `api_key` written like an environment variable name (e.g. "RCP_API_KEY") is read from
# that variable; any other value (e.g. "ollama" for a local server) is used as the key itself.
_ENV_VAR_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")


class MissingAPIKeyError(RuntimeError):
    """Raised when the environment variable holding the configured API key is not set."""


def resolve_api_key(config: AgentConfig) -> str:
    """Returns the API key of the configured endpoint, or raises MissingAPIKeyError."""
    name = config.api_key.strip()
    if not _ENV_VAR_NAME.fullmatch(name):
        return name
    value = os.getenv(name, "").strip()
    if not value:
        raise MissingAPIKeyError(
            f"The configuration reads its API key from the environment variable `{name}`, which is not set. "
            f"Set it with `export {name}=<your key>` for the endpoint {config.endpoint_url}, or set "
            "`api_key` in the configuration to the literal key (e.g. `ollama` for a local server)."
        )
    return value


def make_json_safe(value: Any) -> Any:
    """
    Recursively converts request payloads into JSON-safe values.

    This prevents intermittent provider-side parse failures when non-finite floats
    or other non-serializable values leak into message or tool payloads.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]

    if hasattr(value, "model_dump"):
        return make_json_safe(value.model_dump())

    if hasattr(value, "__dict__"):
        return {
            str(key): make_json_safe(item)
            for key, item in vars(value).items()
            if not str(key).startswith("_")
        }

    if hasattr(value, "tolist"):
        try:
            return make_json_safe(value.tolist())
        except Exception:
            return str(value)

    return value


class RCAAgent(ABC):
    """
    Abstract Base Class for all Root Cause Analysis Agents.
    Enforces a strict interface for typing and linting across different agent internal architectures.
    """

    def __init__(self, config: AgentConfig):
        self.config = config
        self.dataset: WindowDataset

    @abstractmethod
    def diagnose(
        self,
        faulty_window: torch.Tensor,
        silent: bool = False,
        window_id: str | None = None,
    ) -> tuple[FaultDiagnosis, list[dict], float]:
        raise NotImplementedError()

    @abstractmethod
    def diagnose_alternative(
        self,
        faulty_window: torch.Tensor,
        previous_messages: list[dict],
        excluded_faults: list[str] | None = None,
        silent: bool = False,
        window_id: str | None = None,
    ) -> tuple[FaultDiagnosis, list[dict], float]:
        raise NotImplementedError()

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError()


class BaseToolCallingAgent(RCAAgent):
    """Shared OpenAI, dataset, tool, and message handling for RCA agents."""

    def __init__(self, config: AgentConfig):
        super().__init__(config)

        self.client = OpenAI(
            api_key=resolve_api_key(config),
            base_url=config.endpoint_url,
            timeout=config.request_timeout_seconds,
        )
        self.input_tokens = 0
        self.cached_tokens = 0
        self.output_tokens = 0
        self.context_token_usages: list[int] = []
        self.run_context_token_usages: list[int] = []
        self._stream_responses = True
        self.stream_reasoning = False

        self.dataset = self._build_dataset()

        self.tools: list[dict[str, Any]] = []
        self.tool_map: dict[str, Any] = {}
        self.active_tool_instances = []
        # Tool instances by their YAML key (e.g. "tool_statistics").
        self.tool_instances_by_key: dict[str, Any] = {}
        # Evidence swap: YAML tool key -> (window, window_id) that this tool sees instead of the diagnosed window.
        self.sample_overrides: dict[str, tuple[torch.Tensor, str | None]] = {}

        self._register_dynamic_tools()
        self._register_submit_diagnosis_tool()

    def reset(self) -> None:
        self._reset_run_context_usage()
        self._reset_token_counters()
        self._reset_tools()
        self._reset_agent_state()

    def diagnose(
        self,
        faulty_window: torch.Tensor,
        silent: bool = False,
        window_id: str | None = None,
    ) -> tuple[FaultDiagnosis, list[dict], float]:
        self._stream_responses = not silent
        self._reset_run_context_usage()
        self._before_primary_session()
        messages = self._initial_messages()
        return self._run_diagnosis_session(
            faulty_window=faulty_window,
            messages=messages,
            silent=silent,
            window_id=window_id,
            session_label="Primary Diagnosis",
        )

    def diagnose_alternative(
        self,
        faulty_window: torch.Tensor,
        previous_messages: list[dict],
        excluded_faults: list[str] | None = None,
        silent: bool = False,
        window_id: str | None = None,
    ) -> tuple[FaultDiagnosis, list[dict], float]:
        self._stream_responses = not silent
        self._before_alternative_session(excluded_faults or [])
        messages = list(previous_messages)
        messages.append(
            {
                "role": "user",
                "content": self._alternative_diagnosis_prompt(excluded_faults or []),
            }
        )
        return self._run_diagnosis_session(
            faulty_window=faulty_window,
            messages=messages,
            silent=silent,
            excluded_faults=excluded_faults,
            window_id=window_id,
            session_label="Secondary Diagnosis",
        )

    @abstractmethod
    def _run_diagnosis_session(
        self,
        faulty_window: torch.Tensor,
        messages: list[dict[str, Any]],
        silent: bool = False,
        excluded_faults: list[str] | None = None,
        window_id: str | None = None,
        session_label: str = "Diagnosis",
    ) -> tuple[FaultDiagnosis, list[dict], float]:
        raise NotImplementedError()

    def _before_primary_session(self) -> None:
        """Hook for subclasses that need to reset state before a new primary diagnosis."""

    def _before_alternative_session(self, excluded_faults: list[str]) -> None:
        """Hook for subclasses that need to prepare state for follow-up diagnoses."""

    def _reset_agent_state(self) -> None:
        """Hook for subclasses that maintain extra state."""

    def _system_prompt(self) -> str:
        """The configured system prompt, followed by the document in `system_prompt_file` if one is set
        (e.g. a technical report; relative paths are resolved from the repository root)."""
        if not self.config.system_prompt_file:
            return self.config.system_prompt
        path = Path(self.config.system_prompt_file)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        return f"{self.config.system_prompt.rstrip()}\n\n{path.read_text(encoding='utf-8')}"

    def _initial_messages(self) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": self._system_prompt()},
            {
                "role": "user",
                "content": "A new data window is available in the system. Begin Root Cause Analysis.",
            },
        ]

    def _alternative_diagnosis_prompt(self, excluded_faults: list[str]) -> str:
        excluded_display = self._format_diagnoses(excluded_faults)
        return (
            "Human review indicates that your previous final diagnosis should be treated as incorrect. "
            "Keep the same data window and reuse all prior context, tool calls, and observations above. "
            "Now provide the single most probable alternative diagnosis among the remaining supported faults. "
            f"You MUST NOT submit any of these excluded fault labels again: {excluded_display}. "
            "You may call more tools if you need more evidence, but your final answer must be a different diagnosis."
        )

    def _build_dataset(self) -> WindowDataset:
        return build_dataset_from_options(
            self.config.dataset,
            window_size=self.config.window_size,
            stride=self.config.window_stride,
            dataset_options=self.config.dataset_options,
        )

    def _register_dynamic_tools(self) -> None:
        for tool_key, tool_yaml_config in self.config.tools.items():
            if not tool_yaml_config.enable:
                continue

            class_name = tool_yaml_config.tool

            if class_name not in TOOL_REGISTRY:
                raise ValueError(
                    f"Tool class '{class_name}' specified in YAML is not registered in TOOL_REGISTRY."
                )

            ToolClass, ConfigClass = TOOL_REGISTRY[class_name]

            try:
                specific_config = ConfigClass(**tool_yaml_config.config)
            except Exception as exc:
                raise ValueError(f"Failed to parse config for '{tool_key}': {exc}")

            if hasattr(specific_config, "signals") and specific_config.signals:
                spec = self.dataset.get_spec()
                if spec is None or spec.signal_enum is None:
                    raise ValueError(
                        f"Dataset '{self.config.dataset}' does not define a signal enum."
                    )
                enum_class = spec.signal_enum
                converted_signals = []
                for sig in specific_config.signals:
                    try:
                        if isinstance(sig, str):
                            converted_signals.append(enum_class[sig])
                        else:
                            converted_signals.append(enum_class(sig))
                    except (KeyError, ValueError) as exc:
                        raise ValueError(
                            f"'{sig}' is not a valid signal for {self.config.dataset}."
                        ) from exc

                specific_config.signals = converted_signals

            tool_instance = ToolClass(specific_config)
            tool_instance.set_dataset(self.dataset)

            self.active_tool_instances.append(tool_instance)
            self.tool_instances_by_key[tool_key] = tool_instance
            self.tool_map[tool_yaml_config.name] = tool_instance.execute
            self.tools.append(
                tool_instance.get_json_schema(
                    name=tool_yaml_config.name,
                    description=tool_yaml_config.description,
                )
            )

    def _register_submit_diagnosis_tool(self) -> None:
        diagnosis_schema = FaultDiagnosis.model_json_schema()
        valid_diagnosis = self._valid_diagnosis_names()
        diagnosis_schema["properties"]["fault_type"]["enum"] = valid_diagnosis
        self.tools.append(
            {
                "type": "function",
                "function": {
                    "name": "submit_diagnosis",
                    "description": (
                        "Call this tool ONLY when you have enough evidence to make your final root cause diagnosis. "
                        f"You MUST submit exactly one of these supported faults: {', '.join(valid_diagnosis)}. "
                        "Do not invent new fault types. This ends the analysis."
                    ),
                    "strict": True,
                    "parameters": diagnosis_schema,
                },
            }
        )

    def _valid_diagnosis_labels(self) -> list[str]:
        config = getattr(self, "config", None)
        dataset_options = (
            getattr(config, "dataset_options", {}) if config is not None else {}
        )
        return get_configured_diagnosis_labels(self.dataset, dataset_options)

    def _diagnosis_names(self) -> dict[str, str]:
        """Label -> name shown to the model (e.g. "Fault 04" -> "Reactor Cooling Water ...")."""
        return get_diagnosis_names(self.dataset, self._valid_diagnosis_labels())

    def _valid_diagnosis_names(self) -> list[str]:
        """The diagnoses the model may submit, as names (never internal "Fault XX" labels)."""
        return list(self._diagnosis_names().values())

    def _diagnosis_name(self, label: str) -> str:
        names = {key.lower(): value for key, value in self._diagnosis_names().items()}
        return names.get(str(label).lower(), str(label))

    def _format_diagnoses(self, labels, *, empty: str = "none") -> str:
        """Comma-separated names of diagnosis labels, for messages shown to the model."""
        names = sorted(self._diagnosis_name(label) for label in (labels or []))
        return ", ".join(names) if names else empty

    def _fault_name_map(self) -> dict[str, str]:
        """Lower-cased submitted name -> internal label. Only names are accepted."""
        return {name.lower(): label for label, name in self._diagnosis_names().items()}

    def _prepare_tools(
        self, faulty_window: torch.Tensor, window_id: str | None = None
    ) -> None:
        for tool in self.active_tool_instances:
            tool.set_sample(faulty_window, window_id=window_id)
        for tool_key, (sample, sample_id) in getattr(self, "sample_overrides", {}).items():
            if tool_key not in self.tool_instances_by_key:
                raise KeyError(f"Sample override for unknown or disabled tool '{tool_key}'.")
            self.tool_instances_by_key[tool_key].set_sample(sample, window_id=sample_id)

    def _stream_assistant_turn(
        self,
        messages: Transcript,
        console: Console,
    ) -> tuple[Transcript, list[ToolCall]]:
        """Run one Responses API turn and convert it back into the local transcript."""
        completed_response = self._send_responses_request(messages, console)
        self._record_usage(getattr(completed_response, "usage", None))

        response_items = self._response_output_items(completed_response)
        tool_calls = self._response_tool_calls(response_items)
        response_messages = self._response_output_to_messages(
            response_items, tool_calls
        )
        return response_messages, tool_calls

    def _send_responses_request(
        self,
        messages: Transcript,
        console: Console,
    ) -> Any:
        request_payload = self._build_responses_request(messages)
        response = self.client.responses.create(**request_payload)
        if bool(getattr(self, "_stream_responses", True)):
            return self._consume_responses_stream(response, console)
        return response

    def _build_responses_request(self, messages: Transcript) -> dict[str, Any]:
        """Build a single Responses API request from the current transcript."""
        request_payload = {
            "model": self.config.model,
            "input": self._responses_input_from_messages(messages),
            "reasoning": {"effort": self.config.reasoning_effort},
            "tools": self._responses_tool_specs(),
            "tool_choice": "auto",
            "temperature": self.config.temperature,
            "stream": bool(getattr(self, "_stream_responses", True)),
        }
        return make_json_safe(request_payload)

    def _responses_tool_specs(self) -> list[dict[str, Any]]:
        """Convert internal tool schemas into Responses API tool definitions."""
        response_tools = []
        for tool in self.tools:
            if tool.get("type") == "function" and "function" in tool:
                function = dict(tool["function"])
                response_tool = {
                    "type": "function",
                    "name": function["name"],
                    "description": function.get("description"),
                    "parameters": function.get("parameters"),
                    "strict": function.get("strict", True),
                }
                response_tools.append(make_json_safe(response_tool))
                continue
            response_tools.append(make_json_safe(tool))
        return response_tools

    def _responses_input_from_messages(
        self, messages: Transcript
    ) -> list[dict[str, Any]]:
        """Translate the local chat-style transcript into Responses API input items."""
        input_items: list[dict[str, Any]] = []

        for message in messages:
            role = message.get("role")
            content = message.get("content")

            if role in {"system", "user", "assistant"}:
                text_content = str(content or "")
                if text_content:
                    input_items.append(
                        {
                            "role": role,
                            "content": text_content,
                        }
                    )

                for tool_call in message.get("tool_calls") or []:
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": tool_call.get("id", ""),
                            "name": tool_call.get("function", {}).get("name", ""),
                            "arguments": tool_call.get("function", {}).get(
                                "arguments", ""
                            ),
                        }
                    )
                continue

            if role == "tool":
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.get("tool_call_id", ""),
                        "output": str(content or ""),
                    }
                )

        return input_items

    def _response_output_to_messages(
        self,
        response_items: list[ResponseItem],
        tool_calls: list[ToolCall] | None = None,
    ) -> Transcript:
        """Translate Responses API output items back into the local transcript format."""
        transcript_items: Transcript = []
        assistant_text_parts: list[str] = []
        normalized_tool_calls = tool_calls
        if normalized_tool_calls is None:
            normalized_tool_calls = self._response_tool_calls(response_items)

        for item in response_items:
            if item.get("type") != "message":
                continue

            for content_item in item.get("content") or []:
                if content_item.get("type") == "output_text":
                    text = str(content_item.get("text", ""))
                    if text:
                        assistant_text_parts.append(text)

        if not assistant_text_parts and not normalized_tool_calls:
            return transcript_items

        assistant_message: TranscriptMessage = {
            "role": "assistant",
            "content": "".join(assistant_text_parts),
        }
        if normalized_tool_calls:
            assistant_message["tool_calls"] = normalized_tool_calls

        transcript_items.append(assistant_message)
        return transcript_items

    def _response_output_items(self, completed_response: Any) -> list[ResponseItem]:
        return [
            make_json_safe(item) for item in getattr(completed_response, "output", [])
        ]

    def _registered_tool_names(self) -> set[str]:
        return {
            str(tool["function"]["name"])
            for tool in self.tools
            if tool.get("type") == "function"
            and tool.get("function", {}).get("name")
        }

    def _empty_turn_abort_threshold(self) -> int:
        """Maximum number of consecutive fully empty assistant turns before aborting."""
        return 2

    def _empty_turn_system_error(
        self,
        *,
        consecutive_empty_turns: int,
        excluded_faults: set[str],
    ) -> RuntimeError:
        excluded_display = self._format_diagnoses(excluded_faults)
        return RuntimeError(
            "SYSTEM_ERROR: consecutive empty assistant turns from the provider "
            f"({consecutive_empty_turns} in a row). No assistant text and no tool calls were returned. "
            f"Excluded faults: {excluded_display}."
        )

    def _sanitize_tool_name(self, tool_name: str) -> str:
        normalized = tool_name.strip()
        registered = self._registered_tool_names()
        if normalized in registered:
            return normalized

        candidates = [normalized]

        if "<|" in normalized:
            candidates.append(normalized.split("<|", 1)[0].strip())

        token_match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)", normalized)
        if token_match:
            candidates.append(token_match.group(1))

        dotted_match = re.search(r"functions\.([A-Za-z_][A-Za-z0-9_]*)", normalized)
        if dotted_match:
            candidates.append(dotted_match.group(1))

        for candidate in candidates:
            if candidate in registered:
                return candidate

        return normalized

    def _consume_responses_stream(self, response_stream: Any, console: Console) -> Any:
        """Render streamed deltas and return the final completed response object."""
        completed_response = None
        reasoning_started = False
        content_started = False
        tool_arguments_started = False
        consecutive_newlines = 0
        streamed_any_text = False

        def print_stream_text(text: Any) -> None:
            nonlocal consecutive_newlines, streamed_any_text
            if text is None:
                return

            normalized_chars: list[str] = []
            for char in str(text):
                if char == "\n":
                    if consecutive_newlines < 2:
                        normalized_chars.append(char)
                    consecutive_newlines += 1
                    continue

                consecutive_newlines = 0
                normalized_chars.append(char)

            if normalized_chars:
                streamed_any_text = True
                console.print(
                    "".join(normalized_chars),
                    end="",
                    markup=False,
                    highlight=False,
                )

        for event in response_stream:
            event_type = getattr(event, "type", "")

            if event_type in {
                "response.reasoning_text.delta",
                "response.reasoning_summary_text.delta",
            }:
                reasoning_delta = getattr(event, "delta", None)
                if reasoning_delta and getattr(self, "stream_reasoning", False):
                    if not reasoning_started and reasoning_delta.strip():
                        console.print("[bold yellow]🧠 Thinking Process:[/bold yellow]")
                        reasoning_started = True
                    print_stream_text(reasoning_delta)
                continue

            if event_type == "response.output_text.delta":
                content_delta = getattr(event, "delta", None)
                if content_delta:
                    if not content_started and content_delta.strip():
                        if reasoning_started:
                            console.print("")
                        console.print("[bold cyan]💬 Response:[/bold cyan]")
                        content_started = True
                    print_stream_text(content_delta)
                continue

            if event_type == "response.function_call_arguments.delta":
                arguments_delta = getattr(event, "delta", None)
                if arguments_delta and arguments_delta.strip():
                    tool_arguments_started = True
                continue

            if event_type == "response.completed":
                completed_response = getattr(event, "response", None)

        if (
            (reasoning_started or content_started or tool_arguments_started)
            and streamed_any_text
            and consecutive_newlines < 2
        ):
            console.print()

        if completed_response is None:
            raise RuntimeError(
                "Responses API stream ended without a `response.completed` event."
            )

        return completed_response

    def _record_usage(self, usage: Any) -> None:
        input_tokens, cached_tokens, output_tokens = parse_usage(usage)
        self.input_tokens += input_tokens
        self.cached_tokens += cached_tokens
        self.output_tokens += output_tokens
        total_context_tokens = input_tokens + output_tokens

        if not hasattr(self, "context_token_usages"):
            self.context_token_usages = []
        if not hasattr(self, "run_context_token_usages"):
            self.run_context_token_usages = []

        self.context_token_usages.append(total_context_tokens)
        self.run_context_token_usages.append(total_context_tokens)

    def _response_tool_calls(
        self, response_items: list[ResponseItem]
    ) -> list[ToolCall]:
        tool_calls: list[ToolCall] = []

        for item in response_items:
            if item.get("type") != "function_call":
                continue

            tool_calls.append(
                {
                    "id": item.get("call_id") or item.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": self._sanitize_tool_name(str(item.get("name", ""))),
                        "arguments": item.get("arguments", "") or "",
                    },
                }
            )

        return tool_calls

    def _continuation_prompt(self, excluded_faults: set[str]) -> str:
        content = (
            "You must either call a tool to gather more evidence, or call "
            "`submit_diagnosis` to conclude."
        )
        if excluded_faults:
            excluded_display = self._format_diagnoses(excluded_faults)
            content += f" Do not submit any excluded diagnoses: {excluded_display}."
        return content

    def _load_tool_args(self, tool_args_str: str) -> dict[str, Any]:
        try:
            return json.loads(tool_args_str or "{}")
        except json.JSONDecodeError:
            return {}

    def _display_tool_thought(
        self,
        tool_args: dict[str, Any],
        console: Console,
    ) -> dict[str, Any]:
        parsed_args = dict(tool_args)
        thought = parsed_args.pop("thought", None)
        if thought:
            console.print(
                f"\n💡 [bold cyan]Explicit Thought:[/bold cyan] {str(thought).strip()}"
            )
        return parsed_args

    def _preview_observation(self, console: Console, observation_string: str) -> None:
        preview = (
            observation_string.split("\n")[:4]
            if "\n" in observation_string
            else observation_string
        )
        console.print(f"📉 [dim]Observation: {preview}...[/dim]")

    def _execute_tool_call(
        self,
        tool_name: str,
        tool_args_str: str,
        tool_id: str,
        messages: list[dict],
        console: Console,
    ) -> None:
        tool_args = self._display_tool_thought(
            self._load_tool_args(tool_args_str), console=console
        )

        console.print(f"\n🛠️  [bold green]Action:[/bold green] Calling `{tool_name}`...")

        if tool_name in self.tool_map:
            try:
                observation_string = self.tool_map[tool_name](**tool_args)
            except Exception as exc:
                observation_string = f"System Error executing {tool_name}: {str(exc)}"
        else:
            observation_string = f"Error: The tool '{tool_name}' is not recognized."

        self._preview_observation(console, observation_string)
        self._append_tool_message(
            messages=messages,
            tool_call_id=tool_id,
            tool_name=tool_name,
            content=observation_string,
        )

    def _handle_submit_diagnosis(
        self,
        tool_args_str: str,
        tool_id: str,
        messages: list[dict],
        console: Console,
        excluded_faults: set[str],
    ) -> FaultDiagnosis | None:
        try:
            final_args = json.loads(tool_args_str or "{}")
        except json.JSONDecodeError as exc:
            self._append_tool_message(
                messages=messages,
                tool_call_id=tool_id,
                tool_name="submit_diagnosis",
                content=(
                    "Schema validation error: invalid JSON arguments supplied to "
                    f"`submit_diagnosis` ({exc}). Please correct your arguments."
                ),
            )
            return None

        predicted_fault = str(final_args.get("fault_type", "")).strip()
        canonical_fault_map = self._fault_name_map()

        if predicted_fault.lower() not in canonical_fault_map:
            console.print(
                f"⚠️ [bold yellow]Agent Hallucinated Fault: {predicted_fault}. Forcing retry...[/bold yellow]"
            )
            error_msg = (
                f"Error: '{predicted_fault}' is not a supported fault. "
                "You MUST submit your diagnosis using exactly one of these strings: "
                f"{', '.join(self._valid_diagnosis_names())}."
            )
            self._append_tool_message(
                messages=messages,
                tool_call_id=tool_id,
                tool_name="submit_diagnosis",
                content=error_msg,
            )
            return None

        canonical_fault = canonical_fault_map[predicted_fault.lower()]
        if canonical_fault.lower() in {fault.lower() for fault in excluded_faults}:
            console.print(
                f"⚠️ [bold yellow]Agent repeated excluded diagnosis: {canonical_fault}. Forcing retry...[/bold yellow]"
            )
            excluded_display = self._format_diagnoses(excluded_faults)
            error_msg = (
                f"Error: '{self._diagnosis_name(canonical_fault)}' is excluded for this follow-up diagnosis. "
                "You must select the most probable diagnosis from the remaining supported faults. "
                f"Excluded faults: {excluded_display}."
            )
            self._append_tool_message(
                messages=messages,
                tool_call_id=tool_id,
                tool_name="submit_diagnosis",
                content=error_msg,
            )
            return None

        final_args["fault_type"] = canonical_fault

        try:
            diagnosis_obj = FaultDiagnosis(**final_args)
        except Exception as exc:
            self._append_tool_message(
                messages=messages,
                tool_call_id=tool_id,
                tool_name="submit_diagnosis",
                content=f"Schema validation error: {str(exc)}. Please correct your arguments.",
            )
            return None

        self._append_tool_message(
            messages=messages,
            tool_call_id=tool_id,
            tool_name="submit_diagnosis",
            content=(
                "Diagnosis accepted. Final structured diagnosis: "
                + diagnosis_obj.model_copy(
                    update={"fault_type": self._diagnosis_name(diagnosis_obj.fault_type)}
                ).model_dump_json()
            ),
        )
        console.print("🎯 [bold green]Diagnosis Reached![/bold green]")
        return diagnosis_obj

    def _append_tool_message(
        self,
        messages: list[dict],
        tool_call_id: str,
        tool_name: str,
        content: str,
    ) -> None:
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": content,
            }
        )

    def _fallback_diagnosis(self) -> FaultDiagnosis:
        return FaultDiagnosis(
            is_faulty=False,
            fault_type="Normal",
            fault_severity="Mild",
            evidence=(
                "Maximum number of diagnosis steps was reached before the agent "
                "submitted a valid final diagnosis. This fallback result is a "
                "conservative placeholder and should not be treated as a "
                "confident Normal classification."
            ),
        )

    def _reset_tools(self) -> None:
        for tool in self.active_tool_instances:
            tool.reset()

    def _reset_run_context_usage(self) -> None:
        self.run_context_token_usages = []

    def _reset_token_counters(self) -> None:
        self.input_tokens = 0
        self.cached_tokens = 0
        self.output_tokens = 0
        self.context_token_usages = []

    def _run_cost(self) -> float:
        return compute_cost(
            self.config.model, self.input_tokens, self.cached_tokens, self.output_tokens
        )


def compute_cost(
    model: str, input_tokens: int, cached_input_tokens: int, output_tokens: int
) -> float:
    # USD per 1M tokens. OpenAI: standard short-context prices (<= 272K input tokens per request),
    # https://developers.openai.com/api/docs/pricing. DeepSeek-V4.1-Flash and Qwen3-30B: institutional
    # prices per 1M tokens of 0.0167 / 0.5014 CHF and 0.2227 / 0.6680 CHF (input / output), converted
    # at 1 USD = 0.77 CHF. Models without an entry are counted as free.
    pricing = {
        "deepseek-ai/DeepSeek-V4.1-Flash": {"input": 0.0217, "output": 0.6512},
        "Qwen/Qwen3-30B-A3B-Thinking-2507": {"input": 0.2892, "output": 0.8675},
        "gpt-5.6-luna": {"input": 0.20, "cached": 0.02, "output": 1.20},
        "gpt-5.6-terra": {"input": 2.00, "cached": 0.20, "output": 12.00},
    }

    rates = pricing.get(model, {"input": 0.0, "output": 0.0})
    cached_rate = rates.get("cached", rates["input"])
    uncached_input_tokens = max(0, input_tokens - cached_input_tokens)

    prompt_cost_uncached = (uncached_input_tokens / 1_000_000) * rates["input"]
    prompt_cost_cached = (cached_input_tokens / 1_000_000) * cached_rate
    completion_cost = (output_tokens / 1_000_000) * rates["output"]
    total_cost = prompt_cost_uncached + prompt_cost_cached + completion_cost

    return total_cost


def nearest_rank_percentile(values: list[int], percentile: float) -> int:
    if not values:
        return 0
    if not 0 <= percentile <= 1:
        raise ValueError("Percentile must be between 0 and 1.")

    sorted_values = sorted(int(value) for value in values)
    rank = max(1, math.ceil(percentile * len(sorted_values)))
    return sorted_values[rank - 1]


def summarize_context_usage(context_token_usages: list[int]) -> tuple[int, int]:
    return (
        nearest_rank_percentile(context_token_usages, 0.50),
        nearest_rank_percentile(context_token_usages, 0.99),
    )


def parse_usage(usage: Any) -> tuple[int, int, int]:
    if not usage:
        return 0, 0, 0

    def safe_get(obj: Any, key: str) -> Any:
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    input_tokens = safe_get(usage, "prompt_tokens")
    if input_tokens is None:
        input_tokens = safe_get(usage, "input_tokens") or 0

    output_tokens = safe_get(usage, "completion_tokens")
    if output_tokens is None:
        output_tokens = safe_get(usage, "output_tokens") or 0

    cached_tokens = 0
    details = safe_get(usage, "prompt_tokens_details") or safe_get(
        usage, "input_tokens_details"
    )

    if details:
        cached = safe_get(details, "cached_tokens")
        if cached is not None:
            cached_tokens = cached

    return int(input_tokens), int(cached_tokens), int(output_tokens)


# Imported at the end because these modules subclass BaseToolCallingAgent.
from .direct import DirectAgent
from .free_form import FreeFormAgent
from .hypothesis import HypothesisAgent
from .react import ReActAgent
from .single_pass import SinglePassAgent


def build_agent(config: AgentConfig) -> RCAAgent:
    if config.strategy == AgentStrategies.DIRECT:
        return DirectAgent(config)
    if config.strategy == AgentStrategies.FREE_FORM:
        return FreeFormAgent(config)
    if config.strategy == AgentStrategies.REACT:
        return ReActAgent(config)
    if config.strategy == AgentStrategies.HYPOTHESIS:
        return HypothesisAgent(config)
    if config.strategy == AgentStrategies.SINGLE_PASS:
        return SinglePassAgent(config)
    raise RuntimeError(f"Unknown agent strategy {config.strategy}")
