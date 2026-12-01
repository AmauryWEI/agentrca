from typing import Any

from rich.console import Console
import torch

from .agent import BaseToolCallingAgent
from .diagnosis import FaultDiagnosis


class SinglePassAgent(BaseToolCallingAgent):
    """Precompute all diagnostic evidence before one submit-only model turn."""

    EVIDENCE_HEADER = "## Precomputed diagnostic evidence"

    def __init__(self, config):
        super().__init__(config)
        self._validate_tool_schedule()

    def _validate_tool_schedule(self) -> None:
        scheduled_keys = [call.tool for call in self.config.single_pass_tool_calls]
        if not scheduled_keys:
            raise ValueError("SinglePassAgent requires `single_pass_tool_calls`.")

        enabled_keys = {
            key for key, tool_config in self.config.tools.items() if tool_config.enable
        }
        unknown_keys = set(scheduled_keys) - enabled_keys
        if unknown_keys:
            raise ValueError(
                "SinglePass tool schedule contains unknown or disabled tools: "
                + ", ".join(sorted(unknown_keys))
            )

        missing_keys = enabled_keys - set(scheduled_keys)
        if missing_keys:
            raise ValueError(
                "SinglePass tool schedule must include every enabled tool: "
                + ", ".join(sorted(missing_keys))
            )

        uncallable_keys = {
            key
            for key in enabled_keys
            if self.config.tools[key].name not in self.tool_map
        }
        if uncallable_keys:
            raise ValueError(
                "SinglePass only supports locally executable tools: "
                + ", ".join(sorted(uncallable_keys))
            )

        spec = self.dataset.get_spec()
        if spec is None or not spec.operating_context:
            return

        first_tool = self.config.tools[scheduled_keys[0]]
        first_signals = {
            getattr(signal, "name", str(signal))
            for signal in first_tool.config.get("signals", [])
        }
        required_signals = {
            variable.signal_name for variable in spec.operating_context
        }
        if not required_signals.issubset(first_signals):
            raise ValueError(
                "The first SinglePass tool must expose every operating-context "
                f"signal: {', '.join(sorted(required_signals))}."
            )

    def _operating_context_args(
        self, faulty_window: torch.Tensor
    ) -> dict[str, float]:
        spec = self.dataset.get_spec()
        if spec is None or spec.signal_enum is None:
            return {}

        return {
            variable.arg_name: float(
                faulty_window[:, spec.signal_enum[variable.signal_name].value]
                .mean()
                .item()
            )
            for variable in spec.operating_context
        }

    def _precompute_evidence(self, faulty_window: torch.Tensor) -> str:
        context_args: dict[str, float] = {}
        evidence_blocks = [self.EVIDENCE_HEADER]

        for index, call in enumerate(self.config.single_pass_tool_calls):
            tool_config = self.config.tools[call.tool]
            tool_name = tool_config.name
            arguments = dict(call.arguments)
            if index > 0:
                arguments.update(context_args)
            arguments.pop("thought", None)

            try:
                output = str(self.tool_map[tool_name](**arguments))
            except Exception as exc:
                raise RuntimeError(
                    f"SinglePass pre-call `{tool_name}` failed: {exc}"
                ) from exc

            if output.lstrip().startswith(
                ("Error:", "System Error", "Schema validation error")
            ):
                raise RuntimeError(
                    f"SinglePass pre-call `{tool_name}` failed: {output}"
                )

            evidence_blocks.append(f"### {tool_name}\n{output}")
            if index == 0:
                context_args = self._operating_context_args(faulty_window)

        return "\n\n".join(evidence_blocks)

    def _append_precomputed_evidence(
        self,
        messages: list[dict[str, Any]],
        faulty_window: torch.Tensor,
    ) -> None:
        if not messages or messages[0].get("role") != "system":
            raise RuntimeError("SinglePassAgent requires a leading system message.")

        system_content = str(messages[0].get("content", ""))
        if self.EVIDENCE_HEADER in system_content:
            return

        messages[0] = {
            **messages[0],
            "content": f"{system_content.rstrip()}\n\n{self._precompute_evidence(faulty_window)}",
        }

    def _responses_tool_specs(self) -> list[dict[str, Any]]:
        return [
            tool
            for tool in super()._responses_tool_specs()
            if tool.get("type") == "function"
            and tool.get("name") == "submit_diagnosis"
        ]

    def _alternative_diagnosis_prompt(self, excluded_faults: list[str]) -> str:
        excluded_display = self._format_diagnoses(excluded_faults)
        return (
            "Human review indicates that the previous diagnosis was incorrect. "
            "Reuse the precomputed diagnostic evidence in the system message and "
            "submit the single most probable remaining diagnosis. Do not request "
            "or call diagnostic tools. You MUST NOT submit any of these excluded "
            f"fault labels: {excluded_display}. Call `submit_diagnosis` exactly once."
        )

    def _build_responses_request(
        self, messages: list[dict[str, Any]]
    ) -> dict[str, Any]:
        payload = super()._build_responses_request(messages)
        payload.pop("include", None)
        payload["tool_choice"] = {
            "type": "function",
            "name": "submit_diagnosis",
        }
        return payload

    def _run_diagnosis_session(
        self,
        faulty_window: torch.Tensor,
        messages: list[dict[str, Any]],
        silent: bool = False,
        excluded_faults: list[str] | None = None,
        window_id: str | None = None,
        session_label: str = "Diagnosis",
    ) -> tuple[FaultDiagnosis, list[dict], float]:
        console = Console(quiet=silent)
        excluded_faults_set = {fault.lower() for fault in (excluded_faults or [])}

        self._reset_token_counters()
        self._prepare_tools(faulty_window, window_id=window_id)

        try:
            self._append_precomputed_evidence(messages, faulty_window)
            console.print(
                f"\n[bold cyan]Starting {session_label} SinglePass Agent...[/bold cyan]"
            )
            response_items, tool_calls = self._stream_assistant_turn(messages, console)
            messages.extend(response_items)

            if len(tool_calls) != 1 or tool_calls[0]["function"]["name"] != "submit_diagnosis":
                raise RuntimeError(
                    "SinglePassAgent expected exactly one `submit_diagnosis` call."
                )

            tool_call = tool_calls[0]
            diagnosis = self._handle_submit_diagnosis(
                tool_args_str=tool_call["function"]["arguments"],
                tool_id=tool_call["id"],
                messages=messages,
                console=console,
                excluded_faults=excluded_faults_set,
            )
            if diagnosis is None:
                raise RuntimeError(
                    "SinglePassAgent received an invalid `submit_diagnosis` call."
                )
            return diagnosis, messages, self._run_cost()
        finally:
            self._reset_tools()
