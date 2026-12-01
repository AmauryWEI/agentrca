from typing import Any

from rich.console import Console
import torch

from .agent import BaseToolCallingAgent, make_json_safe
from .diagnosis import FaultDiagnosis


class FreeFormAgent(BaseToolCallingAgent):
    """Unconstrained tool-calling agent for Root Cause Analysis."""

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

        console.print(
            f"\n[bold cyan]Starting {session_label} FreeForm Agent Loop...[/bold cyan]"
        )

        consecutive_empty_turns = 0
        for step in range(self.config.max_steps):
            console.print(
                f"\n[bold magenta]--- Step {step + 1} / {self.config.max_steps} ---[/bold magenta]"
            )

            response_items, tool_calls = self._stream_assistant_turn(
                messages, console
            )
            messages.extend(response_items)

            if not tool_calls:
                if not response_items:
                    consecutive_empty_turns += 1
                    if consecutive_empty_turns >= self._empty_turn_abort_threshold():
                        self._reset_tools()
                        raise self._empty_turn_system_error(
                            consecutive_empty_turns=consecutive_empty_turns,
                            excluded_faults=excluded_faults_set,
                        )
                else:
                    consecutive_empty_turns = 0
                messages.append(
                    {
                        "role": "user",
                        "content": self._continuation_prompt(excluded_faults_set),
                    }
                )
                continue

            consecutive_empty_turns = 0
            diagnosis_obj = self._execute_tool_calls(
                tool_calls=tool_calls,
                messages=messages,
                console=console,
                excluded_faults=excluded_faults_set,
            )
            if diagnosis_obj is not None:
                self._reset_tools()
                return diagnosis_obj, messages, self._run_cost()

        self._reset_tools()
        return self._fallback_diagnosis(), messages, self._run_cost()

    def _responses_tool_specs(self) -> list[dict[str, Any]]:
        """Expose tool schemas without the internal `thought` argument."""
        response_tools = []

        for tool in super()._responses_tool_specs():
            if tool.get("type") != "function":
                response_tools.append(tool)
                continue

            function_tool = dict(tool)
            parameters = dict(function_tool.get("parameters") or {})
            properties = dict(parameters.get("properties") or {})
            properties.pop("thought", None)
            parameters["properties"] = properties

            required = parameters.get("required")
            if isinstance(required, list):
                parameters["required"] = [
                    name for name in required if name != "thought"
                ]

            function_tool["parameters"] = parameters
            response_tools.append(make_json_safe(function_tool))

        return response_tools

    def _load_tool_args(self, tool_args_str: str) -> dict[str, Any]:
        tool_args = super()._load_tool_args(tool_args_str)
        tool_args.setdefault("thought", "")
        return tool_args

    def _continuation_prompt(self, excluded_faults: set[str]) -> str:
        content = (
            "Continue the diagnosis. You may respond with text, call diagnostic "
            "tools if useful, or call `submit_diagnosis` when ready. Final "
            "diagnosis must be submitted with `submit_diagnosis`."
        )
        if excluded_faults:
            excluded_display = self._format_diagnoses(excluded_faults)
            content += f" Do not submit any excluded diagnoses: {excluded_display}."
        return content

    def _execute_tool_calls(
        self,
        tool_calls: list[dict[str, Any]],
        messages: list[dict],
        console: Console,
        excluded_faults: set[str],
    ) -> FaultDiagnosis | None:
        final_diagnosis = None

        for tool_call in tool_calls:
            tool_name = tool_call["function"]["name"]
            tool_args_str = tool_call["function"]["arguments"]
            tool_id = tool_call["id"]

            if tool_name == "submit_diagnosis":
                diagnosis_obj = self._handle_submit_diagnosis(
                    tool_args_str=tool_args_str,
                    tool_id=tool_id,
                    messages=messages,
                    console=console,
                    excluded_faults=excluded_faults,
                )
                if diagnosis_obj is not None:
                    final_diagnosis = diagnosis_obj
                continue

            self._execute_tool_call(
                tool_name=tool_name,
                tool_args_str=tool_args_str,
                tool_id=tool_id,
                messages=messages,
                console=console,
            )

        return final_diagnosis
