import json
from typing import Any

from rich.console import Console

from .agent import BaseToolCallingAgent
from .diagnosis import FaultDiagnosis
from .react import ReActAgent


class HypothesisAgent(ReActAgent):
    """ReAct agent whose final answer returns a ranked shortlist of hypotheses."""

    def _hypothesis_shortlist_size(self) -> int:
        config = getattr(self, "config", None)
        dataset_options = (
            getattr(config, "dataset_options", {}) if config is not None else {}
        )
        configured_size = dataset_options.get("diagnosis_shortlist_size")
        if configured_size is None:
            return len(self._valid_diagnosis_labels())
        try:
            return max(1, min(int(configured_size), len(self._valid_diagnosis_labels())))
        except (TypeError, ValueError):
            return len(self._valid_diagnosis_labels())

    def _register_submit_diagnosis_tool(self) -> None:
        valid_diagnosis = self._valid_diagnosis_names()
        shortlist_size = self._hypothesis_shortlist_size()
        self.tools.append(
            {
                "type": "function",
                "function": {
                    "name": "submit_diagnosis",
                    "description": (
                        "Call this tool ONLY when you have enough evidence to make your final root cause diagnosis. "
                        f"Submit the top {shortlist_size} supported diagnoses from most likely to least likely. "
                        f"You MUST use exactly these supported labels: {', '.join(valid_diagnosis)}. "
                        "The first ranked label is treated as the final diagnosis. This ends the analysis."
                    ),
                    "strict": True,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "is_faulty": {
                                "type": "boolean",
                                "description": (
                                    "Whether the top-ranked diagnosis is a fault state."
                                ),
                            },
                            "hypothesis_ranking": {
                                "type": "array",
                                "description": (
                                    f"The top {shortlist_size} supported diagnoses ranked from most likely first to third most likely."
                                ),
                                "items": {
                                    "type": "string",
                                    "enum": valid_diagnosis,
                                },
                                "minItems": shortlist_size,
                                "maxItems": shortlist_size,
                            },
                            "fault_severity": {
                                "type": "string",
                                "enum": ["Mild", "Medium", "Severe"],
                                "description": (
                                    "Categorical severity for the top-ranked diagnosis."
                                ),
                            },
                            "evidence": {
                                "type": "string",
                                "description": (
                                    "A detailed summary of the evidence, exact metrics, and reasoning that prove the top-ranked diagnosis."
                                ),
                            },
                        },
                        "required": [
                            "is_faulty",
                            "hypothesis_ranking",
                            "fault_severity",
                            "evidence",
                        ],
                        "additionalProperties": False,
                    },
                },
            }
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

        ranking = self._parse_hypothesis_ranking(
            final_args.get("hypothesis_ranking"),
            tool_id=tool_id,
            messages=messages,
            console=console,
        )
        if ranking is None:
            return None

        top_fault = ranking[0]
        diagnosis_obj = BaseToolCallingAgent._handle_submit_diagnosis(
            self,
            tool_args_str=json.dumps(
                {
                    "is_faulty": top_fault.lower() != "normal",
                    "fault_type": self._diagnosis_name(top_fault),
                    "fault_severity": final_args.get("fault_severity"),
                    "evidence": final_args.get("evidence"),
                }
            ),
            tool_id=tool_id,
            messages=messages,
            console=console,
            excluded_faults=excluded_faults,
        )
        if diagnosis_obj is not None:
            messages[-1]["content"] = "Diagnosis accepted."
        return diagnosis_obj

    def _parse_hypothesis_ranking(
        self,
        ranking: Any,
        tool_id: str,
        messages: list[dict],
        console: Console,
    ) -> list[str] | None:
        if isinstance(ranking, str):
            try:
                ranking = json.loads(ranking)
            except json.JSONDecodeError:
                pass

        if not isinstance(ranking, list):
            self._append_tool_message(
                messages=messages,
                tool_call_id=tool_id,
                tool_name="submit_diagnosis",
                content=(
                    "Schema validation error: `hypothesis_ranking` must be an array of supported diagnosis strings."
                ),
            )
            return None

        canonical_fault_map = self._fault_name_map()
        canonical_ranking: list[str] = []
        seen: set[str] = set()
        for item in ranking:
            fault_type = self._normalize_schema_string(item)
            if not isinstance(fault_type, str):
                fault_type = str(fault_type)
            fault_type = fault_type.strip()
            canonical_fault = canonical_fault_map.get(fault_type.lower())
            if canonical_fault is None:
                console.print(
                    f"⚠️ [bold yellow]Agent Hallucinated Fault: {fault_type}. Forcing retry...[/bold yellow]"
                )
                self._append_tool_message(
                    messages=messages,
                    tool_call_id=tool_id,
                    tool_name="submit_diagnosis",
                    content=(
                        f"Error: '{fault_type}' is not a supported fault. "
                        "Rank diagnoses using exactly these strings: "
                        f"{', '.join(self._valid_diagnosis_names())}."
                    ),
                )
                return None

            if canonical_fault in seen:
                self._append_tool_message(
                    messages=messages,
                    tool_call_id=tool_id,
                    tool_name="submit_diagnosis",
                    content=(
                        f"Schema validation error: `{self._diagnosis_name(canonical_fault)}` appears more than once in `hypothesis_ranking`."
                    ),
                )
                return None

            canonical_ranking.append(canonical_fault)
            seen.add(canonical_fault)

        shortlist_size = self._hypothesis_shortlist_size()
        if len(canonical_ranking) != shortlist_size:
            self._append_tool_message(
                messages=messages,
                tool_call_id=tool_id,
                tool_name="submit_diagnosis",
                content=(
                    f"Schema validation error: `hypothesis_ranking` must contain exactly {shortlist_size} unique supported diagnoses."
                ),
            )
            return None

        return canonical_ranking

    @staticmethod
    def _normalize_schema_string(value: Any) -> Any:
        if not isinstance(value, str):
            return value

        stripped_value = value.strip()
        try:
            parsed_value = json.loads(stripped_value)
        except json.JSONDecodeError:
            return stripped_value

        if isinstance(parsed_value, str):
            return parsed_value.strip()
        return stripped_value
