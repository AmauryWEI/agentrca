from typing import Any

import torch

from .single_pass import SinglePassAgent


class DirectAgent(SinglePassAgent):
    """Diagnose one raw, named time-series window in a single model turn."""

    EVIDENCE_HEADER = "## Raw time-series window"

    def _validate_tool_schedule(self) -> None:
        enabled_tools = [
            key for key, tool in self.config.tools.items() if tool.enable
        ]
        if enabled_tools:
            raise ValueError(
                "DirectAgent does not accept diagnostic tools: "
                + ", ".join(sorted(enabled_tools))
            )
        if self.config.single_pass_tool_calls:
            raise ValueError("DirectAgent does not accept `single_pass_tool_calls`.")

    @staticmethod
    def _format_sample_period(seconds: int | None) -> str:
        if seconds is None:
            return "unknown"
        if seconds % 60 == 0:
            minutes = seconds // 60
            return f"{minutes} minute{'s' if minutes != 1 else ''}"
        return f"{seconds} second{'s' if seconds != 1 else ''}"

    def _raw_window_text(self, faulty_window: torch.Tensor) -> str:
        spec = self.dataset.get_spec()
        if spec is None:
            raise RuntimeError("DirectAgent requires dataset signal metadata.")
        if faulty_window.ndim != 2:
            raise ValueError(
                "DirectAgent expects a [samples, signals] time-series window."
            )
        if faulty_window.shape[1] != len(spec.signals):
            raise ValueError(
                f"Window has {faulty_window.shape[1]} signals, but "
                f"{spec.dataset_name} defines {len(spec.signals)}."
            )

        blocks = [
            self.EVIDENCE_HEADER,
            f"Sampling interval: {self._format_sample_period(spec.sample_period_seconds)}",
            f"Samples per signal: {faulty_window.shape[0]}",
            "Values are ordered from earliest to latest.",
        ]
        for signal in sorted(spec.signals, key=lambda item: item.index):
            unit = f" [{signal.unit}]" if signal.unit else ""
            values = ", ".join(
                f"{float(value):.3f}"
                for value in faulty_window[:, signal.index].detach().cpu().tolist()
            )
            blocks.append(f"{signal.name}{unit}:\n[{values}]")
        return "\n\n".join(blocks)

    def _append_precomputed_evidence(
        self,
        messages: list[dict[str, Any]],
        faulty_window: torch.Tensor,
    ) -> None:
        if any(
            self.EVIDENCE_HEADER in str(message.get("content", ""))
            for message in messages
        ):
            return

        for index, message in enumerate(messages):
            if message.get("role") != "user":
                continue
            content = str(message.get("content", ""))
            messages[index] = {
                **message,
                "content": f"{content.rstrip()}\n\n{self._raw_window_text(faulty_window)}",
            }
            return
        raise RuntimeError("DirectAgent requires an initial user message.")

    def _alternative_diagnosis_prompt(self, excluded_faults: list[str]) -> str:
        excluded_display = self._format_diagnoses(excluded_faults)
        return (
            "Human review indicates that the previous diagnosis was incorrect. "
            "Reuse the same technical documentation and raw time-series window, "
            "then submit the single most probable remaining diagnosis. You MUST "
            "NOT submit any of these excluded fault labels: "
            f"{excluded_display}. Call `submit_diagnosis` exactly once."
        )
