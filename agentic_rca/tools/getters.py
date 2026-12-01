from typing import Literal

from pydantic import Field, model_validator

from .base import BaseRCATool, BaseToolConfig


# Specific configs that need extra fields (inheriting the base)
class SimpleGetToolConfig(BaseToolConfig):
    """Configuration for GetTool tool"""

    name: str = Field(default="", description="Name of the tool in the output string")
    mode: Literal["mean", "mean_std"] = Field(default="mean")
    units: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_units_length(self) -> "SimpleGetToolConfig":
        if self.units and len(self.units) != len(self.signals):
            raise ValueError(
                f"Length mismatch: {len(self.units)} units provided for {len(self.signals)} signals."
            )
        return self


class SimpleGetTool(BaseRCATool):
    def __init__(self, config: SimpleGetToolConfig):
        super().__init__(config)
        self.output_title = config.name
        self.mode = config.mode

        # If units aren't provided in the YAML, default to an array of empty strings
        self.units = self._configured_signal_units()

    def _fit(self) -> None:
        """No baseline fitting required for a simple raw value getter."""
        pass

    def execute(self, **kwargs) -> str:
        if self.current_sample is None:
            raise RuntimeError("No sample currently injected.")

        if len(self.config.signals) == 0:
            raise RuntimeError("No signals configured in 'config.signals'")

        # Build a list of readable string lines
        lines = [f"### {self.output_title}:"]

        if self.mode == "mean":
            # Compute a simple mean over all timesteps (dim=0)
            signals_mean = self.current_sample.mean(dim=0).cpu().numpy()

            # Iterate through the specific sensors and their units
            for i, sensor in enumerate(self.config.signals):
                sensor_idx = sensor.value
                raw_name = sensor.name
                if self._should_filter_signal(raw_name):
                    continue
                sensor_name = self._signal_display_name(raw_name)
                unit = self.units[i]

                # Extract the specific mean value
                val = signals_mean[sensor_idx]

                unit_str = f" {unit}" if unit else ""
                lines.append(f"- {sensor_name}: {val:.4f}{unit_str}")
        elif self.mode == "mean_std":
            # Compute a simple mean and std over all timesteps (dim=0)
            signals_mean = self.current_sample.mean(dim=0).cpu().numpy()
            signals_std = self.current_sample.std(dim=0).cpu().numpy()

            for i, sensor in enumerate(self.config.signals):
                sensor_idx = sensor.value
                raw_name = sensor.name
                if self._should_filter_signal(raw_name):
                    continue
                sensor_name = self._signal_display_name(raw_name)
                unit = self.units[i]

                # Extract the specific mean and standard deviation values
                mean = signals_mean[sensor_idx]
                std = signals_std[sensor_idx]

                unit_str = f" {unit}" if unit else ""
                lines.append(
                    f"- {sensor_name}: Mean value {mean:.4f}{unit_str} | Std dev {std:.4f}{unit_str}"
                )
        else:
            raise RuntimeError(f"Unknown mode {self.mode}")

        if len(lines) == 1:
            lines.append("No unfiltered signals remain after applying `filter_out`.")

        # Join the lines with a newline character
        return "\n".join(lines)


class ProntoSimpleGetTool(SimpleGetTool):
    supported_datasets = ("PRONTO",)


class TepSimpleGetTool(SimpleGetTool):
    supported_datasets = ("TEP",)
