from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field
import torch

from ..data.base import WindowDataset
from ..data.specs import DatasetSpec, OperatingContextVariable


class BaseToolConfig(BaseModel):
    """Reusable base configuration for all tools"""

    enable: bool = False
    # Accept strings from YAML and convert them to Enums later
    signals: list[Any] = Field(default_factory=list)
    filter_out: list[str] = Field(default_factory=list)


class BaseRCATool(ABC):
    """
    Abstract Base Class for all LLM RCA Tools.
    Handles data state injection securely outside the LLM prompt.
    """

    supported_datasets: tuple[str, ...] = ()

    def __init__(self, config: BaseToolConfig):
        self.config: BaseToolConfig = config
        self.dataset: WindowDataset | None = None
        self.current_sample: torch.Tensor | None = None
        self.current_window_id: str | None = None

    def reset(self) -> None:
        """Clears the current sample state between diagnosis runs."""
        self.current_sample = None
        self.current_window_id = None

    def set_dataset(self, dataset: WindowDataset) -> None:
        """
        Injects the full dataset.
        Calls an optional internal hook to pre-compute baselines (like Normal means/stds).
        """
        spec = getattr(dataset, "get_spec", lambda: None)()
        if self.supported_datasets and spec is not None:
            if spec.dataset_name not in self.supported_datasets:
                supported = ", ".join(self.supported_datasets)
                raise ValueError(
                    f"{self.__class__.__name__} only supports datasets: {supported}."
                )
        self.dataset = dataset
        if hasattr(self, "units"):
            self.units = self._configured_signal_units()
        self._fit()

    def _dataset_spec(self) -> DatasetSpec | None:
        if self.dataset is None:
            return None
        get_spec = getattr(self.dataset, "get_spec", None)
        if get_spec is None:
            return None
        return get_spec()

    def set_sample(self, sample: torch.Tensor, window_id: str | None = None) -> None:
        """Injects the specific faulty window to be analyzed."""
        self.current_sample = sample
        self.current_window_id = window_id

    def _fit(self) -> None:
        """Optional hook for subclasses to compute dataset-wide statistics."""
        pass

    def _filtered_signal_names(self) -> set[str]:
        return set(getattr(self.config, "filter_out", []))

    def _should_filter_signal(self, signal_name: str) -> bool:
        return signal_name in self._filtered_signal_names()

    def _configured_signal_units(self) -> list[str]:
        units = getattr(self.config, "units", None)
        if units:
            return list(units)

        spec = self._dataset_spec()
        if spec is None:
            return [""] * len(getattr(self.config, "signals", []))

        configured_units = []
        for signal in getattr(self.config, "signals", []):
            signal_spec = spec.signal_specs_by_name.get(signal.name)
            configured_units.append(signal_spec.unit if signal_spec is not None else "")
        return configured_units

    def _signal_display_name(self, signal_name: str) -> str:
        spec = self._dataset_spec()
        if spec is None:
            return signal_name
        signal_spec = spec.signal_specs_by_name.get(signal_name)
        if signal_spec is None:
            return signal_name
        return signal_spec.display_name or signal_name

    def _operating_context_variables(self) -> tuple[OperatingContextVariable, ...]:
        spec = self._dataset_spec()
        return spec.operating_context if spec is not None else ()

    def _parse_operating_context(self, kwargs: dict[str, Any]) -> dict[str, float] | None:
        context_variables = self._operating_context_variables()
        if not context_variables:
            return None
        context: dict[str, float] = {}
        for variable in context_variables:
            value = kwargs.get(variable.arg_name)
            if value is None:
                return None
            try:
                context[variable.arg_name] = float(value)
            except (TypeError, ValueError):
                return {}
        return context

    def _resolve_operating_context(
        self, kwargs: dict[str, Any]
    ) -> tuple[dict[str, float] | None, str | None]:
        context_variables = self._operating_context_variables()
        if context_variables:
            context = self._parse_operating_context(kwargs)
            if context is None:
                return None, self._operating_context_error_message()
            if not context:
                return None, self._operating_context_type_error_message()
            return context, None

        if self.dataset is None:
            return None, self._operating_context_error_message()
        if self.current_window_id is None:
            return None, "Error: No window ID currently injected for operating-context matching."

        try:
            return self.dataset.get_operating_context_for_window(self.current_window_id), None
        except Exception as exc:
            return None, f"Error: {exc}"

    def _operating_context_error_message(self) -> str:
        arg_names = [variable.arg_name for variable in self._operating_context_variables()]
        if not arg_names:
            return (
                "Error: Missing required parameters. You must provide operating-context values to use this tool."
            )
        joined = ", ".join(f"'{name}'" for name in arg_names)
        return (
            "Error: Missing required parameters. You must provide "
            f"{joined} to use this tool."
        )

    def _operating_context_type_error_message(self) -> str:
        arg_names = [variable.arg_name for variable in self._operating_context_variables()]
        if not arg_names:
            return "Error: Operating-context values must be numeric."
        joined = ", ".join(f"'{name}'" for name in arg_names)
        return f"Error: {joined} must be numeric values."

    def _format_operating_context(
        self, context: dict[str, float], *, include_units: bool = True
    ) -> str:
        context_variables = self._operating_context_variables()
        if not context_variables:
            return " | ".join(f"{name}={value:.4f}" for name, value in context.items())

        formatted_parts = []
        for variable in context_variables:
            value = context[variable.arg_name]
            if include_units and variable.unit:
                formatted_parts.append(
                    f"{variable.display_name}={value:.4f} {variable.unit}"
                )
            else:
                formatted_parts.append(f"{variable.display_name}={value:.4f}")
        return " | ".join(formatted_parts)

    def _get_windows_by_operating_context(
        self, fault_type: str, context: dict[str, float], split: str
    ) -> tuple[list[torch.Tensor], list[str]]:
        if self.dataset is None:
            raise RuntimeError("No dataset currently injected.")

        spec = self._dataset_spec()
        if (
            spec is not None
            and spec.capabilities.supports_condition_matching
            and hasattr(self.dataset, "get_windows_by_operating_context")
        ):
            return self.dataset.get_windows_by_operating_context(
                fault_type=fault_type,
                context=context,
                split=split,
            )

        # Datasets without operating-context matching.
        if hasattr(self.dataset, "get_windows_by_condition"):
            return self.dataset.get_windows_by_condition(
                fault_type=fault_type,
                split=split,
                **context,
            )

        raise RuntimeError("Dataset does not support operating-condition matching.")

    def _extend_schema_with_operating_context(self, schema: dict) -> dict:
        context_variables = self._operating_context_variables()
        properties = schema["function"]["parameters"]["properties"]
        required = schema["function"]["parameters"]["required"]
        for variable in context_variables:
            properties[variable.arg_name] = {
                "type": "number",
                "description": variable.schema_description
                or f"The {variable.display_name.lower()} operating-context value for the current window.",
            }
            if variable.arg_name not in required:
                required.append(variable.arg_name)
        return schema

    def _get_context_window_for_current_sample(self) -> torch.Tensor | None:
        if self.dataset is None or self.current_window_id is None:
            return None
        get_context_window = getattr(self.dataset, "get_context_window_by_id", None)
        if get_context_window is None:
            return None
        try:
            return get_context_window(self.current_window_id)
        except Exception:
            return None

    def get_json_schema(self, name: str, description: str) -> dict:
        """
        Generates the OpenAI function calling JSON schema for this tool.
        Override this method in subclasses if the tool requires extra parameters.
        """
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "thought": {
                            "type": "string",
                            "description": f"Your explicit reasoning until now and what led you to call {name} now.",
                        }
                    },
                    "required": ["thought"],
                    "additionalProperties": False,
                },
            },
        }

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """
        The actual method exposed to the LLM.
        MUST return a string (usually JSON formatted) for the LLM to read.
        """
        raise NotImplementedError()
