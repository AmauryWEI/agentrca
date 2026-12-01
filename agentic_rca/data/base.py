from abc import abstractmethod
from typing import Any, Mapping

import torch

from .specs import DatasetSpec

TEP_UNKNOWN_FAULT_LABELS = tuple(f"Fault {idx:02d}" for idx in range(16, 21))


class WindowDataset(torch.utils.data.Dataset):
    """Abstract class for a window-based fault diagnosis dataset"""

    def get_spec(self) -> DatasetSpec | None:
        """Return dataset metadata used by agents and tools."""
        return None

    def supports_fault_grouping(self) -> bool:
        spec = self.get_spec()
        return spec is not None and bool(spec.fault_groups)

    def map_fault_label(
        self, fault_label: str, enable_fault_grouping: bool = False
    ) -> str:
        spec = self.get_spec()
        if spec is None or not enable_fault_grouping:
            return fault_label
        return spec.map_fault_label(fault_label)

    def get_supported_diagnosis_labels(
        self, enable_fault_grouping: bool = False
    ) -> list[str]:
        spec = self.get_spec()
        normal_label = spec.normal_label if spec is not None else "Normal"
        if enable_fault_grouping and spec is not None and spec.fault_groups:
            return [normal_label, *spec.fault_group_names]
        return [normal_label, *sorted(self.get_faults_labels())]

    @abstractmethod
    def get_faults_labels(self) -> list[str]:
        """Return the list of all fault types in the dataset (except "Normal")"""
        raise NotImplementedError()

    @abstractmethod
    def get_windows_by_fault(self, fault_type: str, split: str) -> tuple[list[torch.Tensor], list[str]]:
        """Return all the windows and their unique IDs demonstrating a specific system fault"""
        raise NotImplementedError()

    def get_sampled_windows_by_fault(
        self,
        fault_type: str,
        split: str,
        max_windows: int | None = None,
        seed: int | None = None,
        strategy: str | None = None,
    ) -> tuple[list[torch.Tensor], list[str]]:
        """Optional deterministic sampled subset of get_windows_by_fault()."""
        return self.get_windows_by_fault(fault_type=fault_type, split=split)

    @abstractmethod
    def get_windows_by_condition(
        self, fault_type: str, split: str = "all", **kwargs
    ) -> tuple[list[torch.Tensor], list[str]]:
        raise NotImplementedError()

    def get_windows_by_operating_context(
        self, fault_type: str, context: dict[str, float], split: str = "all"
    ) -> tuple[list[torch.Tensor], list[str]]:
        """Optional generic wrapper for condition-matched window lookup."""
        raise NotImplementedError()

    def get_operating_context_for_window(self, window_id: str) -> dict[str, float]:
        """Optional helper to derive operating context from a dataset window id."""
        raise NotImplementedError()

    def get_context_window_by_id(self, window_id: str) -> torch.Tensor:
        """Optional helper returning a same-run reference window for the given id."""
        raise NotImplementedError()

    @abstractmethod
    def get_window_by_id(self, window_id: str) -> tuple[torch.Tensor, str]:
        raise NotImplementedError()


def get_configured_diagnosis_labels(
    dataset: WindowDataset,
    dataset_options: Mapping[str, Any] | None = None,
) -> list[str]:
    options = dataset_options or {}
    enable_fault_grouping = bool(options.get("enable_fault_grouping", False))
    supported = dataset.get_supported_diagnosis_labels(
        enable_fault_grouping=enable_fault_grouping
    )
    excluded = {
        label.lower()
        for label in get_configured_excluded_diagnosis_labels(dataset, options)
    }
    if not excluded:
        return supported
    return [label for label in supported if label.lower() not in excluded]


def get_diagnosis_names(dataset: WindowDataset, labels: list[str]) -> dict[str, str]:
    """Map each diagnosis label to the name the agent sees and submits.

    Datasets whose labels are opaque identifiers (TEP: "Fault 01", ...) define descriptive
    names in their spec; other labels (PRONTO faults, TEP fault groups) are their own names.
    """
    spec = dataset.get_spec() if hasattr(dataset, "get_spec") else None
    names = {label: (spec.diagnosis_name(label) if spec is not None else label) for label in labels}
    duplicates = {name for name in names.values() if list(names.values()).count(name) > 1}
    if duplicates:
        raise ValueError(f"Several diagnosis labels share the same name: {sorted(duplicates)}")
    return names


def get_configured_excluded_diagnosis_labels(
    dataset: WindowDataset,
    dataset_options: Mapping[str, Any] | None = None,
) -> list[str]:
    options = dataset_options or {}
    enable_fault_grouping = bool(options.get("enable_fault_grouping", False))
    configured_labels = _normalized_configured_excluded_labels(
        dataset,
        options.get("excluded_diagnosis_labels", []),
        enable_fault_grouping=enable_fault_grouping,
    )
    if not bool(options.get("exclude_unknown_faults", False)):
        return _dedupe_labels(configured_labels)

    unknown_labels = (
        [
            dataset.map_fault_label(label, enable_fault_grouping=True)
            for label in TEP_UNKNOWN_FAULT_LABELS
        ]
        if enable_fault_grouping
        else list(TEP_UNKNOWN_FAULT_LABELS)
    )
    return _dedupe_labels([*configured_labels, *unknown_labels])


def _dedupe_labels(labels: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for label in labels:
        lowered = label.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        deduped.append(label)
    return deduped


def _normalized_configured_excluded_labels(
    dataset: WindowDataset,
    labels: object,
    *,
    enable_fault_grouping: bool,
) -> list[str]:
    normalized: list[str] = []
    label_values = labels if isinstance(labels, (list, tuple, set)) else ()
    for label in label_values:
        cleaned = str(label).strip()
        if not cleaned:
            continue
        normalized.append(cleaned)
        if enable_fault_grouping:
            normalized.append(
                dataset.map_fault_label(cleaned, enable_fault_grouping=True)
            )
    return _dedupe_labels(normalized)
