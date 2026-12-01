"""Preprocessed TEP dataset backed by HDF5 windows and parquet metadata."""

import os
from pathlib import Path

import h5py
import pandas as pd
import torch

from .tep import TEP_SPEC
from .tep_sampling import (
    fault_rows_from_metadata,
    sample_run_balanced_metadata_subset,
    sampled_fault_rows_from_metadata,
)


PACKAGE_BASE = Path(__file__).resolve().parent.parent
DEFAULT_PREPROCESSED_BASE_DIR = os.path.join(
    PACKAGE_BASE, "..", "data", "TEP", "preprocessed"
)


def tep_preprocessed_dir(
    window_size: int,
    stride: int,
    base_dir: str = DEFAULT_PREPROCESSED_BASE_DIR,
) -> str:
    return os.path.join(base_dir, f"w{window_size}_s{stride}")


def tep_preprocessed_paths(
    window_size: int,
    stride: int,
    root_dir: str | None = None,
) -> tuple[str, str]:
    dataset_dir = root_dir or tep_preprocessed_dir(window_size, stride)
    return (
        os.path.join(dataset_dir, "windows.h5"),
        os.path.join(dataset_dir, "metadata.parquet"),
    )


def normalize_tep_group_labels(metadata: pd.DataFrame) -> pd.DataFrame:
    normalized = metadata.copy()
    if "label" in normalized.columns:
        normalized["label"] = normalized["label"].astype("string")
        normalized["group_label"] = (
            normalized["label"].map(TEP_SPEC.map_fault_label).astype("string")
        )
    elif "group_label" in normalized.columns:
        normalized["group_label"] = normalized["group_label"].astype("string")
    return normalized


class PreprocessedTEPDataset(torch.utils.data.Dataset):
    """Pre-windowed TEP dataset with direct numeric access and rich metadata."""

    def __init__(
        self,
        window_size: int = 20,
        stride: int = 20,
        root_dir: str | None = None,
        windows_path: str | None = None,
        metadata_path: str | None = None,
        split: str = "all",
        labels: list[str] | None = None,
        group_labels: list[str] | None = None,
        return_grouped_label_as_label: bool = False,
        validation_windows_per_label: int = 0,
        validation_sampling_seed: int = 0,
        validation_sampling_strategy: str = "run_balanced",
    ):
        resolved_windows_path, resolved_metadata_path = tep_preprocessed_paths(
            window_size=window_size,
            stride=stride,
            root_dir=root_dir,
        )
        self.windows_path = windows_path or resolved_windows_path
        self.metadata_path = metadata_path or resolved_metadata_path
        self.return_grouped_label_as_label = return_grouped_label_as_label
        self.validation_windows_per_label = int(validation_windows_per_label)
        self.validation_sampling_seed = int(validation_sampling_seed)
        self.validation_sampling_strategy = str(validation_sampling_strategy)

        if not os.path.isfile(self.windows_path):
            raise RuntimeError(
                f"Preprocessed windows file does not exist: {self.windows_path}"
            )
        if not os.path.isfile(self.metadata_path):
            raise RuntimeError(
                f"Preprocessed metadata file does not exist: {self.metadata_path}"
            )

        self.metadata = normalize_tep_group_labels(pd.read_parquet(self.metadata_path))
        self.metadata = self._filter_metadata(
            metadata=self.metadata,
            split=split,
            labels=labels,
            group_labels=group_labels,
        ).reset_index(drop=True)
        self._h5_file: h5py.File | None = None

    @staticmethod
    def _normalize_split(split: str) -> str:
        return "test" if split == "validation" else split

    def _filter_metadata(
        self,
        metadata: pd.DataFrame,
        split: str,
        labels: list[str] | None,
        group_labels: list[str] | None,
    ) -> pd.DataFrame:
        normalized_split = self._normalize_split(split)
        filtered = metadata
        if normalized_split != "all":
            filtered = filtered[filtered["split"] == normalized_split]
        if labels:
            label_set = {label.lower() for label in labels}
            filtered = filtered[
                filtered["label"].str.lower().isin(label_set)
            ]
        if group_labels:
            group_label_set = {label.lower() for label in group_labels}
            filtered = filtered[
                filtered["group_label"].str.lower().isin(group_label_set)
            ]
        return filtered

    def _require_h5(self) -> h5py.File:
        if self._h5_file is None:
            self._h5_file = h5py.File(self.windows_path, "r")
        return self._h5_file

    def close(self) -> None:
        if self._h5_file is not None:
            self._h5_file.close()
            self._h5_file = None

    def __del__(self):
        self.close()

    def __len__(self) -> int:
        return len(self.metadata)

    def _label_from_row(self, row: pd.Series) -> str:
        if self.return_grouped_label_as_label:
            return str(row["group_label"])
        return str(row["label"])

    def _window_tensor(self, dataset_name: str, array_index: int) -> torch.Tensor:
        h5_file = self._require_h5()
        return torch.tensor(h5_file[dataset_name][array_index], dtype=torch.float32)

    def __getitem__(self, idx: int) -> dict[str, object]:
        row = self.metadata.iloc[idx]
        array_index = int(row["index"])
        return {
            "window": self._window_tensor("windows", array_index),
            "context_window": self._window_tensor("context_windows", array_index),
            "label": self._label_from_row(row),
            "group_label": str(row["group_label"]),
            "window_id": str(row["window_id"]),
            "fault_number": int(row["fault_number"]),
            "simulation_run": int(row["simulation_run"]),
            "start_index": int(row["start_index"]),
            "context_start_index": int(row["context_start_index"]),
            "context_window_id": str(row["context_window_id"]),
            "split": str(row["split"]),
        }

    def get_faults_labels(self) -> list[str]:
        labels = sorted(
            {
                str(label)
                for label in self.metadata["label"].unique().tolist()
                if str(label).lower() != "normal"
            }
        )
        return labels

    def sample_validation_metadata(
        self,
        *,
        label_column: str = "label",
        class_order: list[str] | None = None,
        max_windows_per_label: int | None = None,
        seed: int | None = None,
        strategy: str | None = None,
    ) -> pd.DataFrame:
        raw_label_column = "label" if label_column == "group_label" else label_column
        return sample_run_balanced_metadata_subset(
            self.metadata,
            label_column=label_column,
            raw_label_column=raw_label_column,
            class_order=class_order,
            max_windows_per_label=(
                self.validation_windows_per_label
                if max_windows_per_label is None
                else int(max_windows_per_label)
            ),
            seed=self.validation_sampling_seed if seed is None else int(seed),
            strategy=self.validation_sampling_strategy if strategy is None else str(strategy),
        )

    def get_windows_by_fault(
        self, fault_type: str, split: str = "all"
    ) -> tuple[list[torch.Tensor], list[str]]:
        rows, _label_column, _raw_label_column = fault_rows_from_metadata(
            self.metadata,
            fault_type=fault_type,
            split=split,
        )
        windows: list[torch.Tensor] = []
        window_ids: list[str] = []
        for _, row in rows.iterrows():
            windows.append(self._window_tensor("windows", int(row["index"])))
            window_ids.append(str(row["window_id"]))
        return windows, window_ids

    def get_sampled_windows_by_fault(
        self,
        fault_type: str,
        split: str,
        max_windows: int | None = None,
        seed: int | None = None,
        strategy: str | None = None,
    ) -> tuple[list[torch.Tensor], list[str]]:
        sampled_rows = sampled_fault_rows_from_metadata(
            self.metadata,
            fault_type=fault_type,
            split=split,
            default_max_windows=self.validation_windows_per_label,
            default_seed=self.validation_sampling_seed,
            default_strategy=self.validation_sampling_strategy,
            max_windows=max_windows,
            seed=seed,
            strategy=strategy,
        )
        windows: list[torch.Tensor] = []
        window_ids: list[str] = []
        for _, row in sampled_rows.iterrows():
            windows.append(self._window_tensor("windows", int(row["index"])))
            window_ids.append(str(row["window_id"]))
        return windows, window_ids

    def get_window_by_id(self, window_id: str) -> tuple[torch.Tensor, str]:
        rows = self.metadata[self.metadata["window_id"] == window_id]
        if rows.empty:
            raise ValueError(f"Window ID '{window_id}' not found.")
        row = rows.iloc[0]
        return (
            self._window_tensor("windows", int(row["index"])),
            self._label_from_row(row),
        )

    def get_context_window_by_id(self, window_id: str) -> torch.Tensor:
        rows = self.metadata[self.metadata["window_id"] == window_id]
        if rows.empty:
            raise ValueError(f"Window ID '{window_id}' not found.")
        row = rows.iloc[0]
        return self._window_tensor("context_windows", int(row["index"]))
