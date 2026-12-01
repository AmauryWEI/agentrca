from enum import IntEnum
import threading
from typing import Any
import warnings

import matplotlib.pyplot as plt
import numpy as np
from pydantic import Field
import seaborn as sns


from .base import BaseRCATool, BaseToolConfig


def compute_windowed_correlation_stats(
    windows: list[np.ndarray], variables: list[IntEnum]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the average and standard deviation of correlation matrices
    for specific variables across all windows of a given fault type.

    Args:
        windows: List of windows to process
        variables: List of variables to include.

    Returns:
        mean_corr_array: NumPy array of shape (len(variables), len(variables))
        std_corr_array: NumPy array of shape (len(variables), len(variables))
    """
    # Extract the integer column indices from the Enum list
    col_indices = [var.value for var in variables]

    corr_matrices = []

    # 2. Iterate through each PyTorch tensor window
    for window in windows:
        window_data = window[:, col_indices]

        # Calculate Pearson correlation matrix natively in NumPy
        # rowvar=False tells NumPy that columns are variables and rows are observations
        corr = np.corrcoef(window_data, rowvar=False)

        # If all sensors flatlined, the entire matrix becomes NaN. Skip it.
        if not np.isnan(corr).all():
            # Force the diagonal to 1.0 (self-correlation)
            np.fill_diagonal(corr, 1.0)
            corr_matrices.append(corr)

    if not corr_matrices:
        raise ValueError("All windows resulted in NaN correlations.")

    # 3. Stack all matrices into a 3D numpy array:
    # Shape: (num_windows, len(variables), len(variables))
    stacked_matrices = np.array(corr_matrices)

    # 4. Compute Mean and Standard Deviation across the windows (axis=0)
    # np.nanmean ignores specific NaNs if a single sensor flatlined in one window
    mean_corr_array = np.nanmean(stacked_matrices, axis=0)
    std_corr_array = np.nanstd(stacked_matrices, axis=0)

    return mean_corr_array, std_corr_array


def plot_correlation_stats(
    mean_matrix: np.ndarray,
    std_matrix: np.ndarray,
    variables: list[IntEnum],
    title_prefix: str,
    delta_mode: bool = False,
) -> plt.Figure:
    """
    Plots the Mean and Standard Deviation correlation matrices side-by-side from NumPy arrays.

    Args:
        mean_matrix: 2D NumPy array of mean correlations.
        std_matrix: 2D NumPy array of standard deviations.
        variables: List of variables used to generate the matrices.
        title_prefix: String prefix for the plot titles.
        delta_mode: Updates legends and plot title if matrices are relativedifferences
    """
    # Extract the string names from the Enum for our axis labels
    labels = [var.name for var in variables]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    # Common heatmap arguments
    heatmap_args = {
        "annot": True,
        "fmt": ".2f",
        "cbar": True,
        "square": True,
        "xticklabels": labels,
        "yticklabels": labels,
    }

    # Plot 1: Mean Correlation
    sns.heatmap(
        mean_matrix, ax=axes[0], cmap="coolwarm", vmin=-1, vmax=1, **heatmap_args
    )
    axes[0].set_title(
        f"{title_prefix} - Average{' Δ' if delta_mode else ' '}Correlation",
        fontsize=14,
        fontweight="bold",
    )
    axes[0].tick_params(axis="x", rotation=45)

    # Plot 2: Standard Deviation of Correlation
    sns.heatmap(
        std_matrix,
        ax=axes[1],
        cmap="Reds",
        vmin=0,
        vmax=1,
        **heatmap_args,
    )
    axes[1].set_title(
        f"{title_prefix} - Std of{' Δ' if delta_mode else ' '}Correlation",
        fontsize=14,
        fontweight="bold",
    )
    axes[1].tick_params(axis="x", rotation=45)

    return fig


# Specific configs that need extra fields (inheriting the base)
class CorrelationToolConfig(BaseToolConfig):
    """Configuration for correlation tool"""

    safety_factor: float = Field(default=1.0, description="Safe residual multiplier")
    match_operating_conditions: bool = Field(default=True)


class CorrelationTool(BaseRCATool):
    # Global (non-context-matched) baselines are identical for every window, so share them
    # across agents and threads instead of recomputing them on every call.
    _BASELINE_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    _BASELINE_CACHE_LOCK = threading.Lock()

    def __init__(self, config: CorrelationToolConfig):
        super().__init__(config)
        self.safety_factor = config.safety_factor
        self.match_operating_conditions = getattr(
            config, "match_operating_conditions", True
        )
        self.baseline_split = "all"

    def _fit(self) -> None:
        """Baselines are dynamically computed in execute() based on operating conditions."""
        pass

    @staticmethod
    def _compute_baseline(
        normal_data: list, indices: list[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        window_corrs = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            for window in normal_data:
                data_slice = window[:, indices].cpu().numpy().T
                corr = np.corrcoef(data_slice)
                corr = np.nan_to_num(corr, nan=0.0)
                window_corrs.append(corr)

        window_corrs = np.array(window_corrs)
        normal_corr_matrix = np.mean(window_corrs, axis=0)

        abs_shifts = np.abs(window_corrs - normal_corr_matrix)
        normal_shift_thresholds = np.percentile(abs_shifts, 99, axis=0)
        # Safety: Apply a minimum threshold (e.g., 0.20) so micro-drifts aren't flagged
        normal_shift_thresholds = np.clip(
            normal_shift_thresholds, a_min=0.20, a_max=None
        )
        return normal_corr_matrix, normal_shift_thresholds

    def _global_baseline(
        self, indices: list[int]
    ) -> tuple[np.ndarray, np.ndarray] | None:
        dataset = self.dataset
        # Datasets without a data_dir (e.g. PRONTO) are only shared with themselves.
        data_dir = getattr(dataset, "data_dir", None)
        cache_key = (
            dataset.__class__.__name__,
            data_dir if data_dir is not None else id(dataset),
            getattr(dataset, "window_size", None),
            getattr(dataset, "stride", None),
            self.baseline_split,
            tuple(indices),
        )
        with self._BASELINE_CACHE_LOCK:
            cached = self._BASELINE_CACHE.get(cache_key)
            if cached is not None:
                return cached

            normal_data, _ = dataset.get_windows_by_fault("Normal", self.baseline_split)
            if len(normal_data) == 0:
                return None
            baseline = self._compute_baseline(normal_data, indices)
            self._BASELINE_CACHE[cache_key] = baseline
            return baseline

    def execute(self, **kwargs: Any) -> str:
        if self.current_sample is None:
            return "Error: No sample currently injected."
        if not self.config.signals:
            return "Error: No signals configured."

        indices = [sensor.value for sensor in self.config.signals]
        raw_names = [sensor.name for sensor in self.config.signals]
        names = [self._signal_display_name(name) for name in raw_names]

        operating_context = None
        if self.match_operating_conditions:
            operating_context, error = self._resolve_operating_context(kwargs)
            if error is not None:
                return error

            # 1. Fetch the contextual baseline from the training set
            normal_data, _ = self._get_windows_by_operating_context(
                fault_type="Normal",
                split=self.baseline_split,
                context=operating_context,
            )
            if len(normal_data) == 0:
                return (
                    f"No 'Normal' baseline data exists in the dataset for {self._format_operating_context(operating_context)}. "
                    "The CorrelationTool cannot compute meaningful correlation shifts without a valid local baseline. "
                    "Please rely on other tools for your diagnosis."
                )
            # 2. Compute dynamic contextual baseline and thresholds
            normal_corr_matrix, normal_shift_thresholds = self._compute_baseline(
                normal_data, indices
            )
        else:
            # Ablation mode: compare against all Normal windows, regardless of
            # the current operating-condition setpoints.
            baseline = self._global_baseline(indices)
            if baseline is None:
                return "Error: No normal baseline data found in the entire dataset."
            normal_corr_matrix, normal_shift_thresholds = baseline

        # 3. Compute current window correlations
        current_data_slice = self.current_sample[:, indices].cpu().numpy().T
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            current_corr = np.corrcoef(current_data_slice)
        current_corr = np.nan_to_num(current_corr, nan=0.0)

        # 4. Collect and evaluate all shifts
        all_shifts = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if self._should_filter_signal(raw_names[i]) and self._should_filter_signal(
                    raw_names[j]
                ):
                    continue
                curr_val = current_corr[i, j]
                base_val = normal_corr_matrix[i, j]
                shift = curr_val - base_val

                threshold_limit = self.safety_factor * normal_shift_thresholds[i, j]
                severity_ratio = abs(shift) / (threshold_limit + 1e-7)

                all_shifts.append(
                    {
                        "pair": f"{names[i]} <-> {names[j]}",
                        "curr_val": curr_val,
                        "base_val": base_val,
                        "shift": shift,
                        "abs_shift": abs(shift),
                        "threshold_limit": threshold_limit,
                        "severity_ratio": severity_ratio,
                    }
                )

        # Sort by Severity Ratio (how badly it broke its specific normal threshold)
        all_shifts.sort(key=lambda x: x["severity_ratio"], reverse=True)

        # Take the top 10 largest shifts
        top_k = min(10, len(all_shifts))
        top_shifts = all_shifts[:top_k]

        lines = [
            f"### Top {top_k} Sensor Correlation Shifts",
            (
                f"Comparing current window against baseline at {self._format_operating_context(operating_context, include_units=False)}"
                if self.match_operating_conditions
                else (
                    "Comparing current window against global Normal baseline across all operating conditions"
                    if self.baseline_split == "all"
                    else f"Comparing current window against global Normal baseline from the {self.baseline_split} split across all operating conditions"
                )
            ),
            "(Sorted by severity relative to normal 99th percentile limits)\n",
        ]

        if not top_shifts:
            lines.append(
                "No unfiltered correlation pairs remain after applying `filter_out`."
            )
            return "\n".join(lines)

        for rank, data in enumerate(top_shifts, 1):
            # Purely objective, data-driven tagging based on the dynamic thresholds
            if data["severity_ratio"] > 1.0:
                if data["shift"] < 0:
                    tag = "[SEVERE DECREASE]"
                else:
                    tag = "[SEVERE INCREASE]"
            else:
                tag = "[NORMAL DRIFT]"

            lines.append(
                f"{rank}. {tag} {data['pair']}:\n"
                f"   -> Current: {data['curr_val']:+.2f} (Baseline: {data['base_val']:+.2f} | Shift: {data['shift']:+.2f})\n"
                f"   -> Severity: {data['severity_ratio']:.2f}x normal threshold limit"
            )

        return "\n".join(lines)

    def get_json_schema(self, name: str, description: str) -> dict:
        """Overrides the base schema to inject target setpoints."""
        schema = super().get_json_schema(name, description)
        if not self.match_operating_conditions:
            return schema

        return self._extend_schema_with_operating_context(schema)


class ProntoCorrelationTool(CorrelationTool):
    supported_datasets = ("PRONTO",)


class TepCorrelationTool(CorrelationTool):
    supported_datasets = ("TEP",)

    def __init__(self, config: CorrelationToolConfig):
        super().__init__(config)
        self.baseline_split = "train"
