from __future__ import annotations

from typing import Any
import threading

import numpy as np
from pydantic import Field
import torch

from .base import BaseRCATool, BaseToolConfig


class TemporalSignatureToolConfig(BaseToolConfig):
    """Configuration for the TEP temporal-signature tool."""

    name: str = Field(default="Temporal Signature Report")
    top_k: int = Field(default=8, ge=1, le=20)
    include_context_delta: bool = Field(default=True)
    all_families: bool = Field(default=False)


class TepTemporalSignatureTool(BaseRCATool):
    supported_datasets = ("TEP",)

    _PRESET_VERSION = 2
    _BASELINE_CACHE: dict[tuple, tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], dict[str, float]], int]] = {}
    _BASELINE_CACHE_LOCK = threading.Lock()

    _FAMILY_PRESETS: dict[str, dict[str, list[str]]] = {
        "normal": {
            "signals": [
                "ReactorCoolingWaterOutletTemperature",
                "ReactorCoolingWaterFlowSetpoint",
                "StripperTemperature",
                "StripperPressure",
                "CompressorWork",
            ],
            "features": ["slope", "range"],
            "lag1_signals": [
                "ReactorCoolingWaterOutletTemperature",
                "StripperTemperature",
                "StripperPressure",
            ],
        },
        "upstream_composition": {
            "signals": [
                "AFeed",
                "AFeedFlowSetpoint",
                "PurgeRate",
                "StripperPressure",
                "CompressorWork",
                "PurgeAComposition",
                "PurgeBComposition",
                "PurgeCComposition",
                "ReactorFeedBComposition",
                "ReactorFeedCComposition",
            ],
            "features": ["slope", "range"],
            "lag1_signals": [],
        },
        "feed_thermal": {
            "signals": [
                "ReactorCoolingWaterOutletTemperature",
                "StripperTemperature",
                "CompressorWork",
                "StripperSteamFlow",
                "StripperSteamValve",
                "DFeed",
                "DFeedFlowSetpoint",
                "ReactorCoolingWaterFlowSetpoint",
                "AAndCFeed",
            ],
            "features": ["slope", "range"],
            "lag1_signals": [
                "ReactorCoolingWaterOutletTemperature",
                "StripperTemperature",
                "StripperSteamFlow",
                "StripperSteamValve",
            ],
        },
        "feed_availability": {
            "signals": [
                "AAndCFeedFlowSetpoint",
                "AAndCFeed",
                "AFeed",
                "AFeedFlowSetpoint",
                "ProductSeparatorPressure",
                "ReactorPressure",
                "ProductEComposition",
            ],
            "features": ["slope", "range"],
            "lag1_signals": [
                "AAndCFeedFlowSetpoint",
                "AAndCFeed",
                "ProductSeparatorPressure",
                "ReactorPressure",
            ],
        },
        "reactor_cooling": {
            "signals": [
                "ReactorCoolingWaterFlowSetpoint",
                "ReactorTemperature",
                "ReactorCoolingWaterOutletTemperature",
                "CompressorRecycleValve",
                "RecycleFlow",
                "ReactorPressure",
                "StripperPressure",
            ],
            "features": ["slope", "range"],
            "lag1_signals": [
                "ReactorCoolingWaterFlowSetpoint",
                "ReactorTemperature",
                "ReactorCoolingWaterOutletTemperature",
                "CompressorRecycleValve",
                "RecycleFlow",
                "ReactorPressure",
                "StripperPressure",
            ],
        },
        "condenser_cooling": {
            "signals": [
                "SeparatorCoolingWaterOutletTemperature",
                "CondenserCoolingWaterFlowSetpoint",
                "ProductSeparatorTemperature",
                "StripperTemperature",
                "ReactorCoolingWaterOutletTemperature",
                "StripperPressure",
                "StripperSteamFlow",
            ],
            "features": ["slope", "range"],
            "lag1_signals": [
                "SeparatorCoolingWaterOutletTemperature",
                "CondenserCoolingWaterFlowSetpoint",
                "ProductSeparatorTemperature",
                "StripperTemperature",
                "ReactorCoolingWaterOutletTemperature",
                "StripperPressure",
                "StripperSteamFlow",
            ],
        },
        "kinetics": {
            "signals": [
                "StripperPressure",
                "ReactorPressure",
                "ReactorCoolingWaterOutletTemperature",
                "PurgeDComposition",
                "PurgeCComposition",
                "StripperTemperature",
                "StripperSteamFlow",
                "StripperSteamValve",
            ],
            "features": ["slope", "range"],
            "lag1_signals": [
                "StripperPressure",
                "ReactorPressure",
                "ReactorCoolingWaterOutletTemperature",
                "StripperTemperature",
                "StripperSteamFlow",
                "StripperSteamValve",
            ],
        },
    }

    def __init__(self, config: TemporalSignatureToolConfig):
        super().__init__(config)
        self.output_title = config.name
        self.top_k = config.top_k
        self.include_context_delta = config.include_context_delta
        self.all_families = config.all_families
        self._baseline_feature_values: dict[tuple[str, str], np.ndarray] = {}
        self._baseline_feature_stats: dict[tuple[str, str], dict[str, float]] = {}
        self._baseline_window_count = 0

    def _baseline_cache_key(self) -> tuple:
        dataset = self.dataset
        return (
            dataset.__class__.__name__ if dataset is not None else None,
            getattr(dataset, "data_dir", None),
            getattr(dataset, "window_size", None),
            getattr(dataset, "stride", None),
            getattr(dataset, "windows_path", None),
            getattr(dataset, "metadata_path", None),
            self._PRESET_VERSION,
        )

    @classmethod
    def _all_required_signals(cls) -> list[str]:
        return sorted(
            {
                signal_name
                for preset in cls._FAMILY_PRESETS.values()
                for signal_name in preset["signals"]
            }
        )

    @classmethod
    def _all_required_features(cls) -> list[str]:
        return sorted(
            {
                feature_name
                for preset in cls._FAMILY_PRESETS.values()
                for feature_name in preset["features"]
            }
            | {
                "lag1_autocorr"
                for preset in cls._FAMILY_PRESETS.values()
                if preset.get("lag1_signals")
            }
        )

    def _fit(self) -> None:
        cache_key = self._baseline_cache_key()
        with self._BASELINE_CACHE_LOCK:
            cached = self._BASELINE_CACHE.get(cache_key)
            if cached is not None:
                (
                    self._baseline_feature_values,
                    self._baseline_feature_stats,
                    self._baseline_window_count,
                ) = cached
                return

            normal_windows, _ = self.dataset.get_windows_by_fault("Normal", split="train")
            if len(normal_windows) == 0:
                raise RuntimeError("No training Normal windows in dataset.")

            baseline_values, baseline_stats = self._build_feature_baselines(normal_windows)
            self._baseline_feature_values = baseline_values
            self._baseline_feature_stats = baseline_stats
            self._baseline_window_count = len(normal_windows)
            self._BASELINE_CACHE[cache_key] = (
                baseline_values,
                baseline_stats,
                len(normal_windows),
            )

    def _build_feature_baselines(
        self, normal_windows: list[torch.Tensor]
    ) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], dict[str, float]]]:
        all_normal = torch.stack(normal_windows).cpu().numpy().astype(np.float32)
        spec = self._dataset_spec()
        if spec is None or spec.signal_enum is None:
            raise RuntimeError("TEP temporal signatures require a dataset signal enum.")

        baseline_values: dict[tuple[str, str], np.ndarray] = {}
        baseline_stats: dict[tuple[str, str], dict[str, float]] = {}

        for signal_name in self._all_required_signals():
            signal_idx = spec.signal_enum[signal_name].value
            signal_windows = all_normal[:, :, signal_idx]
            for feature_name in self._all_required_features():
                values = self._compute_feature(signal_windows, feature_name).astype(np.float32)
                q25 = float(np.percentile(values, 25))
                q75 = float(np.percentile(values, 75))
                baseline_values[(signal_name, feature_name)] = values
                baseline_stats[(signal_name, feature_name)] = {
                    "median": float(np.median(values)),
                    "iqr": float(q75 - q25),
                    "std": float(np.std(values)),
                    "p05": float(np.percentile(values, 5)),
                    "p95": float(np.percentile(values, 95)),
                }

        return baseline_values, baseline_stats

    @staticmethod
    def _compute_feature(signal_windows: np.ndarray, feature_name: str) -> np.ndarray:
        if signal_windows.ndim != 2:
            raise ValueError("Expected a 2D array of shape (num_windows, window_size).")

        if feature_name == "mean":
            return signal_windows.mean(axis=1)
        if feature_name == "last":
            return signal_windows[:, -1]
        if feature_name == "first":
            return signal_windows[:, 0]
        if feature_name == "std":
            return signal_windows.std(axis=1)
        if feature_name == "range":
            return signal_windows.max(axis=1) - signal_windows.min(axis=1)
        if feature_name == "min":
            return signal_windows.min(axis=1)
        if feature_name == "max":
            return signal_windows.max(axis=1)
        if feature_name == "median":
            return np.median(signal_windows, axis=1)
        if feature_name == "q10":
            return np.percentile(signal_windows, 10, axis=1)
        if feature_name == "q90":
            return np.percentile(signal_windows, 90, axis=1)
        if feature_name == "iqr":
            q75 = np.percentile(signal_windows, 75, axis=1)
            q25 = np.percentile(signal_windows, 25, axis=1)
            return q75 - q25
        if feature_name == "slope":
            time_idx = np.arange(signal_windows.shape[1], dtype=np.float32)
            time_centered = time_idx - time_idx.mean()
            denominator = float(np.sum(time_centered**2))
            signal_centered = signal_windows - signal_windows.mean(axis=1, keepdims=True)
            return np.sum(signal_centered * time_centered, axis=1) / max(denominator, 1e-6)
        if feature_name == "lag1_autocorr":
            left = signal_windows[:, :-1]
            right = signal_windows[:, 1:]
            left_centered = left - left.mean(axis=1, keepdims=True)
            right_centered = right - right.mean(axis=1, keepdims=True)
            numerator = np.sum(left_centered * right_centered, axis=1)
            denominator = np.sqrt(
                np.sum(left_centered**2, axis=1) * np.sum(right_centered**2, axis=1)
            )
            autocorr = np.divide(
                numerator,
                denominator,
                out=np.zeros_like(numerator, dtype=np.float32),
                where=denominator > 1e-6,
            )
            return autocorr
        if feature_name == "mean_abs_step":
            return np.abs(np.diff(signal_windows, axis=1)).mean(axis=1)
        if feature_name == "max_abs_step":
            return np.abs(np.diff(signal_windows, axis=1)).max(axis=1)

        raise ValueError(f"Unsupported temporal feature: {feature_name}")

    @staticmethod
    def _family_title(family: str) -> str:
        return family.replace("_", " ").title()

    @staticmethod
    def _feature_tag(feature_name: str, robust_z: float) -> str:
        if feature_name in {"mean", "last", "first", "median", "q10", "q90", "min", "max"}:
            return "HIGH LEVEL" if robust_z >= 0 else "LOW LEVEL"
        if feature_name in {"std", "range", "iqr"}:
            return "HIGH VARIABILITY" if robust_z >= 0 else "LOW VARIABILITY"
        if feature_name == "slope":
            return "UPWARD TREND" if robust_z >= 0 else "DOWNWARD TREND"
        if feature_name == "lag1_autocorr":
            return "HIGH AUTOCORRELATION" if robust_z >= 0 else "LOW AUTOCORRELATION"
        if feature_name in {"mean_abs_step", "max_abs_step"}:
            return "HIGH SHORT-TERM MOVEMENT" if robust_z >= 0 else "LOW SHORT-TERM MOVEMENT"
        return "ABNORMAL"

    @staticmethod
    def _safe_scale(stats: dict[str, float]) -> float:
        if abs(stats["iqr"]) > 1e-6:
            return stats["iqr"]
        if abs(stats["std"]) > 1e-6:
            return stats["std"]
        return 1.0

    def _render_family_report(
        self,
        family: str,
        spec: Any,
        current_window: np.ndarray,
        current_context: np.ndarray | None,
    ) -> str:
        preset = self._FAMILY_PRESETS[family]
        temporal_entries = []
        for signal_name in preset["signals"]:
            if self._should_filter_signal(signal_name):
                continue
            signal_idx = spec.signal_enum[signal_name].value
            current_signal = current_window[:, signal_idx][None, :]
            context_signal = (
                current_context[:, signal_idx][None, :] if current_context is not None else None
            )
            feature_names = list(preset["features"])
            if signal_name in preset.get("lag1_signals", []):
                feature_names.append("lag1_autocorr")
            for feature_name in feature_names:
                current_value = float(self._compute_feature(current_signal, feature_name)[0])
                baseline_values = self._baseline_feature_values[(signal_name, feature_name)]
                baseline_stats = self._baseline_feature_stats[(signal_name, feature_name)]
                scale = self._safe_scale(baseline_stats)
                robust_z = (current_value - baseline_stats["median"]) / scale
                percentile = 100.0 * float(np.mean(baseline_values <= current_value))
                entry = {
                    "signal_name": signal_name,
                    "feature_name": feature_name,
                    "current_value": current_value,
                    "median": baseline_stats["median"],
                    "robust_z": robust_z,
                    "percentile": percentile,
                    "tag": self._feature_tag(feature_name, robust_z),
                    "score": abs(robust_z),
                }
                if context_signal is not None:
                    context_value = float(self._compute_feature(context_signal, feature_name)[0])
                    entry["context_value"] = context_value
                    entry["context_delta"] = current_value - context_value
                temporal_entries.append(entry)

        temporal_entries.sort(key=lambda item: item["score"], reverse=True)
        top_entries = temporal_entries[: self.top_k]

        lines = [
            f"### {self.output_title}",
            f"Family focus: {self._family_title(family)}",
            f"Baseline derived globally from {self._baseline_window_count} Normal training windows.",
            "",
            "Top temporal deviations from baseline:",
        ]

        if not top_entries:
            lines.append("No unfiltered temporal entries remain after applying `filter_out`.")
            return "\n".join(lines)

        for rank, entry in enumerate(top_entries, 1):
            line = (
                f"{rank}. {entry['signal_name']} / {entry['feature_name']}: {entry['tag']} "
                f"(Current: {entry['current_value']:.3f} | Normal median: {entry['median']:.3f} | "
                f"Robust Z-Score: {entry['robust_z']:+.2f} | Percentile: {entry['percentile']:.1f})"
            )
            if "context_delta" in entry:
                line += (
                    f"\n   -> Same-run pre-fault context: {entry['context_value']:.3f} "
                    f"(Delta: {entry['context_delta']:+.3f})"
                )
            lines.append(line)

        return "\n".join(lines)

    def execute(self, **kwargs: Any) -> str:
        if self.current_sample is None:
            raise RuntimeError("Error: No sample currently injected.")

        if self.all_families:
            families = list(self._FAMILY_PRESETS)
        else:
            family = str(kwargs.get("family", "")).strip().lower()
            if family not in self._FAMILY_PRESETS:
                supported = ", ".join(sorted(self._FAMILY_PRESETS))
                return f"Error: Unsupported family '{family}'. Supported families: {supported}."
            families = [family]

        spec = self._dataset_spec()
        if spec is None or spec.signal_enum is None:
            raise RuntimeError("TEP temporal signatures require a dataset signal enum.")

        current_window = self.current_sample.cpu().numpy().astype(np.float32)
        current_context = None
        if self.include_context_delta:
            context_window = self._get_context_window_for_current_sample()
            if context_window is not None:
                current_context = context_window.cpu().numpy().astype(np.float32)

        return "\n\n".join(
            self._render_family_report(
                family,
                spec,
                current_window,
                current_context,
            )
            for family in families
        )

    def get_json_schema(self, name: str, description: str) -> dict:
        thought_description = (
            f"Your explicit reasoning until now and why you need {name} across all families."
            if self.all_families
            else f"Your explicit reasoning until now and why you need {name} for this family."
        )
        properties: dict[str, Any] = {
            "thought": {
                "type": "string",
                "description": thought_description,
            }
        }
        required = ["thought"]
        if not self.all_families:
            properties["family"] = {
                "type": "string",
                "enum": sorted(self._FAMILY_PRESETS),
                "description": "The most likely hidden TEP diagnosis family to inspect more closely.",
            }
            required.append("family")

        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }
