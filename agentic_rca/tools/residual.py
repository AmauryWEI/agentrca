from typing import Any, Literal
import threading

import numpy as np
from pydantic import Field
import torch
from tqdm.auto import tqdm

from .base import BaseRCATool, BaseToolConfig
from ..models import Conv1DAutoencoder, LSTMAutoencoder


# Specific configs that need extra fields (inheriting the base)
class ResidualToolConfig(BaseToolConfig):
    """Configuration for residual models"""

    model: Literal["Conv1DAutoencoder", "LSTMAutoencoder"] = Field(
        default="Conv1DAutoencoder"
    )
    checkpoint: str = Field(default="", description="Path to the pretrained weights")
    safety_factor: float = Field(default=1.0, description="Safe residual multiplier")
    match_operating_conditions: bool = Field(default=False)
    num_setpoints: int = Field(
        default=2, description="Number of setpoints to ignore in output"
    )


class ResidualTool(BaseRCATool):
    _BASELINE_CACHE: dict[tuple, tuple[float, np.ndarray]] = {}
    _BASELINE_CACHE_LOCK = threading.Lock()

    def __init__(self, config: ResidualToolConfig):
        super().__init__(config)

        # 1. Auto-detect hardware acceleration
        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )

        # 2. Load the checkpoint
        checkpoint = torch.load(
            config.checkpoint, map_location=self.device, weights_only=True
        )

        # 3. Extract the architecture configuration dictionary
        model_kwargs = checkpoint.get("model_config", {})

        # Safely extract num_setpoints (prefer config, fallback to checkpoint metadata)
        self.num_setpoints = config.num_setpoints
        self.match_operating_conditions = getattr(
            config, "match_operating_conditions", True
        )

        # Remove metadata that shouldn't be passed to the model constructor
        model_kwargs.pop("num_setpoints", None)
        model_kwargs.pop("model_type", None)

        # 4. Instantiate the model dynamically by unpacking the kwargs
        if config.model == "Conv1DAutoencoder":
            self.model = Conv1DAutoencoder(**model_kwargs)
        elif config.model == "LSTMAutoencoder":
            self.model = LSTMAutoencoder(**model_kwargs)
        else:
            raise ValueError(f"Unsupported model architecture: {config.model}")

        # 5. Load states and move everything to the target device
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # 6. Store normalization tensors securely in the class
        self.means = checkpoint["means"].squeeze().to(self.device)
        self.stds = checkpoint["stds"].squeeze().to(self.device)

        # 7. Dynamic threshold storage
        self.safety_factor = config.safety_factor
        self.normal_total_mse_threshold: float
        self.normal_sensor_mse_thresholds: np.ndarray

    def _baseline_cache_key(self) -> tuple:
        dataset = self.dataset
        return (
            dataset.__class__.__name__ if dataset is not None else None,
            getattr(dataset, "data_dir", None),
            getattr(dataset, "window_size", None),
            getattr(dataset, "stride", None),
            getattr(dataset, "windows_path", None),
            getattr(dataset, "metadata_path", None),
            self.config.model,
            self.config.checkpoint,
            self.num_setpoints,
            self.safety_factor,
            tuple(signal.name for signal in self.config.signals),
        )

    def _fit(self, batch_size: int = 32) -> None:
        """Compute the baseline reconstruction errors across all normal training data using batch inference."""
        cache_key = self._baseline_cache_key()
        with self._BASELINE_CACHE_LOCK:
            cached = self._BASELINE_CACHE.get(cache_key)
            if cached is not None:
                (
                    self.normal_total_mse_threshold,
                    self.normal_sensor_mse_thresholds,
                ) = cached
                return

            normal_data, _ = self.dataset.get_windows_by_fault("Normal", split="train")
            if len(normal_data) == 0:
                raise RuntimeError("No training Normal windows in dataset.")

            all_sensor_mses = self._compute_reconstruction_errors_from_windows(
                normal_data,
                batch_size=batch_size,
                desc="Fitting residual baseline (Normal/train)",
            )

            # Set dynamic thresholds to the 99th percentile (increase for margin)
            self.normal_total_mse_threshold, self.normal_sensor_mse_thresholds = (
                self._compute_thresholds(all_sensor_mses)
            )
            self._BASELINE_CACHE[cache_key] = (
                self.normal_total_mse_threshold,
                self.normal_sensor_mse_thresholds.copy(),
            )

    def _compute_reconstruction_errors_from_windows(
        self,
        windows: list[torch.Tensor],
        batch_size: int = 32,
        desc: str | None = None,
    ) -> np.ndarray:
        total_batches = (len(windows) + batch_size - 1) // batch_size
        indices = [sensor.value for sensor in self.config.signals]

        sensor_mses_list = []
        with torch.no_grad():
            for start in tqdm(
                range(0, len(windows), batch_size),
                total=total_batches,
                desc=desc or "Fitting residual baseline",
                unit="batch",
                leave=True,
            ):
                # 1. Stack into a batch and move to device
                # Shape: (Batch, Time, Total_Features)
                batch_windows = torch.stack(windows[start : start + batch_size]).to(
                    self.device
                )

                # 2. Extract relevant sensors and normalize
                raw_x = batch_windows[:, :, indices]
                x_norm = (raw_x - self.means) / (self.stds + 1e-7)

                # 3. Reconstruct the entire batch
                reconstructed = self.model(x_norm)

                # 4. Slice off the setpoints (we only care about process variable errors)
                x_norm_process = x_norm[:, :, self.num_setpoints :]
                reconstructed_process = reconstructed[:, :, self.num_setpoints :]

                # 5. Compute MSE over the Time dimension (dim=1)
                # Shape: (Batch, Process_Features)
                mse_batch = torch.mean(
                    (x_norm_process - reconstructed_process) ** 2, dim=1
                )

                # Append the GPU tensor directly to our list
                sensor_mses_list.append(mse_batch)

        # 6. Concatenate all batches on the GPU, then transfer to CPU/NumPy
        # Shape: (Total_Samples, Process_Features)
        return torch.cat(sensor_mses_list, dim=0).cpu().numpy()

    def _compute_thresholds(self, sensor_mses: np.ndarray) -> tuple[float, np.ndarray]:
        # Compute the total window MSEs using a single vectorized NumPy operation
        # Shape: (Total_Samples,)
        total_mses = sensor_mses.mean(axis=1)

        total_threshold = self.safety_factor * np.percentile(
            total_mses, 99
        )
        sensor_thresholds = self.safety_factor * np.percentile(
            sensor_mses, 99, axis=0
        )
        return total_threshold, sensor_thresholds

    def execute(self, **kwargs: Any) -> str:
        """Runs the faulty window through the Autoencoder and returns the top residuals."""

        # --- Safety Checks ---
        if self.current_sample is None:
            raise RuntimeError("No sample currently injected.")
        if not self.config.signals:
            raise RuntimeError("No signals configured.")
        assert self.normal_total_mse_threshold is not None
        assert self.normal_sensor_mse_thresholds is not None

        # SLICE NAMES: The LLM should only see the names of the process variables
        raw_names = [sensor.name for sensor in self.config.signals]
        process_raw_names = raw_names[self.num_setpoints :]
        process_names = [
            self._signal_display_name(name) for name in process_raw_names
        ]

        indices = [sensor.value for sensor in self.config.signals]
        total_thresh = self.normal_total_mse_threshold
        sensor_thresholds = self.normal_sensor_mse_thresholds

        if self.match_operating_conditions:
            operating_context, error = self._resolve_operating_context(kwargs)
            if error is not None:
                return error

            normal_data, _ = self._get_windows_by_operating_context(
                fault_type="Normal",
                split="train",
                context=operating_context,
            )
            if len(normal_data) == 0:
                return (
                    f"No 'Normal' baseline data exists in the training dataset for {self._format_operating_context(operating_context)}. "
                    "The ResidualTool cannot compute meaningful local residual thresholds without a valid local baseline. "
                    "Please rely on the global-threshold residual configuration or other tools for your diagnosis."
                )

            local_sensor_mses = self._compute_reconstruction_errors_from_windows(
                normal_data,
                batch_size=32,
                desc="Fitting residual local baseline",
            )
            total_thresh, sensor_thresholds = self._compute_thresholds(
                local_sensor_mses
            )

        raw_x = self.current_sample[:, indices].to(self.device)
        x_norm = (raw_x - self.means) / (self.stds + 1e-7)
        x_norm = x_norm.unsqueeze(0).to(self.device)

        # --- Inference ---
        with torch.no_grad():
            reconstructed = self.model(x_norm)

            # SLICE OFF SETPOINTS
            x_norm_process = x_norm[:, :, self.num_setpoints :]
            reconstructed_process = reconstructed[:, :, self.num_setpoints :]

            mse_per_feature = torch.mean(
                (x_norm_process - reconstructed_process) ** 2, dim=(0, 1)
            )

        # --- Analytics ---
        total_residual = mse_per_feature.mean().item()
        total_ratio = total_residual / (total_thresh + 1e-7)

        total_tag = (
            "[SUSPICIOUS ERROR]" if total_residual > total_thresh else "[NORMAL ERROR]"
        )

        feature_errors = []
        for i in range(len(process_names)):
            if self._should_filter_signal(process_raw_names[i]):
                continue
            threshold = sensor_thresholds[i]
            mse_val = mse_per_feature[i].item()
            feature_errors.append(
                {
                    "name": process_names[i],
                    "mse": mse_val,
                    "threshold": threshold,
                    "severity_ratio": mse_val / (threshold + 1e-7),
                }
            )

        # Sort descending by severity ratio (how many times over the limit it is)
        feature_errors.sort(key=lambda x: x["severity_ratio"], reverse=True)

        # Extract top errors
        top_k = min(10, len(feature_errors))
        top_errors = feature_errors[:top_k]

        # --- Formatting for the LLM ---
        lines = [
            "### Autoencoder Reconstruction Analysis",
            f"{total_tag} Total Window Residual Error: {total_residual:.4f} (99th Percentile Threshold: {total_thresh:.4f} | Severity Ratio: {total_ratio:.2f}x)",
            f"\n{top_k} Highest Residual Errors:",
        ]

        if not top_errors:
            lines.append(
                "No unfiltered residual entries remain after applying `filter_out`."
            )
            return "\n".join(lines)

        for rank, data in enumerate(top_errors, 1):
            tag = (
                "[SUSPICIOUS ERROR]"
                if data["mse"] > data["threshold"]
                else "[NORMAL ERROR]"
            )
            lines.append(
                f"{rank}. {tag} {data['name']}: MSE = {data['mse']:.4f} (99th Percentile Threshold: {data['threshold']:.4f} | Severity Ratio: {data['severity_ratio']:.2f}x)"
            )

        return "\n".join(lines)

    def get_json_schema(self, name: str, description: str) -> dict:
        """Overrides the base schema to inject target setpoints when requested."""
        schema = super().get_json_schema(name, description)
        if not self.match_operating_conditions:
            return schema

        return self._extend_schema_with_operating_context(schema)


class ProntoResidualTool(ResidualTool):
    supported_datasets = ("PRONTO",)


class TepResidualTool(ResidualTool):
    supported_datasets = ("TEP",)
