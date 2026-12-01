import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from agentic_rca.models import Conv1DAutoencoder, LSTMAutoencoder
from agentic_rca.data import (
    PreprocessedTEPDataset,
    ProntoDataset,
    ProntoVariables,
    TEPVariables,
)
from agentic_rca.utils import set_all_seeds

PACKAGE_BASE = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = os.path.join(PACKAGE_BASE, "checkpoints")


def _iter_fault_batches(
    dataset,
    fault: str,
    split: str,
    col_indices: list[int],
    batch_size: int,
    num_workers: int,
):
    if hasattr(dataset, "windows_path") and hasattr(dataset, "metadata_path"):
        fault_dataset = PreprocessedTEPDataset(
            windows_path=dataset.windows_path,
            metadata_path=dataset.metadata_path,
            split=split,
            labels=[fault],
        )
        if len(fault_dataset) == 0:
            return
        loader = DataLoader(
            fault_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        for batch in loader:
            yield batch["window"][:, :, col_indices]
        return

    windows, _ = dataset.get_windows_by_fault(fault, split)
    if not windows:
        return
    tensors = torch.stack([win[:, col_indices] for win in windows])
    for start in range(0, len(tensors), batch_size):
        yield tensors[start : start + batch_size]


def _num_fault_batches(
    dataset,
    fault: str,
    split: str,
    batch_size: int,
) -> int:
    if hasattr(dataset, "windows_path") and hasattr(dataset, "metadata_path"):
        fault_dataset = PreprocessedTEPDataset(
            windows_path=dataset.windows_path,
            metadata_path=dataset.metadata_path,
            split=split,
            labels=[fault],
        )
        return (len(fault_dataset) + batch_size - 1) // batch_size

    windows, _ = dataset.get_windows_by_fault(fault, split)
    return (len(windows) + batch_size - 1) // batch_size


def train_normal_autoencoder(
    windows_train: list[torch.Tensor],
    windows_val: list[torch.Tensor],
    target_variables: list,
    model_type: str = "cnn",
    cnn_hidden_dims: list[int] | None = None,
    cnn_bottleneck_dim: int = 8,
    num_setpoints: int = 2,
    epochs: int = 10,
    batch_size: int = 32,
    num_workers: int = 0,
    lr: float = 1e-3,
    quiet: bool = False,
):
    """
    Trains the specified Autoencoder (CNN or LSTM).
    It takes all target_variables as input, but only calculates loss
    on the process variables (ignoring the first `num_setpoints`).
    """
    # 1. Setup device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if not quiet:
        print(f"Training on device: {device}")

    # 2. Extract columns and stack tensors
    col_indices = [var.value for var in target_variables]
    train_tensors = torch.stack([win[:, col_indices] for win in windows_train])
    val_tensors = torch.stack([win[:, col_indices] for win in windows_val])

    # 3. Standardize the data (FIT ONLY ON TRAIN SET!)
    sensor_means = train_tensors.mean(dim=(0, 1), keepdim=True)
    sensor_stds = train_tensors.std(dim=(0, 1), keepdim=True)
    sensor_stds[sensor_stds == 0] = 1e-5  # Prevent division by zero

    train_tensors_scaled = (train_tensors - sensor_means) / sensor_stds
    val_tensors_scaled = (val_tensors - sensor_means) / sensor_stds

    # 4. Create DataLoaders
    train_dataset = TensorDataset(train_tensors_scaled, train_tensors_scaled)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_dataset = TensorDataset(val_tensors_scaled, val_tensors_scaled)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    # 5. Initialize Model, Loss, and Optimizer based on CLI argument
    if model_type.lower() == "lstm":
        model = LSTMAutoencoder(
            num_features=len(target_variables), hidden_dim=16, num_layers=1
        ).to(device)
    else:
        cnn_hidden_dims = cnn_hidden_dims or [32, 64]
        model = Conv1DAutoencoder(
            num_features=len(target_variables),
            hidden_dims=cnn_hidden_dims,
            bottleneck_dim=cnn_bottleneck_dim,
        ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if not quiet:
        print(model)

    # Tracking lists for the plot
    history_train_loss = []
    history_val_loss = []

    # 6. Training Loop with one batch progress bar per epoch
    avg_val_loss = 0.0
    for epoch in range(1, epochs + 1):

        # --- TRAIN PHASE ---
        model.train()
        epoch_train_loss = 0.0

        with tqdm(
            total=len(train_loader),
            desc=f"Epoch {epoch}/{epochs}",
            unit="batch",
            ncols=150,
            disable=quiet,
        ) as pbar:
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                optimizer.zero_grad()
                reconstructed = model(batch_x)

                # Slice off the setpoints before calculating loss
                reconstructed_process = reconstructed[:, :, num_setpoints:]
                target_process = batch_y[:, :, num_setpoints:]

                loss = criterion(reconstructed_process, target_process)
                loss.backward()
                optimizer.step()

                epoch_train_loss += loss.item() * batch_x.size(0)

                pbar.set_postfix(
                    {
                        "Train Loss": f"{loss.item():.4f}",
                        "Prev Val Loss": f"{avg_val_loss:.4f}",
                    }
                )
                pbar.update(1)

        avg_train_loss = epoch_train_loss / len(train_dataset)
        history_train_loss.append(avg_train_loss)

        # --- VALIDATION PHASE ---
        model.eval()
        epoch_val_loss = 0.0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                reconstructed = model(batch_x)

                # Slice off the setpoints for the validation loss too
                reconstructed_process = reconstructed[:, :, num_setpoints:]
                target_process = batch_y[:, :, num_setpoints:]

                loss = criterion(reconstructed_process, target_process)
                epoch_val_loss += loss.item() * batch_x.size(0)

        avg_val_loss = epoch_val_loss / len(val_dataset)
        history_val_loss.append(avg_val_loss)

        if not quiet:
            print(
                f"Epoch {epoch}/{epochs} complete - "
                f"train_loss={avg_train_loss:.4f} val_loss={avg_val_loss:.4f}"
            )

    if not quiet:
        print("\nTraining complete!")

        # 7. Plot the Learning Curves
        plt.figure(figsize=(10, 5))
        plt.plot(
            range(1, epochs + 1),
            history_train_loss,
            label="Training Loss",
            marker="o",
            linewidth=2,
        )
        plt.plot(
            range(1, epochs + 1),
            history_val_loss,
            label="Validation Loss",
            marker="s",
            linewidth=2,
            linestyle="--",
        )
        plt.title(
            f"{model_type.upper()} Autoencoder Learning Curves",
            fontsize=14,
            fontweight="bold",
        )
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Mean Squared Error (MSE)", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.legend(fontsize=12)
        plt.tight_layout()
        plt.show()

    return model, sensor_means, sensor_stds


def evaluate_and_plot_residuals(
    dataset,
    target_variables: list,
    model: torch.nn.Module,
    sensor_means: torch.Tensor,
    sensor_stds: torch.Tensor,
    num_setpoints: int = 2,
    fault_types: list[str] | None = None,
    batch_size: int = 64,
    num_workers: int = 0,
    quiet: bool = False,
):
    """
    Computes residuals and plots a clean overall histogram and a root-cause heatmap.
    Also calculates and prints empirical thresholds for overall and per-sensor Normal operating conditions.
    """
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    model.eval()

    sensor_means = sensor_means.to(device)
    sensor_stds = sensor_stds.to(device)

    col_indices = [var.value for var in target_variables]

    if fault_types is None:
        fault_types = ["Normal", *dataset.get_faults_labels()]

    # Extract only the process variables for labeling the heatmap
    process_sensor_names = [var.name for var in target_variables[num_setpoints:]]

    # Storage for our plots and stats
    total_residuals_list = []
    mean_sensor_residuals = []
    normal_mse_matrix = None
    detected_fault_types = []

    with torch.no_grad():
        iterator = (
            fault_types
            if quiet
            else tqdm(fault_types, desc="Evaluating Fault Types", unit="fault", ncols=120)
        )
        for fault in iterator:
            fault_sensor_mses: list[np.ndarray] = []
            fault_batch_iterator = _iter_fault_batches(
                dataset=dataset,
                fault=fault,
                split="validation",
                col_indices=col_indices,
                batch_size=batch_size,
                num_workers=num_workers,
            )

            if quiet:
                fault_batch_progress = fault_batch_iterator
            else:
                fault_batch_progress = tqdm(
                    fault_batch_iterator,
                    total=_num_fault_batches(
                        dataset=dataset,
                        fault=fault,
                        split="validation",
                        batch_size=batch_size,
                    ),
                    desc=f"  {fault}",
                    unit="batch",
                    ncols=120,
                    leave=False,
                )

            for tensors in fault_batch_progress:
                tensors_scaled = (tensors.to(device) - sensor_means) / sensor_stds
                reconstructed = model(tensors_scaled)

                # Slice to process variables only
                reconstructed_process = reconstructed[:, :, num_setpoints:]
                target_process = tensors_scaled[:, :, num_setpoints:]

                mse_per_sensor = (
                    torch.mean((reconstructed_process - target_process) ** 2, dim=1)
                    .cpu()
                    .numpy()
                )
                fault_sensor_mses.append(mse_per_sensor)

            if not fault_sensor_mses:
                continue

            detected_fault_types.append(fault)
            fault_mse_matrix = np.vstack(fault_sensor_mses)

            if fault == "Normal":
                normal_mse_matrix = fault_mse_matrix

            total_mse_per_window = fault_mse_matrix.mean(axis=1)
            for val in total_mse_per_window:
                total_residuals_list.append({"Fault": fault, "Total MSE": val})

            mean_sensor_residuals.append(fault_mse_matrix.mean(axis=0))

    df_totals = pd.DataFrame(total_residuals_list)
    df_heatmap = pd.DataFrame(
        mean_sensor_residuals, index=detected_fault_types, columns=process_sensor_names
    )
    row_max = df_heatmap.max(axis=1).replace(0, 1.0)
    df_heatmap_display = df_heatmap.div(row_max, axis=0)

    if not quiet and not df_totals.empty:
        # --- 1. PRINT TOTAL NORMAL THRESHOLDS ---
        normal_mses = df_totals[df_totals["Fault"] == "Normal"]["Total MSE"]
        if not normal_mses.empty:
            print("\n" + "=" * 75)
            print("🟢 AUTOENCODER NORMAL THRESHOLDS (TOTAL WINDOW MSE)")
            print("=" * 75)
            print(f"Count of Normal Windows: {len(normal_mses)}")
            print(f"Mean Normal MSE:   {normal_mses.mean():.4f}")
            print(f"Max Normal MSE:    {normal_mses.max():.4f}")
            print("-" * 75)
            print(f"95.0th Percentile: {normal_mses.quantile(0.95):.4f}  (Standard)")
            print(
                f"99.0th Percentile: {normal_mses.quantile(0.99):.4f}  (Strict - Recommended for Prompt)"
            )

        # --- 2. PRINT PER-SENSOR NORMAL THRESHOLDS ---
        if normal_mse_matrix is not None:
            print("\n" + "=" * 75)
            print("🟢 PER-SENSOR NORMAL RESIDUAL THRESHOLDS")
            print("=" * 75)
            print(
                f"{'Sensor Name':<35} | {'Mean':<8} | {'Std Dev':<8} | {'99th Perc.':<8}"
            )
            print("-" * 75)

            for i, sensor in enumerate(process_sensor_names):
                s_mean = normal_mse_matrix[:, i].mean()
                s_std = normal_mse_matrix[:, i].std()
                s_99 = np.percentile(normal_mse_matrix[:, i], 99)
                print(f"{sensor:<35} | {s_mean:<8.4f} | {s_std:<8.4f} | {s_99:<8.4f}")
            print("=" * 75 + "\n")

        # --- PLOTTING ---
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)

        sns.histplot(
            data=df_totals,
            x="Total MSE",
            hue="Fault",
            element="step",
            fill=True,
            alpha=0.3,
            bins=75,
            log_scale=True,
            ax=axes[0],
        )
        axes[0].set_title(
            f"[{model.__class__.__name__}] System-Wide Anomaly Score",
            fontsize=14,
            fontweight="bold",
        )
        axes[0].set_xlabel("Total Mean Squared Error (Log Scale)", fontsize=12)
        axes[0].set_ylabel("Count of Windows", fontsize=12)

        sns.heatmap(
            df_heatmap_display,
            annot=False,
            cmap="Reds",
            linewidths=0.5,
            vmin=0.0,
            vmax=1.0,
            cbar_kws={"label": "Relative sensor residual within each fault"},
            ax=axes[1],
        )
        axes[1].set_title(
            "Root Cause Signature (Row-Normalized Average MSE per Sensor)",
            fontsize=14,
            fontweight="bold",
        )
        axes[1].set_xlabel("Sensors", fontsize=12)
        axes[1].set_ylabel("Fault Type", fontsize=12)
        axes[1].tick_params(axis="x", rotation=45)

        plt.show()

    return df_totals, df_heatmap


def _dataset_defaults(dataset_name: str) -> tuple[int, int]:
    if dataset_name == "TEP":
        return 20, 20
    return 60, 60


def _cnn_architecture_for_dataset(dataset_name: str) -> tuple[list[int], int]:
    if dataset_name == "TEP":
        return [32, 64, 128], 32
    return [32, 64], 8


def _build_training_dataset(dataset_name: str, window_size: int, stride: int):
    if dataset_name == "TEP":
        return PreprocessedTEPDataset(window_size=window_size, stride=stride)
    if dataset_name == "PRONTO":
        return ProntoDataset(window_size=window_size, stride=stride)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def _target_variables_for_dataset(dataset_name: str) -> tuple[list, int]:
    if dataset_name == "TEP":
        return list(TEPVariables), 0

    return (
        [
            ProntoVariables.InputAirFlow,
            ProntoVariables.InputWaterFlow,
            ProntoVariables.InputAirDeliveryPressure,
            ProntoVariables.MixingZonePressure,
            ProntoVariables.RiserTopPressure,
            ProntoVariables.TopSeparatorPressure,
            ProntoVariables.ThreePhaseSeparatorPressure,
            ProntoVariables.TopSeparatorGasOutletFlow,
            ProntoVariables.TopSeparatorLiquidOutletFlow,
            ProntoVariables.ThreePhaseSeparatorAirValve,
            ProntoVariables.ThreePhaseSeparatorWaterLevel,
        ],
        2,
    )


def _normal_train_validation_windows(dataset) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    if hasattr(dataset, "get_balanced_normal_train_windows"):
        windows_train, _ = dataset.get_balanced_normal_train_windows()
    else:
        windows_train, _ = dataset.get_windows_by_fault("Normal", "train")

    windows_val, _ = dataset.get_windows_by_fault("Normal", "validation")
    return windows_train, windows_val


def _checkpoint_name(dataset_name: str, model_type: str) -> str:
    prefix = "LSTMAutoencoder" if model_type.lower() == "lstm" else "Conv1DAutoencoder"
    return f"{prefix}_{dataset_name}.pth"


def main(
    seed: int,
    model_type: str,
    dataset_name: str = "PRONTO",
    window_size: int | None = None,
    window_stride: int | None = None,
    preprocessed_dir: str | None = None,
    num_workers: int = 0,
    save_model: bool = True,
    quiet: bool = False,
) -> int:
    set_all_seeds(seed)

    if save_model:
        os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    default_window_size, default_window_stride = _dataset_defaults(dataset_name)
    window_size = window_size or default_window_size
    window_stride = window_stride or default_window_stride

    if not quiet:
        print(
            f"Loading {dataset_name} Dataset (window_size={window_size}, stride={window_stride})..."
        )
    if dataset_name == "TEP" and preprocessed_dir is not None:
        dataset = PreprocessedTEPDataset(
            window_size=window_size,
            stride=window_stride,
            root_dir=preprocessed_dir,
        )
    else:
        dataset = _build_training_dataset(
            dataset_name=dataset_name,
            window_size=window_size,
            stride=window_stride,
        )

    target_variables, num_setpoints = _target_variables_for_dataset(dataset_name)
    cnn_hidden_dims, cnn_bottleneck_dim = _cnn_architecture_for_dataset(dataset_name)
    windows_train, windows_val = _normal_train_validation_windows(dataset)

    trained_model, means, stds = train_normal_autoencoder(
        windows_train=windows_train,
        windows_val=windows_val,
        target_variables=target_variables,
        model_type=model_type,
        cnn_hidden_dims=cnn_hidden_dims,
        cnn_bottleneck_dim=cnn_bottleneck_dim,
        num_setpoints=num_setpoints,
        epochs=1600 if dataset_name == "PRONTO" and model_type == "cnn" else 50,
        batch_size=64,
        num_workers=num_workers,
        lr=1e-3,
        quiet=quiet,
    )

    if not quiet:
        print("\nEvaluating Autoencoder on all Fault Types...")

    evaluate_and_plot_residuals(
        dataset=dataset,
        target_variables=target_variables,
        model=trained_model,
        sensor_means=means,
        sensor_stds=stds,
        num_setpoints=num_setpoints,
        batch_size=256,
        num_workers=num_workers,
        quiet=quiet,
    )

    if save_model:
        # Save the architecture-specific parameters with the weights
        if model_type.lower() == "lstm":
            checkpoint_name = _checkpoint_name(dataset_name, model_type)
            model_config = {
                "model_type": "lstm",
                "num_features": trained_model.num_features,
                "hidden_dim": trained_model.hidden_dim,
                "num_layers": trained_model.num_layers,
                "num_setpoints": num_setpoints,
            }
        else:
            checkpoint_name = _checkpoint_name(dataset_name, model_type)
            model_config = {
                "model_type": "cnn",
                "num_features": trained_model.num_features,
                "hidden_dims": trained_model.hidden_dims,
                "bottleneck_dim": trained_model.bottleneck_dim,
                "num_setpoints": num_setpoints,
            }

        checkpoint_path = os.path.join(CHECKPOINTS_DIR, checkpoint_name)
        torch.save(
            {
                "model_state_dict": trained_model.state_dict(),
                "means": means,
                "stds": stds,
                "model_config": model_config,
            },
            checkpoint_path,
        )
        if not quiet:
            print(f"Model successfully saved to {checkpoint_path}")

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train an AutoEncoder for the ResidualTool"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["PRONTO", "TEP"],
        default="PRONTO",
        help="Dataset to train on.",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["cnn", "lstm"],
        default="cnn",
        help="Model architecture",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=None,
        help="Optional window size override. Defaults depend on the dataset.",
    )
    parser.add_argument(
        "--window-stride",
        type=int,
        default=None,
        help="Optional window stride override. Defaults depend on the dataset.",
    )
    parser.add_argument(
        "--preprocessed-dir",
        type=str,
        default=None,
        help="Optional root directory for preprocessed TEP artifacts.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes to use.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", action="store_true", default=False)
    parser.add_argument("--quiet", action="store_true", default=False)
    args = parser.parse_args()

    ret = main(
        seed=args.seed,
        model_type=args.model,
        dataset_name=args.dataset,
        window_size=args.window_size,
        window_stride=args.window_stride,
        preprocessed_dir=args.preprocessed_dir,
        num_workers=args.num_workers,
        save_model=args.save,
        quiet=args.quiet,
    )
    exit(ret)
