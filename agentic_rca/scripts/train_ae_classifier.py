"""Supervised autoencoder + classifier baseline (PRONTO or TEP).

The Conv1D autoencoder of the agent's digital twin gets a classification head and is
trained on labelled windows with a joint classification + reconstruction loss. The model
is evaluated on exactly the windows the agent is evaluated on for ``--agent-config``
(see ``agentic_rca.baselines.common``); the best epoch is selected on that same set.
PRONTO uses the signals of the agent's residual (autoencoder) tool; TEP uses all 52
variables.

A checkpoint is reused only when it was trained on the same training windows, with the
same evaluation set and hyperparameters; otherwise the model is retrained.

Examples:
    uv run train-ae-classifier --dataset PRONTO --repeats 5
    uv run train-ae-classifier --dataset PRONTO --run-sensitivity
    uv run train-ae-classifier --dataset TEP --run-sensitivity
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from agentic_rca.baselines.common import (
    BASELINE_RESULTS_DIR,
    EvaluationSet,
    align_tep_eval_set_with_preprocessed,
    classification_metrics,
    config_signal_names,
    finalize_sensitivity,
    frame_signature,
    load_agent_evaluation_set,
    parse_int_list,
    pronto_training_windows,
    read_h5_windows,
    resolve_agent_config_path,
    sample_balanced_indices,
    sample_stratified_training_metadata,
    save_figure,
    signal_indices,
    tep_training_metadata,
    training_size_fields,
    upsert_results_row,
    write_run_outputs,
)
from agentic_rca.utils import set_all_seeds


METHOD = "ae_classifier"
DEFAULT_SENSITIVITY_SIZES = {
    "PRONTO": [2, 3, 4, 5, 10, 15, 20, 26, 40, 60, 80, 100, 0],  # windows per class, capped at the class size
    "TEP": [10, 25, 50, 200, 1000, 5000, 10000, 0],  # windows in total
}
DEFAULT_SENSITIVITY_REPEATS = {"PRONTO": 5, "TEP": 5}
# PRONTO has only a few hundred training windows: small batches and many epochs; TEP has
# ~170k windows per epoch.
DEFAULT_TRAINING = {
    "PRONTO": {"batch_size": 32, "epochs": 180, "patience": 30},
    "TEP": {"batch_size": 256, "epochs": 40, "patience": 8},
}
# PRONTO training subsets of the sensitivity study (fewer windows) use a shorter budget:
# (max epochs, early-stopping patience).
PRONTO_SUBSET_TRAINING = (120, 20)
# Patience of the learning-rate scheduler (ReduceLROnPlateau on validation macro-F1).
SCHEDULER_PATIENCE = {"PRONTO": 10, "TEP": None}  # None: max(2, early-stopping patience // 2)


def _build_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _architecture_defaults(dataset_name: str) -> tuple[list[int], int]:
    if dataset_name == "TEP":
        return [32, 64, 128], 32
    return [32, 64], 8


class ConvAutoencoderClassifier(nn.Module):
    """Conv1DAutoencoder architecture plus a supervised classifier head."""

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        hidden_dims: list[int] | None = None,
        bottleneck_dim: int = 8,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [32, 64]
        self.num_features = num_features
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.bottleneck_dim = bottleneck_dim

        encoder_layers = []
        in_channels = num_features
        for i, hidden_dim in enumerate(hidden_dims):
            stride = 2 if i < 2 else 1
            encoder_layers.append(
                nn.Conv1d(in_channels, hidden_dim, kernel_size=3, stride=stride, padding=1)
            )
            encoder_layers.append(nn.ReLU())
            in_channels = hidden_dim
        encoder_layers.append(
            nn.Conv1d(in_channels, bottleneck_dim, kernel_size=1, stride=1, padding=0)
        )
        encoder_layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers = [
            nn.Conv1d(bottleneck_dim, hidden_dims[-1], kernel_size=1, stride=1, padding=0),
            nn.ReLU(),
        ]
        in_channels = hidden_dims[-1]
        reversed_dims = hidden_dims[:-1][::-1] + [num_features]
        for i, out_channels in enumerate(reversed_dims):
            is_upsample_layer = (len(reversed_dims) - i) <= 2
            stride = 2 if is_upsample_layer else 1
            output_padding = 1 if is_upsample_layer else 0
            decoder_layers.append(
                nn.ConvTranspose1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    output_padding=output_padding,
                )
            )
            if i < len(reversed_dims) - 1:
                decoder_layers.append(nn.ReLU())
            in_channels = out_channels
        self.decoder = nn.Sequential(*decoder_layers)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(bottleneck_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(x.permute(0, 2, 1))
        reconstructed = self.decoder(encoded).permute(0, 2, 1)
        logits = self.classifier(encoded)
        return reconstructed, logits


class TensorWindowClassificationDataset(Dataset):
    def __init__(self, windows: torch.Tensor, labels: list[int], metadata: pd.DataFrame):
        self.windows = windows.float()
        self.label_ids = list(labels)
        self.metadata = metadata.reset_index(drop=True).copy()

    def __len__(self) -> int:
        return len(self.label_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.windows[idx], torch.tensor(self.label_ids[idx], dtype=torch.long)


def make_class_weights(label_ids: list[int], num_classes: int) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(label_ids, dtype=torch.long), minlength=num_classes).float()
    total = counts.sum()
    return total / (num_classes * counts.clamp_min(1.0))


def build_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int | None = None,
) -> DataLoader:
    kwargs = {
        "dataset": dataset,
        "batch_size": min(batch_size, len(dataset)) if len(dataset) else batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
    }
    if shuffle and seed is not None:
        kwargs["generator"] = torch.Generator().manual_seed(seed)
    return DataLoader(**kwargs)


def compute_streaming_sensor_stats(
    dataset: Dataset,
    *,
    batch_size: int,
    num_workers: int,
    quiet: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(dataset, TensorWindowClassificationDataset):
        flat = dataset.windows.reshape(-1, dataset.windows.shape[-1])
        mean = flat.mean(dim=0)
        std = flat.std(dim=0, unbiased=False).clamp_min(1e-3)
        return mean.view(1, 1, -1), std.view(1, 1, -1)

    loader = build_loader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    total_count = 0
    total_sum = None
    total_sumsq = None

    iterator = loader if quiet else tqdm(loader, desc="Computing normalization", ncols=120)
    for batch_x, _ in iterator:
        batch_x = batch_x.float()
        flat = batch_x.reshape(-1, batch_x.shape[-1])
        batch_sum = flat.sum(dim=0)
        batch_sumsq = (flat ** 2).sum(dim=0)
        if total_sum is None:
            total_sum = batch_sum
            total_sumsq = batch_sumsq
        else:
            total_sum += batch_sum
            total_sumsq += batch_sumsq
        total_count += flat.shape[0]

    mean = total_sum / total_count
    var = total_sumsq / total_count - mean ** 2
    std = torch.sqrt(torch.clamp(var, min=1e-6))
    return mean.view(1, 1, -1), std.view(1, 1, -1)


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    classification_loss_fn: nn.Module,
    reconstruction_loss_fn: nn.Module,
    reconstruction_loss_weight: float,
    reconstruction_start: int = 0,
) -> dict[str, float | np.ndarray]:
    model.eval()
    mean_device = mean.to(device)
    std_device = std.to(device)

    total_loss = 0.0
    total_cls_loss = 0.0
    total_rec_loss = 0.0
    total_examples = 0
    all_targets = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_x = (batch_x - mean_device) / std_device

            reconstructed, logits = model(batch_x)
            cls_loss = classification_loss_fn(logits, batch_y)
            rec_loss = reconstruction_loss_fn(
                reconstructed[:, :, reconstruction_start:], batch_x[:, :, reconstruction_start:]
            )
            loss = cls_loss + reconstruction_loss_weight * rec_loss

            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)

            batch_n = len(batch_x)
            total_loss += float(loss.detach().cpu()) * batch_n
            total_cls_loss += float(cls_loss.detach().cpu()) * batch_n
            total_rec_loss += float(rec_loss.detach().cpu()) * batch_n
            total_examples += batch_n
            all_targets.append(batch_y.detach().cpu())
            all_predictions.append(predictions.detach().cpu())
            all_probabilities.append(probabilities.detach().cpu())

    targets = torch.cat(all_targets).numpy()
    predictions = torch.cat(all_predictions).numpy()
    probabilities = torch.cat(all_probabilities).numpy()
    return {
        "loss": total_loss / total_examples,
        "classification_loss": total_cls_loss / total_examples,
        "reconstruction_loss": total_rec_loss / total_examples,
        "accuracy": accuracy_score(targets, predictions),
        "balanced_accuracy": balanced_accuracy_score(targets, predictions),
        "macro_f1": f1_score(targets, predictions, average="macro"),
        "weighted_f1": f1_score(targets, predictions, average="weighted"),
        "targets": targets,
        "predictions": predictions,
        "probabilities": probabilities,
    }


def train_classifier_once(
    train_dataset: Dataset,
    val_dataset: Dataset,
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    num_classes: int,
    num_features: int,
    hidden_dims: list[int],
    bottleneck_dim: int,
    batch_size: int,
    num_workers: int,
    learning_rate: float,
    reconstruction_loss_weight: float,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    quiet: bool,
    reconstruction_start: int = 0,
    scheduler_patience: int | None = None,
) -> tuple[nn.Module, dict[str, float], pd.DataFrame]:
    set_all_seeds(seed)
    train_loader = build_loader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        seed=seed,
    )
    val_loader = build_loader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = ConvAutoencoderClassifier(
        num_features=num_features,
        num_classes=num_classes,
        hidden_dims=hidden_dims,
        bottleneck_dim=bottleneck_dim,
    ).to(device)
    class_weights = make_class_weights(train_dataset.label_ids, num_classes).to(device)
    classification_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    reconstruction_loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=scheduler_patience if scheduler_patience is not None else max(2, patience // 2),
    )

    best_state = None
    best_metrics = None
    best_epoch = 0
    best_macro_f1 = -np.inf
    epochs_without_improvement = 0
    history_rows = []
    mean_device = mean.to(device)
    std_device = std.to(device)

    epoch_iter = range(1, max_epochs + 1)
    if not quiet:
        epoch_iter = tqdm(epoch_iter, desc="AE classifier epochs", ncols=120)

    for epoch in epoch_iter:
        model.train()
        running_loss = 0.0
        running_cls_loss = 0.0
        running_rec_loss = 0.0
        seen = 0
        train_targets = []
        train_predictions = []

        batch_iter = train_loader
        if not quiet:
            batch_iter = tqdm(train_loader, desc=f"Epoch {epoch:03d} train", leave=False, ncols=120)

        for batch_x, batch_y in batch_iter:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_x = (batch_x - mean_device) / std_device

            optimizer.zero_grad(set_to_none=True)
            reconstructed, logits = model(batch_x)
            cls_loss = classification_loss_fn(logits, batch_y)
            rec_loss = reconstruction_loss_fn(
                reconstructed[:, :, reconstruction_start:], batch_x[:, :, reconstruction_start:]
            )
            loss = cls_loss + reconstruction_loss_weight * rec_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            predictions = logits.argmax(dim=1)
            train_targets.append(batch_y.detach().cpu())
            train_predictions.append(predictions.detach().cpu())

            batch_n = len(batch_x)
            running_loss += float(loss.detach().cpu()) * batch_n
            running_cls_loss += float(cls_loss.detach().cpu()) * batch_n
            running_rec_loss += float(rec_loss.detach().cpu()) * batch_n
            seen += batch_n

            if not quiet:
                batch_iter.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}", refresh=False)

        train_targets_np = torch.cat(train_targets).numpy()
        train_predictions_np = torch.cat(train_predictions).numpy()
        train_accuracy = accuracy_score(train_targets_np, train_predictions_np)
        train_macro_f1 = f1_score(train_targets_np, train_predictions_np, average="macro")

        val_eval = evaluate_classifier(
            model,
            val_loader,
            mean=mean,
            std=std,
            device=device,
            classification_loss_fn=classification_loss_fn,
            reconstruction_loss_fn=reconstruction_loss_fn,
            reconstruction_loss_weight=reconstruction_loss_weight,
            reconstruction_start=reconstruction_start,
        )
        scheduler.step(float(val_eval["macro_f1"]))

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / seen,
                "train_classification_loss": running_cls_loss / seen,
                "train_reconstruction_loss": running_rec_loss / seen,
                "train_accuracy": train_accuracy,
                "train_macro_f1": train_macro_f1,
                "val_loss": val_eval["loss"],
                "val_classification_loss": val_eval["classification_loss"],
                "val_reconstruction_loss": val_eval["reconstruction_loss"],
                "val_accuracy": val_eval["accuracy"],
                "val_macro_f1": val_eval["macro_f1"],
            }
        )

        if val_eval["macro_f1"] > best_macro_f1 + 1e-4:
            best_macro_f1 = float(val_eval["macro_f1"])
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = val_eval
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if not quiet:
            epoch_iter.set_postfix(
                train_acc=f"{train_accuracy:.4f}",
                val_acc=f"{val_eval['accuracy']:.4f}",
                val_f1=f"{val_eval['macro_f1']:.4f}",
                refresh=False,
            )

        if epochs_without_improvement >= patience:
            break

    assert best_state is not None and best_metrics is not None
    model.load_state_dict(best_state)
    history_df = pd.DataFrame(history_rows)
    metrics = {
        "best_epoch": best_epoch,
        "accuracy": float(best_metrics["accuracy"]),
        "balanced_accuracy": float(best_metrics["balanced_accuracy"]),
        "macro_f1": float(best_metrics["macro_f1"]),
        "weighted_f1": float(best_metrics["weighted_f1"]),
    }
    return model, metrics, history_df


def plot_training_curves(history_df: pd.DataFrame, best_epoch: int, title_prefix: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Validation loss")
    axes[0].axvline(best_epoch, color="0.3", linestyle="--", linewidth=1, label="Best epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Joint loss")
    axes[0].set_title(f"{title_prefix} Training Curve")
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["train_macro_f1"], label="Train macro-F1")
    axes[1].plot(history_df["epoch"], history_df["val_macro_f1"], label="Validation macro-F1")
    axes[1].axvline(best_epoch, color="0.3", linestyle="--", linewidth=1, label="Best epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(f"{title_prefix} Classification Performance")
    axes[1].legend()
    return fig


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class TrainingPool:
    """Labelled training windows of the agent's candidate labels, restricted to the model's signals."""

    def __init__(self, eval_set: EvaluationSet, args):
        self.eval_set = eval_set
        self.quiet = args.quiet
        if eval_set.dataset_name == "PRONTO":
            self.signals = config_signal_names(eval_set.config, tool_key="tool_residuals")
            self.columns = signal_indices(eval_set.dataset, self.signals)
            # The first `num_setpoints` residual-tool signals are setpoints: inputs that are
            # not reconstructed, as in the agent's autoencoder.
            residual_tool = eval_set.config.tools.get("tool_residuals")
            self.num_setpoints = int((residual_tool.config or {}).get("num_setpoints", 0)) if residual_tool else 0
            windows, self.metadata = pronto_training_windows(eval_set)
            self._windows = windows[:, :, self.columns]
            self._h5_path = None
        else:
            self.signals = [signal.name for signal in eval_set.dataset.get_spec().signals]
            self.columns = signal_indices(eval_set.dataset, self.signals)
            self.num_setpoints = 0
            align_tep_eval_set_with_preprocessed(eval_set, args.preprocessed_dir)
            train_dataset, self.metadata = tep_training_metadata(eval_set, args.preprocessed_dir)
            self._h5_path = train_dataset.windows_path
            train_dataset.close()
            self._windows = None

    def sample(self, train_size: int, seed: int) -> TensorWindowClassificationDataset:
        label_to_id = self.eval_set.label_to_id
        if self.eval_set.dataset_name == "PRONTO":
            rows = sample_balanced_indices(
                self.metadata["true_label"].tolist(),
                class_order=self.eval_set.class_order,
                samples_per_class=train_size,
                seed=seed,
            )
            metadata = self.metadata.iloc[rows].reset_index(drop=True)
            windows = self._windows[rows]
        else:
            metadata = sample_stratified_training_metadata(
                self.metadata,
                label_column="true_label",
                class_order=self.eval_set.class_order,
                total_windows=train_size,
                seed=seed,
            )
            windows = read_h5_windows(
                self._h5_path, metadata["index"].to_numpy(), desc="Loading TEP train windows", quiet=self.quiet
            )[:, :, self.columns]
        labels = metadata["true_label"].map(label_to_id).astype(int).tolist()
        return TensorWindowClassificationDataset(torch.from_numpy(np.ascontiguousarray(windows)), labels, metadata)

    def eval_dataset(self) -> TensorWindowClassificationDataset:
        windows = np.ascontiguousarray(self.eval_set.windows[:, :, self.columns])
        return TensorWindowClassificationDataset(
            torch.from_numpy(windows), self.eval_set.label_ids.tolist(), self.eval_set.metadata
        )


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def save_checkpoint(
    checkpoint_path: Path,
    *,
    model: ConvAutoencoderClassifier,
    mean: torch.Tensor,
    std: torch.Tensor,
    history_df: pd.DataFrame,
    class_order: list[str],
    signals: list[str],
    provenance: dict[str, object],
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "mean": mean,
            "std": std,
            "history": history_df.to_dict(orient="records"),
            "model_config": {
                "num_features": model.num_features,
                "num_classes": model.num_classes,
                "hidden_dims": model.hidden_dims,
                "bottleneck_dim": model.bottleneck_dim,
                "class_order": class_order,
                "signals": signals,
            },
            "provenance": provenance,
        },
        checkpoint_path,
    )


def load_matching_checkpoint(checkpoint_path: Path, provenance: dict[str, object], device: torch.device):
    """Load ``checkpoint_path`` if it was trained with exactly ``provenance``; otherwise return None."""
    if not checkpoint_path.exists():
        return None
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("provenance") != provenance:
        return None
    config = checkpoint["model_config"]
    model = ConvAutoencoderClassifier(
        num_features=int(config["num_features"]),
        num_classes=int(config["num_classes"]),
        hidden_dims=list(config["hidden_dims"]),
        bottleneck_dim=int(config["bottleneck_dim"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint["mean"], checkpoint["std"], pd.DataFrame(checkpoint.get("history", []))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_once(
    *,
    pool: TrainingPool,
    eval_dataset: TensorWindowClassificationDataset,
    train_size: int,
    repeat: int,
    seed: int,
    base_dir: Path,
    full_train_x: int,
    device: torch.device,
    args,
) -> dict[str, object]:
    eval_set = pool.eval_set
    dataset_name = eval_set.dataset_name
    class_order = eval_set.class_order
    hidden_dims, bottleneck_dim = _architecture_defaults(dataset_name)
    size_tag = "all" if train_size == 0 else f"n{train_size}"
    output_dir = base_dir / "runs" / f"{size_tag}_seed{seed}"
    checkpoint_path = output_dir / "model.pth"

    epochs, patience = args.epochs, args.patience
    if dataset_name == "PRONTO" and train_size > 0:
        subset_epochs, subset_patience = PRONTO_SUBSET_TRAINING
        epochs = epochs if getattr(args, "_epochs_given", True) else subset_epochs
        patience = patience if getattr(args, "_patience_given", True) else subset_patience
    scheduler_patience = SCHEDULER_PATIENCE[dataset_name]

    set_all_seeds(seed)
    train_dataset = pool.sample(train_size, seed)
    train_signature = frame_signature(train_dataset.metadata["window_id"], train_dataset.metadata["true_label"])
    provenance = {
        "agent_config": str(eval_set.config_path),
        "eval_set_signature": eval_set.signature,
        "train_set_signature": train_signature,
        "signals": pool.signals,
        "class_order": class_order,
        "seed": seed,
        "hidden_dims": hidden_dims,
        "bottleneck_dim": bottleneck_dim,
        "batch_size": args.batch_size,
        "epochs": epochs,
        "patience": patience,
        "scheduler_patience": scheduler_patience,
        "reconstruction_start": pool.num_setpoints,
        "learning_rate": args.learning_rate,
        "reconstruction_loss_weight": args.reconstruction_loss_weight,
    }

    loaded = None if args.overwrite else load_matching_checkpoint(checkpoint_path, provenance, device)
    if loaded is not None:
        model, mean, std, history_df = loaded
        if not args.quiet:
            print(f"Reusing {checkpoint_path} (same training windows, evaluation set and hyperparameters)")
    else:
        mean, std = compute_streaming_sensor_stats(
            train_dataset, batch_size=args.batch_size, num_workers=args.num_workers, quiet=args.quiet
        )
        model, _, history_df = train_classifier_once(
            train_dataset,
            eval_dataset,
            mean=mean,
            std=std,
            num_classes=len(class_order),
            num_features=int(mean.shape[-1]),
            hidden_dims=hidden_dims,
            bottleneck_dim=bottleneck_dim,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            learning_rate=args.learning_rate,
            reconstruction_loss_weight=args.reconstruction_loss_weight,
            max_epochs=epochs,
            patience=patience,
            seed=seed,
            device=device,
            quiet=args.quiet,
            reconstruction_start=pool.num_setpoints,
            scheduler_patience=scheduler_patience,
        )
        save_checkpoint(
            checkpoint_path,
            model=model,
            mean=mean,
            std=std,
            history_df=history_df,
            class_order=class_order,
            signals=pool.signals,
            provenance=provenance,
        )

    eval_loader = build_loader(eval_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    class_weights = make_class_weights(train_dataset.label_ids, len(class_order)).to(device)
    final_eval = evaluate_classifier(
        model,
        eval_loader,
        mean=mean,
        std=std,
        device=device,
        classification_loss_fn=nn.CrossEntropyLoss(weight=class_weights),
        reconstruction_loss_fn=nn.MSELoss(),
        reconstruction_loss_weight=args.reconstruction_loss_weight,
        reconstruction_start=pool.num_setpoints,
    )
    y_pred = final_eval["predictions"]
    best_epoch = int(history_df.loc[history_df["val_macro_f1"].idxmax(), "epoch"]) if not history_df.empty else 0

    metrics_row = {
        "method": METHOD,
        "dataset": dataset_name,
        "agent_config": str(eval_set.config_path),
        "eval_set_signature": eval_set.signature,
        "train_set_signature": train_signature,
        "repeat": repeat,
        "seed": seed,
        "best_epoch": best_epoch,
        "eval_windows_total": len(y_pred),
        **training_size_fields(
            dataset_name=dataset_name,
            train_size=train_size,
            train_windows_used=len(train_dataset),
            full_train_x=full_train_x,
        ),
        **classification_metrics(eval_set.label_ids, y_pred),
        "checkpoint_path": str(checkpoint_path),
        "output_dir": str(output_dir),
    }
    write_run_outputs(
        output_dir,
        eval_set=eval_set,
        y_pred=y_pred,
        confidence=final_eval["probabilities"].max(axis=1),
        metrics_row=metrics_row,
        title=f"{dataset_name} AE + classifier ({size_tag}, seed {seed})",
        quiet=True,
    )
    history_df.to_csv(output_dir / "history.csv", index=False)
    if not history_df.empty:
        save_figure(plot_training_curves(history_df, best_epoch, dataset_name), output_dir / "training_curves")
    return metrics_row


def run(args) -> int:
    dataset_name = args.dataset
    if not hasattr(args, "_epochs_given"):
        args._epochs_given = args.epochs is not None
        args._patience_given = args.patience is not None
    for key, value in DEFAULT_TRAINING[dataset_name].items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    config_path = resolve_agent_config_path(dataset_name, args.agent_config)
    eval_set = load_agent_evaluation_set(config_path, expected_dataset=dataset_name)
    pool = TrainingPool(eval_set, args)
    eval_dataset = pool.eval_dataset()
    device = _build_device()
    if not args.quiet:
        print(eval_set.describe())
        print(f"Signals ({len(pool.signals)}): {pool.signals}")
        print(f"Training windows available: {len(pool.metadata):,}")
        print(f"Device: {device}")

    if args.run_sensitivity:
        train_sizes = parse_int_list(args.train_sizes) if args.train_sizes else DEFAULT_SENSITIVITY_SIZES[dataset_name]
        repeats = args.repeats if args.repeats is not None else DEFAULT_SENSITIVITY_REPEATS[dataset_name]
    else:
        train_sizes = parse_int_list(args.train_sizes) if args.train_sizes else [0]
        repeats = args.repeats if args.repeats is not None else 1
    full_train_x = max([size for size in train_sizes if size > 0], default=26) + 5

    base_dir = BASELINE_RESULTS_DIR / f"{METHOD}_{dataset_name.lower()}_{eval_set.config_tag}"
    eval_set.write_manifest(base_dir)
    results_csv = base_dir / "runs.csv"

    plan = [(size, repeat) for size in train_sizes for repeat in range(repeats)]
    iterator = plan if args.quiet or len(plan) == 1 else tqdm(plan, desc="AE classifier runs", ncols=120)
    for train_size, repeat in iterator:
        seed = args.seed + repeat
        metrics_row = run_once(
            pool=pool,
            eval_dataset=eval_dataset,
            train_size=train_size,
            repeat=repeat,
            seed=seed,
            base_dir=base_dir,
            full_train_x=full_train_x,
            device=device,
            args=args,
        )
        upsert_results_row(results_csv, metrics_row, key_columns=("output_dir",))
        if not args.quiet:
            print(
                f"train size {('All' if train_size == 0 else train_size)!s:>6}, seed {seed}: "
                f"accuracy={metrics_row['accuracy']:.4f}, macro-F1={metrics_row['macro_f1']:.4f}"
            )

    finalize_sensitivity(
        results_csv=results_csv,
        sensitivity_dir=base_dir,
        eval_set=eval_set,
        method_name="AE + classifier",
        figure_name=f"{METHOD}_{dataset_name.lower()}_training_size_sensitivity",
        x_label="Training windows per class" if dataset_name == "PRONTO" else "Training windows",
        color="tab:purple",
        agent_top1=args.agent_top1,
        agent_top2=args.agent_top2,
        quiet=args.quiet,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["PRONTO", "TEP"], required=True)
    parser.add_argument(
        "--agent-config",
        default=None,
        help="Agent YAML whose evaluation windows, candidate labels and signals are used "
        "(default: the zero-shot Hypothesis config of the dataset).",
    )
    parser.add_argument("--preprocessed-dir", default=None, help="TEP only: directory with windows.h5 and metadata.parquet.")
    parser.add_argument("--seed", type=int, default=42, help="Base training seed; repeat r uses seed + r.")
    parser.add_argument("--repeats", type=int, default=None, help="Repeats per training size (default 1; sensitivity: 5).")
    parser.add_argument(
        "--train-sizes",
        default=None,
        help="Comma-separated training sizes; 0 = full training set (default). "
        "PRONTO: windows per class (capped at the class size); TEP: windows in total.",
    )
    parser.add_argument("--run-sensitivity", action="store_true", help="Run the default training-size sensitivity grid.")
    parser.add_argument("--batch-size", type=int, default=None, help="Default: PRONTO 32, TEP 256.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Maximum epochs. Default: PRONTO 180 (120 for the per-class subsets), TEP 40.",
    )
    parser.add_argument(
        "--patience", type=int, default=None,
        help="Early-stopping patience. Default: PRONTO 30 (20 for the per-class subsets), TEP 8.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--reconstruction-loss-weight", type=float, default=0.25)
    parser.add_argument("--overwrite", action="store_true", help="Retrain even when a matching checkpoint exists.")
    parser.add_argument("--agent-top1", type=float, default=None, help="Agent top-1 accuracy drawn in the sensitivity figure.")
    parser.add_argument("--agent-top2", type=float, default=None, help="Agent top-2 accuracy drawn in the sensitivity figure.")
    parser.add_argument("--quiet", action="store_true")
    return parser


def cli_main() -> int:
    return run(build_arg_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(cli_main())
