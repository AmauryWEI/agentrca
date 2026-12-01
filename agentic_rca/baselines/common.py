"""Shared utilities for the supervised baselines.

Every baseline is evaluated on exactly the windows that ``run-rca-batch`` gives the
agent for the same agent config: the dataset is built with the agent's own builder and
the windows are selected with the functions ``run_batch`` uses. The evaluation set
therefore depends only on the agent config (``validation_windows_per_label``,
``validation_sampling_seed``, ``validation_sampling_strategy``, label exclusions and
grouping), never on the baseline's training seed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import h5py
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tqdm import tqdm

from agentic_rca.agent.config import AgentConfig
from agentic_rca.data import PreprocessedTEPDataset, build_dataset_from_options
from agentic_rca.scripts.run_batch import (
    get_evaluation_windows_by_fault,
    get_supported_evaluation_labels,
    load_config,
)
from agentic_rca.utils import (
    classification_report_frame,
    summarize_classification_report_frames,
)


PACKAGE_BASE = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PACKAGE_BASE.parent
CONFIGS_DIR = PACKAGE_BASE / "configs"
CHECKPOINTS_DIR = PACKAGE_BASE / "checkpoints"
BASELINE_RESULTS_DIR = PROJECT_ROOT / "results" / "baselines"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

DEFAULT_AGENT_CONFIGS = {
    "PRONTO": CONFIGS_DIR / "zeroshot" / "pronto_hypothesis.yaml",
    "TEP": CONFIGS_DIR / "zeroshot" / "tep-nogroup_hypothesis.yaml",
}

# Label used for the "full training set" point in sensitivity tables.
FULL_TRAIN_LABEL = "All"


# ---------------------------------------------------------------------------
# Agent config and evaluation set
# ---------------------------------------------------------------------------


def resolve_agent_config_path(dataset_name: str, agent_config: str | Path | None) -> Path:
    path = Path(agent_config) if agent_config else DEFAULT_AGENT_CONFIGS[dataset_name]
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Agent config not found: {path}")
    return path.resolve()


def load_agent_config(config_path: str | Path, *, expected_dataset: str | None = None) -> AgentConfig:
    config = load_config(str(config_path))
    if expected_dataset and config.dataset.upper() != expected_dataset.upper():
        raise ValueError(
            f"Agent config {config_path} is for dataset {config.dataset}, not {expected_dataset}."
        )
    return config


def config_signal_names(config: AgentConfig, *, tool_key: str | None = None) -> list[str]:
    """Signals visible to the agent's tools.

    With ``tool_key`` (e.g. ``"tool_residuals"``) return that tool's signal list; otherwise
    return the ordered union of the signals of all enabled tools.
    """
    names: list[str] = []
    for key, tool in config.tools.items():
        if not tool.enable:
            continue
        if tool_key is not None and key != tool_key:
            continue
        for name in (tool.config or {}).get("signals", []) or []:
            if name not in names:
                names.append(str(name))
    if not names:
        target = f"tool '{tool_key}'" if tool_key else "the enabled tools"
        raise ValueError(f"No signals found for {target} in the agent config.")
    return names


def _to_numpy_window(window: Any) -> np.ndarray:
    if hasattr(window, "detach"):
        window = window.detach().cpu().numpy()
    return np.asarray(window, dtype=np.float32)


def frame_signature(window_ids: Iterable[str], labels: Iterable[str]) -> str:
    """Short, order-independent hash of a set of (window_id, label) pairs."""
    lines = sorted(f"{wid}\t{label}" for wid, label in zip(window_ids, labels))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


@dataclass
class EvaluationSet:
    """The windows the agent is evaluated on, in the order ``run_batch`` collects them."""

    dataset_name: str
    config_path: Path
    config: AgentConfig
    dataset: Any
    label_column: str
    class_order: list[str]
    metadata: pd.DataFrame  # window_id, true_label (+ dataset-specific columns)
    windows: np.ndarray  # (N, T, M) float32, exactly as the agent's dataset returns them

    @property
    def window_size(self) -> int:
        return int(self.config.window_size)

    @property
    def window_stride(self) -> int:
        return int(self.config.window_stride)

    @property
    def config_tag(self) -> str:
        return self.config_path.stem

    @property
    def signature(self) -> str:
        return frame_signature(self.metadata["window_id"], self.metadata["true_label"])

    @property
    def label_to_id(self) -> dict[str, int]:
        return {label: idx for idx, label in enumerate(self.class_order)}

    @property
    def label_ids(self) -> np.ndarray:
        mapping = self.label_to_id
        return self.metadata["true_label"].map(mapping).to_numpy(dtype=np.int64)

    def describe(self) -> str:
        counts = self.metadata["true_label"].value_counts().reindex(self.class_order).fillna(0)
        per_label = ", ".join(f"{label}: {int(n)}" for label, n in counts.items())
        return (
            f"Agent config: {self.config_path}\n"
            f"Evaluation windows: {len(self.metadata)} ({per_label})\n"
            f"Evaluation set signature: {self.signature}"
        )

    def write_manifest(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.metadata.to_csv(output_dir / "eval_windows.csv", index=False)
        (output_dir / "eval_set.json").write_text(
            json.dumps(
                {
                    "agent_config": str(self.config_path),
                    "dataset": self.dataset_name,
                    "window_size": self.window_size,
                    "window_stride": self.window_stride,
                    "label_column": self.label_column,
                    "class_order": self.class_order,
                    "num_windows": int(len(self.metadata)),
                    "signature": self.signature,
                    "dataset_options": dict(self.config.dataset_options),
                },
                indent=2,
            )
        )


def load_agent_evaluation_set(config_path: str | Path, *, expected_dataset: str | None = None) -> EvaluationSet:
    """Build the agent's dataset and select the agent's evaluation windows."""
    config_path = Path(config_path).resolve()
    config = load_agent_config(config_path, expected_dataset=expected_dataset)
    dataset = build_dataset_from_options(
        config.dataset,
        window_size=config.window_size,
        stride=config.window_stride,
        dataset_options=config.dataset_options,
    )
    class_order = list(get_supported_evaluation_labels(dataset, config))

    rows: list[dict[str, str]] = []
    windows: list[np.ndarray] = []
    for label in class_order:
        label_windows, label_ids = get_evaluation_windows_by_fault(dataset, label, config)
        for window, window_id in zip(label_windows, label_ids):
            rows.append({"window_id": str(window_id), "true_label": label})
            windows.append(_to_numpy_window(window))
    if not rows:
        raise RuntimeError(f"The agent config {config_path} selects no evaluation windows.")

    metadata = pd.DataFrame(rows)
    if metadata["window_id"].duplicated().any():
        raise RuntimeError("The agent evaluation set contains duplicated window IDs.")
    grouped = bool(config.dataset_options.get("enable_fault_grouping", False))
    return EvaluationSet(
        dataset_name=config.dataset.upper(),
        config_path=config_path,
        config=config,
        dataset=dataset,
        label_column="group_label" if grouped else "label",
        class_order=class_order,
        metadata=metadata,
        windows=np.stack(windows).astype(np.float32, copy=False),
    )


# ---------------------------------------------------------------------------
# TEP: preprocessed HDF5 windows
# ---------------------------------------------------------------------------


def read_h5_windows(
    windows_path: str | Path,
    h5_indices: np.ndarray,
    *,
    desc: str = "Loading windows",
    quiet: bool = False,
    chunk_rows: int = 16384,
) -> np.ndarray:
    """Read rows of the preprocessed TEP ``windows`` dataset in the requested order."""
    h5_indices = np.asarray(h5_indices, dtype=np.int64)
    order = np.argsort(h5_indices, kind="stable")
    sorted_indices = h5_indices[order]
    with h5py.File(windows_path, "r") as h5_file:
        h5_windows = h5_file["windows"]
        out = np.empty((len(h5_indices),) + h5_windows.shape[1:], dtype=np.float32)
        starts = range(0, len(sorted_indices), chunk_rows)
        if not quiet:
            starts = tqdm(starts, desc=desc, ncols=120)
        for start in starts:
            end = min(start + chunk_rows, len(sorted_indices))
            chunk = sorted_indices[start:end]
            unique, inverse = np.unique(chunk, return_inverse=True)
            out[order[start:end]] = h5_windows[unique].astype(np.float32, copy=False)[inverse]
    return out


def open_preprocessed_tep(eval_set: EvaluationSet, split: str, preprocessed_dir: str | None) -> PreprocessedTEPDataset:
    return PreprocessedTEPDataset(
        window_size=eval_set.window_size,
        stride=eval_set.window_stride,
        root_dir=preprocessed_dir,
        split=split,
    )


def align_tep_eval_set_with_preprocessed(
    eval_set: EvaluationSet,
    preprocessed_dir: str | None = None,
    *,
    atol: float = 1e-4,
) -> None:
    """Check that the preprocessed HDF5 holds the agent's windows with the same labels and values.

    Adds the preprocessed metadata (raw label, group label, run, start index, HDF5 row) to
    ``eval_set.metadata``. Fails loudly when the preprocessed files are stale, e.g. created
    before a change to the raw-data labelling.
    """
    preprocessed = open_preprocessed_tep(eval_set, "validation", preprocessed_dir)
    stale_hint = (
        f"The preprocessed TEP files in {Path(preprocessed.metadata_path).parent} do not match the "
        "agent's dataset. Regenerate them with `uv run preprocess-tep --window-size "
        f"{eval_set.window_size} --window-stride {eval_set.window_stride} --overwrite`."
    )
    lookup = preprocessed.metadata.drop_duplicates("window_id").set_index("window_id", drop=False)
    ids = eval_set.metadata["window_id"].tolist()
    missing = [wid for wid in ids if wid not in lookup.index]
    if missing:
        raise RuntimeError(f"{len(missing)} agent windows are missing (e.g. {missing[:3]}). {stale_hint}")
    rows = lookup.loc[ids].reset_index(drop=True)
    preprocessed_labels = rows[eval_set.label_column].astype(str).to_numpy()
    agent_labels = eval_set.metadata["true_label"].astype(str).to_numpy()
    mismatched = np.flatnonzero(preprocessed_labels != agent_labels)
    if len(mismatched):
        idx = int(mismatched[0])
        raise RuntimeError(
            f"{len(mismatched)} agent windows have a different label in the preprocessed metadata "
            f"(e.g. {ids[idx]}: agent '{agent_labels[idx]}', preprocessed '{preprocessed_labels[idx]}'). "
            f"{stale_hint}"
        )
    h5_windows = read_h5_windows(preprocessed.windows_path, rows["index"].to_numpy(), quiet=True)
    if h5_windows.shape != eval_set.windows.shape or not np.allclose(
        h5_windows, eval_set.windows, atol=atol, rtol=1e-5, equal_nan=True
    ):
        raise RuntimeError(f"Preprocessed window values differ from the agent's windows. {stale_hint}")
    preprocessed.close()

    extra_columns = ["label", "group_label", "fault_number", "simulation_run", "start_index", "index"]
    extra = rows[[col for col in extra_columns if col in rows.columns]].rename(
        columns={"label": "raw_label", "index": "h5_index"}
    )
    eval_set.metadata = pd.concat([eval_set.metadata.reset_index(drop=True), extra], axis=1)


def tep_training_metadata(
    eval_set: EvaluationSet,
    preprocessed_dir: str | None = None,
) -> tuple[PreprocessedTEPDataset, pd.DataFrame]:
    """All preprocessed TEP training windows whose label is one of the agent's candidate labels."""
    train_dataset = open_preprocessed_tep(eval_set, "train", preprocessed_dir)
    metadata = train_dataset.metadata
    metadata = metadata[metadata[eval_set.label_column].astype(str).isin(set(eval_set.class_order))]
    metadata = metadata.reset_index(drop=True).copy()
    metadata["true_label"] = metadata[eval_set.label_column].astype(str)
    return train_dataset, metadata


def sample_stratified_training_metadata(
    metadata: pd.DataFrame,
    *,
    label_column: str,
    class_order: list[str],
    total_windows: int,
    seed: int,
) -> pd.DataFrame:
    """Stratified subsample of ``total_windows`` training rows (0 = all rows, shuffled)."""
    if total_windows == 0 or total_windows >= len(metadata):
        return metadata.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    counts = metadata[label_column].value_counts().reindex(class_order).fillna(0).astype(int)
    active_labels = [label for label, count in counts.items() if count > 0]
    if not active_labels:
        raise ValueError("No training rows available for sampling.")

    active_counts = counts.loc[active_labels].to_numpy(dtype=int)
    proportional_targets = active_counts / active_counts.sum() * total_windows
    base_targets = np.floor(proportional_targets).astype(int)
    if total_windows >= len(active_labels):
        base_targets = np.maximum(base_targets, 1)
    base_targets = np.minimum(base_targets, active_counts)

    assigned = int(base_targets.sum())
    remainders = proportional_targets - np.floor(proportional_targets)
    while assigned < total_windows:
        candidates = [idx for idx in range(len(active_labels)) if base_targets[idx] < active_counts[idx]]
        if not candidates:
            break
        idx = max(candidates, key=lambda i: (remainders[i], -i))
        base_targets[idx] += 1
        assigned += 1

    parts = []
    for label, take_n in zip(active_labels, base_targets):
        class_df = metadata[metadata[label_column] == label]
        parts.append(class_df.sample(n=int(take_n), random_state=seed))
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# PRONTO: training windows from the agent's dataset
# ---------------------------------------------------------------------------


def pronto_training_windows(eval_set: EvaluationSet) -> tuple[np.ndarray, pd.DataFrame]:
    """All PRONTO training-split windows of the agent's candidate labels."""
    rows: list[dict[str, str]] = []
    windows: list[np.ndarray] = []
    for label in eval_set.class_order:
        label_windows, label_ids = eval_set.dataset.get_windows_by_fault(label, split="train")
        for window, window_id in zip(label_windows, label_ids):
            rows.append({"window_id": str(window_id), "true_label": label})
            windows.append(_to_numpy_window(window))
    metadata = pd.DataFrame(rows)
    overlap = set(metadata["window_id"]) & set(eval_set.metadata["window_id"])
    if overlap:
        raise RuntimeError(f"{len(overlap)} PRONTO windows are in both the training and evaluation sets.")
    return np.stack(windows).astype(np.float32, copy=False), metadata


def sample_balanced_indices(
    labels: Sequence[str],
    *,
    class_order: list[str],
    samples_per_class: int,
    seed: int,
) -> np.ndarray:
    """``samples_per_class`` random rows of every class (0 = all rows), without replacement.

    A class with fewer rows contributes all of them (capped balanced sampling): the training set
    stays balanced up to the smallest class, then only the larger classes keep growing.
    """
    labels_np = np.asarray(labels)
    if samples_per_class == 0:
        return np.random.default_rng(seed).permutation(len(labels_np))
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for class_name in class_order:
        class_indices = np.flatnonzero(labels_np == class_name)
        if len(class_indices) == 0:
            raise ValueError(f"No training rows available for {class_name}.")
        take = min(samples_per_class, len(class_indices))
        selected.extend(rng.choice(class_indices, size=take, replace=False).tolist())
    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)


def signal_indices(dataset: Any, signal_names: list[str]) -> list[int]:
    """Column indices of ``signal_names`` in the dataset's window tensors."""
    spec = dataset.get_spec()
    return [int(spec.get_signal_spec(name).index) for name in signal_names]


# ---------------------------------------------------------------------------
# Metrics, outputs and figures
# ---------------------------------------------------------------------------


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
    }


def per_label_accuracy_table(y_true: np.ndarray, y_pred: np.ndarray, *, class_order: list[str]) -> pd.DataFrame:
    rows = []
    for class_idx, class_name in enumerate(class_order):
        mask = y_true == class_idx
        total = int(mask.sum())
        correct = int((y_pred[mask] == class_idx).sum()) if total else 0
        rows.append({"label": class_name, "correct": correct, "total": total, "accuracy": correct / total if total else np.nan})
    return pd.DataFrame(rows)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, *, class_order: list[str], title: str):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_order)))
    fig, ax = plt.subplots(figsize=(max(6.8, len(class_order) * 0.5), max(5.6, len(class_order) * 0.4)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_order, yticklabels=class_order, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    return fig


def save_figure(fig, output_base: Path) -> list[Path]:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        path = output_base.with_suffix(f".{ext}")
        fig.savefig(path, bbox_inches="tight", dpi=300)
        paths.append(path)
    plt.close(fig)
    return paths


def write_run_outputs(
    output_dir: Path,
    *,
    eval_set: EvaluationSet,
    y_pred: np.ndarray,
    confidence: np.ndarray | None,
    metrics_row: dict[str, object],
    title: str,
    quiet: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Write metrics, per-label accuracy, predictions, report and confusion matrix for one run."""
    class_order = eval_set.class_order
    y_true = eval_set.label_ids
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame([metrics_row])
    per_label_df = per_label_accuracy_table(y_true, y_pred, class_order=class_order)
    predictions_df = eval_set.metadata.copy()
    predictions_df["predicted_label"] = [class_order[int(idx)] for idx in y_pred]
    if confidence is not None:
        predictions_df["confidence"] = confidence
    predictions_df["correct"] = predictions_df["true_label"] == predictions_df["predicted_label"]

    metrics_df.to_csv(output_dir / "metrics.csv", index=False)
    per_label_df.to_csv(output_dir / "per_label_accuracy.csv", index=False)
    predictions_df.to_csv(output_dir / "predictions.csv", index=False)
    (output_dir / "classification_report.txt").write_text(
        classification_report(
            y_true,
            y_pred,
            labels=np.arange(len(class_order)),
            target_names=class_order,
            digits=3,
            zero_division=0,
        )
    )
    fig_paths = save_figure(
        plot_confusion_matrix(y_true, y_pred, class_order=class_order, title=title),
        output_dir / "confusion_matrix",
    )
    if not quiet:
        print(metrics_df.to_string(index=False))
        print("\nPer-label accuracy:")
        print(per_label_df.to_string(index=False))
        print(f"\nOutputs written to {output_dir}")
        for path in fig_paths:
            print(f"Figure: {path}")
    return metrics_df, per_label_df, predictions_df


def upsert_results_row(results_csv: Path, row: dict[str, object], *, key_columns: Sequence[str]) -> None:
    """Add ``row`` to ``results_csv``, replacing any earlier row with the same key."""
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    if results_csv.exists():
        existing = pd.read_csv(results_csv)
        if all(col in existing.columns for col in key_columns):
            same_key = np.ones(len(existing), dtype=bool)
            for col in key_columns:
                if col == "output_dir":
                    # Compare run folders, not absolute paths, so results copied between machines match.
                    same_key &= existing[col].map(lambda p: Path(str(p)).name).to_numpy() == Path(str(row[col])).name
                else:
                    same_key &= existing[col].astype(str).to_numpy() == str(row[col])
            existing = existing[~same_key]
        combined = pd.concat([existing, new_row], ignore_index=True)
    else:
        combined = new_row
    combined.to_csv(results_csv, index=False)


def training_size_fields(
    *,
    dataset_name: str,
    train_size: int,
    train_windows_used: int,
    full_train_x: int | None = None,
) -> dict[str, object]:
    """Columns describing the training-set size.

    For PRONTO ``train_size`` counts windows per class; for TEP it counts windows in total.
    In both cases 0 means the full training set.
    """
    is_full = int(train_size) == 0
    label = FULL_TRAIN_LABEL if is_full else str(int(train_size))
    fields: dict[str, object] = {
        "train_size_requested": int(train_size),
        "training_windows_label": label,
        "training_windows_sort": int(train_windows_used) if is_full else int(train_size),
        "train_windows_total": int(train_windows_used),
    }
    if dataset_name == "PRONTO":
        fields["samples_per_class"] = int(full_train_x if is_full and full_train_x else train_size)
        fields["training_regime"] = "All train" if is_full else f"{int(train_size)}/class"
    return fields


def summarize_sensitivity(results_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [m for m in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1") if m in results_df.columns]
    aggregations: dict[str, tuple[str, str]] = {"runs": ("accuracy", "count")}
    for metric in metrics:
        aggregations[f"{metric}_mean"] = (metric, "mean")
        aggregations[f"{metric}_std"] = (metric, "std")
    return (
        results_df.groupby(["train_size_requested", "training_windows_label"], as_index=False)
        .agg(
            training_windows_sort=("training_windows_sort", "max"),
            train_windows_total=("train_windows_total", "mean"),
            **aggregations,
        )
        .sort_values("training_windows_sort")
        .reset_index(drop=True)
    )


def write_sensitivity_classification_reports(
    results_df: pd.DataFrame,
    *,
    sensitivity_dir: Path,
    class_order: list[str],
) -> None:
    reports_dir = sensitivity_dir / "classification_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    for label, group_df in results_df.groupby("training_windows_label", sort=False):
        frames = []
        for output_dir in group_df["output_dir"]:
            run_dir = Path(output_dir)
            if not run_dir.exists():
                # Results copied from another machine: the recorded absolute path is stale.
                run_dir = sensitivity_dir / "runs" / run_dir.name
            predictions = pd.read_csv(run_dir / "predictions.csv")
            frames.append(
                classification_report_frame(
                    predictions["true_label"].astype(str).to_numpy(),
                    predictions["predicted_label"].astype(str).to_numpy(),
                    class_order=class_order,
                    labels=class_order,
                )
            )
        summary = summarize_classification_report_frames(frames)
        slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(label)).strip("_") or "report"
        (reports_dir / f"classification_report_{slug}.txt").write_text(summary.to_string())
        summary.to_csv(reports_dir / f"classification_report_{slug}.csv")


def plot_sensitivity_curve(
    results_df: pd.DataFrame,
    *,
    method_name: str,
    title: str,
    x_label: str,
    color: str,
    agent_top1: float | None = None,
    agent_top2: float | None = None,
):
    summary = summarize_sensitivity(results_df)
    order = summary["training_windows_label"].tolist()
    positions = {label: idx for idx, label in enumerate(order)}
    plot_df = results_df.assign(position=results_df["training_windows_label"].map(positions))

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    sns.lineplot(data=plot_df, x="position", y="accuracy", marker="o", errorbar="sd", color=color, label=method_name, ax=ax)
    if agent_top1 is not None:
        ax.axhline(agent_top1, color="tab:green", linestyle="--", linewidth=1.8, label="AgentRCA (top-1, no training data)")
    if agent_top2 is not None:
        ax.axhline(agent_top2, color="tab:orange", linestyle=":", linewidth=2.0, label="AgentRCA (top-2, no training data)")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(list(positions.values()))
    ax.set_xticklabels(order)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Diagnosis accuracy")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def finalize_sensitivity(
    *,
    results_csv: Path,
    sensitivity_dir: Path,
    eval_set: EvaluationSet,
    method_name: str,
    figure_name: str,
    x_label: str,
    color: str,
    agent_top1: float | None,
    agent_top2: float | None,
    quiet: bool = False,
) -> pd.DataFrame:
    """Summarise the sensitivity runs that used the current evaluation set and plot them."""
    results_df = pd.read_csv(results_csv)
    results_df = results_df[results_df["eval_set_signature"].astype(str) == eval_set.signature].copy()
    summary = summarize_sensitivity(results_df)
    summary_path = sensitivity_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    write_sensitivity_classification_reports(results_df, sensitivity_dir=sensitivity_dir, class_order=eval_set.class_order)
    fig_paths: list[Path] = []
    if len(summary) > 1:  # a curve needs at least two training sizes
        fig = plot_sensitivity_curve(
            results_df,
            method_name=method_name,
            title=f"{method_name}: sensitivity to labelled training data ({eval_set.dataset_name})",
            x_label=x_label,
            color=color,
            agent_top1=agent_top1,
            agent_top2=agent_top2,
        )
        fig_paths = save_figure(fig, FIGURES_DIR / figure_name)
    if not quiet:
        print(summary.to_string(index=False))
        print(f"\nAll runs: {results_csv}")
        print(f"Summary: {summary_path}")
        for path in fig_paths:
            print(f"Figure: {path}")
    return summary


def parse_int_list(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]
