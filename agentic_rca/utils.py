import os
import random

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
import torch


def set_all_seeds(seed: int = 42) -> None:
    """
    Locks all random seeds for deterministic behavior across Python,
    NumPy, and PyTorch (including CPU, CUDA, and MPS).
    """
    # 1. Python built-in pseudo-random generator
    random.seed(seed)

    # 2. Python hash seed (Ensures dictionary and set orders are consistent)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 3. NumPy random number generator
    np.random.seed(seed)

    # 4. PyTorch CPU and Apple Silicon (MPS) seed
    torch.manual_seed(seed)

    # 5. PyTorch CUDA (NVIDIA GPU) seeds
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # If you are using multi-GPU

        # Force cuDNN to use deterministic algorithms
        torch.backends.cudnn.deterministic = True

        # Disable cuDNN benchmarking (which dynamically picks the fastest algorithms)
        torch.backends.cudnn.benchmark = False


def classification_report_frame(
    y_true,
    y_pred,
    *,
    class_order: list[str],
    labels=None,
) -> pd.DataFrame:
    if labels is None:
        labels = np.arange(len(class_order))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_order,
        digits=3,
        zero_division=0,
        output_dict=True,
    )
    support_total = int(sum(int(report[class_name]["support"]) for class_name in class_order))
    rows = []
    for class_name in class_order:
        row = report[class_name]
        rows.append(
            {
                "label": class_name,
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1-score": float(row["f1-score"]),
                "support": int(row["support"]),
            }
        )
    rows.append(
        {
            "label": "accuracy",
            "precision": np.nan,
            "recall": np.nan,
            "f1-score": float(
                report.get("accuracy", np.mean(np.asarray(y_true) == np.asarray(y_pred)))
            ),
            "support": support_total,
        }
    )
    for average_name in ["macro avg", "weighted avg"]:
        row = report[average_name]
        rows.append(
            {
                "label": average_name,
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1-score": float(row["f1-score"]),
                "support": int(row["support"]),
            }
        )
    return pd.DataFrame(rows).set_index("label")


def summarize_classification_report_frames(report_frames: list[pd.DataFrame]) -> pd.DataFrame:
    assert report_frames, "Need at least one classification-report frame."
    if len(report_frames) == 1:
        return report_frames[0]

    metric_columns = ["precision", "recall", "f1-score"]
    metric_stack = pd.concat(
        [frame[metric_columns] for frame in report_frames],
        keys=range(len(report_frames)),
    )
    mean_df = metric_stack.groupby(level=1).mean()
    std_df = metric_stack.groupby(level=1).std()

    support_stack = pd.concat(
        [frame[["support"]] for frame in report_frames],
        keys=range(len(report_frames)),
    )
    support_mean = support_stack.groupby(level=1).mean()["support"]
    support_std = support_stack.groupby(level=1).std()["support"].fillna(0.0)

    formatted_df = pd.DataFrame(index=report_frames[0].index)
    for column in metric_columns:
        formatted_df[column] = [
            f"{mean_df.at[label, column]:.3f} +/- {std_df.at[label, column]:.3f}"
            for label in report_frames[0].index
        ]
    formatted_df["support"] = [
        (
            str(int(round(support_mean.at[label])))
            if np.isclose(float(support_std.at[label]), 0.0)
            else f"{support_mean.at[label]:.1f} +/- {support_std.at[label]:.1f}"
        )
        for label in report_frames[0].index
    ]
    return formatted_df


def summarize_classification_report(
    y_true,
    y_pred_runs,
    *,
    class_order: list[str],
    labels=None,
) -> pd.DataFrame:
    if isinstance(y_pred_runs, np.ndarray) and y_pred_runs.ndim == 1:
        y_pred_runs = [y_pred_runs]
    report_frames = [
        classification_report_frame(y_true, y_pred, class_order=class_order, labels=labels)
        for y_pred in y_pred_runs
    ]
    return summarize_classification_report_frames(report_frames)


def print_classification_report_summary(
    y_true,
    y_pred_runs,
    *,
    class_order: list[str],
    labels=None,
) -> None:
    if isinstance(y_pred_runs, np.ndarray) and y_pred_runs.ndim == 1:
        y_pred_runs = [y_pred_runs]
    if len(y_pred_runs) == 1:
        print(
            classification_report(
                y_true,
                y_pred_runs[0],
                labels=(labels if labels is not None else np.arange(len(class_order))),
                target_names=class_order,
                digits=3,
                zero_division=0,
            )
        )
        return
    print(
        summarize_classification_report(
            y_true,
            y_pred_runs,
            class_order=class_order,
            labels=labels,
        ).to_string()
    )
