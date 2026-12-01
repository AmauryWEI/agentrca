"""Supervised MiniRocket + RidgeClassifierCV baseline on raw windows (PRONTO or TEP).

The model is evaluated on exactly the windows the agent is evaluated on for
``--agent-config`` (see ``agentic_rca.baselines.common``). PRONTO uses the signals of
the agent's residual (autoencoder) tool; TEP uses all 52 variables.

To fit in memory on the full TEP training set, the MiniRocket kernels are fitted on the
first ``--batch-rows`` training windows, and the transformed features are streamed to a
temporary memory-mapped file that is deleted after the run.

Examples:
    uv run train-minirocket --dataset PRONTO --repeats 5
    uv run train-minirocket --dataset PRONTO --run-sensitivity
    uv run train-minirocket --dataset TEP --run-sensitivity
"""

from __future__ import annotations

import argparse
import os
import tempfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import LinAlgWarning
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler
from sktime.transformations.panel.rocket import MiniRocketMultivariate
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
    signal_indices,
    tep_training_metadata,
    training_size_fields,
    upsert_results_row,
    write_run_outputs,
)


METHOD = "minirocket"
DEFAULT_SENSITIVITY_SIZES = {
    "PRONTO": [2, 3, 4, 5, 10, 15, 20, 26, 40, 60, 80, 100, 0],  # windows per class, capped at the class size
    "TEP": [10, 25, 50, 200, 1000, 5000, 10000, 0],  # windows in total
}
DEFAULT_SENSITIVITY_REPEATS = {"PRONTO": 5, "TEP": 5}
DEFAULT_TRAIN_SIZE = {"PRONTO": 0, "TEP": 200_000}
# PRONTO: efficient leave-one-out ridge CV (works with 2 windows per class); TEP: 5-fold.
RIDGE_CV = {"PRONTO": None, "TEP": 5}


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
            windows, self.metadata = pronto_training_windows(eval_set)
            self._windows = windows[:, :, self.columns]
            self._h5_path = None
        else:
            self.signals = [signal.name for signal in eval_set.dataset.get_spec().signals]
            self.columns = signal_indices(eval_set.dataset, self.signals)
            align_tep_eval_set_with_preprocessed(eval_set, args.preprocessed_dir)
            train_dataset, self.metadata = tep_training_metadata(eval_set, args.preprocessed_dir)
            self._h5_path = train_dataset.windows_path
            train_dataset.close()
            self._windows = None
        self.signature = frame_signature(self.metadata["window_id"], self.metadata["true_label"])

    def sample(self, train_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Training windows (N, T, M) and label ids for one run."""
        label_to_id = self.eval_set.label_to_id
        if self.eval_set.dataset_name == "PRONTO":
            rows = sample_balanced_indices(
                self.metadata["true_label"].tolist(),
                class_order=self.eval_set.class_order,
                samples_per_class=train_size,
                seed=seed,
            )
            labels = self.metadata["true_label"].iloc[rows].map(label_to_id).to_numpy(dtype=np.int64)
            return self._windows[rows], labels
        sampled = sample_stratified_training_metadata(
            self.metadata,
            label_column="true_label",
            class_order=self.eval_set.class_order,
            total_windows=train_size,
            seed=seed,
        )
        windows = read_h5_windows(self._h5_path, sampled["index"].to_numpy(), desc="Loading TEP train windows", quiet=self.quiet)
        return windows[:, :, self.columns], sampled["true_label"].map(label_to_id).to_numpy(dtype=np.int64)

    def eval_windows(self) -> np.ndarray:
        return self.eval_set.windows[:, :, self.columns]


# ---------------------------------------------------------------------------
# MiniRocket pipeline
# ---------------------------------------------------------------------------


def channel_stats(windows: np.ndarray, batch_rows: int) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(windows.shape[-1])
    total_sq = np.zeros(windows.shape[-1])
    count = 0
    for start in range(0, len(windows), batch_rows):
        flat = windows[start : start + batch_rows].reshape(-1, windows.shape[-1]).astype(np.float64)
        total += flat.sum(axis=0)
        total_sq += np.square(flat).sum(axis=0)
        count += flat.shape[0]
    mean = total / count
    std = np.sqrt(np.clip(total_sq / count - mean**2, 1e-6, None))
    return mean.astype(np.float32), std.astype(np.float32)


def to_panel(windows: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardise per channel and convert (N, T, M) to sktime's (N, M, T)."""
    scaled = (windows - mean[None, None, :]) / std[None, None, :]
    return np.ascontiguousarray(scaled.transpose(0, 2, 1), dtype=np.float32)


def as_array(features) -> np.ndarray:
    if isinstance(features, pd.DataFrame):
        return features.to_numpy(dtype=np.float32, copy=False)
    return np.asarray(features, dtype=np.float32)


def train_and_predict(
    train_windows: np.ndarray,
    y_train: np.ndarray,
    eval_windows: np.ndarray,
    *,
    dataset_name: str,
    num_kernels: int,
    seed: int,
    batch_rows: int,
    n_jobs: int,
    scratch_dir: Path,
    quiet: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    mean, std = channel_stats(train_windows, batch_rows)
    transformer = MiniRocketMultivariate(num_kernels=num_kernels, random_state=seed, n_jobs=n_jobs)

    X_train = None
    starts = range(0, len(train_windows), batch_rows)
    if not quiet and len(train_windows) > batch_rows:
        starts = tqdm(starts, desc="MiniRocket transform (train)", ncols=120)
    for start in starts:
        panel = to_panel(train_windows[start : start + batch_rows], mean, std)
        if X_train is None:
            # Kernels and bias quantiles are fitted on the first batch only (memory).
            features = as_array(transformer.fit_transform(panel))
            X_train = np.lib.format.open_memmap(
                scratch_dir / "X_train.npy", mode="w+", dtype=np.float32, shape=(len(train_windows), features.shape[1])
            )
        else:
            features = as_array(transformer.transform(panel))
        X_train[start : start + len(features)] = features
    X_eval = as_array(transformer.transform(to_panel(eval_windows, mean, std)))

    scaler = StandardScaler(with_mean=False)
    for start in range(0, len(X_train), batch_rows):
        scaler.partial_fit(X_train[start : start + batch_rows])
    for start in range(0, len(X_train), batch_rows):
        X_train[start : start + batch_rows] = scaler.transform(X_train[start : start + batch_rows])
    X_train.flush()
    X_eval = scaler.transform(X_eval).astype(np.float32, copy=False)

    cv = RIDGE_CV[dataset_name]
    if cv is not None and np.bincount(y_train).min(initial=len(y_train)) < cv:
        # Stratified k-fold needs k windows per class; fall back to efficient leave-one-out.
        cv = None
    classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10), class_weight="balanced", cv=cv)
    with warnings.catch_warnings():
        # The dual solve for the smallest alphas is ill-conditioned when windows < features;
        # CV discards those alphas, and the chosen alpha is recorded as ``ridge_alpha``.
        warnings.simplefilter("ignore", LinAlgWarning)
        classifier.fit(X_train, y_train)
    del X_train

    y_pred = classifier.predict(X_eval)
    scores = classifier.decision_function(X_eval)
    confidence = np.abs(scores) if scores.ndim == 1 else scores.max(axis=1)
    artifact = {
        "transformer": transformer,
        "channel_mean": mean,
        "channel_std": std,
        "scaler": scaler,
        "classifier": classifier,
        "num_kernels": num_kernels,
        "ridge_cv": "loo" if cv is None else f"{cv}fold",
    }
    return y_pred, confidence, artifact


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(args) -> int:
    dataset_name = args.dataset
    config_path = resolve_agent_config_path(dataset_name, args.agent_config)
    eval_set = load_agent_evaluation_set(config_path, expected_dataset=dataset_name)
    pool = TrainingPool(eval_set, args)
    eval_windows = pool.eval_windows()
    if not args.quiet:
        print(eval_set.describe())
        print(f"Signals ({len(pool.signals)}): {pool.signals}")
        print(f"Training windows available: {len(pool.metadata):,}")

    if args.run_sensitivity:
        train_sizes = parse_int_list(args.train_sizes) if args.train_sizes else DEFAULT_SENSITIVITY_SIZES[dataset_name]
        repeats = args.repeats if args.repeats is not None else DEFAULT_SENSITIVITY_REPEATS[dataset_name]
    else:
        train_sizes = parse_int_list(args.train_sizes) if args.train_sizes else [DEFAULT_TRAIN_SIZE[dataset_name]]
        repeats = args.repeats if args.repeats is not None else 1
    full_train_x = max([size for size in train_sizes if size > 0], default=26) + 5

    base_dir = BASELINE_RESULTS_DIR / f"{METHOD}_{dataset_name.lower()}_{eval_set.config_tag}_k{args.num_kernels}"
    eval_set.write_manifest(base_dir)
    results_csv = base_dir / "runs.csv"

    for train_size in train_sizes:
        for repeat in range(repeats):
            seed = args.seed + repeat
            size_tag = "all" if train_size == 0 else f"n{train_size}"
            output_dir = base_dir / "runs" / f"{size_tag}_seed{seed}"
            output_dir.mkdir(parents=True, exist_ok=True)
            train_windows, y_train = pool.sample(train_size, seed)
            with tempfile.TemporaryDirectory(dir=output_dir, prefix="feature_cache_") as scratch:
                y_pred, confidence, artifact = train_and_predict(
                    train_windows,
                    y_train,
                    eval_windows,
                    dataset_name=dataset_name,
                    num_kernels=args.num_kernels,
                    seed=seed,
                    batch_rows=args.batch_rows,
                    n_jobs=args.n_jobs,
                    scratch_dir=Path(scratch),
                    quiet=args.quiet,
                )
            if args.save_model:
                joblib.dump({**artifact, "class_order": eval_set.class_order, "signals": pool.signals}, output_dir / "model.joblib")

            metrics_row = {
                "method": METHOD,
                "dataset": dataset_name,
                "agent_config": str(eval_set.config_path),
                "eval_set_signature": eval_set.signature,
                "train_set_signature": pool.signature,
                "num_kernels": args.num_kernels,
                "ridge_alpha": float(artifact["classifier"].alpha_),
                "ridge_cv": artifact["ridge_cv"],
                "repeat": repeat,
                "seed": seed,
                "eval_windows_total": len(y_pred),
                **training_size_fields(
                    dataset_name=dataset_name,
                    train_size=train_size,
                    train_windows_used=len(y_train),
                    full_train_x=full_train_x,
                ),
                **classification_metrics(eval_set.label_ids, y_pred),
                "output_dir": str(output_dir),
            }
            write_run_outputs(
                output_dir,
                eval_set=eval_set,
                y_pred=y_pred,
                confidence=confidence,
                metrics_row=metrics_row,
                title=f"{dataset_name} MiniRocket + RidgeClassifierCV ({size_tag}, seed {seed})",
                quiet=True,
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
        method_name="MiniRocket + Ridge",
        figure_name=f"{METHOD}_{dataset_name.lower()}_training_size_sensitivity",
        x_label="Training windows per class" if dataset_name == "PRONTO" else "Training windows",
        color="tab:red",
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
        help="Comma-separated training sizes; 0 = full training set. PRONTO: windows per class (capped at the class size) "
        "(default 0); TEP: windows in total (default 200000).",
    )
    parser.add_argument("--run-sensitivity", action="store_true", help="Run the default training-size sensitivity grid.")
    parser.add_argument("--num-kernels", type=int, default=10_000)
    parser.add_argument("--batch-rows", type=int, default=4096, help="Windows per transform batch; kernels are fitted on the first batch.")
    parser.add_argument("--n-jobs", type=int, default=max(1, min(os.cpu_count() or 1, 67)))
    parser.add_argument("--save-model", action="store_true", help="Save the fitted transformer, scaler and classifier per run.")
    parser.add_argument("--agent-top1", type=float, default=None, help="Agent top-1 accuracy drawn in the sensitivity figure.")
    parser.add_argument("--agent-top2", type=float, default=None, help="Agent top-2 accuracy drawn in the sensitivity figure.")
    parser.add_argument("--quiet", action="store_true")
    return parser


def cli_main() -> int:
    return run(build_arg_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(cli_main())
