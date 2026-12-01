"""Supervised LightGBM baseline on hand-crafted window features (PRONTO or TEP).

The model is evaluated on exactly the windows the agent is evaluated on for
``--agent-config`` (see ``agentic_rca.baselines.common``). The training data are the
dataset's labelled training windows of the same candidate labels.

Examples:
    uv run train-lightgbm --dataset PRONTO --repeats 5
    uv run train-lightgbm --dataset PRONTO --run-sensitivity
    uv run train-lightgbm --dataset TEP --run-sensitivity --train-sizes 10,25,50,200,1000,5000,10000,0
"""

from __future__ import annotations

import argparse
from collections import Counter

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from agentic_rca.baselines.common import (
    BASELINE_RESULTS_DIR,
    FIGURES_DIR,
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
from agentic_rca.baselines.features import feature_names, window_features


METHOD = "lightgbm"
DEFAULT_SENSITIVITY_SIZES = {
    "PRONTO": [2, 3, 4, 5, 10, 15, 20, 26, 40, 60, 80, 100, 0],  # windows per class, capped at the class size
    "TEP": [10, 25, 50, 200, 1000, 5000, 10000, 0],  # windows in total
}
DEFAULT_SENSITIVITY_REPEATS = {"PRONTO": 10, "TEP": 5}


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def featurize_in_chunks(windows: np.ndarray, *, add_frequency_features: bool, chunk_rows: int = 8192) -> np.ndarray:
    parts = [
        window_features(windows[start : start + chunk_rows], add_frequency_features=add_frequency_features)
        for start in range(0, len(windows), chunk_rows)
    ]
    return np.concatenate(parts, axis=0)


def featurize_tep_h5(
    windows_path: str,
    h5_indices: np.ndarray,
    *,
    columns: list[int],
    add_frequency_features: bool,
    chunk_rows: int = 16384,
    quiet: bool = False,
) -> np.ndarray:
    """Features of TEP training windows, read from the HDF5 file chunk by chunk."""
    parts = []
    starts = range(0, len(h5_indices), chunk_rows)
    if not quiet:
        from tqdm import tqdm

        starts = tqdm(starts, desc="TEP training features", ncols=120)
    for start in starts:
        chunk = read_h5_windows(windows_path, h5_indices[start : start + chunk_rows], quiet=True)
        parts.append(window_features(chunk[:, :, columns], add_frequency_features=add_frequency_features))
    return np.concatenate(parts, axis=0)


def build_data(eval_set: EvaluationSet, args) -> dict[str, object]:
    """Training features/labels and evaluation features, restricted to the agent's signals."""
    if eval_set.dataset_name == "PRONTO":
        signals = config_signal_names(eval_set.config)  # union of the enabled tools' signals
        add_frequency_features = not args.no_frequency_features
        columns = signal_indices(eval_set.dataset, signals)
        train_windows, train_metadata = pronto_training_windows(eval_set)
        X_train = featurize_in_chunks(train_windows[:, :, columns], add_frequency_features=add_frequency_features)
    else:
        # The TEP tools expose every process, analyzer and manipulated variable.
        spec = eval_set.dataset.get_spec()
        signals = [signal.name for signal in spec.signals]
        add_frequency_features = args.frequency_features
        columns = signal_indices(eval_set.dataset, signals)
        align_tep_eval_set_with_preprocessed(eval_set, args.preprocessed_dir)
        train_dataset, train_metadata = tep_training_metadata(eval_set, args.preprocessed_dir)
        X_train = featurize_tep_h5(
            train_dataset.windows_path,
            train_metadata["index"].to_numpy(),
            columns=columns,
            add_frequency_features=add_frequency_features,
            quiet=args.quiet,
        )
        train_dataset.close()
    X_eval = featurize_in_chunks(eval_set.windows[:, :, columns], add_frequency_features=add_frequency_features)
    y_train = train_metadata["true_label"].map(eval_set.label_to_id).to_numpy(dtype=np.int64)
    return {
        "signals": signals,
        "feature_names": feature_names(signals, add_frequency_features=add_frequency_features),
        "X_train": X_train,
        "y_train": y_train,
        "train_metadata": train_metadata,
        "X_eval": X_eval,
    }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def inverse_frequency_weights(labels: np.ndarray) -> np.ndarray:
    counts = Counter(labels.tolist())
    n_samples, n_classes = len(labels), len(counts)
    return np.array([n_samples / (n_classes * counts[label]) for label in labels], dtype=np.float64)


def tep_min_data_in_leaf(n_train: int, num_classes: int) -> int:
    """TEP leaf size: 20, lowered for small training sets so that trees can still split.

    With a fixed 20, a split needs >= 40 (bagged) windows, so models trained on fewer windows
    cannot split at all and predict a single class.
    """
    return min(20, max(2, n_train // (2 * num_classes)))


def lightgbm_params(dataset_name: str, num_classes: int, seed: int, n_train: int) -> dict[str, object]:
    """Fixed hyperparameters (not tuned on the evaluation set)."""
    if dataset_name == "PRONTO":  # small training set: shallow trees
        return {
            "objective": "multiclass",
            "num_class": num_classes,
            "num_iterations": 250,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_data_in_leaf": 5,
            "bagging_fraction": 0.9,
            "bagging_freq": 0,
            "feature_fraction": 0.8,
            "lambda_l1": 0.1,
            "lambda_l2": 1.0,
            "seed": seed,
            "verbosity": -1,
        }
    return {
        "objective": "multiclass",
        "num_class": num_classes,
        "metric": "multi_logloss",
        "num_iterations": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": tep_min_data_in_leaf(n_train, num_classes),
        "feature_fraction": 0.8,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "lambda_l1": 0.1,
        "lambda_l2": 1.0,
        "seed": seed,
        "verbosity": -1,
    }


def train_model(X: np.ndarray, y: np.ndarray, *, dataset_name: str, num_classes: int, seed: int, balanced: bool) -> lgb.Booster:
    weights = inverse_frequency_weights(y) if balanced else None
    train_set = lgb.Dataset(X, label=y, weight=weights, free_raw_data=True)
    return lgb.train(params=lightgbm_params(dataset_name, num_classes, seed, len(y)), train_set=train_set)


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------


def feature_importance_tables(model: lgb.Booster, names: list[str], class_order: list[str]) -> dict[str, pd.DataFrame]:
    overall = pd.DataFrame({"feature": names, "importance": model.feature_importance(importance_type="split")})
    overall["signal"] = overall["feature"].str.split("__").str[0]
    overall = overall.sort_values("importance", ascending=False).reset_index(drop=True)
    by_signal = overall.groupby("signal", as_index=False)["importance"].sum().sort_values("importance", ascending=False)

    # Multiclass boosters hold one tree per class per round, interleaved by class index.
    per_label = {label: np.zeros(len(names)) for label in class_order}

    def collect(node: dict, target: np.ndarray) -> None:
        if node.get("split_feature") is not None:
            target[node["split_feature"]] += 1.0
            collect(node["left_child"], target)
            collect(node["right_child"], target)

    for tree_idx, tree in enumerate(model.dump_model()["tree_info"]):
        collect(tree["tree_structure"], per_label[class_order[tree_idx % len(class_order)]])
    per_label_df = pd.concat(
        [pd.DataFrame({"label": label, "feature": names, "importance": values}) for label, values in per_label.items()],
        ignore_index=True,
    )
    per_label_df["signal"] = per_label_df["feature"].str.split("__").str[0]
    per_label_signal_df = (
        per_label_df.groupby(["label", "signal"], as_index=False)["importance"]
        .sum()
        .sort_values(["label", "importance"], ascending=[True, False])
    )
    return {
        "feature_importance": overall,
        "signal_importance": by_signal,
        "per_label_feature_importance": per_label_df,
        "per_label_signal_importance": per_label_signal_df,
    }


def plot_feature_importance(tables: dict[str, pd.DataFrame], *, dataset_name: str, top_features: int = 30, top_signals: int = 20):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    sns.barplot(data=tables["feature_importance"].head(top_features), x="importance", y="feature", color="steelblue", ax=axes[0])
    axes[0].set_title(f"Top {dataset_name} LightGBM features")
    axes[0].set_xlabel("Split importance")
    axes[0].set_ylabel("")
    sns.barplot(data=tables["signal_importance"].head(top_signals), x="importance", y="signal", color="indianred", ax=axes[1])
    axes[1].set_title(f"Top {dataset_name} signals")
    axes[1].set_xlabel("Aggregated split importance")
    axes[1].set_ylabel("")
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def select_training_rows(data: dict[str, object], eval_set: EvaluationSet, *, train_size: int, seed: int) -> np.ndarray:
    metadata: pd.DataFrame = data["train_metadata"]  # type: ignore[assignment]
    if eval_set.dataset_name == "PRONTO":
        return sample_balanced_indices(
            metadata["true_label"].tolist(),
            class_order=eval_set.class_order,
            samples_per_class=train_size,
            seed=seed,
        )
    indexed = metadata.assign(_row=np.arange(len(metadata)))
    sampled = sample_stratified_training_metadata(
        indexed,
        label_column="true_label",
        class_order=eval_set.class_order,
        total_windows=train_size,
        seed=seed,
    )
    return sampled["_row"].to_numpy(dtype=np.int64)


def run(args) -> int:
    dataset_name = args.dataset
    config_path = resolve_agent_config_path(dataset_name, args.agent_config)
    eval_set = load_agent_evaluation_set(config_path, expected_dataset=dataset_name)
    data = build_data(eval_set, args)
    if not args.quiet:
        print(eval_set.describe())
        print(f"Signals ({len(data['signals'])}): {data['signals']}")
        print(f"Training windows available: {len(data['y_train']):,}; features: {len(data['feature_names'])}")

    if args.run_sensitivity:
        train_sizes = parse_int_list(args.train_sizes) if args.train_sizes else DEFAULT_SENSITIVITY_SIZES[dataset_name]
        repeats = args.repeats if args.repeats is not None else DEFAULT_SENSITIVITY_REPEATS[dataset_name]
    else:
        train_sizes = parse_int_list(args.train_sizes) if args.train_sizes else [0]
        repeats = args.repeats if args.repeats is not None else 5
    full_train_x = max([size for size in train_sizes if size > 0], default=26) + 5

    weighting = "balanced" if not args.no_class_weights else "unweighted"
    base_dir = BASELINE_RESULTS_DIR / f"{METHOD}_{dataset_name.lower()}_{eval_set.config_tag}_{weighting}"
    eval_set.write_manifest(base_dir)
    results_csv = base_dir / "runs.csv"
    train_signature_all = frame_signature(data["train_metadata"]["window_id"], data["train_metadata"]["true_label"])

    for train_size in train_sizes:
        for repeat in range(repeats):
            seed = args.seed + repeat
            rows = select_training_rows(data, eval_set, train_size=train_size, seed=seed)
            X_train = data["X_train"][rows]
            y_train = data["y_train"][rows]
            model = train_model(
                X_train,
                y_train,
                dataset_name=dataset_name,
                num_classes=len(eval_set.class_order),
                seed=seed,
                balanced=not args.no_class_weights,
            )
            probabilities = model.predict(data["X_eval"])
            y_pred = probabilities.argmax(axis=1)
            size_tag = "all" if train_size == 0 else f"n{train_size}"
            output_dir = base_dir / "runs" / f"{size_tag}_seed{seed}"
            metrics_row = {
                "method": METHOD,
                "dataset": dataset_name,
                "agent_config": str(eval_set.config_path),
                "eval_set_signature": eval_set.signature,
                "train_set_signature": train_signature_all,
                "class_weighting": weighting,
                "min_data_in_leaf": int(model.params["min_data_in_leaf"]),
                "repeat": repeat,
                "seed": seed,
                "eval_windows_total": len(y_pred),
                **training_size_fields(
                    dataset_name=dataset_name,
                    train_size=train_size,
                    train_windows_used=len(rows),
                    full_train_x=full_train_x,
                ),
                **classification_metrics(eval_set.label_ids, y_pred),
                "output_dir": str(output_dir),
            }
            write_run_outputs(
                output_dir,
                eval_set=eval_set,
                y_pred=y_pred,
                confidence=probabilities.max(axis=1),
                metrics_row=metrics_row,
                title=f"{dataset_name} LightGBM ({size_tag}, seed {seed})",
                quiet=True,
            )
            upsert_results_row(results_csv, metrics_row, key_columns=("output_dir",))
            if not args.quiet:
                print(
                    f"train size {('All' if train_size == 0 else train_size)!s:>6}, seed {seed}: "
                    f"accuracy={metrics_row['accuracy']:.4f}, macro-F1={metrics_row['macro_f1']:.4f}"
                )

            if train_size == 0 and repeat == 0 and not args.no_feature_importance:
                tables = feature_importance_tables(model, data["feature_names"], eval_set.class_order)
                for name, table in tables.items():
                    table.to_csv(output_dir / f"{name}.csv", index=False)
                fig_paths = save_figure(
                    plot_feature_importance(tables, dataset_name=dataset_name),
                    FIGURES_DIR / f"{METHOD}_{dataset_name.lower()}_feature_importance",
                )
                if not args.quiet:
                    for path in fig_paths:
                        print(f"Figure: {path}")

    finalize_sensitivity(
        results_csv=results_csv,
        sensitivity_dir=base_dir,
        eval_set=eval_set,
        method_name="LightGBM",
        figure_name=f"{METHOD}_{dataset_name.lower()}_training_size_sensitivity",
        x_label="Training windows per class" if dataset_name == "PRONTO" else "Training windows",
        color="tab:blue",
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
    parser.add_argument("--repeats", type=int, default=None, help="Repeats per training size (default 5; sensitivity: PRONTO 10, TEP 5).")
    parser.add_argument(
        "--train-sizes",
        default=None,
        help="Comma-separated training sizes; 0 = full training set. PRONTO: windows per class (capped at the class size); TEP: windows in total.",
    )
    parser.add_argument("--run-sensitivity", action="store_true", help="Run the default training-size sensitivity grid.")
    parser.add_argument("--no-class-weights", action="store_true", help="Train without inverse-frequency sample weights.")
    parser.add_argument("--no-frequency-features", action="store_true", help="PRONTO only: drop the FFT band-energy features.")
    parser.add_argument("--frequency-features", action="store_true", help="TEP only: add the FFT band-energy features.")
    parser.add_argument("--no-feature-importance", action="store_true")
    parser.add_argument("--agent-top1", type=float, default=None, help="Agent top-1 accuracy drawn in the sensitivity figure.")
    parser.add_argument("--agent-top2", type=float, default=None, help="Agent top-2 accuracy drawn in the sensitivity figure.")
    parser.add_argument("--quiet", action="store_true")
    return parser


def cli_main() -> int:
    return run(build_arg_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(cli_main())
