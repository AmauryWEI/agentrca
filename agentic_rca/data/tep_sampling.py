"""Shared sampling helpers for TEP validation windows."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd


DEFAULT_TEP_EVAL_LABEL_COLUMN = "label"
DEFAULT_TEP_GROUP_LABEL_COLUMN = "group_label"
DEFAULT_TEP_SPLIT_COLUMN = "split"
DEFAULT_TEP_RUN_IDENTITY_COLUMNS = ("file_key", "fault_number", "simulation_run")
DEFAULT_TEP_SOURCE_INDEX_COLUMN = "dataset_row_index"


def extract_tep_source_indices(metadata: pd.DataFrame) -> np.ndarray:
    if DEFAULT_TEP_SOURCE_INDEX_COLUMN in metadata.columns:
        return metadata[DEFAULT_TEP_SOURCE_INDEX_COLUMN].to_numpy(dtype=np.int64)
    if "index" in metadata.columns:
        return metadata["index"].to_numpy(dtype=np.int64)
    raise KeyError(
        "TEP metadata is missing both "
        f"'{DEFAULT_TEP_SOURCE_INDEX_COLUMN}' and 'index' source index columns."
    )


def resolve_sampling_config(
    *,
    normalized_split: str,
    default_max_windows: int,
    default_seed: int,
    default_strategy: str,
    max_windows: int | None,
    seed: int | None,
    strategy: str | None,
) -> tuple[int, int, str]:
    if normalized_split == "test":
        return (
            default_max_windows if max_windows is None else int(max_windows),
            default_seed if seed is None else int(seed),
            default_strategy if strategy is None else str(strategy),
        )

    return (
        0 if max_windows is None else int(max_windows),
        0 if seed is None else int(seed),
        "run_balanced" if strategy is None else str(strategy),
    )


def sample_run_balanced_rows(
    rows: pd.DataFrame,
    *,
    max_windows: int,
    seed: int,
    strategy: str = "run_balanced",
    run_identity_columns: tuple[str, ...] = DEFAULT_TEP_RUN_IDENTITY_COLUMNS,
    seed_namespace: str = "",
) -> pd.DataFrame:
    if max_windows <= 0 or len(rows) <= max_windows:
        return rows.reset_index(drop=True).copy()

    if strategy != "run_balanced":
        raise ValueError(f"Unsupported TEP validation sampling strategy: {strategy}")

    available_run_identity_columns = tuple(
        column for column in run_identity_columns if column in rows.columns
    )
    if not available_run_identity_columns:
        raise ValueError("No run identity columns are available for TEP sampling.")

    rng = random.Random(f"{seed}:{seed_namespace}")
    grouped_indices: dict[tuple[object, ...], list[int]] = {}
    for row_index, row in rows.iterrows():
        run_key = tuple(row[column] for column in available_run_identity_columns)
        grouped_indices.setdefault(run_key, []).append(int(row_index))

    run_keys = sorted(grouped_indices)
    rng.shuffle(run_keys)

    run_queues: dict[tuple[object, ...], list[int]] = {}
    start_index_by_row: dict[int, int] | None = None
    if "start_index" in rows.columns:
        start_index_by_row = rows["start_index"].astype(int).to_dict()
    for run_key in run_keys:
        queue = list(grouped_indices[run_key])
        if start_index_by_row is not None:
            queue.sort(key=start_index_by_row.__getitem__)
        rng.shuffle(queue)
        run_queues[run_key] = queue

    selected_indices: list[int] = []
    while len(selected_indices) < max_windows:
        made_progress = False
        for run_key in run_keys:
            queue = run_queues[run_key]
            if not queue:
                continue
            selected_indices.append(queue.pop())
            made_progress = True
            if len(selected_indices) >= max_windows:
                break
        if not made_progress:
            break

    return rows.loc[selected_indices].reset_index(drop=True).copy()


def sample_run_balanced_metadata_subset(
    metadata: pd.DataFrame,
    *,
    label_column: str = DEFAULT_TEP_EVAL_LABEL_COLUMN,
    raw_label_column: str | None = None,
    class_order: list[str] | None = None,
    max_windows_per_label: int,
    seed: int,
    strategy: str = "run_balanced",
    run_identity_columns: tuple[str, ...] = DEFAULT_TEP_RUN_IDENTITY_COLUMNS,
    source_index_column: str = DEFAULT_TEP_SOURCE_INDEX_COLUMN,
) -> pd.DataFrame:
    if raw_label_column is None:
        raw_label_column = label_column

    if max_windows_per_label <= 0:
        full_metadata = metadata.copy()
        if source_index_column not in full_metadata.columns:
            full_metadata = full_metadata.reset_index().rename(
                columns={"index": source_index_column}
            )
        return full_metadata.reset_index(drop=True)

    metadata_with_source_index = metadata.copy()
    if source_index_column not in metadata_with_source_index.columns:
        metadata_with_source_index = metadata_with_source_index.reset_index().rename(
            columns={"index": source_index_column}
        )
    metadata_with_source_index[label_column] = metadata_with_source_index[label_column].astype(str)
    metadata_with_source_index[raw_label_column] = metadata_with_source_index[
        raw_label_column
    ].astype(str)

    labels = class_order or sorted(
        metadata_with_source_index[label_column].unique().tolist()
    )
    parts: list[pd.DataFrame] = []
    for label in labels:
        class_rows = metadata_with_source_index[
            metadata_with_source_index[label_column] == label
        ].copy()
        if class_rows.empty:
            continue

        if raw_label_column == label_column:
            parts.append(
                sample_run_balanced_rows(
                    class_rows,
                    max_windows=max_windows_per_label,
                    seed=seed,
                    strategy=strategy,
                    run_identity_columns=run_identity_columns,
                    seed_namespace=f"{label_column}:{label}",
                )
            )
            continue

        raw_labels = sorted(class_rows[raw_label_column].unique().tolist())
        member_counts = {
            raw_label: int((class_rows[raw_label_column] == raw_label).sum())
            for raw_label in raw_labels
        }
        quotas = _balanced_member_quotas(
            member_counts=member_counts,
            total=max_windows_per_label,
        )
        member_parts: list[pd.DataFrame] = []
        for raw_label in raw_labels:
            member_quota = quotas[raw_label]
            if member_quota <= 0:
                continue
            member_rows = class_rows[class_rows[raw_label_column] == raw_label].copy()
            member_parts.append(
                sample_run_balanced_rows(
                    member_rows,
                    max_windows=member_quota,
                    seed=seed,
                    strategy=strategy,
                    run_identity_columns=run_identity_columns,
                    seed_namespace=f"{label_column}:{label}:{raw_label_column}:{raw_label}",
                )
            )
        if member_parts:
            parts.append(
                pd.concat(member_parts, ignore_index=True)
                .sample(frac=1.0, random_state=seed)
                .reset_index(drop=True)
            )

    if not parts:
        return metadata_with_source_index.iloc[0:0].copy()

    combined = pd.concat(parts, ignore_index=True)
    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def fault_rows_from_metadata(
    metadata: pd.DataFrame,
    *,
    fault_type: str,
    split: str,
    split_column: str = DEFAULT_TEP_SPLIT_COLUMN,
    raw_label_column: str = DEFAULT_TEP_EVAL_LABEL_COLUMN,
    grouped_label_column: str = DEFAULT_TEP_GROUP_LABEL_COLUMN,
) -> tuple[pd.DataFrame, str, str]:
    normalized_split = "test" if split == "validation" else split
    filtered = metadata
    if normalized_split != "all":
        filtered = filtered[filtered[split_column] == normalized_split]

    fault_lower = fault_type.lower()
    raw_rows = filtered[filtered[raw_label_column].astype(str).str.lower() == fault_lower].copy()
    if not raw_rows.empty:
        return raw_rows.reset_index(drop=True), raw_label_column, raw_label_column

    if grouped_label_column in filtered.columns:
        grouped_rows = filtered[
            filtered[grouped_label_column].astype(str).str.lower() == fault_lower
        ].copy()
        if not grouped_rows.empty:
            return grouped_rows.reset_index(drop=True), grouped_label_column, raw_label_column

    return filtered.iloc[0:0].copy(), raw_label_column, raw_label_column


def sampled_fault_rows_from_metadata(
    metadata: pd.DataFrame,
    *,
    fault_type: str,
    split: str,
    default_max_windows: int,
    default_seed: int,
    default_strategy: str,
    max_windows: int | None = None,
    seed: int | None = None,
    strategy: str | None = None,
    split_column: str = DEFAULT_TEP_SPLIT_COLUMN,
    raw_label_column: str = DEFAULT_TEP_EVAL_LABEL_COLUMN,
    grouped_label_column: str = DEFAULT_TEP_GROUP_LABEL_COLUMN,
) -> pd.DataFrame:
    rows, label_column, member_raw_label_column = fault_rows_from_metadata(
        metadata,
        fault_type=fault_type,
        split=split,
        split_column=split_column,
        raw_label_column=raw_label_column,
        grouped_label_column=grouped_label_column,
    )
    resolved_max_windows, resolved_seed, resolved_strategy = resolve_sampling_config(
        normalized_split="test" if split == "validation" else split,
        default_max_windows=default_max_windows,
        default_seed=default_seed,
        default_strategy=default_strategy,
        max_windows=max_windows,
        seed=seed,
        strategy=strategy,
    )
    return sample_run_balanced_metadata_subset(
        rows,
        label_column=label_column,
        raw_label_column=member_raw_label_column,
        class_order=[fault_type],
        max_windows_per_label=resolved_max_windows,
        seed=resolved_seed,
        strategy=resolved_strategy,
    )


def _balanced_member_quotas(
    *,
    member_counts: dict[str, int],
    total: int,
) -> dict[str, int]:
    active_members = [member for member, count in member_counts.items() if count > 0]
    quotas = {member: 0 for member in member_counts}
    if total <= 0 or not active_members:
        return quotas

    base_quota, remainder = divmod(total, len(active_members))
    for member in active_members:
        quotas[member] = min(base_quota, member_counts[member])

    leftover = total - sum(quotas.values())
    ordered_members = sorted(active_members)
    while leftover > 0:
        made_progress = False
        for member in ordered_members:
            if quotas[member] >= member_counts[member]:
                continue
            quotas[member] += 1
            leftover -= 1
            made_progress = True
            if leftover == 0:
                break
        if not made_progress:
            break

    return quotas
