import argparse
import os

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

from agentic_rca.data import TEPDataset
from agentic_rca.data.tep_preprocessed import tep_preprocessed_dir, tep_preprocessed_paths


def _append_chunk(dataset, chunk: np.ndarray) -> None:
    if len(chunk) == 0:
        return
    current_size = dataset.shape[0]
    dataset.resize(current_size + len(chunk), axis=0)
    dataset[current_size : current_size + len(chunk)] = chunk


def _group_records_by_file_and_run(records) -> dict[str, dict[tuple[int, int], list]]:
    grouped_records: dict[str, dict[tuple[int, int], list]] = {}
    for record in records:
        grouped_records.setdefault(record.file_key, {}).setdefault(
            (record.source_fault_number, record.simulation_run), []
        ).append(record)
    return grouped_records


def preprocess_tep_dataset(
    window_size: int = 20,
    stride: int = 20,
    output_dir: str | None = None,
    data_dir: str | None = None,
    chunk_size: int = 512,
    compression: str | None = "lzf",
    overwrite: bool = False,
    quiet: bool = False,
) -> tuple[str, str]:
    dataset = (
        TEPDataset(window_size=window_size, stride=stride, data_dir=data_dir)
        if data_dir is not None
        else TEPDataset(window_size=window_size, stride=stride)
    )
    windows_path, metadata_path = tep_preprocessed_paths(
        window_size=window_size,
        stride=stride,
        root_dir=output_dir,
    )
    dataset_dir = os.path.dirname(windows_path)
    os.makedirs(dataset_dir, exist_ok=True)

    if not overwrite:
        for path in (windows_path, metadata_path):
            if os.path.exists(path):
                raise RuntimeError(
                    f"Refusing to overwrite existing artifact: {path}. Use --overwrite."
                )

    record_lookup = {
        (
            record.file_key,
            record.source_fault_number,
            record.simulation_run,
            record.start_index,
        ): record.window_id
        for record in dataset._records
    }

    records = dataset._records
    records_by_file_and_run = _group_records_by_file_and_run(records)
    num_features = len(dataset.feature_cols)
    metadata_rows: list[dict[str, object]] = []
    windows_chunk: list[np.ndarray] = []
    context_windows_chunk: list[np.ndarray] = []
    next_index = 0

    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(windows_path, "w") as h5_file:
        windows_ds = h5_file.create_dataset(
            "windows",
            shape=(0, window_size, num_features),
            maxshape=(None, window_size, num_features),
            chunks=(chunk_size, window_size, num_features),
            compression=compression,
            dtype="float32",
        )
        context_ds = h5_file.create_dataset(
            "context_windows",
            shape=(0, window_size, num_features),
            maxshape=(None, window_size, num_features),
            chunks=(chunk_size, window_size, num_features),
            compression=compression,
            dtype="float32",
        )
        h5_file.create_dataset(
            "signal_names",
            data=np.array(dataset.feature_cols, dtype=object),
            dtype=string_dtype,
        )
        h5_file.attrs["dataset_name"] = "TEP"
        h5_file.attrs["window_size"] = window_size
        h5_file.attrs["stride"] = stride
        h5_file.attrs["num_features"] = num_features

        progress = None
        if not quiet:
            progress = tqdm(
                total=len(records),
                desc="Preprocessing TEP",
                unit="window",
                ncols=120,
            )

        for file_key, run_records in records_by_file_and_run.items():
            frame = dataset._load_frame(file_key)
            for (source_fault_number, simulation_run), run_record_list in run_records.items():
                run_frame = frame[
                    (frame["faultNumber"] == source_fault_number)
                    & (frame["simulationRun"] == simulation_run)
                ]
                run_values = run_frame[dataset.feature_cols].to_numpy(dtype="float32")

                for record in run_record_list:
                    start_index = int(record.start_index)
                    context_start_index = int(dataset._context_start_index(record))
                    context_window_id = record_lookup[
                        (
                            record.file_key,
                            record.source_fault_number,
                            record.simulation_run,
                            context_start_index,
                        )
                    ]

                    windows_chunk.append(
                        run_values[start_index : start_index + window_size]
                    )
                    context_windows_chunk.append(
                        run_values[
                            context_start_index : context_start_index + window_size
                        ]
                    )
                    metadata_rows.append(
                        {
                            "index": next_index,
                            "split": record.split,
                            "label": record.fault_label,
                            "group_label": dataset.map_fault_label(
                                record.fault_label, enable_fault_grouping=True
                            ),
                            "fault_number": int(record.source_fault_number),
                            "simulation_run": int(record.simulation_run),
                            "start_index": start_index,
                            "window_id": record.window_id,
                            "file_key": record.file_key,
                            "context_start_index": context_start_index,
                            "context_window_id": context_window_id,
                        }
                    )
                    next_index += 1

                    if len(windows_chunk) >= chunk_size:
                        _append_chunk(windows_ds, np.stack(windows_chunk))
                        _append_chunk(context_ds, np.stack(context_windows_chunk))
                        windows_chunk.clear()
                        context_windows_chunk.clear()

                    if progress is not None:
                        progress.update(1)

        if windows_chunk:
            _append_chunk(windows_ds, np.stack(windows_chunk))
            _append_chunk(context_ds, np.stack(context_windows_chunk))

        if progress is not None:
            progress.close()

    metadata = pd.DataFrame(metadata_rows)
    metadata.to_parquet(metadata_path, index=False)
    return windows_path, metadata_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Preprocess the raw TEP dataset into HDF5 windows and parquet metadata."
    )
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--window-stride", type=int, default=20)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Directory where windows.h5 and metadata.parquet will be written. "
            "Defaults to data/TEP/preprocessed/w{window_size}_s{window_stride}."
        ),
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument(
        "--compression",
        type=str,
        choices=["lzf", "gzip", "none"],
        default="lzf",
    )
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--quiet", action="store_true", default=False)
    args = parser.parse_args()

    compression = None if args.compression == "none" else args.compression
    output_dir = args.output_dir or tep_preprocessed_dir(
        window_size=args.window_size,
        stride=args.window_stride,
    )
    windows_path, metadata_path = preprocess_tep_dataset(
        window_size=args.window_size,
        stride=args.window_stride,
        output_dir=output_dir,
        data_dir=args.data_dir,
        chunk_size=args.chunk_size,
        compression=compression,
        overwrite=args.overwrite,
        quiet=args.quiet,
    )
    if not args.quiet:
        print(f"Wrote HDF5 windows to {windows_path}")
        print(f"Wrote metadata to {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
