"""Classes related to the Tennessee Eastman Process (TEP) dataset."""

from dataclasses import dataclass
from enum import IntEnum
import os
from pathlib import Path
import threading

import numpy as np
import torch
import pandas as pd

from .base import WindowDataset
from .specs import DatasetCapabilities, DatasetSpec, FaultGroupSpec, SignalSpec
from .tep_sampling import fault_rows_from_metadata, sampled_fault_rows_from_metadata


PACKAGE_BASE = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = os.path.join(PACKAGE_BASE, "..", "data", "TEP")
NORMAL_LABEL = "Normal"
NUM_SIMULATION_RUNS = 500
TRAINING_RUN_LENGTH = 500
TESTING_RUN_LENGTH = 960
NUM_FAULTS = 20
# First faulty sample (1-based) in each faulty file of the Rieth et al. (2017) TEP dataset:
# faults are introduced after 1 h (sample 21) in training runs and after 8 h (sample 161) in testing runs.
FAULT_ONSET_SAMPLE_TRAIN = 21
FAULT_ONSET_SAMPLE_TEST = 161
TEP_OPERATING_CONTEXT_SIGNAL_NAMES = (
    "DFeedFlowSetpoint",
    "EFeedFlowSetpoint",
    "AFeedFlowSetpoint",
    "AAndCFeedFlowSetpoint",
    "ReactorCoolingWaterFlowSetpoint",
    "CondenserCoolingWaterFlowSetpoint",
)


TEP_SIGNAL_DEFINITIONS = (
    ("AFeed", "xmeas_1", "A feed (stream 1)", "kscmh", "process"),
    ("DFeed", "xmeas_2", "D feed (stream 2)", "kg/h", "process"),
    ("EFeed", "xmeas_3", "E feed (stream 3)", "kg/h", "process"),
    ("AAndCFeed", "xmeas_4", "A and C feed (stream 4)", "kscmh", "process"),
    ("RecycleFlow", "xmeas_5", "Recycle flow (stream 8)", "kscmh", "process"),
    ("ReactorFeedRate", "xmeas_6", "Reactor feed rate (stream 6)", "kscmh", "process"),
    ("ReactorPressure", "xmeas_7", "Reactor pressure", "kPa gauge", "process"),
    ("ReactorLevel", "xmeas_8", "Reactor level", "%", "process"),
    ("ReactorTemperature", "xmeas_9", "Reactor temperature", "degC", "process"),
    ("PurgeRate", "xmeas_10", "Purge rate (stream 9)", "kscmh", "process"),
    (
        "ProductSeparatorTemperature",
        "xmeas_11",
        "Product separator temperature",
        "degC",
        "process",
    ),
    ("ProductSeparatorLevel", "xmeas_12", "Product separator level", "%", "process"),
    (
        "ProductSeparatorPressure",
        "xmeas_13",
        "Product separator pressure",
        "kPa gauge",
        "process",
    ),
    (
        "ProductSeparatorUnderflow",
        "xmeas_14",
        "Product separator underflow (stream 10)",
        "m3/h",
        "process",
    ),
    ("StripperLevel", "xmeas_15", "Stripper level", "%", "process"),
    ("StripperPressure", "xmeas_16", "Stripper pressure", "kPa gauge", "process"),
    (
        "StripperUnderflow",
        "xmeas_17",
        "Stripper underflow (stream 11)",
        "m3/h",
        "process",
    ),
    ("StripperTemperature", "xmeas_18", "Stripper temperature", "degC", "process"),
    ("StripperSteamFlow", "xmeas_19", "Stripper steam flow", "kg/h", "process"),
    ("CompressorWork", "xmeas_20", "Compressor work", "kW", "process"),
    (
        "ReactorCoolingWaterOutletTemperature",
        "xmeas_21",
        "Reactor cooling water outlet temperature",
        "degC",
        "process",
    ),
    (
        "SeparatorCoolingWaterOutletTemperature",
        "xmeas_22",
        "Separator cooling water outlet temperature",
        "degC",
        "process",
    ),
    (
        "ReactorFeedAComposition",
        "xmeas_23",
        "Reactor feed A composition (stream 6)",
        "mol%",
        "analyzer",
    ),
    (
        "ReactorFeedBComposition",
        "xmeas_24",
        "Reactor feed B composition (stream 6)",
        "mol%",
        "analyzer",
    ),
    (
        "ReactorFeedCComposition",
        "xmeas_25",
        "Reactor feed C composition (stream 6)",
        "mol%",
        "analyzer",
    ),
    (
        "ReactorFeedDComposition",
        "xmeas_26",
        "Reactor feed D composition (stream 6)",
        "mol%",
        "analyzer",
    ),
    (
        "ReactorFeedEComposition",
        "xmeas_27",
        "Reactor feed E composition (stream 6)",
        "mol%",
        "analyzer",
    ),
    (
        "ReactorFeedFComposition",
        "xmeas_28",
        "Reactor feed F composition (stream 6)",
        "mol%",
        "analyzer",
    ),
    ("PurgeAComposition", "xmeas_29", "Purge A composition (stream 9)", "mol%", "analyzer"),
    ("PurgeBComposition", "xmeas_30", "Purge B composition (stream 9)", "mol%", "analyzer"),
    ("PurgeCComposition", "xmeas_31", "Purge C composition (stream 9)", "mol%", "analyzer"),
    ("PurgeDComposition", "xmeas_32", "Purge D composition (stream 9)", "mol%", "analyzer"),
    ("PurgeEComposition", "xmeas_33", "Purge E composition (stream 9)", "mol%", "analyzer"),
    ("PurgeFComposition", "xmeas_34", "Purge F composition (stream 9)", "mol%", "analyzer"),
    ("PurgeGComposition", "xmeas_35", "Purge G composition (stream 9)", "mol%", "analyzer"),
    ("PurgeHComposition", "xmeas_36", "Purge H composition (stream 9)", "mol%", "analyzer"),
    ("ProductDComposition", "xmeas_37", "Product D composition (stream 11)", "mol%", "analyzer"),
    ("ProductEComposition", "xmeas_38", "Product E composition (stream 11)", "mol%", "analyzer"),
    ("ProductFComposition", "xmeas_39", "Product F composition (stream 11)", "mol%", "analyzer"),
    ("ProductGComposition", "xmeas_40", "Product G composition (stream 11)", "mol%", "analyzer"),
    ("ProductHComposition", "xmeas_41", "Product H composition (stream 11)", "mol%", "analyzer"),
    ("DFeedFlowSetpoint", "xmv_1", "D feed flow setpoint", "%", "manipulated"),
    ("EFeedFlowSetpoint", "xmv_2", "E feed flow setpoint", "%", "manipulated"),
    ("AFeedFlowSetpoint", "xmv_3", "A feed flow setpoint", "%", "manipulated"),
    ("AAndCFeedFlowSetpoint", "xmv_4", "A and C feed flow setpoint", "%", "manipulated"),
    ("CompressorRecycleValve", "xmv_5", "Compressor recycle valve", "%", "manipulated"),
    ("PurgeValve", "xmv_6", "Purge valve", "%", "manipulated"),
    (
        "ProductSeparatorPotLiquidFlowCommand",
        "xmv_7",
        "Product separator pot liquid flow command",
        "%",
        "manipulated",
    ),
    (
        "StripperLiquidProductFlowCommand",
        "xmv_8",
        "Stripper liquid product flow command",
        "%",
        "manipulated",
    ),
    ("StripperSteamValve", "xmv_9", "Stripper steam valve", "%", "manipulated"),
    (
        "ReactorCoolingWaterFlowSetpoint",
        "xmv_10",
        "Reactor cooling water flow setpoint",
        "%",
        "manipulated",
    ),
    (
        "CondenserCoolingWaterFlowSetpoint",
        "xmv_11",
        "Condenser cooling water flow setpoint",
        "%",
        "manipulated",
    ),
)

TEPVariables = IntEnum(
    "TEPVariables",
    {name: idx for idx, (name, *_rest) in enumerate(TEP_SIGNAL_DEFINITIONS)},
)

# Descriptive names of the TEP faults (Downs & Vogel, 1993, IDV(1)-IDV(20)). The agent sees
# and submits these names; "Fault XX" labels are only used internally and for evaluation.
TEP_FAULT_NAMES = {
    "Fault 01": "A/C Feed Ratio Disturbance",
    "Fault 02": "B Composition Disturbance",
    "Fault 03": "D Feed Temperature Disturbance",
    "Fault 04": "Reactor Cooling Water Temperature Disturbance",
    "Fault 05": "Condenser Cooling Water Temperature Disturbance",
    "Fault 06": "A Feed Loss Disturbance",
    "Fault 07": "C Header Pressure / Availability Disturbance",
    "Fault 08": "Stream-4 Feed Composition Variation",
    "Fault 09": "D Feed Temperature Variation",
    "Fault 10": "C Feed Temperature Variation",
    "Fault 11": "Reactor Cooling Water Temperature Variation",
    "Fault 12": "Condenser Cooling Water Temperature Variation",
    "Fault 13": "Reaction Kinetics Disturbance",
    "Fault 14": "Reactor Cooling Water Valve Sticking",
    "Fault 15": "Condenser Cooling Water Valve Sticking",
    **{f"Fault {idx:02d}": f"Unknown Process Disturbance {idx:02d}" for idx in range(16, 21)},
}

TEP_SPEC = DatasetSpec(
    dataset_name="TEP",
    signal_enum=TEPVariables,
    sample_period_seconds=180,
    signals=tuple(
        SignalSpec(
            name=name,
            index=idx,
            display_name=display_name,
            source_column=source_column,
            unit=unit,
            role=role,
        )
        for idx, (name, source_column, display_name, unit, role) in enumerate(
            TEP_SIGNAL_DEFINITIONS
        )
    ),
    capabilities=DatasetCapabilities(
        supports_condition_matching=False,
        supports_digital_twin=False,
        supports_reference_docs=False,
    ),
    fault_groups=(
        FaultGroupSpec(
            name="A/C Feed Ratio Disturbance",
            members=("Fault 01",),
        ),
        FaultGroupSpec(
            name="B Composition Disturbance",
            members=("Fault 02",),
        ),
        FaultGroupSpec(
            name="D Feed Temperature Disturbance",
            members=("Fault 03", "Fault 09"),
        ),
        FaultGroupSpec(
            name="Reactor Cooling Water Temperature Disturbance",
            members=("Fault 04", "Fault 11"),
        ),
        FaultGroupSpec(
            name="Condenser Cooling Water Temperature Disturbance",
            members=("Fault 05", "Fault 12"),
        ),
        FaultGroupSpec(
            name="A Feed Loss Disturbance",
            members=("Fault 06",),
        ),
        FaultGroupSpec(
            name="C Header Pressure / Availability Disturbance",
            members=("Fault 07",),
        ),
        FaultGroupSpec(
            name="Stream-4 Feed Composition Variation",
            members=("Fault 08",),
        ),
        FaultGroupSpec(
            name="C Feed Temperature Disturbance",
            members=("Fault 10",),
        ),
        FaultGroupSpec(
            name="Reaction Kinetics Disturbance",
            members=("Fault 13",),
        ),
        FaultGroupSpec(
            name="Reactor Cooling Water Valve Sticking",
            members=("Fault 14",),
        ),
        FaultGroupSpec(
            name="Condenser Cooling Water Valve Sticking",
            members=("Fault 15",),
        ),
        FaultGroupSpec(
            name="Unknown / Unsupported Process Disturbance",
            members=("Fault 16", "Fault 17", "Fault 18", "Fault 19", "Fault 20"),
        ),
    ),
    fault_names=TEP_FAULT_NAMES,
)

TEP_DIFFICULT_FAULT_LABELS = ("Fault 03", "Fault 09", "Fault 15")
TEP_UNKNOWN_FAULT_LABELS = tuple(f"Fault {idx:02d}" for idx in range(16, 21))


def _dedupe_labels(labels: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for label in labels:
        lowered = label.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        deduped.append(label)
    return deduped


def tep_excluded_diagnosis_labels(
    *,
    label_mode: str = "label",
    exclude_unknown_faults: bool = False,
    exclude_difficult_faults: bool = False,
) -> list[str]:
    raw_labels: list[str] = []
    if exclude_difficult_faults:
        raw_labels.extend(TEP_DIFFICULT_FAULT_LABELS)
    if exclude_unknown_faults:
        raw_labels.extend(TEP_UNKNOWN_FAULT_LABELS)

    if label_mode == "group_label":
        return _dedupe_labels([TEP_SPEC.map_fault_label(label) for label in raw_labels])
    return _dedupe_labels(raw_labels)


def tep_class_order(
    label_mode: str = "label",
    *,
    exclude_unknown_faults: bool = False,
    exclude_difficult_faults: bool = False,
) -> list[str]:
    if label_mode == "group_label":
        labels = ["Normal", *TEP_SPEC.fault_group_names]
    else:
        labels = ["Normal", *[f"Fault {idx:02d}" for idx in range(1, NUM_FAULTS + 1)]]

    excluded = {
        label.lower()
        for label in tep_excluded_diagnosis_labels(
            label_mode=label_mode,
            exclude_unknown_faults=exclude_unknown_faults,
            exclude_difficult_faults=exclude_difficult_faults,
        )
    }
    if not excluded:
        return labels
    return [label for label in labels if label.lower() not in excluded]


@dataclass(frozen=True)
class TEPWindowRecord:
    split: str
    file_key: str
    source_fault_number: int
    fault_label: str
    simulation_run: int
    start_index: int
    window_id: str


class TEPDataset(WindowDataset):
    """Window-based access to the TEP dataset using lazy file loading."""

    _FRAME_CACHE: dict[tuple[str, str], pd.DataFrame] = {}
    _FRAME_CACHE_LOCK = threading.Lock()
    # Per-run feature arrays, so window extraction is a slice instead of a full-frame scan.
    _RUN_VALUES_CACHE: dict[tuple, dict[tuple[int, int], np.ndarray]] = {}
    _RUN_VALUES_CACHE_LOCK = threading.Lock()

    _FILE_SPECS = {
        "train_normal": {
            "filename": "TEP_FaultFree_Training.RData",
            "object_name": "fault_free_training",
            "split": "train",
            "source_fault_numbers": (0,),
            "run_length": TRAINING_RUN_LENGTH,
        },
        "train_faulty": {
            "filename": "TEP_Faulty_Training.RData",
            "object_name": "faulty_training",
            "split": "train",
            "source_fault_numbers": tuple(range(1, NUM_FAULTS + 1)),
            "run_length": TRAINING_RUN_LENGTH,
            "fault_onset_sample": FAULT_ONSET_SAMPLE_TRAIN,
        },
        "test_normal": {
            "filename": "TEP_FaultFree_Testing.RData",
            "object_name": "fault_free_testing",
            "split": "test",
            "source_fault_numbers": (0,),
            "run_length": TESTING_RUN_LENGTH,
        },
        "test_faulty": {
            "filename": "TEP_Faulty_Testing.RData",
            "object_name": "faulty_testing",
            "split": "test",
            "source_fault_numbers": tuple(range(1, NUM_FAULTS + 1)),
            "run_length": TESTING_RUN_LENGTH,
            "fault_onset_sample": FAULT_ONSET_SAMPLE_TEST,
        },
    }

    def __init__(
        self,
        window_size: int = 20,
        stride: int = 5,
        data_dir: str = DEFAULT_DATA_DIR,
        validation_windows_per_label: int = 0,
        validation_sampling_seed: int = 0,
        validation_sampling_strategy: str = "run_balanced",
    ):
        self.window_size = window_size
        self.stride = stride
        self.data_dir = data_dir
        self.validation_windows_per_label = int(validation_windows_per_label)
        self.validation_sampling_seed = int(validation_sampling_seed)
        self.validation_sampling_strategy = str(validation_sampling_strategy)
        self.feature_cols = [
            signal.source_column or signal.name for signal in TEP_SPEC.signals
        ]
        signal_specs = TEP_SPEC.signal_specs_by_name
        self.context_signals = tuple(
            signal_specs[signal_name]
            for signal_name in TEP_OPERATING_CONTEXT_SIGNAL_NAMES
        )
        self._records = self._build_index()
        self._records_by_id = {record.window_id: record for record in self._records}
        self.metadata = self._build_metadata()

    def get_spec(self) -> DatasetSpec:
        return TEP_SPEC

    def _record_for_window_id(self, window_id: str) -> TEPWindowRecord:
        try:
            return self._records_by_id[window_id]
        except KeyError as exc:
            raise ValueError(f"Window ID '{window_id}' not found.") from exc

    def _normalize_split(self, split: str) -> str:
        if split == "validation":
            return "test"
        return split

    def _window_fault_label(
        self, file_key: str, source_fault_number: int, start_index: int
    ) -> str | None:
        if source_fault_number == 0:
            return NORMAL_LABEL

        onset_sample = int(self._FILE_SPECS[file_key]["fault_onset_sample"])
        start_sample = start_index + 1
        end_sample = start_sample + self.window_size - 1
        if end_sample < onset_sample:
            return NORMAL_LABEL
        if start_sample >= onset_sample:
            return self._fault_label(source_fault_number)
        return None

    def _build_index(self) -> list[TEPWindowRecord]:
        for file_spec in self._FILE_SPECS.values():
            file_path = os.path.join(self.data_dir, file_spec["filename"])
            if not os.path.isfile(file_path):
                raise RuntimeError(f"Dataset file {file_path} does not exist.")

        records: list[TEPWindowRecord] = []
        for file_key, file_spec in self._FILE_SPECS.items():
            split = str(file_spec["split"])
            run_length = int(file_spec["run_length"])
            if run_length < self.window_size:
                continue

            start_indices = range(0, run_length - self.window_size + 1, self.stride)
            for source_fault_number in file_spec["source_fault_numbers"]:
                for simulation_run in range(1, NUM_SIMULATION_RUNS + 1):
                    for start_index in start_indices:
                        fault_label = self._window_fault_label(
                            file_key=file_key,
                            source_fault_number=source_fault_number,
                            start_index=start_index,
                        )
                        if fault_label is None:
                            continue

                        records.append(
                            TEPWindowRecord(
                                split=split,
                                file_key=file_key,
                                source_fault_number=int(source_fault_number),
                                fault_label=fault_label,
                                simulation_run=simulation_run,
                                start_index=start_index,
                                window_id=(
                                    f"{split}_{file_key}_SF{int(source_fault_number):02d}"
                                    f"_L{fault_label.replace(' ', '')}_R{simulation_run:03d}"
                                    f"_T{start_index:04d}"
                                ),
                            )
                        )
        return records

    def _fault_label(self, fault_number: int) -> str:
        return NORMAL_LABEL if fault_number == 0 else f"Fault {fault_number:02d}"

    def _group_label(self, fault_label: str) -> str:
        return self.map_fault_label(fault_label, enable_fault_grouping=True)

    def _build_metadata(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "_record_index": idx,
                    "split": record.split,
                    "window_id": record.window_id,
                    "label": record.fault_label,
                    "group_label": self._group_label(record.fault_label),
                    "file_key": record.file_key,
                    "fault_number": int(record.source_fault_number),
                    "simulation_run": int(record.simulation_run),
                    "start_index": int(record.start_index),
                }
                for idx, record in enumerate(self._records)
            ]
        )

    def _load_frame(self, file_key: str):
        cache_key = (os.path.abspath(self.data_dir), file_key)
        cached = self._FRAME_CACHE.get(cache_key)
        if cached is not None:
            return cached

        try:
            import pyreadr
        except ImportError as exc:
            raise RuntimeError(
                "Loading the TEP dataset requires the optional dependency 'pyreadr'."
            ) from exc

        file_spec = self._FILE_SPECS[file_key]
        file_path = os.path.join(self.data_dir, file_spec["filename"])
        with self._FRAME_CACHE_LOCK:
            cached = self._FRAME_CACHE.get(cache_key)
            if cached is not None:
                return cached
            frame = pyreadr.read_r(file_path)[file_spec["object_name"]]
            self._FRAME_CACHE[cache_key] = frame
            return frame

    def _run_values(self, file_key: str) -> dict[tuple[int, int], np.ndarray]:
        cache_key = (os.path.abspath(self.data_dir), file_key, tuple(self.feature_cols))
        cached = self._RUN_VALUES_CACHE.get(cache_key)
        if cached is not None:
            return cached

        frame = self._load_frame(file_key)
        with self._RUN_VALUES_CACHE_LOCK:
            cached = self._RUN_VALUES_CACHE.get(cache_key)
            if cached is not None:
                return cached
            values = frame[self.feature_cols].to_numpy(dtype=np.float32)
            group_positions = frame.groupby(
                ["faultNumber", "simulationRun"], sort=False
            ).indices
            run_values = {
                (int(fault_number), int(simulation_run)): values[positions]
                for (fault_number, simulation_run), positions in group_positions.items()
            }
            self._RUN_VALUES_CACHE[cache_key] = run_values
            return run_values

    def _run_array(self, record: TEPWindowRecord) -> np.ndarray:
        return self._run_values(record.file_key)[
            (record.source_fault_number, record.simulation_run)
        ]

    def _materialize_record(self, record: TEPWindowRecord) -> torch.Tensor:
        run_array = self._run_array(record)
        return torch.from_numpy(
            run_array[record.start_index : record.start_index + self.window_size].copy()
        )

    def _context_start_index(self, record: TEPWindowRecord) -> int:
        if record.fault_label == NORMAL_LABEL:
            return max(0, record.start_index - self.stride)

        for candidate_start in range(record.start_index - self.stride, -1, -self.stride):
            if (
                self._window_fault_label(
                    file_key=record.file_key,
                    source_fault_number=record.source_fault_number,
                    start_index=candidate_start,
                )
                == NORMAL_LABEL
            ):
                return candidate_start

        return 0

    def _context_frame_for_record(self, record: TEPWindowRecord):
        frame = self._load_frame(record.file_key)
        run_frame = frame[
            (frame["faultNumber"] == record.source_fault_number)
            & (frame["simulationRun"] == record.simulation_run)
        ]
        context_start = self._context_start_index(record)
        return run_frame.iloc[context_start : context_start + self.window_size]

    def get_operating_context_for_window(self, window_id: str) -> dict[str, float]:
        record = self._record_for_window_id(window_id)
        context_frame = self._context_frame_for_record(record)
        return {
            signal.name: float(context_frame[signal.source_column].mean())
            for signal in self.context_signals
        }

    def get_context_window_by_id(self, window_id: str) -> torch.Tensor:
        record = self._record_for_window_id(window_id)
        context_start = self._context_start_index(record)
        return torch.from_numpy(
            self._run_array(record)[context_start : context_start + self.window_size].copy()
        )

    def _records_for_fault(self, fault_type: str, split: str = "all") -> list[TEPWindowRecord]:
        rows, _label_column, _raw_label_column = fault_rows_from_metadata(
            self.metadata,
            fault_type=fault_type,
            split=split,
        )
        return [
            self._records[int(idx)] for idx in rows["_record_index"].astype(int).tolist()
        ]

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx) -> tuple[torch.Tensor, str]:
        record = self._records[idx]
        return self._materialize_record(record), record.fault_label

    def get_faults_labels(self) -> list[str]:
        return [self._fault_label(fault_number) for fault_number in range(1, NUM_FAULTS + 1)]

    def get_windows_by_fault(
        self, fault_type: str, split: str = "all"
    ) -> tuple[list[torch.Tensor], list[str]]:
        records = self._records_for_fault(fault_type=fault_type, split=split)
        return [self._materialize_record(record) for record in records], [
            record.window_id for record in records
        ]

    def get_sampled_windows_by_fault(
        self,
        fault_type: str,
        split: str,
        max_windows: int | None = None,
        seed: int | None = None,
        strategy: str | None = None,
    ) -> tuple[list[torch.Tensor], list[str]]:
        sampled_rows = sampled_fault_rows_from_metadata(
            self.metadata,
            fault_type=fault_type,
            split=split,
            default_max_windows=self.validation_windows_per_label,
            default_seed=self.validation_sampling_seed,
            default_strategy=self.validation_sampling_strategy,
            max_windows=max_windows,
            seed=seed,
            strategy=strategy,
        )
        records = [
            self._records[int(idx)]
            for idx in sampled_rows["_record_index"].astype(int).tolist()
        ]
        return [self._materialize_record(record) for record in records], [
            record.window_id for record in records
        ]

    def get_windows_by_condition(
        self, fault_type: str, split: str = "all", **kwargs
    ) -> tuple[list[torch.Tensor], list[str]]:
        raise RuntimeError(
            "TEP does not support operating-condition matching. Use the global Normal reference pool instead."
        )

    def get_windows_by_operating_context(
        self, fault_type: str, context: dict[str, float], split: str = "all"
    ) -> tuple[list[torch.Tensor], list[str]]:
        raise RuntimeError(
            "TEP does not support operating-condition matching. Use the global Normal reference pool instead."
        )

    def get_window_by_id(self, window_id: str) -> tuple[torch.Tensor, str]:
        record = self._record_for_window_id(window_id)
        return self._materialize_record(record), record.fault_label
