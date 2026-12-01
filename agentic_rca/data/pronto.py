"""Classes related to the PRONTO dataset"""

from collections import defaultdict
import difflib
from enum import IntEnum
import os
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd
import torch

from .base import WindowDataset
from .specs import (
    DatasetCapabilities,
    DatasetSpec,
    OperatingContextVariable,
    SignalSpec,
)

PACKAGE_BASE = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = os.path.join(PACKAGE_BASE, "..", "data", "PRONTO")
FAULT_VALIDATION_ORDER = (
    "Air blockage",
    "Diverted flow",
    "Slugging",
    "Air leakage",
)


class ProntoVariables(IntEnum):
    """Defines the variables inside the tensor returned by the ProntoDataset"""

    InputAirFlow = 0
    InputAirTemperature = 1
    InputAirDeliveryPressure = 2
    InputWaterFlow = 3
    InputWaterTemperature = 4
    MixingZonePressure = 5
    RiserTopPressure = 6
    TopSeparatorPressure = 7
    TopSeparatorGasOutletFlow = 8
    TopSeparatorLiquidOutletFlow = 9
    ThreePhaseSeparatorPressure = 10
    ThreePhaseSeparatorAirValve = 11
    ThreePhaseSeparatorWaterLevel = 12
    WaterCoalescerLevel = 13
    WaterCoalescerOutletValve = 14
    WaterTankLevel = 15


PRONTO_SIGNAL_UNITS = {
    "InputAirFlow": "Sm3/h",
    "InputAirTemperature": "°C",
    "InputAirDeliveryPressure": "barg",
    "InputWaterFlow": "kg/s",
    "InputWaterTemperature": "°C",
    "MixingZonePressure": "barg",
    "RiserTopPressure": "barg",
    "TopSeparatorPressure": "barg",
    "TopSeparatorGasOutletFlow": "m3/h",
    "TopSeparatorLiquidOutletFlow": "kg/s",
    "ThreePhaseSeparatorPressure": "barg",
    "ThreePhaseSeparatorAirValve": "%",
    "ThreePhaseSeparatorWaterLevel": "%",
    "WaterCoalescerLevel": "%",
    "WaterCoalescerOutletValve": "%",
    "WaterTankLevel": "m",
}


PRONTO_SPEC = DatasetSpec(
    dataset_name="PRONTO",
    signal_enum=ProntoVariables,
    sample_period_seconds=1,
    signals=tuple(
        SignalSpec(
            name=signal.name,
            index=signal.value,
            unit=PRONTO_SIGNAL_UNITS[signal.name],
            role=(
                "setpoint"
                if signal.name in {"InputAirFlow", "InputWaterFlow"}
                else "environment"
                if signal.name in {"InputAirTemperature", "InputWaterTemperature"}
                else "control"
                if signal.name
                in {"ThreePhaseSeparatorAirValve", "WaterCoalescerOutletValve"}
                else "process"
            ),
        )
        for signal in ProntoVariables
    ),
    capabilities=DatasetCapabilities(
        supports_condition_matching=True,
        supports_digital_twin=True,
        supports_reference_docs=True,
    ),
    operating_context=(
        OperatingContextVariable(
            signal_name="InputAirFlow",
            arg_name="airflow_setpoint",
            display_name="Air",
            unit="Sm3/h",
            tolerance=5.0,
            schema_description="The input air flow setpoint for the system in the current window.",
        ),
        OperatingContextVariable(
            signal_name="InputWaterFlow",
            arg_name="waterflow_setpoint",
            display_name="Water",
            unit="kg/s",
            tolerance=0.1,
            schema_description="The input water flow setpoint for the system in the current window.",
        ),
    ),
)


class ProntoDataset(WindowDataset):
    """Extracts fixed-size windows from the PRONTO dataset"""

    def __init__(
        self,
        window_size: int = 60,
        stride: int = 30,
        data_dir: str = DEFAULT_DATA_DIR,
    ):
        """
        Args:
            window_size: Length of the time window in seconds (e.g., 180).
            stride: Step size between consecutive windows (e.g., 60).
            data_dir: Directory containing the CSV files.
        """
        self.window_size = window_size
        self.stride = stride
        self.dataset_files = [
            os.path.join(data_dir, "Testday2_merged.csv"),
            os.path.join(data_dir, "Testday3_merged.csv"),
            os.path.join(data_dir, "Testday4_merged.csv"),
        ]
        self.validation_ratio = 0.2
        self.fault_validation_seed = 42

        self.feature_cols = [
            "AirIn",
            "Air.T",
            "Air.P",
            "WaterIn",
            "Water.T",
            "Mixture.zone.P",
            "riser.outlet.P",
            "P.topsep",
            "FR.topsep.gas",
            "FR.topsep.liquid",
            "P_3phase",
            "Air.Valve",
            "Water.level",
            "Water.coalescer",
            "Water.level.valve",
            "water.tank.level",
        ]

        # Hardcoded Steady State Slices
        self.day2_ss_slices = [
            (0, 360),  # Normal
            (2500, 3850),  # Zero blockage before 2500
            (6500, 8650),  # Air blockage
            (9300, 9600),  # Normal
            (9700, 12500),  # Air Leakage
        ]
        self.day3_ss_slices = [
            (0, 900),  # Normal
            (1630, 3700),  # Air leakage (water flow sensor error before 1630)
            (4400, 5350),  # Normal
            (5850, 7900),  # Air Leakage
            (8550, 9250),  # Normal
            (10900, 16550),  # Diverted Flow
            (16923, 17103),  # Normal
            (17750, 20460),  # Diverted Flow (after that, someone flushed the system)
        ]
        self.day4_ss_slices = [
            (0, 900),  # Slugging
            (1150, 1420),  # Slugging
            (1650, 1800),  # Normal
            (2000, 2300),  # Normal
            (2500, 2850),  # Normal
            (3200, 3500),  # Normal
            (3800, 4350),  # Slugging
            (4700, 5450),  # Normal
            (5800, 6750),  # Normal
            (7000, 7270),  # Normal
            (7550, 7900),  # Slugging
            (8050, 8350),  # Slugging
            (8650, 8950),  # Slugging
            (9180, 9470),  # Slugging
            (9650, 9950),  # Normal
            (10200, 10650),  # Normal
            (10900, 11200),  # Normal
            (11400, 11650),  # Normal
        ]

        # Data loading and pre-processing
        self.master_df = self._load_and_merge_data()
        self.windows, self.labels, self.setpoints, self.window_ids = (
            self._extract_windows()
        )

        # Normal data splitting
        self.normal_indices_train: list[int] = []
        self.normal_indices_val: list[int] = []
        self.fault_indices_train: dict[str, list[int]] = {}
        self.fault_indices_val: dict[str, list[int]] = {}
        self._create_stratified_split()
        self._create_fault_split()

    def get_spec(self) -> DatasetSpec:
        return PRONTO_SPEC

    def _add_steady_state_column(
        self, df: pd.DataFrame, time_slices: list
    ) -> pd.DataFrame:
        df["steady_state"] = 0
        for start, end in time_slices:
            df.loc[start:end, "steady_state"] = 1
        return df

    def _load_and_merge_data(self) -> pd.DataFrame:
        dataframes_to_merge = []
        slices_map = {
            0: self.day2_ss_slices,
            1: self.day3_ss_slices,
            2: self.day4_ss_slices,
        }
        day_map = {0: 2, 1: 3, 2: 4}  # Day numbers

        for i, file_path in enumerate(self.dataset_files):
            if not os.path.isfile(file_path):
                raise RuntimeError(f"Dataset file {file_path} does not exist.")

            df = pd.read_csv(file_path)

            # Add steady state and day tracking
            df = self._add_steady_state_column(df, slices_map[i])
            df["Day"] = day_map[i]
            df["Time_sec"] = df.index

            dataframes_to_merge.append(df)

        return pd.concat(dataframes_to_merge, ignore_index=True)

    def _extract_windows(
        self,
    ) -> tuple[list[torch.Tensor], list[str], list[tuple[float, float]], list[str]]:
        windows_list = []
        labels_list = []
        setpoints_list = []
        window_ids_list = []

        block_id = (
            self.master_df["steady_state"].ne(self.master_df["steady_state"].shift())
            | self.master_df["Fault"].ne(self.master_df["Fault"].shift())
            | self.master_df["Day"].ne(self.master_df["Day"].shift())
        ).cumsum()

        air_idx = ProntoVariables.InputAirFlow.value
        water_idx = ProntoVariables.InputWaterFlow.value

        for _, group in self.master_df.groupby(block_id):
            if group["steady_state"].iloc[0] == 1:
                fault_type = str(group["Fault"].iloc[0])
                group_data = group[self.feature_cols].values

                # Extract tracking arrays for fast ID generation
                day_array = group["Day"].values
                time_array = group["Time_sec"].values

                num_rows = len(group_data)
                for start_idx in range(0, num_rows - self.window_size + 1, self.stride):
                    end_idx = start_idx + self.window_size
                    window_slice = group_data[start_idx:end_idx]

                    if np.isnan(window_slice).any():
                        continue

                    # Extract average setpoints for this window
                    air_mean = float(np.mean(window_slice[:, air_idx]))
                    water_mean = float(np.mean(window_slice[:, water_idx]))

                    # Generate the unique identifier (e.g., "Day2_T9700")
                    window_id = f"Day{day_array[start_idx]}_T{time_array[start_idx]}"

                    tensor_window = torch.tensor(window_slice, dtype=torch.float32)
                    windows_list.append(tensor_window)
                    labels_list.append(fault_type)
                    setpoints_list.append((air_mean, water_mean))
                    window_ids_list.append(window_id)

        return windows_list, labels_list, setpoints_list, window_ids_list

    def _create_stratified_split(self):
        """Ensures that every single operating condition (setpoint) is represented in the training set."""
        # Group relative indices of "Normal" windows by their setpoint regime
        # Rounding air to nearest 10 and water to nearest 0.1 to cluster minor fluctuations
        setpoint_groups = defaultdict(list)

        normal_idx_counter = 0
        for global_idx, label in enumerate(self.labels):
            if label.lower() == "normal":
                air, water = self.setpoints[global_idx]
                regime_key = (round(air, -1), round(water, 1))
                setpoint_groups[regime_key].append(normal_idx_counter)
                normal_idx_counter += 1

        gen = np.random.default_rng(seed=42)

        # Apply the split strictly within each cluster
        for regime_key, relative_indices in setpoint_groups.items():
            shuffled = gen.permutation(relative_indices).tolist()
            num_val = int(len(shuffled) * self.validation_ratio)

            self.normal_indices_val.extend(shuffled[:num_val])
            self.normal_indices_train.extend(shuffled[num_val:])

    def _create_fault_split(self) -> None:
        """Create a balanced faulty validation split, sampling the faults in a fixed order."""
        target_val_count = len(self.normal_indices_val)
        if target_val_count == 0:
            return

        fault_to_indices: dict[str, list[int]] = defaultdict(list)
        for global_idx, label in enumerate(self.labels):
            if label.lower() != "normal":
                fault_to_indices[label].append(global_idx)

        ordered_faults = [
            fault for fault in FAULT_VALIDATION_ORDER if fault in fault_to_indices
        ]
        ordered_faults.extend(
            sorted(fault for fault in fault_to_indices if fault not in ordered_faults)
        )

        gen = random.Random(self.fault_validation_seed)
        for fault in ordered_faults:
            all_indices = fault_to_indices[fault]
            if len(all_indices) <= target_val_count:
                val_indices = list(all_indices)
            else:
                val_indices = gen.sample(all_indices, target_val_count)

            val_index_set = set(val_indices)
            self.fault_indices_val[fault] = val_indices
            self.fault_indices_train[fault] = [
                idx for idx in all_indices if idx not in val_index_set
            ]

    def _get_fault_split_indices(self, fault_type: str, split: str) -> list[int]:
        canonical_fault = next(
            (
                fault
                for fault in self.fault_indices_val
                if fault.lower() == fault_type.lower()
            ),
            None,
        )
        if canonical_fault is None:
            return []

        if split == "train":
            return list(self.fault_indices_train[canonical_fault])
        if split == "validation":
            return list(self.fault_indices_val[canonical_fault])

        return [
            i for i, label in enumerate(self.labels) if label.lower() == fault_type.lower()
        ]

    # --- Standard PyTorch Dataset Methods ---
    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx) -> tuple[torch.Tensor, str]:
        return self.windows[idx], self.labels[idx]

    # --- Abstract methods implementations
    def get_faults_labels(self) -> list[str]:
        faults_labels = list(set(self.labels))
        faults_labels.remove("Normal")
        return faults_labels

    def get_windows_by_fault(
        self,
        fault_type: str,
        split: str = "all",
    ) -> tuple[list[torch.Tensor], list[str]]:
        """
        Returns a tuple containing (list_of_tensors, list_of_window_ids).
        """
        assert split in ["all", "train", "validation"]
        
        # 1. Get all global indices matching the fault
        valid_indices = [
            i for i, label in enumerate(self.labels) if label.lower() == fault_type.lower()
        ]

        if not valid_indices:
            print(f"Warning: No windows found for fault type '{fault_type}'.")
            return [], []

        # 2. Filter by split
        if fault_type.lower() == "normal":
            if split == "train":
                valid_indices = [valid_indices[i] for i in self.normal_indices_train]
            elif split == "validation":
                valid_indices = [valid_indices[i] for i in self.normal_indices_val]
        elif split != "all":
            valid_indices = self._get_fault_split_indices(fault_type, split)

        # 3. Build and return the two separate lists
        windows_out = [self.windows[i] for i in valid_indices]
        ids_out = [self.window_ids[i] for i in valid_indices]
        
        return windows_out, ids_out

    def get_windows_by_condition(
        self,
        fault_type: str,
        target_air: float,
        target_water: float,
        air_tol: float = 5.0,
        water_tol: float = 0.1,
        split: str = "all",
    ) -> tuple[list[torch.Tensor], list[str]]:
        """
        Returns a tuple of (list_of_tensors, list_of_window_ids) matching a fault and setpoint.
        """
        assert split in ["all", "train", "validation"]

        valid_global_indices = []

        if fault_type.lower() == "normal":
            normal_globals = [
                i for i, lbl in enumerate(self.labels) if lbl.lower() == "normal"
            ]
            if split == "train":
                valid_global_indices = [normal_globals[i] for i in self.normal_indices_train]
            elif split == "validation":
                valid_global_indices = [normal_globals[i] for i in self.normal_indices_val]
            else:
                valid_global_indices = normal_globals
        else:
            valid_global_indices = self._get_fault_split_indices(fault_type, split)

        matched_windows = []
        matched_ids = []
        
        for idx in valid_global_indices:
            air, water = self.setpoints[idx]
            if abs(air - target_air) <= air_tol and abs(water - target_water) <= water_tol:
                matched_windows.append(self.windows[idx])
                matched_ids.append(self.window_ids[idx])

        return matched_windows, matched_ids

    def get_windows_by_operating_context(
        self, fault_type: str, context: dict[str, float], split: str = "all"
    ) -> tuple[list[torch.Tensor], list[str]]:
        return self.get_windows_by_condition(
            fault_type=fault_type,
            target_air=float(context["airflow_setpoint"]),
            target_water=float(context["waterflow_setpoint"]),
            air_tol=self.get_spec().operating_context_by_arg["airflow_setpoint"].tolerance,
            water_tol=self.get_spec().operating_context_by_arg["waterflow_setpoint"].tolerance,
            split=split,
        )

    def get_balanced_normal_train_windows(self) -> tuple[list[torch.Tensor], list[str]]:
        """
        Returns a perfectly balanced tuple of (list_of_tensors, list_of_window_ids).
        """
        normal_global_indices = [
            i for i, lbl in enumerate(self.labels) if lbl.lower() == "normal"
        ]
        
        setpoint_groups = defaultdict(list)
        for rel_idx in self.normal_indices_train:
            global_idx = normal_global_indices[rel_idx]
            air, water = self.setpoints[global_idx]
            regime_key = (round(air, -1), round(water, 1))
            setpoint_groups[regime_key].append(rel_idx)
            
        if not setpoint_groups:
            return [], []

        min_count = min(len(indices) for indices in setpoint_groups.values())
        
        gen = np.random.default_rng(seed=42)
        balanced_rel_indices = []
        
        for indices in setpoint_groups.values():
            sampled = gen.choice(indices, size=min_count, replace=False).tolist()
            balanced_rel_indices.extend(sampled)
            
        balanced_rel_indices = gen.permutation(balanced_rel_indices).tolist()
        
        # Map back to global indices
        final_global_indices = [normal_global_indices[i] for i in balanced_rel_indices]
        
        balanced_windows = [self.windows[i] for i in final_global_indices]
        balanced_ids = [self.window_ids[i] for i in final_global_indices]
        
        return balanced_windows, balanced_ids
    
    def get_window_by_id(self, window_id: str) -> tuple[torch.Tensor, str]:
        """
        Returns the tensor window and its ground-truth label for a given window_id.
        Raises a ValueError if the ID does not exist in the extracted windows.
        """
        try:
            # Find the global index of the requested ID
            idx = self.window_ids.index(window_id)
            return self.windows[idx], self.labels[idx]
        except ValueError:
            close_matches = []
            
            # 2. Try numerical proximity matching
            match = re.match(r"Day(\d+)_T(\d+)", window_id)
            if match:
                target_day = int(match.group(1))
                target_time = int(match.group(2))
                
                # Extract all valid timestamps for this specific day
                valid_times = []
                for existing_id in self.window_ids:
                    m = re.match(r"Day(\d+)_T(\d+)", existing_id)
                    if m and int(m.group(1)) == target_day:
                        valid_times.append(int(m.group(2)))
                
                if valid_times:
                    # Sort the list by the absolute mathematical distance from the target time
                    valid_times.sort(key=lambda t: abs(t - target_time))
                    
                    # Grab the top 5 closest timestamps and reconstruct their IDs
                    close_matches = [f"Day{target_day}_T{t}" for t in valid_times[:5]]
            
            # 3. Fallback to string matching if regex failed (e.g., typo like 'Daay3_T100')
            if not close_matches:
                close_matches = difflib.get_close_matches(
                    word=window_id, 
                    possibilities=self.window_ids, 
                    n=5, 
                    cutoff=0.4
                )
            
            # 4. Construct and raise the helpful error message
            error_msg = (
                f"Window ID '{window_id}' not found. "
                "Ensure the ID exactly matches the format (e.g., 'Day3_T10900') "
                "and that it wasn't skipped due to NaN values."
            )
            
            if close_matches:
                error_msg += "\nDid you mean one of these nearby windows? {}".format(close_matches)
                
            raise ValueError(error_msg)
