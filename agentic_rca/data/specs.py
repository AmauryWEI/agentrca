from dataclasses import dataclass, field
from enum import IntEnum


@dataclass(frozen=True)
class SignalSpec:
    """Metadata describing one dataset signal."""

    name: str
    index: int
    display_name: str = ""
    source_column: str = ""
    unit: str = ""
    role: str = "process"


@dataclass(frozen=True)
class OperatingContextVariable:
    """Metadata for one operating-condition variable exposed to tools."""

    signal_name: str
    arg_name: str
    display_name: str
    unit: str = ""
    tolerance: float = 0.0
    schema_description: str = ""


@dataclass(frozen=True)
class DatasetCapabilities:
    supports_condition_matching: bool = False
    supports_digital_twin: bool = False
    supports_reference_docs: bool = False


@dataclass(frozen=True)
class FaultGroupSpec:
    """Metadata describing one higher-level diagnosis group."""

    name: str
    members: tuple[str, ...]
    description: str = ""


@dataclass(frozen=True)
class DatasetSpec:
    """Shared metadata contract consumed by agents and tools."""

    dataset_name: str
    signal_enum: type[IntEnum] | None
    signals: tuple[SignalSpec, ...]
    sample_period_seconds: int | None = None
    normal_label: str = "Normal"
    capabilities: DatasetCapabilities = field(default_factory=DatasetCapabilities)
    operating_context: tuple[OperatingContextVariable, ...] = ()
    fault_groups: tuple[FaultGroupSpec, ...] = ()
    # Descriptive name of each raw fault label (e.g. "Fault 04" -> "Reactor Cooling Water
    # Temperature Disturbance"). Agents see and submit these names instead of the labels.
    fault_names: dict[str, str] = field(default_factory=dict, hash=False, compare=False)

    @property
    def signal_specs_by_name(self) -> dict[str, SignalSpec]:
        return {signal.name: signal for signal in self.signals}

    @property
    def signal_specs_by_index(self) -> dict[int, SignalSpec]:
        return {signal.index: signal for signal in self.signals}

    @property
    def operating_context_by_arg(self) -> dict[str, OperatingContextVariable]:
        return {item.arg_name: item for item in self.operating_context}

    @property
    def fault_group_names(self) -> list[str]:
        return [group.name for group in self.fault_groups]

    @property
    def fault_group_by_member(self) -> dict[str, FaultGroupSpec]:
        return {
            member.lower(): group
            for group in self.fault_groups
            for member in group.members
        }

    def get_signal_spec(self, signal_name: str) -> SignalSpec:
        try:
            return self.signal_specs_by_name[signal_name]
        except KeyError as exc:
            raise KeyError(
                f"'{signal_name}' is not a valid signal for dataset {self.dataset_name}."
            ) from exc

    def diagnosis_name(self, label: str) -> str:
        """Name shown to the agent for a diagnosis label (the label itself if unnamed)."""
        return self.fault_names.get(label, label)

    def map_fault_label(self, fault_label: str) -> str:
        if fault_label.lower() == self.normal_label.lower():
            return self.normal_label

        group = self.fault_group_by_member.get(fault_label.lower())
        return group.name if group is not None else fault_label
