from collections.abc import Callable
from typing import Any

from .base import WindowDataset


DatasetBuilder = Callable[..., WindowDataset]


DATASET_REGISTRY: dict[str, DatasetBuilder] = {}


def register_dataset(name: str, builder: DatasetBuilder) -> None:
    DATASET_REGISTRY[name.upper()] = builder


def build_dataset(name: str, **kwargs: Any) -> WindowDataset:
    dataset_key = name.upper()
    if dataset_key not in DATASET_REGISTRY:
        raise RuntimeError(f"Unknown dataset '{name}'.")
    return DATASET_REGISTRY[dataset_key](**kwargs)


# Keys in an agent config's dataset_options that control label handling in the agent
# and are not dataset constructor arguments.
AGENT_ONLY_DATASET_OPTIONS = (
    "enable_fault_grouping",
    "excluded_diagnosis_labels",
    "exclude_unknown_faults",
    "diagnosis_shortlist_size",
)


def build_dataset_from_options(
    name: str,
    *,
    window_size: int,
    stride: int,
    dataset_options: dict[str, Any] | None = None,
) -> WindowDataset:
    """Build a dataset exactly as the agent does from its config fields."""
    options = dict(dataset_options or {})
    for key in AGENT_ONLY_DATASET_OPTIONS:
        options.pop(key, None)
    dataset_kwargs = {"window_size": window_size, "stride": stride, **options}
    return build_dataset(name, **dataset_kwargs)
