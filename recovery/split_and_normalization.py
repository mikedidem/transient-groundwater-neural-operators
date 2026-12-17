"""Locked partition and training-only target normalization utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class DataPartition:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    split_id: str
    seed: int


@dataclass(frozen=True)
class MinMaxScaler:
    minimum: float
    maximum: float
    fitted_scenario_ids: tuple[int, ...]

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        return (
            2.0 * (values - self.minimum) / (self.maximum - self.minimum) - 1.0
        ).astype(np.float32)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        return (
            0.5 * (values + 1.0) * (self.maximum - self.minimum) + self.minimum
        ).astype(np.float32)


def validate_partition(partition: DataPartition, scenario_count: int) -> None:
    if scenario_count <= 0:
        raise ValueError("scenario_count must be positive")
    arrays = (partition.train, partition.validation, partition.test)
    names = ("train", "validation", "test")
    for name, values in zip(names, arrays):
        values = np.asarray(values)
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{name} indices must be a one-dimensional integer array")
        if np.unique(values).size != values.size:
            raise ValueError(f"{name} indices contain duplicates")
        if np.any(values < 0) or np.any(values >= scenario_count):
            raise ValueError(f"{name} indices fall outside the dataset")
    sets = [set(np.asarray(values, dtype=np.int64)) for values in arrays]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("train, validation, and test indices overlap")
    combined = np.concatenate(arrays).astype(np.int64)
    if not np.array_equal(
        np.sort(combined), np.arange(scenario_count, dtype=np.int64)
    ):
        raise ValueError("partition is not exhaustive")


def load_locked_legacy_partition(
    path: Path | None = None,
) -> DataPartition:
    if path is None:
        path = (
            Path(__file__).resolve().parents[1]
            / "project_tracking"
            / "phase0"
            / "LEGACY_SPLIT.json"
        )
    record = json.loads(path.read_text(encoding="utf-8"))
    partition = DataPartition(
        train=np.asarray(record["train_indices"], dtype=np.int64),
        validation=np.asarray(record["validation_indices"], dtype=np.int64),
        test=np.asarray(record["test_indices"], dtype=np.int64),
        split_id=str(record["split_id"]),
        seed=int(record["seed"]),
    )
    validate_partition(partition, sum(map(len, (partition.train, partition.validation, partition.test))))
    return partition


def fit_training_minmax(
    values: np.ndarray,
    train_scenario_ids: np.ndarray,
    *,
    padding: float = 0.0,
) -> MinMaxScaler:
    """Fit only on the leading scenario dimension selected by ``train``."""
    values = np.asarray(values)
    train_ids = np.asarray(train_scenario_ids, dtype=np.int64)
    if values.ndim < 1:
        raise ValueError("values must have a scenario dimension")
    if train_ids.ndim != 1 or train_ids.size == 0:
        raise ValueError("train_scenario_ids must be a non-empty 1-D array")
    if np.unique(train_ids).size != train_ids.size:
        raise ValueError("train_scenario_ids contain duplicates")
    if np.any(train_ids < 0) or np.any(train_ids >= values.shape[0]):
        raise ValueError("train_scenario_ids fall outside values")
    if padding < 0:
        raise ValueError("padding cannot be negative")
    # Scan one scenario at a time. A single advanced-indexing expression here
    # can duplicate several gigabytes during 960-scenario production loading.
    observed_minimum = float("inf")
    observed_maximum = float("-inf")
    for scenario_id in train_ids:
        scenario_values = np.asarray(values[int(scenario_id)])
        if not np.isfinite(scenario_values).all():
            raise ValueError("training values contain non-finite entries")
        observed_minimum = min(
            observed_minimum,
            float(np.min(scenario_values)),
        )
        observed_maximum = max(
            observed_maximum,
            float(np.max(scenario_values)),
        )
    minimum = observed_minimum - padding
    maximum = observed_maximum + padding
    if maximum <= minimum:
        raise ValueError("training values have no finite range")
    return MinMaxScaler(
        minimum=minimum,
        maximum=maximum,
        fitted_scenario_ids=tuple(int(item) for item in train_ids),
    )
