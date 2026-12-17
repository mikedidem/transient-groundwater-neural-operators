"""Controlled Dataset B v2 batches for model training.

This module is the boundary between the scientific data contract and model
code. It keeps split membership, target normalization, prescribed inputs, and
simulator targets explicit so legacy loaders cannot silently reintroduce target
leakage or test-set influence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from recovery import dataset_b_v2_contract as contract
from recovery import model_inputs
from recovery.split_and_normalization import (
    DataPartition,
    MinMaxScaler,
    fit_training_minmax,
    load_locked_legacy_partition,
    validate_partition,
)


@dataclass(frozen=True)
class FNOTrainingBatch:
    inputs: np.ndarray
    # The identical operator branch vector, so a forcing-history conditioned
    # field model receives the same declared information as the operators.
    branch_inputs: np.ndarray
    targets: np.ndarray
    scenario_ids: np.ndarray
    time_indices: np.ndarray
    prescribed_left: np.ndarray
    prescribed_right: np.ndarray


@dataclass(frozen=True)
class OperatorTrainingBatch:
    branch_inputs: np.ndarray
    query_coordinates: np.ndarray
    local_features: np.ndarray
    targets: np.ndarray
    scenario_ids: np.ndarray
    time_indices: np.ndarray
    prescribed_left: np.ndarray
    prescribed_right: np.ndarray


class DatasetBTrainingBatches:
    """Build leakage-free batches from one validated Dataset B v2 mapping."""

    def __init__(
        self,
        data: Mapping[str, np.ndarray],
        partition: DataPartition,
        *,
        target_scaler: MinMaxScaler | None = None,
    ) -> None:
        required = {
            "heads",
            "heads_ic",
            "times_norm",
            "t_ic_norm",
            "chd_left_t_norm",
            "chd_right_t_norm",
            "chd_left_ic",
            "chd_right_ic",
        }
        missing = sorted(required - set(data))
        if missing:
            raise KeyError("Missing training arrays: " + ", ".join(missing))
        heads = np.asarray(data["heads"], dtype=np.float32)
        heads_ic = np.asarray(data["heads_ic"], dtype=np.float32)
        if heads.ndim != 4:
            raise ValueError("heads must have shape (scenario,time,row,column)")
        if heads_ic.shape != (heads.shape[0], heads.shape[2], heads.shape[3]):
            raise ValueError("heads_ic must have shape (scenario,row,column)")
        if np.asarray(data["times_norm"]).shape != (heads.shape[1],):
            raise ValueError("times_norm must match the transient head time dimension")
        validate_partition(partition, heads.shape[0])
        self.data = data
        self.partition = partition
        if target_scaler is None:
            self.target_scaler = fit_training_minmax(heads, partition.train)
        else:
            if (
                not np.isfinite(target_scaler.minimum)
                or not np.isfinite(target_scaler.maximum)
                or target_scaler.maximum <= target_scaler.minimum
            ):
                raise ValueError("supplied target scaler is invalid")
            self.target_scaler = target_scaler

    @classmethod
    def from_npz(
        cls,
        path: Path,
        partition: DataPartition | None = None,
    ) -> "DatasetBTrainingBatches":
        with np.load(path, allow_pickle=False) as archive:
            data = {key: np.asarray(archive[key]) for key in archive.files}
        contract.validate_dataset_b_v2(data)
        if partition is None:
            partition = load_locked_legacy_partition()
        return cls(data, partition)

    def _checked_scenarios(
        self,
        split: str,
        scenario_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        split_arrays = {
            "train": self.partition.train,
            "validation": self.partition.validation,
            "test": self.partition.test,
        }
        if split not in split_arrays:
            raise ValueError("split must be 'train', 'validation', or 'test'")
        scenarios = np.asarray(scenario_ids, dtype=np.int64)
        if scenarios.ndim != 1:
            raise ValueError("scenario_ids must be one dimensional")
        allowed = set(np.asarray(split_arrays[split], dtype=np.int64))
        disallowed = sorted(set(scenarios) - allowed)
        if disallowed:
            raise ValueError(
                f"scenario IDs {disallowed} do not belong to the {split} split"
            )
        return scenarios

    def transient_fno(
        self,
        split: str,
        scenario_ids: Sequence[int] | np.ndarray,
        time_indices: Sequence[int] | np.ndarray,
    ) -> FNOTrainingBatch:
        scenarios = self._checked_scenarios(split, scenario_ids)
        times = np.asarray(time_indices, dtype=np.int64)
        if times.shape != scenarios.shape:
            raise ValueError("one time index is required for each scenario")
        inputs = model_inputs.build_fno_inputs(self.data, scenarios, times)
        heads = np.asarray(self.data["heads"], dtype=np.float32)
        targets = self.target_scaler.transform(heads[scenarios, times])[:, None]
        left = self.target_scaler.transform(
            contract.denormalize(
                np.asarray(self.data["chd_left_t_norm"], dtype=np.float32)[
                    scenarios, times
                ],
                contract.BOUNDARY_SERIES_BOUNDS_M,
            )
        )
        right = self.target_scaler.transform(
            contract.denormalize(
                np.asarray(self.data["chd_right_t_norm"], dtype=np.float32)[
                    scenarios, times
                ],
                contract.BOUNDARY_SERIES_BOUNDS_M,
            )
        )
        return FNOTrainingBatch(
            inputs=inputs,
            branch_inputs=model_inputs.build_branch_inputs(self.data, scenarios),
            targets=targets,
            scenario_ids=scenarios,
            time_indices=times,
            prescribed_left=left,
            prescribed_right=right,
        )

    def initial_fno(
        self,
        split: str,
        scenario_ids: Sequence[int] | np.ndarray,
    ) -> FNOTrainingBatch:
        scenarios = self._checked_scenarios(split, scenario_ids)
        inputs = model_inputs.build_fno_initial_inputs(self.data, scenarios)
        targets = self.target_scaler.transform(
            np.asarray(self.data["heads_ic"], dtype=np.float32)[scenarios]
        )[:, None]
        left = self.target_scaler.transform(
            np.asarray(self.data["chd_left_ic"], dtype=np.float32)[scenarios]
        )
        right = self.target_scaler.transform(
            np.asarray(self.data["chd_right_ic"], dtype=np.float32)[scenarios]
        )
        return FNOTrainingBatch(
            inputs=inputs,
            # The operators receive the unmodified full-series branch at t=0
            # and distinguish the steady state through the query coordinate.
            # The conditioned field model must match that exactly.
            branch_inputs=model_inputs.build_branch_inputs(self.data, scenarios),
            targets=targets,
            scenario_ids=scenarios,
            time_indices=np.full(scenarios.size, -1, dtype=np.int64),
            prescribed_left=left,
            prescribed_right=right,
        )

    def transient_operator(
        self,
        split: str,
        scenario_ids: Sequence[int] | np.ndarray,
        row_indices: Sequence[int] | np.ndarray,
        column_indices: Sequence[int] | np.ndarray,
        time_indices: Sequence[int] | np.ndarray,
    ) -> OperatorTrainingBatch:
        scenarios = self._checked_scenarios(split, scenario_ids)
        rows = np.asarray(row_indices, dtype=np.int64)
        columns = np.asarray(column_indices, dtype=np.int64)
        times = np.asarray(time_indices, dtype=np.int64)
        if not (rows.shape == columns.shape == times.shape == scenarios.shape):
            raise ValueError("scenario, row, column, and time arrays must align")
        branch, query = model_inputs.build_operator_inputs(
            self.data, scenarios, rows, columns, times
        )
        local_features = model_inputs.build_operator_local_features(
            self.data, scenarios, rows, columns
        )
        heads = np.asarray(self.data["heads"], dtype=np.float32)
        targets = self.target_scaler.transform(
            heads[scenarios, times, rows, columns]
        )[:, None]
        return OperatorTrainingBatch(
            branch_inputs=branch,
            query_coordinates=query,
            local_features=local_features,
            targets=targets,
            scenario_ids=scenarios,
            time_indices=times,
            prescribed_left=self.target_scaler.transform(
                contract.denormalize(
                    np.asarray(self.data["chd_left_t_norm"], dtype=np.float32)[
                        scenarios, times
                    ],
                    contract.BOUNDARY_SERIES_BOUNDS_M,
                )
            ),
            prescribed_right=self.target_scaler.transform(
                contract.denormalize(
                    np.asarray(self.data["chd_right_t_norm"], dtype=np.float32)[
                        scenarios, times
                    ],
                    contract.BOUNDARY_SERIES_BOUNDS_M,
                )
            ),
        )

    def initial_operator(
        self,
        split: str,
        scenario_ids: Sequence[int] | np.ndarray,
        row_indices: Sequence[int] | np.ndarray,
        column_indices: Sequence[int] | np.ndarray,
    ) -> OperatorTrainingBatch:
        scenarios = self._checked_scenarios(split, scenario_ids)
        rows = np.asarray(row_indices, dtype=np.int64)
        columns = np.asarray(column_indices, dtype=np.int64)
        if not (rows.shape == columns.shape == scenarios.shape):
            raise ValueError("scenario, row, and column arrays must align")
        branch, query = model_inputs.build_operator_initial_inputs(
            self.data, scenarios, rows, columns
        )
        local_features = model_inputs.build_operator_local_features(
            self.data, scenarios, rows, columns
        )
        heads_ic = np.asarray(self.data["heads_ic"], dtype=np.float32)
        targets = self.target_scaler.transform(
            heads_ic[scenarios, rows, columns]
        )[:, None]
        return OperatorTrainingBatch(
            branch_inputs=branch,
            query_coordinates=query,
            local_features=local_features,
            targets=targets,
            scenario_ids=scenarios,
            time_indices=np.full(scenarios.size, -1, dtype=np.int64),
            prescribed_left=self.target_scaler.transform(
                np.asarray(self.data["chd_left_ic"], dtype=np.float32)[scenarios]
            ),
            prescribed_right=self.target_scaler.transform(
                np.asarray(self.data["chd_right_ic"], dtype=np.float32)[scenarios]
            ),
        )
