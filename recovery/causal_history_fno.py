"""Isolated causal-history FNO extension for the post-completion experiment.

The frozen production modules are intentionally not edited.  The experiment
runner installs this adapter in its own Python process, preserving the source
fingerprint of the completed physics-informed study.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence

import numpy as np
from torch import nn

from recovery import model_inputs, models_v2
from recovery.models_v2 import ModelDimensions
from recovery.training_batches import DatasetBTrainingBatches, FNOTrainingBatch


MODEL_NAME = "fno2d_causal_conditioned_v1"
COMPLETE_MODEL_NAME = "fno2d_conditioned_v2"
CAUSAL_HISTORY_ARRAYS = model_inputs.BRANCH_ARRAYS[:-1]
NEUTRAL_NORMALIZED_VALUE = np.float32(0.0)


def _branch_width(data: Mapping[str, np.ndarray]) -> int:
    return sum(
        int(np.prod(np.asarray(data[key]).shape[1:]))
        for key in model_inputs.BRANCH_ARRAYS
    )


def _aligned_indices(
    scenario_ids: Sequence[int] | np.ndarray,
    time_indices: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    scenarios = np.asarray(scenario_ids, dtype=np.int64)
    times = np.asarray(time_indices, dtype=np.int64)
    if scenarios.ndim != 1 or times.shape != scenarios.shape:
        raise ValueError("one time index is required for each scenario")
    if np.any(times < 0):
        raise ValueError("causal transient time indices must be non-negative")
    return scenarios, times


def build_causal_branch_inputs(
    data: Mapping[str, np.ndarray],
    scenario_ids: Sequence[int] | np.ndarray,
    time_indices: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return fixed-width histories containing only values available by time t.

    Histories through and including the requested time are retained. Future
    entries are zeroed in normalized space. The 23 scenario descriptors are
    also zeroed because several encode complete-schedule generator parameters
    and would otherwise leak information about future forcing.
    """

    scenarios, times = _aligned_indices(scenario_ids, time_indices)
    rows: list[np.ndarray] = []
    for scenario, cutoff in zip(scenarios, times, strict=True):
        pieces: list[np.ndarray] = []
        for key in CAUSAL_HISTORY_ARRAYS:
            values = np.asarray(data[key], dtype=np.float32)[scenario].copy()
            if values.ndim == 0:
                raise ValueError(f"{key} must carry a time dimension")
            if cutoff >= values.shape[-1]:
                raise ValueError(f"time index {cutoff} is outside {key}")
            values[..., cutoff + 1 :] = NEUTRAL_NORMALIZED_VALUE
            pieces.append(values.reshape(-1))
        descriptor_width = int(
            np.asarray(data[model_inputs.BRANCH_ARRAYS[-1]])[scenario].size
        )
        pieces.append(
            np.full(descriptor_width, NEUTRAL_NORMALIZED_VALUE, dtype=np.float32)
        )
        rows.append(np.concatenate(pieces).astype(np.float32, copy=False))
    expected_width = _branch_width(data)
    result = (
        np.stack(rows)
        if rows
        else np.empty((0, expected_width), dtype=np.float32)
    )
    if result.shape != (scenarios.size, expected_width):
        raise ValueError(
            f"causal branch shape {result.shape} does not match "
            f"({scenarios.size}, {expected_width})"
        )
    return result


def build_causal_initial_branch_inputs(
    data: Mapping[str, np.ndarray],
    scenario_ids: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return a neutral branch for the steady initial field."""

    scenarios = np.asarray(scenario_ids, dtype=np.int64)
    if scenarios.ndim != 1:
        raise ValueError("scenario_ids must be one dimensional")
    return np.full(
        (scenarios.size, _branch_width(data)),
        NEUTRAL_NORMALIZED_VALUE,
        dtype=np.float32,
    )


def _replace_branch(
    batch: FNOTrainingBatch,
    branch_inputs: np.ndarray,
) -> FNOTrainingBatch:
    return FNOTrainingBatch(
        inputs=batch.inputs,
        branch_inputs=branch_inputs,
        targets=batch.targets,
        scenario_ids=batch.scenario_ids,
        time_indices=batch.time_indices,
        prescribed_left=batch.prescribed_left,
        prescribed_right=batch.prescribed_right,
    )


class CausalHistoryTrainingBatches(DatasetBTrainingBatches):
    """Production batches with causal masking only on the FNO branch vector."""

    def transient_fno(
        self,
        split: str,
        scenario_ids: Sequence[int] | np.ndarray,
        time_indices: Sequence[int] | np.ndarray,
    ) -> FNOTrainingBatch:
        batch = super().transient_fno(split, scenario_ids, time_indices)
        return _replace_branch(
            batch,
            build_causal_branch_inputs(
                self.data, batch.scenario_ids, batch.time_indices
            ),
        )

    def initial_fno(
        self,
        split: str,
        scenario_ids: Sequence[int] | np.ndarray,
    ) -> FNOTrainingBatch:
        batch = super().initial_fno(split, scenario_ids)
        return _replace_branch(
            batch,
            build_causal_initial_branch_inputs(self.data, batch.scenario_ids),
        )


def build_capacity_matched_models_with_causal(
    dimensions: ModelDimensions,
) -> dict[str, nn.Module]:
    """Add an independent, exactly initialized copy of the complete FNO."""

    models = models_v2.build_capacity_matched_models(dimensions)
    models[MODEL_NAME] = copy.deepcopy(models[COMPLETE_MODEL_NAME])
    return models


_INSTALLED = False


def install_causal_history_extension() -> None:
    """Register the causal model only inside the experiment runner process."""

    global _INSTALLED
    if _INSTALLED:
        return

    from recovery import model_evaluation, train_supervised_production

    models_v2.FORCING_CONDITIONED_MODEL_NAMES = (
        models_v2.FORCING_CONDITIONED_MODEL_NAMES | {MODEL_NAME}
    )
    train_supervised_production.FIELD_MODEL_NAMES = (
        train_supervised_production.FIELD_MODEL_NAMES | {MODEL_NAME}
    )
    model_evaluation.FIELD_MODEL_NAMES = (
        model_evaluation.FIELD_MODEL_NAMES | {MODEL_NAME}
    )
    train_supervised_production.build_capacity_matched_models = (
        build_capacity_matched_models_with_causal
    )
    train_supervised_production.DatasetBTrainingBatches = (
        CausalHistoryTrainingBatches
    )
    model_evaluation.DatasetBTrainingBatches = CausalHistoryTrainingBatches
    _INSTALLED = True
