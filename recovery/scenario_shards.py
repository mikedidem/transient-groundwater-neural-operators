"""Selective Dataset B v2 loading from accepted generation shards."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np


_SHARD_SCENARIO_KEYS = (
    "Q_t",
    "Q_t_norm",
    "R_t",
    "R_t_norm",
    "river_stage",
    "river_norm",
    "chd_left_t",
    "chd_right_t",
    "chd_left_t_norm",
    "chd_right_t_norm",
    "chd_left_ic",
    "chd_right_ic",
)

_SHARED_KEYS = (
    "times",
    "times_norm",
    "t_ic",
    "t_ic_norm",
    "perlen",
    "stress_period_start_days",
    "well_loc",
    "riv_cols",
    "grid_info",
    "fixed_sy",
    "fixed_rbot",
    "fixed_cond",
    "n_reaches",
)

_ASSEMBLED_SCENARIO_KEYS = (
    "params_norm",
    "hk_field",
    "river_mask",
    "well_mask",
)


def load_assembled_scenarios(
    *,
    assembled_dataset_path: Path,
    scenario_ids: Sequence[int] | np.ndarray,
    include_budget_results: bool = True,
) -> dict[str, np.ndarray]:
    """Load selected scenarios from one local assembled production archive."""
    identifiers = np.asarray(scenario_ids, dtype=np.int64)
    if identifiers.ndim != 1 or identifiers.size == 0:
        raise ValueError("scenario_ids must be a non-empty one-dimensional array")
    if np.unique(identifiers).size != identifiers.size:
        raise ValueError("scenario_ids contain duplicates")
    if np.any(identifiers < 0):
        raise ValueError("scenario IDs must be non-negative")
    if not assembled_dataset_path.is_file():
        raise FileNotFoundError(assembled_dataset_path)

    scenario_keys = [
        *_SHARD_SCENARIO_KEYS,
        *_ASSEMBLED_SCENARIO_KEYS,
        "heads",
        "heads_ic",
    ]
    if include_budget_results:
        scenario_keys.extend(("flux_riv", "flux_chd", "flux_riv_cells"))
    data: dict[str, np.ndarray] = {}
    with np.load(assembled_dataset_path, allow_pickle=False) as archive:
        missing = [
            key
            for key in (*_SHARED_KEYS, *scenario_keys)
            if key not in archive.files
        ]
        if missing:
            raise KeyError(
                "assembled dataset missing arrays: " + ", ".join(missing)
            )
        scenario_count = int(np.asarray(archive["params_norm"]).shape[0])
        if np.any(identifiers >= scenario_count):
            raise ValueError("scenario IDs exceed assembled dataset")
        for key in _SHARED_KEYS:
            data[key] = np.asarray(archive[key])
        for key in scenario_keys:
            data[key] = np.asarray(archive[key])[identifiers]

    data["original_scenario_ids"] = identifiers.copy()
    data["scenario_ids"] = np.arange(identifiers.size, dtype=np.int64)
    _validate_training_subset(data)
    return data


def load_sharded_scenarios(
    *,
    shard_directory: Path,
    assembled_dataset_path: Path,
    scenario_ids: Sequence[int] | np.ndarray,
    include_budget_results: bool = True,
) -> dict[str, np.ndarray]:
    """Load selected scenarios without materializing the 4.7 GB head tensor."""
    identifiers = np.asarray(scenario_ids, dtype=np.int64)
    if identifiers.ndim != 1 or identifiers.size == 0:
        raise ValueError("scenario_ids must be a non-empty one-dimensional array")
    if np.unique(identifiers).size != identifiers.size:
        raise ValueError("scenario_ids contain duplicates")
    if np.any(identifiers < 0):
        raise ValueError("scenario IDs must be non-negative")
    if not shard_directory.is_dir():
        raise FileNotFoundError(shard_directory)
    if not assembled_dataset_path.is_file():
        raise FileNotFoundError(assembled_dataset_path)

    stacked: dict[str, np.ndarray] = {}
    for output_index, identifier in enumerate(identifiers):
        path = shard_directory / f"scenario_{int(identifier):06d}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as archive:
            missing = [
                key
                for key in _SHARD_SCENARIO_KEYS
                if key not in archive.files
            ]
            result_keys = (
                "result__heads",
                "result__heads_ic",
                "result__flux_riv",
                "result__flux_chd",
                "result__flux_riv_cells",
            )
            missing.extend(
                key for key in result_keys if key not in archive.files
            )
            if missing:
                raise KeyError(
                    f"{path.name} missing arrays: {', '.join(missing)}"
                )
            record: dict[str, np.ndarray] = {
                key: np.asarray(archive[key]) for key in _SHARD_SCENARIO_KEYS
            }
            record["heads"] = np.asarray(archive["result__heads"])
            record["heads_ic"] = np.asarray(archive["result__heads_ic"])
            if include_budget_results:
                record.update(
                    {
                        "flux_riv": np.asarray(archive["result__flux_riv"]),
                        "flux_chd": np.asarray(archive["result__flux_chd"]),
                        "flux_riv_cells": np.asarray(
                            archive["result__flux_riv_cells"]
                        ),
                    }
                )
            if not stacked:
                stacked = {
                    key: np.empty(
                        (identifiers.size, *value.shape),
                        dtype=value.dtype,
                    )
                    for key, value in record.items()
                }
            for key, value in record.items():
                stacked[key][output_index] = value

    data = stacked
    with np.load(assembled_dataset_path, allow_pickle=False) as archive:
        for key in _SHARED_KEYS:
            if key not in archive.files:
                raise KeyError(f"assembled dataset missing shared array {key}")
            data[key] = np.asarray(archive[key])
        scenario_count = int(np.asarray(archive["params_norm"]).shape[0])
        if np.any(identifiers >= scenario_count):
            raise ValueError("scenario IDs exceed assembled dataset")
        for key in _ASSEMBLED_SCENARIO_KEYS:
            if key not in archive.files:
                raise KeyError(f"assembled dataset missing array {key}")
            data[key] = np.asarray(archive[key])[identifiers]

    data["original_scenario_ids"] = identifiers.copy()
    data["scenario_ids"] = np.arange(identifiers.size, dtype=np.int64)
    _validate_training_subset(data)
    return data


def _validate_training_subset(data: dict[str, np.ndarray]) -> None:
    heads = np.asarray(data["heads"])
    heads_ic = np.asarray(data["heads_ic"])
    if heads.ndim != 4 or heads_ic.shape != (
        heads.shape[0],
        heads.shape[2],
        heads.shape[3],
    ):
        raise ValueError("sharded head arrays do not satisfy the training contract")
    scenarios, times, rows, columns = heads.shape
    expected_scenario_time = (scenarios, times)
    for key in (
        "R_t",
        "R_t_norm",
        "river_stage",
        "river_norm",
        "chd_left_t",
        "chd_right_t",
        "chd_left_t_norm",
        "chd_right_t_norm",
    ):
        if np.asarray(data[key]).shape != expected_scenario_time:
            raise ValueError(f"{key} shape mismatch")
    if np.asarray(data["Q_t"]).shape != (scenarios, 3, times):
        raise ValueError("Q_t must preserve three well schedules")
    if np.asarray(data["Q_t_norm"]).shape != (scenarios, 3, times):
        raise ValueError("Q_t_norm must preserve three well schedules")
    if np.asarray(data["hk_field"]).shape != (scenarios, rows, columns):
        raise ValueError("hk_field shape mismatch")
    if np.asarray(data["params_norm"]).shape[0] != scenarios:
        raise ValueError("params_norm scenario count mismatch")
    if not np.isfinite(heads).all() or not np.isfinite(heads_ic).all():
        raise ValueError("selected scenario heads contain non-finite values")
