"""Leakage-free model inputs for Dataset B v2.

All builders read prescribed inputs only. They never read ``heads``,
``heads_ic``, or MODFLOW budget labels. MIONet and DeepONet receive the full
forcing histories through the operator branch. The present FNO receives a
grid-native instantaneous forcing snapshot at each queried time. Those paths
are therefore leakage-free but not information-matched.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from recovery import dataset_b_v2_contract as contract


BRANCH_ARRAYS = (
    "Q_t_norm",
    "R_t_norm",
    "river_norm",
    "chd_left_t_norm",
    "chd_right_t_norm",
    "params_norm",
)

FNO_CHANNEL_NAMES = (
    "x",
    "y",
    "conductivity",
    "river_mask",
    "well_0_mask",
    "well_1_mask",
    "well_2_mask",
    "well_0_pumping",
    "well_1_pumping",
    "well_2_pumping",
    "recharge",
    "river_stage",
    "chd_left",
    "chd_right",
    "time",
)

OPERATOR_LOCAL_FEATURE_NAMES = (
    "conductivity",
    "river_mask",
    "well_0_mask",
    "well_1_mask",
    "well_2_mask",
)


def _indices(values: Sequence[int] | np.ndarray, upper: int, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.int64)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one dimensional")
    if np.any(result < 0) or np.any(result >= upper):
        raise IndexError(f"{name} outside [0, {upper})")
    return result


def _require(data: Mapping[str, np.ndarray], keys: Sequence[str]) -> None:
    missing = [key for key in keys if key not in data]
    if missing:
        raise KeyError("Missing declared input arrays: " + ", ".join(missing))


def _normalized_cell_indices(indices: np.ndarray, size: int) -> np.ndarray:
    """Map the first/last MODFLOW cells exactly to ``-1``/``+1``."""
    if size < 2:
        raise ValueError("spatial grid dimensions must contain at least two cells")
    return (2.0 * indices.astype(np.float32) / (size - 1) - 1.0).astype(
        np.float32
    )


def build_branch_inputs(
    data: Mapping[str, np.ndarray],
    scenario_indices: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return the identical full-forcing branch vector used by all operators."""
    _require(data, BRANCH_ARRAYS)
    count = np.asarray(data["Q_t_norm"]).shape[0]
    scenarios = _indices(scenario_indices, count, "scenario_indices")
    pieces = []
    for key in BRANCH_ARRAYS:
        values = np.asarray(data[key], dtype=np.float32)[scenarios]
        pieces.append(values.reshape(values.shape[0], -1))
    return np.concatenate(pieces, axis=1).astype(np.float32)


def build_query_coordinates(
    data: Mapping[str, np.ndarray],
    row_indices: Sequence[int] | np.ndarray,
    column_indices: Sequence[int] | np.ndarray,
    time_indices: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return normalized ``(x, y, t)`` cell-centre queries."""
    _require(data, ("grid_info", "times_norm"))
    grid = np.asarray(data["grid_info"], dtype=np.float32)
    nrow, ncol = int(grid[0]), int(grid[1])
    rows = _indices(row_indices, nrow, "row_indices")
    columns = _indices(column_indices, ncol, "column_indices")
    times = _indices(
        time_indices, np.asarray(data["times_norm"]).size, "time_indices"
    )
    if not (rows.size == columns.size == times.size):
        raise ValueError("row, column, and time index arrays must have equal length")
    x = _normalized_cell_indices(columns, ncol)
    y = _normalized_cell_indices(rows, nrow)
    t = np.asarray(data["times_norm"], dtype=np.float32)[times]
    return np.column_stack((x, y, t)).astype(np.float32)


def build_operator_inputs(
    data: Mapping[str, np.ndarray],
    scenario_indices: Sequence[int] | np.ndarray,
    row_indices: Sequence[int] | np.ndarray,
    column_indices: Sequence[int] | np.ndarray,
    time_indices: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return common branch vectors and point-query trunks."""
    scenarios = np.asarray(scenario_indices, dtype=np.int64)
    queries = build_query_coordinates(
        data, row_indices, column_indices, time_indices
    )
    if scenarios.size != queries.shape[0]:
        raise ValueError("one scenario index is required for each query")
    return build_branch_inputs(data, scenarios), queries


def build_operator_local_features(
    data: Mapping[str, np.ndarray],
    scenario_indices: Sequence[int] | np.ndarray,
    row_indices: Sequence[int] | np.ndarray,
    column_indices: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return local aquifer and geometry values matching the FNO field channels."""
    _require(data, ("hk_field", "river_mask", "well_loc"))
    conductivity = np.asarray(data["hk_field"], dtype=np.float32)
    if conductivity.ndim != 3:
        raise ValueError("hk_field must have shape (scenario,row,column)")
    count, nrow, ncol = conductivity.shape
    scenarios = _indices(scenario_indices, count, "scenario_indices")
    rows = _indices(row_indices, nrow, "row_indices")
    columns = _indices(column_indices, ncol, "column_indices")
    if not (scenarios.size == rows.size == columns.size):
        raise ValueError("scenario, row, and column index arrays must have equal length")
    conductivity_local = contract.normalize(
        conductivity[scenarios, rows, columns],
        contract.CONDUCTIVITY_BOUNDS_M_D,
    )
    river = np.asarray(data["river_mask"])
    if river.ndim == 3:
        river_local = river[scenarios, rows, columns]
    elif river.ndim == 2:
        river_local = river[rows, columns]
    else:
        raise ValueError("river_mask must have shape (row,column) or (N,row,column)")
    well_locations = np.asarray(data["well_loc"], dtype=np.int64)
    if well_locations.shape != (3, 2):
        raise ValueError("Dataset B v2 requires three fixed well locations")
    well_features = [
        ((rows == row) & (columns == column)).astype(np.float32)
        for row, column in well_locations
    ]
    return np.column_stack(
        (
            conductivity_local,
            np.asarray(river_local, dtype=np.float32),
            *well_features,
        )
    ).astype(np.float32)


def build_operator_initial_inputs(
    data: Mapping[str, np.ndarray],
    scenario_indices: Sequence[int] | np.ndarray,
    row_indices: Sequence[int] | np.ndarray,
    column_indices: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return operator inputs for the separately stored physical ``t=0`` target."""
    _require(data, ("grid_info", "t_ic_norm"))
    grid = np.asarray(data["grid_info"], dtype=np.float32)
    nrow, ncol = int(grid[0]), int(grid[1])
    rows = _indices(row_indices, nrow, "row_indices")
    columns = _indices(column_indices, ncol, "column_indices")
    scenarios = np.asarray(scenario_indices, dtype=np.int64)
    if not (scenarios.size == rows.size == columns.size):
        raise ValueError("scenario, row, and column index arrays must have equal length")
    x = _normalized_cell_indices(columns, ncol)
    y = _normalized_cell_indices(rows, nrow)
    t = np.full(rows.size, float(np.asarray(data["t_ic_norm"]).item()), dtype=np.float32)
    queries = np.column_stack((x, y, t)).astype(np.float32)
    return build_branch_inputs(data, scenarios), queries


def build_fno_inputs(
    data: Mapping[str, np.ndarray],
    scenario_indices: Sequence[int] | np.ndarray,
    time_indices: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return leakage-free FNO fields with shape ``(batch, channel, row, col)``."""
    required = (
        "hk_field",
        "river_mask",
        "well_loc",
        "Q_t_norm",
        "R_t_norm",
        "river_norm",
        "chd_left_t_norm",
        "chd_right_t_norm",
        "times_norm",
    )
    _require(data, required)
    conductivity = np.asarray(data["hk_field"], dtype=np.float32)
    if conductivity.ndim != 3:
        raise ValueError("hk_field must have shape (scenario,row,column)")
    count, nrow, ncol = conductivity.shape
    scenarios = _indices(scenario_indices, count, "scenario_indices")
    times = _indices(
        time_indices, np.asarray(data["times_norm"]).size, "time_indices"
    )
    if scenarios.size != times.size:
        raise ValueError("one time index is required for each scenario index")

    batch = scenarios.size
    x = _normalized_cell_indices(np.arange(ncol, dtype=np.int64), ncol)
    y = _normalized_cell_indices(np.arange(nrow, dtype=np.int64), nrow)
    x_grid = np.broadcast_to(x[None, :], (nrow, ncol))
    y_grid = np.broadcast_to(y[:, None], (nrow, ncol))
    x_batch = np.broadcast_to(x_grid[None], (batch, nrow, ncol))
    y_batch = np.broadcast_to(y_grid[None], (batch, nrow, ncol))

    conductivity_norm = contract.normalize(
        conductivity[scenarios], contract.CONDUCTIVITY_BOUNDS_M_D
    )
    river = np.asarray(data["river_mask"])
    if river.ndim == 3:
        river = river[scenarios]
    elif river.ndim == 2:
        river = np.broadcast_to(river[None], (batch, nrow, ncol))
    else:
        raise ValueError("river_mask must have shape (row,column) or (N,row,column)")
    river = river.astype(np.float32)

    well_locations = np.asarray(data["well_loc"], dtype=np.int64)
    if well_locations.shape != (3, 2):
        raise ValueError("Dataset B v2 requires three fixed well locations")
    well_masks = []
    pumping_fields = []
    pumping = np.asarray(data["Q_t_norm"], dtype=np.float32)
    if pumping.shape[1] != 3:
        raise ValueError("Q_t_norm must preserve three separate well schedules")
    for well_index, (row, column) in enumerate(well_locations):
        mask = np.zeros((nrow, ncol), dtype=np.float32)
        mask[row, column] = 1.0
        mask_batch = np.broadcast_to(mask[None], (batch, nrow, ncol))
        well_masks.append(mask_batch)
        rates = pumping[scenarios, well_index, times]
        pumping_fields.append(rates[:, None, None] * mask_batch)

    def scalar_field(key: str) -> np.ndarray:
        values = np.asarray(data[key], dtype=np.float32)[scenarios, times]
        return np.broadcast_to(values[:, None, None], (batch, nrow, ncol))

    channels = [
        x_batch,
        y_batch,
        conductivity_norm,
        river,
        *well_masks,
        *pumping_fields,
        scalar_field("R_t_norm"),
        scalar_field("river_norm"),
        scalar_field("chd_left_t_norm"),
        scalar_field("chd_right_t_norm"),
        np.broadcast_to(
            np.asarray(data["times_norm"], dtype=np.float32)[times, None, None],
            (batch, nrow, ncol),
        ),
    ]
    return np.stack(channels, axis=1).astype(np.float32)


def build_fno_initial_inputs(
    data: Mapping[str, np.ndarray],
    scenario_indices: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return FNO fields for the physical steady-state target at ``t=0``.

    The steady MODFLOW period uses zero pumping, the first prescribed recharge
    value, the fixed river stage, and the separately saved ``t=0`` boundary
    heads. Solved ``heads_ic`` values are deliberately not read here.
    """
    required = (
        "Q_t_norm",
        "R_t_norm",
        "river_norm",
        "chd_left_ic",
        "chd_right_ic",
        "t_ic_norm",
    )
    _require(data, required)
    count = np.asarray(data["Q_t_norm"]).shape[0]
    scenarios = _indices(scenario_indices, count, "scenario_indices")
    initial: dict[str, np.ndarray] = dict(data)
    zero_pumping_norm = float(
        contract.normalize(
            np.asarray(0.0, dtype=np.float32),
            contract.PUMPING_SCHEDULE_BOUNDS_M3_D,
        )
    )
    initial["Q_t_norm"] = np.full(
        (count, 3, 1), zero_pumping_norm, dtype=np.float32
    )
    initial["R_t_norm"] = np.asarray(data["R_t_norm"], dtype=np.float32)[:, :1]
    initial["river_norm"] = np.asarray(data["river_norm"], dtype=np.float32)[:, :1]
    initial["chd_left_t_norm"] = contract.normalize(
        np.asarray(data["chd_left_ic"], dtype=np.float32),
        contract.BOUNDARY_SERIES_BOUNDS_M,
    )[:, None]
    initial["chd_right_t_norm"] = contract.normalize(
        np.asarray(data["chd_right_ic"], dtype=np.float32),
        contract.BOUNDARY_SERIES_BOUNDS_M,
    )[:, None]
    initial["times_norm"] = np.asarray(
        [float(np.asarray(data["t_ic_norm"]).item())], dtype=np.float32
    )
    return build_fno_inputs(
        initial,
        scenarios,
        np.zeros(scenarios.size, dtype=np.int64),
    )


def declared_input_arrays() -> frozenset[str]:
    """Return and validate the arrays consumed by the shared builders."""
    names = frozenset(
        {
            "Q_t_norm",
            "R_t_norm",
            "river_norm",
            "chd_left_t_norm",
            "chd_right_t_norm",
            "hk_field",
            "river_mask",
            "well_loc",
            "params_norm",
            "grid_info",
            "times_norm",
            "t_ic_norm",
            "chd_left_ic",
            "chd_right_ic",
        }
    )
    contract.assert_inference_inputs_are_leakage_free(names)
    return names
