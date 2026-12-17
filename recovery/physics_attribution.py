"""Paired uncertainty and hydrological attribution for frozen surrogates.

The functions in this module operate on already-generated predictions.  They
do not select checkpoints, tune hyperparameters, or read a dataset split.
Scenario is the independent resampling unit throughout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import numpy as np


@dataclass(frozen=True)
class CellBalanceTerms:
    """Finite-volume terms for one scenario, in m3/day per cell."""

    storage: np.ndarray
    lateral_inflow: np.ndarray
    constant_head_inflow: np.ndarray
    recharge: np.ndarray
    pumping: np.ndarray
    river: np.ndarray
    residual: np.ndarray


def _checked_head_pair(
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    first_array = np.asarray(first, dtype=np.float64)
    second_array = np.asarray(second, dtype=np.float64)
    if first_array.shape != second_array.shape:
        raise ValueError("head arrays must have identical shapes")
    if first_array.ndim != 3:
        raise ValueError("one-scenario heads must have shape (time,row,column)")
    if not np.isfinite(first_array).all() or not np.isfinite(second_array).all():
        raise ValueError("head arrays contain non-finite values")
    return first_array, second_array


def _harmonic(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return 2.0 * first * second / np.maximum(first + second, 1e-30)


def finite_volume_cell_terms(
    *,
    heads_m: np.ndarray,
    heads_ic_m: np.ndarray,
    hydraulic_conductivity_m_d: np.ndarray,
    specific_yield: float,
    pumping_m3_d: np.ndarray,
    well_locations: np.ndarray,
    recharge_m_d: np.ndarray,
    river_stage_m: np.ndarray,
    river_mask: np.ndarray,
    river_conductance_m2_d: float,
    river_bottom_m: float,
    perlen_days: np.ndarray,
    delr_m: float,
    delc_m: float,
    aquifer_bottom_m: float = 0.0,
) -> CellBalanceTerms:
    """Return the validated discrete cell balance for one scenario.

    The equation is the same LPF-style finite-volume equation used by the
    PIMIONet residual.  Positive source terms and face terms add water to the
    cell.  Constant-head columns are prescribed reservoirs, so their entries
    are NaN; their exchange with columns 1 and -2 is reported separately.
    """

    heads = np.asarray(heads_m, dtype=np.float64)
    if heads.ndim != 3:
        raise ValueError("heads_m must have shape (time,row,column)")
    times, rows, columns = heads.shape
    if rows < 1 or columns < 3:
        raise ValueError("grid must include at least one row and three columns")
    if delr_m <= 0.0 or delc_m <= 0.0 or specific_yield <= 0.0:
        raise ValueError("grid spacing and specific yield must be positive")

    initial = np.asarray(heads_ic_m, dtype=np.float64)
    conductivity = np.asarray(hydraulic_conductivity_m_d, dtype=np.float64)
    river_grid = np.asarray(river_mask, dtype=bool)
    if initial.shape != (rows, columns):
        raise ValueError("heads_ic_m shape mismatch")
    if conductivity.shape != (rows, columns):
        raise ValueError("hydraulic_conductivity_m_d shape mismatch")
    if river_grid.shape != (rows, columns):
        raise ValueError("river_mask shape mismatch")

    period_length = np.asarray(perlen_days, dtype=np.float64)
    recharge = np.asarray(recharge_m_d, dtype=np.float64)
    river_stage = np.asarray(river_stage_m, dtype=np.float64)
    if any(values.shape != (times,) for values in (period_length, recharge, river_stage)):
        raise ValueError("time series must contain one value per period")
    if np.any(period_length <= 0.0):
        raise ValueError("period lengths must be positive")

    wells = np.asarray(well_locations, dtype=np.int64)
    pumping = np.asarray(pumping_m3_d, dtype=np.float64)
    if wells.ndim != 2 or wells.shape[1] != 2:
        raise ValueError("well_locations must have shape (well,2)")
    if pumping.shape != (wells.shape[0], times):
        raise ValueError("pumping_m3_d must have shape (well,time)")

    transmissivity = conductivity[None] * np.maximum(
        heads - aquifer_bottom_m,
        0.0,
    )
    net_face_inflow = np.zeros_like(heads)
    constant_head_inflow = np.zeros_like(heads)

    center = heads[:, :, 1:-1]
    center_t = transmissivity[:, :, 1:-1]

    left_flow = (
        _harmonic(center_t, transmissivity[:, :, :-2])
        * (delc_m / delr_m)
        * (heads[:, :, :-2] - center)
    )
    right_flow = (
        _harmonic(center_t, transmissivity[:, :, 2:])
        * (delc_m / delr_m)
        * (heads[:, :, 2:] - center)
    )
    net_face_inflow[:, :, 1:-1] += left_flow + right_flow
    constant_head_inflow[:, :, 1] += left_flow[:, :, 0]
    constant_head_inflow[:, :, -2] += right_flow[:, :, -1]

    if rows > 1:
        upward = (
            _harmonic(
                transmissivity[:, 1:, 1:-1],
                transmissivity[:, :-1, 1:-1],
            )
            * (delr_m / delc_m)
            * (heads[:, :-1, 1:-1] - heads[:, 1:, 1:-1])
        )
        downward = (
            _harmonic(
                transmissivity[:, :-1, 1:-1],
                transmissivity[:, 1:, 1:-1],
            )
            * (delr_m / delc_m)
            * (heads[:, 1:, 1:-1] - heads[:, :-1, 1:-1])
        )
        net_face_inflow[:, 1:, 1:-1] += upward
        net_face_inflow[:, :-1, 1:-1] += downward

    # Separate prescribed-boundary exchange from aquifer-to-aquifer exchange.
    lateral_inflow = net_face_inflow - constant_head_inflow
    previous = np.concatenate((initial[None], heads[:-1]), axis=0)
    cell_area = delr_m * delc_m

    storage = np.zeros_like(heads)
    storage[:, :, 1:-1] = (
        specific_yield
        * cell_area
        * (heads[:, :, 1:-1] - previous[:, :, 1:-1])
        / period_length[:, None, None]
    )
    recharge_grid = np.zeros_like(heads)
    recharge_grid[:, :, 1:-1] = recharge[:, None, None] * cell_area

    pumping_grid = np.zeros_like(heads)
    for well_index, (row, column) in enumerate(wells):
        if not (0 <= row < rows and 0 < column < columns - 1):
            raise ValueError("well lies outside the variable-head domain")
        pumping_grid[:, row, column] += pumping[well_index]

    river_exchange = np.zeros_like(heads)
    active_river = river_grid.copy()
    active_river[:, 0] = False
    active_river[:, -1] = False
    river_exchange[:, active_river] = river_conductance_m2_d * (
        river_stage[:, None]
        - np.maximum(heads[:, active_river], river_bottom_m)
    )

    residual = (
        storage
        - net_face_inflow
        - recharge_grid
        - pumping_grid
        - river_exchange
    )
    for values in (
        storage,
        lateral_inflow,
        constant_head_inflow,
        recharge_grid,
        pumping_grid,
        river_exchange,
        residual,
    ):
        values[:, :, 0] = np.nan
        values[:, :, -1] = np.nan

    return CellBalanceTerms(
        storage=storage,
        lateral_inflow=lateral_inflow,
        constant_head_inflow=constant_head_inflow,
        recharge=recharge_grid,
        pumping=pumping_grid,
        river=river_exchange,
        residual=residual,
    )


def paired_bootstrap_summary(
    a1_values: np.ndarray,
    a2_values: np.ndarray,
    *,
    seed: int = 20260803,
    replicates: int = 10_000,
) -> dict[str, object]:
    """Summarize paired scenario values with scenario-level bootstrap CIs."""

    a1 = np.asarray(a1_values, dtype=np.float64)
    a2 = np.asarray(a2_values, dtype=np.float64)
    if a1.shape != a2.shape or a1.ndim != 1 or a1.size < 2:
        raise ValueError("paired arrays must be one-dimensional and equal length")
    if replicates < 1_000:
        raise ValueError("at least 1,000 bootstrap replicates are required")
    if not np.isfinite(a1).all() or not np.isfinite(a2).all():
        raise ValueError("paired arrays contain non-finite values")
    if np.any(a1 <= 0.0):
        raise ValueError("A1 values must be positive for ratio summaries")

    difference = a2 - a1
    ratio = a2 / a1
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, a1.size, size=(replicates, a1.size))
    sampled_a1 = a1[sample]
    sampled_a2 = a2[sample]
    sampled_difference = sampled_a2 - sampled_a1
    statistics = {
        "mean_difference": np.mean(sampled_difference, axis=1),
        "median_difference": np.median(sampled_difference, axis=1),
        "ratio_of_means": np.mean(sampled_a2, axis=1)
        / np.mean(sampled_a1, axis=1),
        "median_scenario_ratio": np.median(
            sampled_a2 / sampled_a1,
            axis=1,
        ),
    }

    def interval(values: np.ndarray) -> list[float]:
        return [float(item) for item in np.quantile(values, (0.025, 0.975))]

    return {
        "scenario_count": int(a1.size),
        "bootstrap_seed": int(seed),
        "bootstrap_replicates": int(replicates),
        "a1_mean": float(np.mean(a1)),
        "a2_mean": float(np.mean(a2)),
        "a1_median": float(np.median(a1)),
        "a2_median": float(np.median(a2)),
        "mean_difference_a2_minus_a1": float(np.mean(difference)),
        "median_difference_a2_minus_a1": float(np.median(difference)),
        "ratio_of_means_a2_over_a1": float(np.mean(a2) / np.mean(a1)),
        "median_scenario_ratio_a2_over_a1": float(np.median(ratio)),
        "a2_improvement_fraction": float(np.mean(difference < 0.0)),
        "confidence_intervals_95_percent": {
            name: interval(values) for name, values in statistics.items()
        },
        "resampling_unit": "complete forcing scenario",
        "interpretation": (
            "Scenario bootstrap quantifies forcing-scenario variability; "
            "it is not training-seed replication."
        ),
    }


def nearest_mask_distance_m(
    mask: np.ndarray,
    *,
    delr_m: float,
    delc_m: float,
) -> np.ndarray:
    """Exact Euclidean distance from every cell centre to a true mask cell."""

    selected = np.argwhere(np.asarray(mask, dtype=bool))
    if selected.size == 0:
        raise ValueError("distance source mask is empty")
    rows, columns = np.asarray(mask).shape
    row_grid, column_grid = np.indices((rows, columns))
    result = np.full((rows, columns), np.inf, dtype=np.float64)
    for source_row, source_column in selected:
        distance = np.sqrt(
            ((row_grid - source_row) * delc_m) ** 2
            + ((column_grid - source_column) * delr_m) ** 2
        )
        result = np.minimum(result, distance)
    return result


def predefined_spatial_masks(
    *,
    river_mask: np.ndarray,
    well_locations: np.ndarray,
    hydraulic_conductivity_m_d: np.ndarray,
    delr_m: float,
    delc_m: float,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Build error-independent spatial masks fixed by geometry and K."""

    river = np.asarray(river_mask, dtype=bool)
    conductivity = np.asarray(hydraulic_conductivity_m_d, dtype=np.float64)
    if river.shape != conductivity.shape or river.ndim != 2:
        raise ValueError("river and conductivity grids must share shape")
    rows, columns = river.shape
    interior = np.ones_like(river)
    interior[:, 0] = False
    interior[:, -1] = False
    boundary = ~interior

    wells = np.zeros_like(river)
    for row, column in np.asarray(well_locations, dtype=np.int64):
        wells[row, column] = True
    river_distance = nearest_mask_distance_m(
        river & interior,
        delr_m=delr_m,
        delc_m=delc_m,
    )
    well_distance = nearest_mask_distance_m(
        wells,
        delr_m=delr_m,
        delc_m=delc_m,
    )
    cell_scale = max(delr_m, delc_m)

    near_boundary = np.zeros_like(river)
    near_columns = min(5, max((columns - 2) // 2, 1))
    near_boundary[:, 1 : 1 + near_columns] = True
    near_boundary[:, -1 - near_columns : -1] = True
    near_boundary &= interior
    no_flow_rows = np.zeros_like(river)
    no_flow_rows[[0, -1], 1:-1] = True

    interior_k = conductivity[interior]
    low_k, high_k = np.quantile(interior_k, (0.25, 0.75))
    masks: dict[str, np.ndarray] = {
        "all_variable_head_cells": interior,
        "river_cells": river & interior,
        "distance_to_river_0_to_5_cells": (
            (river_distance <= 5.0 * cell_scale) & interior
        ),
        "distance_to_river_5_to_15_cells": (
            (river_distance > 5.0 * cell_scale)
            & (river_distance <= 15.0 * cell_scale)
            & interior
        ),
        "distance_to_river_over_15_cells": (
            (river_distance > 15.0 * cell_scale) & interior
        ),
        "well_cells": wells & interior,
        "distance_to_well_0_to_2_cells": (
            (well_distance <= 2.0 * cell_scale) & interior
        ),
        "distance_to_well_2_to_5_cells": (
            (well_distance > 2.0 * cell_scale)
            & (well_distance <= 5.0 * cell_scale)
            & interior
        ),
        "distance_to_well_5_to_10_cells": (
            (well_distance > 5.0 * cell_scale)
            & (well_distance <= 10.0 * cell_scale)
            & interior
        ),
        "distance_to_well_over_10_cells": (
            (well_distance > 10.0 * cell_scale) & interior
        ),
        "constant_head_boundaries": boundary,
        "constant_head_exchange_cells": (
            np.indices(river.shape)[1] == 1
        )
        | (np.indices(river.shape)[1] == columns - 2),
        "near_constant_head_interior": near_boundary,
        "no_flow_row_edges": no_flow_rows,
        "low_conductivity_q1": (conductivity <= low_k) & interior,
        "middle_conductivity_q2_q3": (
            (conductivity > low_k) & (conductivity < high_k) & interior
        ),
        "high_conductivity_q4": (conductivity >= high_k) & interior,
    }

    # A mutually exclusive hydrological-zone view for grouped plots.
    remaining = interior.copy()
    for name, mask in (
        ("primary_river", river & interior),
        (
            "primary_well_neighbourhood",
            (well_distance <= 2.0 * cell_scale) & interior,
        ),
        ("primary_near_constant_head", near_boundary),
        ("primary_no_flow_row_edge", no_flow_rows),
    ):
        selected = mask & remaining
        masks[name] = selected
        remaining &= ~selected
    masks["primary_other_interior"] = remaining

    metadata = {
        "masks_overlap_unless_prefixed_primary": True,
        "primary_precedence": [
            "river",
            "well_neighbourhood_within_2_cells",
            "near_constant_head_within_5_columns",
            "no_flow_row_edge",
            "other_interior",
        ],
        "conductivity_q25_m_d": float(low_k),
        "conductivity_q75_m_d": float(high_k),
        "cell_counts": {
            name: int(np.count_nonzero(mask)) for name, mask in masks.items()
        },
    }
    return masks, metadata


def _gradient_components(heads: np.ndarray, delr_m: float, delc_m: float):
    row_gradient, column_gradient = np.gradient(
        np.asarray(heads, dtype=np.float64),
        delc_m,
        delr_m,
        axis=(-2, -1),
        edge_order=1,
    )
    return row_gradient, column_gradient


def _spatial_median(
    values: np.ndarray,
    *,
    rows_per_block: int = 5,
) -> np.ndarray:
    if values.ndim != 4:
        raise ValueError("values must have shape (scenario,time,row,column)")
    output = np.empty(values.shape[2:], dtype=np.float64)
    for start in range(0, values.shape[2], rows_per_block):
        stop = min(start + rows_per_block, values.shape[2])
        block = values[:, :, start:stop]
        flattened = block.reshape(block.shape[0] * block.shape[1], -1)
        valid = np.any(np.isfinite(flattened), axis=0)
        reduced = np.full(flattened.shape[1], np.nan, dtype=np.float64)
        reduced[valid] = np.nanmedian(flattened[:, valid], axis=0)
        output[start:stop] = reduced.reshape(block.shape[2:])
    return output


def _spatial_nanmean(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    count = np.sum(finite, axis=(0, 1))
    total = np.nansum(values, axis=(0, 1), dtype=np.float64)
    return np.divide(
        total,
        count,
        out=np.full(values.shape[2:], np.nan, dtype=np.float64),
        where=count > 0,
    )


def analyse_prediction_pair(
    *,
    a1_heads_m: np.ndarray,
    a1_heads_ic_m: np.ndarray,
    a2_heads_m: np.ndarray,
    a2_heads_ic_m: np.ndarray,
    target_heads_m: np.ndarray,
    target_heads_ic_m: np.ndarray,
    hydraulic_conductivity_m_d: np.ndarray,
    specific_yield: float,
    pumping_m3_d: np.ndarray,
    well_locations: np.ndarray,
    recharge_m_d: np.ndarray,
    river_stage_m: np.ndarray,
    prescribed_left_m: np.ndarray,
    prescribed_right_m: np.ndarray,
    river_mask: np.ndarray,
    river_conductance_m2_d: float,
    river_bottom_m: float,
    perlen_days: np.ndarray,
    delr_m: float,
    delc_m: float,
    aquifer_bottom_m: float = 0.0,
    temporary_directory: Path | None = None,
) -> tuple[dict[str, np.ndarray], list[dict[str, object]], dict[str, object]]:
    """Compute maps and scenario-level group rows for one frozen A1/A2 pair."""

    arrays = [
        np.asarray(values, dtype=np.float32)
        for values in (a1_heads_m, a2_heads_m, target_heads_m)
    ]
    if arrays[0].shape != arrays[1].shape or arrays[0].shape != arrays[2].shape:
        raise ValueError("A1, A2, and target heads must share shape")
    if arrays[0].ndim != 4:
        raise ValueError("heads must have shape (scenario,time,row,column)")
    scenarios, times, rows, columns = arrays[0].shape
    initial_arrays = [
        np.asarray(values, dtype=np.float32)
        for values in (a1_heads_ic_m, a2_heads_ic_m, target_heads_ic_m)
    ]
    if any(values.shape != (scenarios, rows, columns) for values in initial_arrays):
        raise ValueError("initial-head arrays have incompatible shapes")

    conductivity = np.asarray(hydraulic_conductivity_m_d, dtype=np.float64)
    if conductivity.ndim == 2:
        conductivity = np.broadcast_to(conductivity, (scenarios, rows, columns))
    if conductivity.shape != (scenarios, rows, columns):
        raise ValueError("conductivity must be fixed grid or one grid per scenario")
    river = np.asarray(river_mask, dtype=bool)
    if river.ndim == 2:
        river = np.broadcast_to(river, (scenarios, rows, columns))
    if river.shape != (scenarios, rows, columns):
        raise ValueError("river mask must be fixed grid or one grid per scenario")
    if not np.all(river == river[0]):
        raise ValueError("predefined spatial analysis requires fixed river geometry")
    if not np.allclose(conductivity, conductivity[0], rtol=0.0, atol=0.0):
        raise ValueError("predefined conductivity groups require a fixed K field")

    masks, mask_metadata = predefined_spatial_masks(
        river_mask=river[0],
        well_locations=well_locations,
        hydraulic_conductivity_m_d=conductivity[0],
        delr_m=delr_m,
        delc_m=delc_m,
    )
    head_change = np.abs(arrays[1] - arrays[2]) - np.abs(arrays[0] - arrays[2])
    head_change_mean = np.mean(head_change, axis=(0, 1), dtype=np.float64)
    head_change_median = _spatial_median(head_change)
    head_improvement_fraction = np.mean(head_change < 0.0, axis=(0, 1))

    created_temp = None
    if temporary_directory is None:
        created_temp = tempfile.TemporaryDirectory(prefix="physics_attribution_")
        temporary_directory = Path(created_temp.name)
    temporary_directory.mkdir(parents=True, exist_ok=True)
    balance_path = temporary_directory / "balance_error_change.float32.dat"
    balance_change = np.memmap(
        balance_path,
        mode="w+",
        dtype=np.float32,
        shape=(scenarios, times, rows, columns),
    )
    group_rows: list[dict[str, object]] = []
    truth_residual_maximum = 0.0
    truth_residual_square_sum = 0.0
    truth_residual_count = 0

    recharge_all = np.asarray(recharge_m_d, dtype=np.float64)
    stage_all = np.asarray(river_stage_m, dtype=np.float64)
    left_all = np.asarray(prescribed_left_m, dtype=np.float64)
    right_all = np.asarray(prescribed_right_m, dtype=np.float64)
    pumping_all = np.asarray(pumping_m3_d, dtype=np.float64)
    if recharge_all.shape != (scenarios, times):
        raise ValueError("recharge_m_d must have shape (scenario,time)")
    if stage_all.shape != (scenarios, times):
        raise ValueError("river_stage_m must have shape (scenario,time)")
    if left_all.shape != (scenarios, times) or right_all.shape != (
        scenarios,
        times,
    ):
        raise ValueError("prescribed boundary heads must have shape (scenario,time)")
    if pumping_all.shape[:1] != (scenarios,) or pumping_all.shape[-1] != times:
        raise ValueError("pumping_m3_d must have shape (scenario,well,time)")

    time_groups = {
        "time_early": np.arange(times) < times // 3,
        "time_middle": (np.arange(times) >= times // 3)
        & (np.arange(times) < 2 * times // 3),
        "time_late": np.arange(times) >= 2 * times // 3,
    }
    recharge_q25, recharge_q75 = np.quantile(recharge_all, (0.25, 0.75))

    def terms_for(values, initial, scenario):
        return finite_volume_cell_terms(
            heads_m=values[scenario],
            heads_ic_m=initial[scenario],
            hydraulic_conductivity_m_d=conductivity[scenario],
            specific_yield=specific_yield,
            pumping_m3_d=pumping_all[scenario],
            well_locations=well_locations,
            recharge_m_d=recharge_all[scenario],
            river_stage_m=stage_all[scenario],
            river_mask=river[scenario],
            river_conductance_m2_d=river_conductance_m2_d,
            river_bottom_m=river_bottom_m,
            perlen_days=perlen_days,
            delr_m=delr_m,
            delc_m=delc_m,
            aquifer_bottom_m=aquifer_bottom_m,
        )

    def record_group(
        scenario: int,
        group_name: str,
        mask: np.ndarray,
        truth_terms: CellBalanceTerms,
        a1_terms: CellBalanceTerms,
        a2_terms: CellBalanceTerms,
    ) -> None:
        if mask.ndim == 1:
            selected = np.broadcast_to(mask[:, None, None], (times, rows, columns))
        elif mask.ndim == 2:
            selected = np.broadcast_to(mask[None], (times, rows, columns))
        elif mask.ndim == 3:
            selected = mask
        else:
            raise ValueError("group mask has unsupported rank")
        selected_head = selected
        selected_balance = selected & np.isfinite(truth_terms.residual)
        if not np.any(selected_head):
            return

        truth = arrays[2][scenario]
        a1 = arrays[0][scenario]
        a2 = arrays[1][scenario]
        row: dict[str, object] = {
            "scenario_index": scenario,
            "group": group_name,
            "head_sample_count": int(np.count_nonzero(selected_head)),
            "balance_sample_count": int(np.count_nonzero(selected_balance)),
            "a1_head_rmse_m": float(
                np.sqrt(np.mean((a1[selected_head] - truth[selected_head]) ** 2))
            ),
            "a2_head_rmse_m": float(
                np.sqrt(np.mean((a2[selected_head] - truth[selected_head]) ** 2))
            ),
            "a1_head_mae_m": float(np.mean(np.abs(a1[selected_head] - truth[selected_head]))),
            "a2_head_mae_m": float(np.mean(np.abs(a2[selected_head] - truth[selected_head]))),
        }
        if np.any(selected_balance):
            a1_balance_error = np.abs(a1_terms.residual - truth_terms.residual)
            a2_balance_error = np.abs(a2_terms.residual - truth_terms.residual)
            row.update(
                {
                    "a1_cell_balance_mae_m3_d": float(
                        np.mean(a1_balance_error[selected_balance])
                    ),
                    "a2_cell_balance_mae_m3_d": float(
                        np.mean(a2_balance_error[selected_balance])
                    ),
                    "a1_storage_mae_m3_d": float(
                        np.mean(
                            np.abs(a1_terms.storage - truth_terms.storage)[
                                selected_balance
                            ]
                        )
                    ),
                    "a2_storage_mae_m3_d": float(
                        np.mean(
                            np.abs(a2_terms.storage - truth_terms.storage)[
                                selected_balance
                            ]
                        )
                    ),
                    "a1_river_exchange_mae_m3_d": float(
                        np.mean(
                            np.abs(a1_terms.river - truth_terms.river)[
                                selected_balance
                            ]
                        )
                    ),
                    "a2_river_exchange_mae_m3_d": float(
                        np.mean(
                            np.abs(a2_terms.river - truth_terms.river)[
                                selected_balance
                            ]
                        )
                    ),
                    "a1_constant_head_exchange_mae_m3_d": float(
                        np.mean(
                            np.abs(
                                a1_terms.constant_head_inflow
                                - truth_terms.constant_head_inflow
                            )[selected_balance]
                        )
                    ),
                    "a2_constant_head_exchange_mae_m3_d": float(
                        np.mean(
                            np.abs(
                                a2_terms.constant_head_inflow
                                - truth_terms.constant_head_inflow
                            )[selected_balance]
                        )
                    ),
                }
            )
        group_rows.append(row)

    for scenario in range(scenarios):
        truth_terms = terms_for(arrays[2], initial_arrays[2], scenario)
        finite_truth_residual = truth_terms.residual[
            np.isfinite(truth_terms.residual)
        ]
        truth_residual_maximum = max(
            truth_residual_maximum,
            float(np.max(np.abs(finite_truth_residual))),
        )
        truth_residual_square_sum += float(
            np.sum(finite_truth_residual**2)
        )
        truth_residual_count += int(finite_truth_residual.size)
        if truth_residual_maximum > 0.11:
            raise RuntimeError(
                "official-validation MODFLOW truth residual exceeds 0.11 m3/day"
            )
        a1_terms = terms_for(arrays[0], initial_arrays[0], scenario)
        a2_terms = terms_for(arrays[1], initial_arrays[1], scenario)
        a1_balance_error = np.abs(a1_terms.residual - truth_terms.residual)
        a2_balance_error = np.abs(a2_terms.residual - truth_terms.residual)
        balance_change[scenario] = (a2_balance_error - a1_balance_error).astype(
            np.float32
        )

        for group_name, group_mask in masks.items():
            record_group(
                scenario,
                group_name,
                group_mask,
                truth_terms,
                a1_terms,
                a2_terms,
            )
        for group_name, group_mask in time_groups.items():
            record_group(
                scenario,
                group_name,
                group_mask,
                truth_terms,
                a1_terms,
                a2_terms,
            )

        pumping_active = np.any(np.abs(pumping_all[scenario]) > 0.0, axis=0)
        dynamic_time_groups = {
            "pumping_active": pumping_active,
            "pumping_inactive": ~pumping_active,
            "recharge_low_q1": recharge_all[scenario] <= recharge_q25,
            "recharge_high_q4": recharge_all[scenario] >= recharge_q75,
        }
        boundary_mean = 0.5 * (left_all[scenario] + right_all[scenario])
        boundary_change = np.diff(boundary_mean, prepend=boundary_mean[0])
        dynamic_time_groups["boundary_head_increasing"] = boundary_change > 0.0
        dynamic_time_groups["boundary_head_decreasing"] = boundary_change < 0.0
        for group_name, group_mask in dynamic_time_groups.items():
            record_group(
                scenario,
                group_name,
                group_mask,
                truth_terms,
                a1_terms,
                a2_terms,
            )

        truth_row_gradient, truth_column_gradient = _gradient_components(
            arrays[2][scenario],
            delr_m,
            delc_m,
        )
        gradient_magnitude = np.sqrt(
            truth_row_gradient**2 + truth_column_gradient**2
        )
        gradient_mask = np.broadcast_to(masks["all_variable_head_cells"], gradient_magnitude.shape)
        ranked = np.where(gradient_mask, gradient_magnitude, np.nan)
        q25 = np.nanquantile(ranked, 0.25, axis=(1, 2))
        q75 = np.nanquantile(ranked, 0.75, axis=(1, 2))
        gradient_groups = {
            "head_gradient_low_within_period_q1": gradient_mask
            & (gradient_magnitude <= q25[:, None, None]),
            "head_gradient_high_within_period_q4": gradient_mask
            & (gradient_magnitude >= q75[:, None, None]),
        }
        exchange_magnitude = (
            np.abs(truth_terms.lateral_inflow)
            + np.abs(truth_terms.constant_head_inflow)
            + np.abs(truth_terms.river)
        )
        storage_magnitude = np.abs(truth_terms.storage)
        gradient_groups["storage_dominated"] = gradient_mask & (
            storage_magnitude > exchange_magnitude
        )
        gradient_groups["exchange_dominated"] = gradient_mask & (
            exchange_magnitude >= storage_magnitude
        )
        for group_name, group_mask in gradient_groups.items():
            record_group(
                scenario,
                group_name,
                group_mask,
                truth_terms,
                a1_terms,
                a2_terms,
            )

    balance_change.flush()
    balance_change_mean = _spatial_nanmean(balance_change)
    balance_change_median = _spatial_median(balance_change)
    balance_improved = np.where(
        np.isfinite(balance_change),
        balance_change < 0.0,
        np.nan,
    )
    balance_improvement_fraction = _spatial_nanmean(balance_improved)
    valid_balance = np.isfinite(balance_change_median)
    category = np.zeros((rows, columns), dtype=np.uint8)
    category[valid_balance & (head_change_median < 0.0) & (balance_change_median < 0.0)] = 1
    category[valid_balance & (head_change_median < 0.0) & (balance_change_median >= 0.0)] = 2
    category[valid_balance & (head_change_median >= 0.0) & (balance_change_median < 0.0)] = 3
    category[valid_balance & (head_change_median >= 0.0) & (balance_change_median >= 0.0)] = 4

    temporal_head = np.mean(head_change, axis=(2, 3))
    temporal_balance = np.nanmean(balance_change, axis=(2, 3))
    maps = {
        "head_absolute_error_change_mean_m": head_change_mean,
        "head_absolute_error_change_median_m": head_change_median,
        "head_improvement_fraction": head_improvement_fraction,
        "cell_balance_absolute_error_change_mean_m3_d": balance_change_mean,
        "cell_balance_absolute_error_change_median_m3_d": balance_change_median,
        "cell_balance_improvement_fraction": balance_improvement_fraction,
        "agreement_conflict_category": category,
        "temporal_head_change_scenario_median_m": np.median(temporal_head, axis=0),
        "temporal_head_change_scenario_q25_m": np.quantile(temporal_head, 0.25, axis=0),
        "temporal_head_change_scenario_q75_m": np.quantile(temporal_head, 0.75, axis=0),
        "temporal_balance_change_scenario_median_m3_d": np.nanmedian(temporal_balance, axis=0),
        "temporal_balance_change_scenario_q25_m3_d": np.nanquantile(temporal_balance, 0.25, axis=0),
        "temporal_balance_change_scenario_q75_m3_d": np.nanquantile(temporal_balance, 0.75, axis=0),
    }
    metadata = {
        "scenario_count": scenarios,
        "time_count": times,
        "grid_shape": [rows, columns],
        "head_change_sign": "negative means A2 improved absolute head error",
        "balance_change_sign": (
            "negative means A2 improved absolute finite-volume residual error "
            "relative to the MODFLOW truth residual"
        ),
        "category_codes": {
            "0": "not evaluated for cell balance",
            "1": "both head and balance improve",
            "2": "head improves and balance worsens",
            "3": "balance improves and head worsens",
            "4": "both head and balance worsen",
        },
        "gradient_groups": (
            "within-scenario-period quartiles of MODFLOW head-gradient magnitude"
        ),
        "dominance_rule": (
            "storage dominated when |storage| exceeds |lateral inflow| + "
            "|constant-head inflow| + |river exchange|; otherwise exchange dominated"
        ),
        "recharge_q25_m_d": float(recharge_q25),
        "recharge_q75_m_d": float(recharge_q75),
        "modflow_truth_residual_rms_m3_d": float(
            np.sqrt(truth_residual_square_sum / truth_residual_count)
        ),
        "modflow_truth_residual_maximum_absolute_m3_d": (
            truth_residual_maximum
        ),
        "spatial_masks": mask_metadata,
    }
    del balance_change
    if created_temp is not None:
        created_temp.cleanup()
    return maps, group_rows, metadata
