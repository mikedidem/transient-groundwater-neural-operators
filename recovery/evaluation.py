"""Common, leakage-aware evaluation metrics for every surrogate model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BudgetDiagnostics:
    """Per-scenario, per-time water-budget components in m3/day."""

    storage_rate: np.ndarray
    recharge: np.ndarray
    pumping: np.ndarray
    river: np.ndarray
    constant_head: np.ndarray
    residual: np.ndarray
    absolute_error: np.ndarray
    relative_to_sum_absolute_components: np.ndarray
    diagnostic_type: str


@dataclass(frozen=True)
class HeadEvaluation:
    """Common head-error report emitted by every trusted model entry point."""

    scenario_ids: np.ndarray
    scenario: dict[str, np.ndarray]
    temporal: dict[str, np.ndarray]
    spatial: dict[str, np.ndarray]
    boundary: dict[str, np.ndarray]
    initial_condition: dict[str, np.ndarray] | None


def _paired_heads(
    prediction: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction shape {prediction.shape} != target shape {target.shape}"
        )
    if prediction.ndim != 4:
        raise ValueError("head arrays must have shape (scenario,time,row,column)")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("head arrays contain non-finite values")
    return prediction, target


def scenario_metrics(
    prediction: np.ndarray, target: np.ndarray
) -> dict[str, np.ndarray]:
    """Return one consistently aggregated metric value per scenario."""
    prediction, target = _paired_heads(prediction, target)
    axes = (1, 2, 3)
    error = prediction - target
    squared_error_sum = np.sum(error**2, axis=axes)
    target_square_sum = np.sum(target**2, axis=axes)
    target_mean = np.mean(target, axis=axes, keepdims=True)
    centered_square_sum = np.sum((target - target_mean) ** 2, axis=axes)
    r2 = np.full(prediction.shape[0], np.nan, dtype=np.float64)
    variable = centered_square_sum > 0
    r2[variable] = 1.0 - (
        squared_error_sum[variable] / centered_square_sum[variable]
    )
    constant_perfect = (~variable) & (squared_error_sum == 0)
    r2[constant_perfect] = 1.0
    return {
        "rmse_m": np.sqrt(np.mean(error**2, axis=axes)),
        "mae_m": np.mean(np.abs(error), axis=axes),
        "relative_l2": np.sqrt(
            squared_error_sum / np.maximum(target_square_sum, 1e-30)
        ),
        "r2": r2,
    }


def temporal_error_profiles(
    prediction: np.ndarray, target: np.ndarray
) -> dict[str, np.ndarray]:
    """Aggregate across scenario and space, retaining time."""
    prediction, target = _paired_heads(prediction, target)
    error = prediction - target
    axes = (0, 2, 3)
    return {
        "rmse_m": np.sqrt(np.mean(error**2, axis=axes)),
        "mae_m": np.mean(np.abs(error), axis=axes),
    }


def spatial_error_profiles(
    prediction: np.ndarray, target: np.ndarray
) -> dict[str, np.ndarray]:
    """Aggregate across scenario and time, retaining grid cells."""
    prediction, target = _paired_heads(prediction, target)
    error = prediction - target
    axes = (0, 1)
    return {
        "rmse_m": np.sqrt(np.mean(error**2, axis=axes)),
        "mae_m": np.mean(np.abs(error), axis=axes),
    }


def boundary_errors(
    prediction: np.ndarray,
    prescribed_left_m: np.ndarray,
    prescribed_right_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compare predicted boundaries only with prescribed input boundaries."""
    prediction = np.asarray(prediction, dtype=np.float64)
    if prediction.ndim != 4:
        raise ValueError("prediction must have shape (scenario,time,row,column)")
    expected_shape = prediction.shape[:2]
    left = np.asarray(prescribed_left_m, dtype=np.float64)
    right = np.asarray(prescribed_right_m, dtype=np.float64)
    if left.shape != expected_shape or right.shape != expected_shape:
        raise ValueError(
            f"prescribed boundary arrays must have shape {expected_shape}"
        )
    left_error = prediction[:, :, :, 0] - left[:, :, None]
    right_error = prediction[:, :, :, -1] - right[:, :, None]
    return {
        "left_mae_m": np.mean(np.abs(left_error), axis=(1, 2)),
        "right_mae_m": np.mean(np.abs(right_error), axis=(1, 2)),
        "combined_mae_m": np.mean(
            np.abs(np.concatenate((left_error, right_error), axis=2)),
            axis=(1, 2),
        ),
    }


def initial_condition_errors(
    predicted_ic: np.ndarray, target_ic: np.ndarray
) -> dict[str, np.ndarray]:
    predicted_ic = np.asarray(predicted_ic, dtype=np.float64)
    target_ic = np.asarray(target_ic, dtype=np.float64)
    if predicted_ic.shape != target_ic.shape or predicted_ic.ndim != 3:
        raise ValueError("IC arrays must share shape (scenario,row,column)")
    error = predicted_ic - target_ic
    return {
        "rmse_m": np.sqrt(np.mean(error**2, axis=(1, 2))),
        "mae_m": np.mean(np.abs(error), axis=(1, 2)),
    }


def evaluate_heads(
    *,
    scenario_ids: np.ndarray,
    predicted_heads: np.ndarray,
    target_heads: np.ndarray,
    prescribed_left_m: np.ndarray,
    prescribed_right_m: np.ndarray,
    predicted_heads_ic: np.ndarray | None = None,
    target_heads_ic: np.ndarray | None = None,
) -> HeadEvaluation:
    """Evaluate one model through the mandatory common head-metric path.

    Scenario IDs are carried in the report and must be unique. Initial
    conditions are either supplied as a pair or omitted as a pair.
    """
    prediction, target = _paired_heads(predicted_heads, target_heads)
    identifiers = np.asarray(scenario_ids, dtype=np.int64)
    if identifiers.shape != (prediction.shape[0],):
        raise ValueError(
            "scenario_ids must contain one identifier per predicted scenario"
        )
    if np.unique(identifiers).size != identifiers.size:
        raise ValueError("scenario_ids contain duplicates")
    if (predicted_heads_ic is None) != (target_heads_ic is None):
        raise ValueError(
            "predicted_heads_ic and target_heads_ic must be supplied together"
        )
    initial = None
    if predicted_heads_ic is not None and target_heads_ic is not None:
        initial = initial_condition_errors(predicted_heads_ic, target_heads_ic)
    return HeadEvaluation(
        scenario_ids=identifiers.copy(),
        scenario=scenario_metrics(prediction, target),
        temporal=temporal_error_profiles(prediction, target),
        spatial=spatial_error_profiles(prediction, target),
        boundary=boundary_errors(
            prediction, prescribed_left_m, prescribed_right_m
        ),
        initial_condition=initial,
    )


def _scenario_grid(
    values: np.ndarray, scenario_count: int, shape: tuple[int, int], name: str
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.shape == shape:
        values = np.broadcast_to(values[None], (scenario_count, *shape))
    if values.shape != (scenario_count, *shape):
        raise ValueError(
            f"{name} must have shape {shape} or {(scenario_count, *shape)}"
        )
    return values


def _scenario_values(
    values: np.ndarray | float, scenario_count: int, name: str
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 0:
        values = np.full(scenario_count, float(values), dtype=np.float64)
    if values.shape != (scenario_count,):
        raise ValueError(f"{name} must be scalar or shape ({scenario_count},)")
    return values


def _storage_rate(
    predicted_heads: np.ndarray,
    predicted_heads_ic: np.ndarray,
    specific_yield: np.ndarray | float,
    perlen_days: np.ndarray,
    cell_area_m2: float,
) -> np.ndarray:
    scenarios, times, _, _ = predicted_heads.shape
    if predicted_heads_ic.shape != (
        scenarios,
        predicted_heads.shape[2],
        predicted_heads.shape[3],
    ):
        raise ValueError("predicted_heads_ic shape mismatch")
    perlen = np.asarray(perlen_days, dtype=np.float64)
    if perlen.shape != (times,) or np.any(perlen <= 0):
        raise ValueError("perlen_days must be positive with one value per time")
    yield_by_scenario = _scenario_values(
        specific_yield, scenarios, "specific_yield"
    )
    previous = np.concatenate(
        (predicted_heads_ic[:, None], predicted_heads[:, :-1]), axis=1
    )
    # Constant-head columns are prescribed reservoirs and do not accumulate
    # storage in this prediction-only interior-domain balance.
    change = predicted_heads[:, :, :, 1:-1] - previous[:, :, :, 1:-1]
    return (
        yield_by_scenario[:, None]
        * cell_area_m2
        * np.sum(change, axis=(2, 3))
        / perlen[None]
    )


def _budget_result(
    *,
    storage_rate: np.ndarray,
    recharge: np.ndarray,
    pumping: np.ndarray,
    river: np.ndarray,
    constant_head: np.ndarray,
    diagnostic_type: str,
) -> BudgetDiagnostics:
    supplied = recharge + pumping + river + constant_head
    residual = storage_rate - supplied
    denominator = (
        np.abs(storage_rate)
        + np.abs(recharge)
        + np.abs(pumping)
        + np.abs(river)
        + np.abs(constant_head)
    )
    relative = np.abs(residual) / np.maximum(denominator, 1e-12)
    return BudgetDiagnostics(
        storage_rate=storage_rate.astype(np.float64),
        recharge=recharge.astype(np.float64),
        pumping=pumping.astype(np.float64),
        river=river.astype(np.float64),
        constant_head=constant_head.astype(np.float64),
        residual=residual.astype(np.float64),
        absolute_error=np.abs(residual).astype(np.float64),
        relative_to_sum_absolute_components=relative.astype(np.float64),
        diagnostic_type=diagnostic_type,
    )


def prediction_only_conservation(
    *,
    predicted_heads: np.ndarray,
    predicted_heads_ic: np.ndarray,
    hydraulic_conductivity_m_d: np.ndarray,
    specific_yield: np.ndarray | float,
    pumping_m3_d: np.ndarray,
    recharge_m_d: np.ndarray,
    river_stage_m: np.ndarray,
    prescribed_left_m: np.ndarray,
    prescribed_right_m: np.ndarray,
    river_mask: np.ndarray,
    river_conductance_m2_d: np.ndarray | float,
    river_bottom_m: np.ndarray | float,
    perlen_days: np.ndarray,
    delr_m: float,
    delc_m: float,
    aquifer_bottom_m: float = 0.0,
) -> BudgetDiagnostics:
    """Compute a prediction-only cell-centred water-balance diagnostic.

    Positive stress terms add water to the groundwater system. Pumping is
    expected to be negative. No MODFLOW target or budget array is used.
    """
    heads = np.asarray(predicted_heads, dtype=np.float64)
    heads_ic = np.asarray(predicted_heads_ic, dtype=np.float64)
    if heads.ndim != 4:
        raise ValueError("predicted_heads must have shape (N,T,H,W)")
    scenarios, times, rows, columns = heads.shape
    if columns < 3 or rows < 1:
        raise ValueError("grid must contain interior cells")
    if delr_m <= 0 or delc_m <= 0:
        raise ValueError("grid spacing must be positive")
    conductivity = _scenario_grid(
        hydraulic_conductivity_m_d,
        scenarios,
        (rows, columns),
        "hydraulic_conductivity_m_d",
    )
    river_masks = _scenario_grid(
        river_mask, scenarios, (rows, columns), "river_mask"
    ).astype(bool)
    left = np.asarray(prescribed_left_m, dtype=np.float64)
    right = np.asarray(prescribed_right_m, dtype=np.float64)
    recharge_rate = np.asarray(recharge_m_d, dtype=np.float64)
    river_stage = np.asarray(river_stage_m, dtype=np.float64)
    if any(
        values.shape != (scenarios, times)
        for values in (left, right, recharge_rate, river_stage)
    ):
        raise ValueError("time-varying scalar inputs must have shape (N,T)")

    pumping = np.asarray(pumping_m3_d, dtype=np.float64)
    if pumping.ndim == 3:
        pumping = pumping.sum(axis=1)
    if pumping.shape != (scenarios, times):
        raise ValueError("pumping_m3_d must have shape (N,T) or (N,wells,T)")

    cell_area = delr_m * delc_m
    storage = _storage_rate(
        heads, heads_ic, specific_yield, perlen_days, cell_area
    )
    recharge = (
        recharge_rate * cell_area * rows * (columns - 2)
    )

    conductance = _scenario_values(
        river_conductance_m2_d, scenarios, "river_conductance_m2_d"
    )
    river_bottom = _scenario_values(
        river_bottom_m, scenarios, "river_bottom_m"
    )
    river = np.zeros((scenarios, times), dtype=np.float64)
    for scenario in range(scenarios):
        mask = river_masks[scenario].copy()
        mask[:, 0] = False
        mask[:, -1] = False
        # Index the scenario first so boolean grid selection retains time as
        # the leading axis: (time, river_cell).
        river_heads = heads[scenario][:, mask]
        effective_head = np.maximum(
            river_heads, river_bottom[scenario]
        )
        river[scenario] = conductance[scenario] * np.sum(
            river_stage[scenario, :, None] - effective_head, axis=1
        )

    def harmonic(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        return 2.0 * first * second / np.maximum(first + second, 1e-30)

    left_interior = heads[:, :, :, 1]
    right_interior = heads[:, :, :, -2]
    left_boundary_transmissivity = (
        conductivity[:, None, :, 0]
        * np.maximum(left[:, :, None] - aquifer_bottom_m, 0.0)
    )
    left_interior_transmissivity = (
        conductivity[:, None, :, 1]
        * np.maximum(left_interior - aquifer_bottom_m, 0.0)
    )
    right_boundary_transmissivity = (
        conductivity[:, None, :, -1]
        * np.maximum(right[:, :, None] - aquifer_bottom_m, 0.0)
    )
    right_interior_transmissivity = (
        conductivity[:, None, :, -2]
        * np.maximum(right_interior - aquifer_bottom_m, 0.0)
    )
    left_face_conductance = (
        harmonic(
            left_boundary_transmissivity,
            left_interior_transmissivity,
        )
        * delc_m
        / delr_m
    )
    right_face_conductance = (
        harmonic(
            right_boundary_transmissivity,
            right_interior_transmissivity,
        )
        * delc_m
        / delr_m
    )
    boundary = np.sum(
        left_face_conductance * (left[:, :, None] - left_interior)
        + right_face_conductance * (right[:, :, None] - right_interior),
        axis=2,
    )
    return _budget_result(
        storage_rate=storage,
        recharge=recharge,
        pumping=pumping,
        river=river,
        constant_head=boundary,
        diagnostic_type="surrogate_conservation_error",
    )


def hybrid_budget_diagnostic(
    *,
    predicted_heads: np.ndarray,
    predicted_heads_ic: np.ndarray,
    specific_yield: np.ndarray | float,
    pumping_m3_d: np.ndarray,
    recharge_m_d: np.ndarray,
    exact_modflow_river_m3_d: np.ndarray,
    exact_modflow_constant_head_m3_d: np.ndarray,
    perlen_days: np.ndarray,
    delr_m: float,
    delc_m: float,
) -> BudgetDiagnostics:
    """Budget diagnostic that explicitly inserts exact MODFLOW flow labels."""
    heads = np.asarray(predicted_heads, dtype=np.float64)
    heads_ic = np.asarray(predicted_heads_ic, dtype=np.float64)
    scenarios, times, rows, columns = heads.shape
    pumping = np.asarray(pumping_m3_d, dtype=np.float64)
    if pumping.ndim == 3:
        pumping = pumping.sum(axis=1)
    recharge_rate = np.asarray(recharge_m_d, dtype=np.float64)
    river = np.asarray(exact_modflow_river_m3_d, dtype=np.float64)
    constant_head = np.asarray(
        exact_modflow_constant_head_m3_d, dtype=np.float64
    )
    expected = (scenarios, times)
    if any(
        values.shape != expected
        for values in (pumping, recharge_rate, river, constant_head)
    ):
        raise ValueError(f"budget time-series arrays must have shape {expected}")
    cell_area = delr_m * delc_m
    storage = _storage_rate(
        heads, heads_ic, specific_yield, perlen_days, cell_area
    )
    recharge = recharge_rate * cell_area * rows * (columns - 2)
    return _budget_result(
        storage_rate=storage,
        recharge=recharge,
        pumping=pumping,
        river=river,
        constant_head=constant_head,
        diagnostic_type="hybrid_budget_error",
    )
