"""Dataset B v2 forcing generation and contract validation.

This module deliberately has no FloPy or PyTorch dependency. It defines the
information contract independently of the simulator and model architecture so
the same saved arrays can be validated and consumed by every surrogate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


SCHEMA_VERSION = "B_v2.0"
T_IC_DAYS = np.float32(0.0)
PERLEN_DAYS = np.asarray([0.25] * 4 + [1.0] * 89, dtype=np.float32)
TRANSIENT_TIMES_DAYS = np.cumsum(PERLEN_DAYS, dtype=np.float32)
STRESS_PERIOD_START_DAYS = np.concatenate(
    (np.asarray([T_IC_DAYS], dtype=np.float32), TRANSIENT_TIMES_DAYS[:-1])
)
TIME_BOUNDS_DAYS = (0.0, 90.0)

BASE_PUMPING_BOUNDS_M3_D = (-5000.0, -200.0)
PUMPING_SCHEDULE_BOUNDS_M3_D = (-5000.0, 0.0)
RECHARGE_BOUNDS_M_D = (1.5e-5, 5.0e-4)
RIVER_STAGE_BOUNDS_M = (5.0, 26.0)
BOUNDARY_MEAN_BOUNDS_M = (12.0, 22.0)
BOUNDARY_AMPLITUDE_BOUNDS_M = (2.0, 5.0)
BOUNDARY_PERIOD_BOUNDS_DAYS = (30.0, 90.0)
BOUNDARY_TREND_MAGNITUDE_BOUNDS_M = (2.0, 4.0)
# Design extrema: mean +/- amplitude +/- signed trend.
BOUNDARY_SERIES_BOUNDS_M = (3.0, 31.0)
CONDUCTIVITY_BOUNDS_M_D = (3.0, 120.0)

PUMP_BLOCK_DAYS = 10.0
PUMP_RECOVERY_PROBABILITY = 0.40
PUMP_VARIATION_FRACTION = 0.35

PRIMARY_INFERENCE_INPUTS = frozenset(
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
TARGET_OR_SIMULATOR_LABELS = frozenset(
    {
        "heads",
        "heads_ic",
        "flux_riv",
        "flux_chd",
        "flux_riv_cells",
    }
)


@dataclass(frozen=True)
class DatasetContractError(ValueError):
    """Raised when a Dataset B v2 array violates the declared contract."""

    problems: tuple[str, ...]

    def __str__(self) -> str:
        return "Dataset B v2 contract failed:\n- " + "\n- ".join(self.problems)


def normalize(values: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    """Map physical values to [-1, 1] using declared design bounds."""
    lower, upper = bounds
    if not np.isfinite([lower, upper]).all() or upper <= lower:
        raise ValueError(f"Invalid normalization bounds: {bounds}")
    values = np.asarray(values, dtype=np.float32)
    return (2.0 * (values - lower) / (upper - lower) - 1.0).astype(np.float32)


def denormalize(values: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    """Map normalized values back to physical units."""
    lower, upper = bounds
    if not np.isfinite([lower, upper]).all() or upper <= lower:
        raise ValueError(f"Invalid normalization bounds: {bounds}")
    values = np.asarray(values, dtype=np.float32)
    return (0.5 * (values + 1.0) * (upper - lower) + lower).astype(np.float32)


def pumping_limit_m3_d(
    hydraulic_conductivity_m_d: np.ndarray | float,
    saturated_thickness_m: float,
    *,
    max_drawdown_fraction: float = 0.50,
    radius_of_influence_m: float = 500.0,
    well_radius_m: float = 5.0,
) -> np.ndarray:
    """Return a positive drawdown-based pumping magnitude.

    Unit check:
      transmissivity = K [m/day] * thickness [m] = [m2/day]
      drawdown = fraction [-] * thickness [m] = [m]
      Q = drawdown * 2*pi*transmissivity / log(R/rw) = [m3/day]
    """
    conductivity = np.asarray(hydraulic_conductivity_m_d, dtype=np.float64)
    if np.any(conductivity <= 0):
        raise ValueError("Hydraulic conductivity must be positive")
    if saturated_thickness_m <= 0:
        raise ValueError("Saturated thickness must be positive")
    if not 0 < max_drawdown_fraction <= 1:
        raise ValueError("Maximum drawdown fraction must be in (0, 1]")
    if radius_of_influence_m <= well_radius_m or well_radius_m <= 0:
        raise ValueError("Require radius_of_influence > well_radius > 0")

    transmissivity_m2_d = conductivity * saturated_thickness_m
    max_drawdown_m = max_drawdown_fraction * saturated_thickness_m
    limit = (
        max_drawdown_m
        * 2.0
        * np.pi
        * transmissivity_m2_d
        / np.log(radius_of_influence_m / well_radius_m)
    )
    return np.asarray(limit, dtype=np.float32)


def boundary_head_m(
    time_days: np.ndarray | float,
    *,
    mean_m: float,
    amplitude_m: float,
    period_days: float,
    phase_rad: float,
    signed_trend_m: float,
) -> np.ndarray:
    """Evaluate the prescribed boundary-head function, including t=0."""
    time = np.asarray(time_days, dtype=np.float64)
    if period_days <= 0:
        raise ValueError("Boundary period must be positive")
    fraction = time / float(TRANSIENT_TIMES_DAYS[-1])
    values = (
        mean_m
        + amplitude_m * np.sin(2.0 * np.pi * time / period_days + phase_rad)
        + signed_trend_m * fraction
    )
    return np.asarray(values, dtype=np.float32)


def sample_forcing(
    rng: np.random.Generator,
    pumping_limits_m3_d: np.ndarray,
) -> dict[str, np.ndarray | np.float32]:
    """Sample one complete, reproducible Dataset B v2 forcing realization."""
    pumping_limits = np.asarray(pumping_limits_m3_d, dtype=np.float32)
    if pumping_limits.ndim != 1 or np.any(pumping_limits <= 0):
        raise ValueError("pumping_limits_m3_d must be a positive 1-D array")

    left_mean = np.float32(rng.uniform(*BOUNDARY_MEAN_BOUNDS_M))
    right_mean = np.float32(rng.uniform(*BOUNDARY_MEAN_BOUNDS_M))
    left_amplitude = np.float32(rng.uniform(*BOUNDARY_AMPLITUDE_BOUNDS_M))
    right_amplitude = np.float32(rng.uniform(*BOUNDARY_AMPLITUDE_BOUNDS_M))
    left_period = np.float32(rng.uniform(*BOUNDARY_PERIOD_BOUNDS_DAYS))
    right_period = np.float32(rng.uniform(*BOUNDARY_PERIOD_BOUNDS_DAYS))
    left_phase = np.float32(rng.uniform(0.0, 2.0 * np.pi))
    right_phase = np.float32(rng.uniform(0.0, 2.0 * np.pi))
    trend = np.float32(
        rng.uniform(*BOUNDARY_TREND_MAGNITUDE_BOUNDS_M)
        * rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32))
    )

    left_ic = boundary_head_m(
        T_IC_DAYS,
        mean_m=float(left_mean),
        amplitude_m=float(left_amplitude),
        period_days=float(left_period),
        phase_rad=float(left_phase),
        signed_trend_m=float(trend),
    )
    right_ic = boundary_head_m(
        T_IC_DAYS,
        mean_m=float(right_mean),
        amplitude_m=float(right_amplitude),
        period_days=float(right_period),
        phase_rad=float(right_phase),
        signed_trend_m=float(-trend),
    )
    left_t = boundary_head_m(
        TRANSIENT_TIMES_DAYS,
        mean_m=float(left_mean),
        amplitude_m=float(left_amplitude),
        period_days=float(left_period),
        phase_rad=float(left_phase),
        signed_trend_m=float(trend),
    )
    right_t = boundary_head_m(
        TRANSIENT_TIMES_DAYS,
        mean_m=float(right_mean),
        amplitude_m=float(right_amplitude),
        period_days=float(right_period),
        phase_rad=float(right_phase),
        signed_trend_m=float(-trend),
    )

    recharge_base = np.float32(rng.uniform(*RECHARGE_BOUNDS_M_D))
    recharge_period = np.float32(rng.uniform(20.0, 60.0))
    recharge_phase = np.float32(rng.uniform(0.0, 2.0 * np.pi))
    recharge_t = np.clip(
        recharge_base
        * (
            1.0
            + 0.30
            * np.sin(
                2.0 * np.pi * STRESS_PERIOD_START_DAYS / recharge_period
                + recharge_phase
            )
        ),
        *RECHARGE_BOUNDS_M_D,
    ).astype(np.float32)

    n_wells = pumping_limits.size
    n_blocks = int(np.ceil(float(TRANSIENT_TIMES_DAYS[-1]) / PUMP_BLOCK_DAYS))
    pumping_base_uncapped = rng.uniform(
        *BASE_PUMPING_BOUNDS_M3_D, size=n_wells
    ).astype(np.float32)
    block_multiplier = (
        1.0
        + rng.uniform(
            -PUMP_VARIATION_FRACTION,
            PUMP_VARIATION_FRACTION,
            size=(n_wells, n_blocks),
        )
    ).astype(np.float32)
    block_active = (
        rng.random((n_wells, n_blocks)) > PUMP_RECOVERY_PROBABILITY
    ).astype(np.float32)
    block_index = np.minimum(
        (STRESS_PERIOD_START_DAYS // PUMP_BLOCK_DAYS).astype(np.int64),
        n_blocks - 1,
    )
    pumping_uncapped = (
        pumping_base_uncapped[:, None]
        * block_multiplier[:, block_index]
        * block_active[:, block_index]
    )
    pumping_uncapped = np.clip(
        pumping_uncapped, BASE_PUMPING_BOUNDS_M3_D[0], 0.0
    ).astype(np.float32)
    pumping_final = np.maximum(
        pumping_uncapped, -pumping_limits[:, None]
    ).astype(np.float32)

    river_stage = np.float32(rng.uniform(*RIVER_STAGE_BOUNDS_M))
    river_t = np.full(TRANSIENT_TIMES_DAYS.size, river_stage, dtype=np.float32)

    return {
        "Q0_uncapped": pumping_base_uncapped,
        "Q_t_uncapped": pumping_uncapped,
        "Q_t": pumping_final,
        "Q_t_norm": normalize(
            pumping_final, PUMPING_SCHEDULE_BOUNDS_M3_D
        ),
        "Q_safe_m3_d": pumping_limits.copy(),
        "pump_block_multiplier": block_multiplier,
        "pump_block_active": block_active,
        "R0": recharge_base,
        "recharge_period_days": recharge_period,
        "recharge_phase_rad": recharge_phase,
        "R_t": recharge_t,
        "R_t_norm": normalize(recharge_t, RECHARGE_BOUNDS_M_D),
        "river_stage_scalar": river_stage,
        "river_stage": river_t,
        "river_norm": normalize(river_t, RIVER_STAGE_BOUNDS_M),
        "chd_left_mean_m": left_mean,
        "chd_right_mean_m": right_mean,
        "chd_left_amplitude_m": left_amplitude,
        "chd_right_amplitude_m": right_amplitude,
        "chd_left_period_days": left_period,
        "chd_right_period_days": right_period,
        "chd_left_phase_rad": left_phase,
        "chd_right_phase_rad": right_phase,
        "chd_left_trend_m": trend,
        "chd_right_trend_m": np.float32(-trend),
        "chd_left_ic": np.float32(left_ic),
        "chd_right_ic": np.float32(right_ic),
        "chd_left_t": left_t,
        "chd_right_t": right_t,
        "chd_left_t_norm": normalize(left_t, BOUNDARY_SERIES_BOUNDS_M),
        "chd_right_t_norm": normalize(right_t, BOUNDARY_SERIES_BOUNDS_M),
    }


def assert_inference_inputs_are_leakage_free(names: set[str] | frozenset[str]) -> None:
    """Reject target or simulator-label arrays from model inference inputs."""
    disallowed = set(names) & TARGET_OR_SIMULATOR_LABELS
    if disallowed:
        raise ValueError(
            "Inference inputs contain target/simulator labels: "
            + ", ".join(sorted(disallowed))
        )
    unknown = set(names) - PRIMARY_INFERENCE_INPUTS
    if unknown:
        raise ValueError(
            "Inference inputs are outside the declared contract: "
            + ", ".join(sorted(unknown))
        )


def _shape(
    data: Mapping[str, np.ndarray],
    key: str,
    expected: tuple[int, ...],
    problems: list[str],
) -> None:
    if key not in data:
        problems.append(f"missing array: {key}")
    elif np.asarray(data[key]).shape != expected:
        problems.append(
            f"{key} shape {np.asarray(data[key]).shape}, expected {expected}"
        )


def validate_dataset_b_v2(
    data: Mapping[str, np.ndarray],
    *,
    boundary_atol_m: float = 1e-4,
) -> None:
    """Validate a saved Dataset B v2 mapping, raising all found problems."""
    problems: list[str] = []
    required_scalars = (
        "schema_version",
        "generation_seed",
        "t_ic",
        "t_ic_norm",
    )
    for key in required_scalars:
        if key not in data:
            problems.append(f"missing scalar: {key}")
    if problems:
        raise DatasetContractError(tuple(problems))

    schema = str(np.asarray(data["schema_version"]).item())
    if schema != SCHEMA_VERSION:
        problems.append(f"schema_version {schema!r}, expected {SCHEMA_VERSION!r}")

    times = np.asarray(data.get("times", []), dtype=np.float32)
    if times.shape != TRANSIENT_TIMES_DAYS.shape:
        problems.append(
            f"times shape {times.shape}, expected {TRANSIENT_TIMES_DAYS.shape}"
        )
    elif not np.allclose(times, TRANSIENT_TIMES_DAYS, rtol=0.0, atol=1e-6):
        problems.append("times do not match the declared transient output times")
    if times.size and (not np.all(np.diff(times) > 0) or not float(data["t_ic"]) < times[0]):
        problems.append("require monotonic times with t_ic < times[0]")

    times_norm = np.asarray(data.get("times_norm", []), dtype=np.float32)
    expected_times_norm = normalize(TRANSIENT_TIMES_DAYS, TIME_BOUNDS_DAYS)
    if times_norm.shape != expected_times_norm.shape or not np.allclose(
        times_norm, expected_times_norm, atol=1e-6
    ):
        problems.append("times_norm does not use the declared [0, 90] day range")
    if np.isclose(float(data["t_ic_norm"]), float(expected_times_norm[0])):
        problems.append("IC and first transient output share a normalized time")

    heads = np.asarray(data.get("heads", []))
    if heads.ndim != 4:
        problems.append(f"heads must have shape (N,T,H,W), got {heads.shape}")
        n_scenarios = 0
        nrow = ncol = 0
    else:
        n_scenarios, n_time, nrow, ncol = heads.shape
        if n_time != TRANSIENT_TIMES_DAYS.size:
            problems.append(
                f"heads time dimension {n_time}, expected {TRANSIENT_TIMES_DAYS.size}"
            )

    if n_scenarios:
        _shape(data, "heads_ic", (n_scenarios, nrow, ncol), problems)
        _shape(data, "Q_t", (n_scenarios, 3, times.size), problems)
        _shape(data, "Q_t_uncapped", (n_scenarios, 3, times.size), problems)
        _shape(data, "Q_t_norm", (n_scenarios, 3, times.size), problems)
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
            _shape(data, key, (n_scenarios, times.size), problems)
        _shape(data, "accepted_scenario_id", (n_scenarios,), problems)
        _shape(data, "accepted_attempt_id", (n_scenarios,), problems)

    round_trip_pairs = (
        ("Q_t", "Q_t_norm", PUMPING_SCHEDULE_BOUNDS_M3_D),
        ("R_t", "R_t_norm", RECHARGE_BOUNDS_M_D),
        ("river_stage", "river_norm", RIVER_STAGE_BOUNDS_M),
        ("chd_left_t", "chd_left_t_norm", BOUNDARY_SERIES_BOUNDS_M),
        ("chd_right_t", "chd_right_t_norm", BOUNDARY_SERIES_BOUNDS_M),
    )
    for raw_key, normalized_key, bounds in round_trip_pairs:
        if raw_key in data and normalized_key in data:
            recovered = denormalize(np.asarray(data[normalized_key]), bounds)
            if not np.allclose(
                recovered, np.asarray(data[raw_key]), rtol=1e-5, atol=1e-6
            ):
                problems.append(f"{raw_key}/{normalized_key} round trip failed")

    if heads.ndim == 4:
        for key, boundary in (
            ("chd_left_t", heads[:, :, :, 0]),
            ("chd_right_t", heads[:, :, :, -1]),
        ):
            if key in data:
                prescribed = np.asarray(data[key])[:, :, None]
                if not np.allclose(
                    boundary, prescribed, rtol=0.0, atol=boundary_atol_m
                ):
                    problems.append(
                        f"{key} does not reproduce MODFLOW boundary cells"
                    )

    if "Q_t" in data and "Q_t_uncapped" in data:
        final = np.asarray(data["Q_t"])
        uncapped = np.asarray(data["Q_t_uncapped"])
        if np.any(final < uncapped - 1e-6) or np.any(final > 1e-6):
            problems.append("final pumping schedules violate cap/sign invariants")

    if "accepted_scenario_id" in data:
        ids = np.asarray(data["accepted_scenario_id"], dtype=np.int64)
        if not np.array_equal(ids, np.arange(ids.size, dtype=np.int64)):
            problems.append("accepted_scenario_id must be consecutive and zero based")
    if "accepted_attempt_id" in data:
        attempts = np.asarray(data["accepted_attempt_id"], dtype=np.int64)
        if np.unique(attempts).size != attempts.size:
            problems.append("accepted_attempt_id values must be unique")

    attempt_keys = (
        "attempt_id",
        "attempt_status",
        "rejection_reason",
        "attempt_accepted_scenario_id",
    )
    present_attempt_keys = [key for key in attempt_keys if key in data]
    if present_attempt_keys and len(present_attempt_keys) != len(attempt_keys):
        problems.append("attempt history is incomplete")
    elif present_attempt_keys:
        lengths = {np.asarray(data[key]).shape[0] for key in attempt_keys}
        if len(lengths) != 1:
            problems.append("attempt-history arrays have inconsistent lengths")

    if problems:
        raise DatasetContractError(tuple(problems))
