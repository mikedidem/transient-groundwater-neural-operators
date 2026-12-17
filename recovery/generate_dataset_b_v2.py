"""Generate the repaired, versioned Dataset B v2 MODFLOW ensemble.

The legacy Dataset B file and generators are never modified. This generator
uses the pure-Python contract in ``recovery.dataset_b_v2_contract`` and writes
all prescribed forcings, generation metadata, attempt history, simulator
targets, and budget labels required by the rescue plan.

Example with a small scenario count:
    python -m recovery.generate_dataset_b_v2 --n-scenarios 1 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from recovery import dataset_b_v2_contract as contract
from recovery.generation_checkpoint import GenerationJournal


NROW = NCOL = 100
DOMAIN_LENGTH_M = 1000.0
DELR_M = DELC_M = DOMAIN_LENGTH_M / NCOL
TOP_M = 100.0
BOTTOM_M = 0.0

FIXED_K_MEDIAN_M_D = 20.0
FIXED_LOG_K_STD = 1.0
FIXED_CORRELATION_LENGTH_M = 180.0
FIXED_SPECIFIC_YIELD = 0.06
FIXED_RIVER_BOTTOM_M = 7.0
FIXED_RIVER_CONDUCTANCE_M2_D = 150.0
FIXED_SATURATED_THICKNESS_M = 10.0
K_BOUNDS_M_D = (3.0, 120.0)
KLE_ENERGY = 0.95
KLE_MAX_MODES_1D = 40

WELL_LOCATIONS_ROW_COLUMN = ((20, 20), (80, 30), (50, 55))
RIVER_COLUMNS = (71, 72, 73)
RIVER_ROWS = range(NROW)
N_RIVER_REACHES = NROW * len(RIVER_COLUMNS)

PARAMETER_NAMES = (
    "K_geometric_mean_m_d",
    "K_p90_m_d",
    "specific_yield",
    "Q0_uncapped_w0_m3_d",
    "Q0_uncapped_w1_m3_d",
    "Q0_uncapped_w2_m3_d",
    "Q_safe_w0_m3_d",
    "Q_safe_w1_m3_d",
    "Q_safe_w2_m3_d",
    "R0_m_d",
    "chd_left_mean_m",
    "chd_right_mean_m",
    "chd_left_amplitude_m",
    "chd_right_amplitude_m",
    "chd_left_period_days",
    "chd_right_period_days",
    "chd_left_phase_rad",
    "chd_right_phase_rad",
    "chd_left_trend_m",
    "chd_right_trend_m",
    "river_conductance_m2_d",
    "river_bottom_m",
    "river_stage_m",
)
PARAMETER_BOUNDS = np.asarray(
    [
        K_BOUNDS_M_D,
        K_BOUNDS_M_D,
        (0.02, 0.10),
        contract.BASE_PUMPING_BOUNDS_M3_D,
        contract.BASE_PUMPING_BOUNDS_M3_D,
        contract.BASE_PUMPING_BOUNDS_M3_D,
        (0.0, 5000.0),
        (0.0, 5000.0),
        (0.0, 5000.0),
        contract.RECHARGE_BOUNDS_M_D,
        contract.BOUNDARY_MEAN_BOUNDS_M,
        contract.BOUNDARY_MEAN_BOUNDS_M,
        contract.BOUNDARY_AMPLITUDE_BOUNDS_M,
        contract.BOUNDARY_AMPLITUDE_BOUNDS_M,
        contract.BOUNDARY_PERIOD_BOUNDS_DAYS,
        contract.BOUNDARY_PERIOD_BOUNDS_DAYS,
        (0.0, 2.0 * np.pi),
        (0.0, 2.0 * np.pi),
        (-4.0, 4.0),
        (-4.0, 4.0),
        (50.0, 300.0),
        (4.0, 10.0),
        contract.RIVER_STAGE_BOUNDS_M,
    ],
    dtype=np.float32,
)

FORCING_ARRAY_KEYS = (
    "Q0_uncapped",
    "Q_t_uncapped",
    "Q_t",
    "Q_t_norm",
    "Q_safe_m3_d",
    "pump_block_multiplier",
    "pump_block_active",
    "R0",
    "recharge_period_days",
    "recharge_phase_rad",
    "R_t",
    "R_t_norm",
    "river_stage_scalar",
    "river_stage",
    "river_norm",
    "chd_left_mean_m",
    "chd_right_mean_m",
    "chd_left_amplitude_m",
    "chd_right_amplitude_m",
    "chd_left_period_days",
    "chd_right_period_days",
    "chd_left_phase_rad",
    "chd_right_phase_rad",
    "chd_left_trend_m",
    "chd_right_trend_m",
    "chd_left_ic",
    "chd_right_ic",
    "chd_left_t",
    "chd_right_t",
    "chd_left_t_norm",
    "chd_right_t_norm",
)


def require_flopy() -> Any:
    try:
        import flopy
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "FloPy is required for generation. Install the recovery dependencies "
            "with: python -m pip install -r requirements-recovery.txt"
        ) from exc
    return flopy


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def kle_1d(
    count: int, spacing_m: float, correlation_length_m: float, max_modes: int
) -> tuple[np.ndarray, np.ndarray]:
    centers = (np.arange(count) + 0.5) * spacing_m
    covariance = np.exp(
        -np.abs(centers[:, None] - centers[None, :]) / correlation_length_m
    )
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1][:max_modes]
    return eigenvalues[order], eigenvectors[:, order]


def make_fixed_conductivity(
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    x_values, x_vectors = kle_1d(
        NCOL, DELR_M, FIXED_CORRELATION_LENGTH_M, KLE_MAX_MODES_1D
    )
    y_values, y_vectors = kle_1d(
        NROW, DELC_M, FIXED_CORRELATION_LENGTH_M, KLE_MAX_MODES_1D
    )
    products = np.outer(y_values, x_values).ravel()
    order = np.argsort(products)[::-1]
    ordered = products[order]
    keep = int(
        np.clip(
            np.searchsorted(np.cumsum(ordered) / ordered.sum(), KLE_ENERGY) + 1,
            1,
            ordered.size,
        )
    )
    selected = order[:keep]
    y_mode, x_mode = np.unravel_index(
        selected, (KLE_MAX_MODES_1D, KLE_MAX_MODES_1D)
    )
    log_conductivity = np.full(
        (NROW, NCOL), np.log(FIXED_K_MEDIAN_M_D), dtype=np.float64
    )
    coefficients = rng.standard_normal(keep)
    for mode in range(keep):
        eigenvalue = y_values[y_mode[mode]] * x_values[x_mode[mode]]
        basis = np.outer(
            y_vectors[:, y_mode[mode]], x_vectors[:, x_mode[mode]]
        )
        log_conductivity += (
            FIXED_LOG_K_STD
            * np.sqrt(max(float(eigenvalue), 0.0))
            * coefficients[mode]
            * basis
        )
    conductivity = np.clip(
        np.exp(log_conductivity), *K_BOUNDS_M_D
    ).astype(np.float32)
    return conductivity, keep


def parameter_vector(
    forcing: dict[str, np.ndarray | np.float32],
    *,
    conductivity_geometric_mean: float,
    conductivity_p90: float,
) -> np.ndarray:
    return np.asarray(
        [
            conductivity_geometric_mean,
            conductivity_p90,
            FIXED_SPECIFIC_YIELD,
            *np.asarray(forcing["Q0_uncapped"]).tolist(),
            *np.asarray(forcing["Q_safe_m3_d"]).tolist(),
            forcing["R0"],
            forcing["chd_left_mean_m"],
            forcing["chd_right_mean_m"],
            forcing["chd_left_amplitude_m"],
            forcing["chd_right_amplitude_m"],
            forcing["chd_left_period_days"],
            forcing["chd_right_period_days"],
            forcing["chd_left_phase_rad"],
            forcing["chd_right_phase_rad"],
            forcing["chd_left_trend_m"],
            forcing["chd_right_trend_m"],
            FIXED_RIVER_CONDUCTANCE_M2_D,
            FIXED_RIVER_BOTTOM_M,
            forcing["river_stage_scalar"],
        ],
        dtype=np.float32,
    )


def head_acceptance_reason(
    heads_ic: np.ndarray,
    heads: np.ndarray,
) -> str | None:
    """Return the stable rejection reason for initial and transient heads."""
    combined = (np.asarray(heads_ic), np.asarray(heads))
    if not all(np.isfinite(values).all() for values in combined):
        return "nonfinite_head"
    if min(float(values.min()) for values in combined) <= BOTTOM_M + 0.05:
        return "dry_or_below_bottom"
    if max(float(values.max()) for values in combined) >= TOP_M:
        return "head_above_model_top"
    return None


def run_modflow_scenario(
    *,
    flopy: Any,
    executable: Path,
    workspace: Path,
    model_name: str,
    conductivity: np.ndarray,
    forcing: dict[str, np.ndarray | np.float32],
    transient_steps_per_period: int = 1,
    pcgn_outer_iterations: int = 150,
    pcgn_inner_iterations: int = 80,
) -> tuple[dict[str, np.ndarray] | None, str]:
    """Run one scenario and return arrays or a stable rejection reason."""
    if transient_steps_per_period <= 0:
        raise ValueError("transient_steps_per_period must be positive")
    if pcgn_outer_iterations <= 0 or pcgn_inner_iterations <= 0:
        raise ValueError("PCGN iteration limits must be positive")
    workspace.mkdir(parents=True, exist_ok=True)
    model = flopy.modflow.Modflow(
        model_name,
        exe_name=str(executable),
        model_ws=str(workspace),
        verbose=False,
    )
    n_transient = contract.TRANSIENT_TIMES_DAYS.size
    model_period_lengths = [1.0, *contract.PERLEN_DAYS.tolist()]
    flopy.modflow.ModflowDis(
        model,
        1,
        NROW,
        NCOL,
        delr=DELR_M,
        delc=DELC_M,
        top=TOP_M,
        botm=BOTTOM_M,
        nper=1 + n_transient,
        perlen=model_period_lengths,
        nstp=[1] + [transient_steps_per_period] * n_transient,
        steady=[True] + [False] * n_transient,
    )

    inactive = np.ones((1, NROW, NCOL), dtype=np.int32)
    inactive[:, :, 0] = -1
    inactive[:, :, -1] = -1
    initial_guess = np.linspace(
        float(forcing["chd_left_ic"]),
        float(forcing["chd_right_ic"]),
        NCOL,
        dtype=np.float32,
    )
    initial_guess = np.broadcast_to(initial_guess, (NROW, NCOL)).copy()
    flopy.modflow.ModflowBas(model, ibound=inactive, strt=initial_guess)

    left_t = np.asarray(forcing["chd_left_t"], dtype=np.float32)
    right_t = np.asarray(forcing["chd_right_t"], dtype=np.float32)
    boundary_data: dict[int, list[list[float | int]]] = {
        0: [
            *[
                [0, row, 0, float(forcing["chd_left_ic"]), float(forcing["chd_left_ic"])]
                for row in range(NROW)
            ],
            *[
                [
                    0,
                    row,
                    NCOL - 1,
                    float(forcing["chd_right_ic"]),
                    float(forcing["chd_right_ic"]),
                ]
                for row in range(NROW)
            ],
        ]
    }
    for time_index in range(n_transient):
        boundary_data[time_index + 1] = [
            *[
                [0, row, 0, float(left_t[time_index]), float(left_t[time_index])]
                for row in range(NROW)
            ],
            *[
                [
                    0,
                    row,
                    NCOL - 1,
                    float(right_t[time_index]),
                    float(right_t[time_index]),
                ]
                for row in range(NROW)
            ],
        ]
    flopy.modflow.ModflowChd(model, stress_period_data=boundary_data)
    flopy.modflow.ModflowLpf(
        model,
        hk=conductivity,
        sy=FIXED_SPECIFIC_YIELD,
        laytyp=1,
        laywet=1,
        wetfct=0.1,
        iwetit=1,
        ihdwet=1,
        wetdry=-0.01,
        ipakcb=53,
    )

    pumping = np.asarray(forcing["Q_t"], dtype=np.float32)
    well_data: dict[int, list[list[float | int]]] = {
        0: [[0, row, column, 0.0] for row, column in WELL_LOCATIONS_ROW_COLUMN]
    }
    for time_index in range(n_transient):
        well_data[time_index + 1] = [
            [0, row, column, float(pumping[well_index, time_index])]
            for well_index, (row, column) in enumerate(WELL_LOCATIONS_ROW_COLUMN)
        ]
    flopy.modflow.ModflowWel(model, stress_period_data=well_data, ipakcb=53)

    recharge = np.asarray(forcing["R_t"], dtype=np.float32)
    recharge_data = {
        period: np.full(
            (NROW, NCOL),
            float(recharge[max(period - 1, 0)]),
            dtype=np.float32,
        )
        for period in range(1 + n_transient)
    }
    flopy.modflow.ModflowRch(
        model, nrchop=3, rech=recharge_data, ipakcb=53
    )

    river_cells = [
        [
            0,
            row,
            column,
            float(forcing["river_stage_scalar"]),
            FIXED_RIVER_CONDUCTANCE_M2_D,
            FIXED_RIVER_BOTTOM_M,
        ]
        for row in RIVER_ROWS
        for column in RIVER_COLUMNS
    ]
    flopy.modflow.ModflowRiv(
        model,
        stress_period_data={
            period: river_cells for period in range(1 + n_transient)
        },
        ipakcb=53,
    )
    flopy.modflow.ModflowPcgn(
        model,
        iter_mo=pcgn_outer_iterations,
        iter_mi=pcgn_inner_iterations,
        close_h=1e-4,
        close_r=1e-1,
        relax=0.98,
        ifill=1,
        adamp=2,
        damp=0.5,
        damp_lb=0.001,
        rate_d=0.1,
        acnvg=2,
        cnvg_lb=0.001,
        mcnvg=4,
        rate_c=-1.0,
    )
    flopy.modflow.ModflowOc(
        model,
        stress_period_data={
            (0, 0): ["save head", "save budget"],
            **{
                (period, transient_steps_per_period - 1): [
                    "save head",
                    "save budget",
                ]
                for period in range(1, 1 + n_transient)
            },
        },
    )

    model.write_input()
    succeeded, _ = model.run_model(silent=True)
    if not succeeded:
        return None, "modflow_run_failed"

    try:
        head_file = flopy.utils.HeadFile(str(workspace / f"{model_name}.hds"))
        all_heads = head_file.get_alldata()
        head_file.close()
        if all_heads.ndim == 4 and all_heads.shape[1] == 1:
            all_heads = all_heads[:, 0]
        if all_heads.shape != (1 + n_transient, NROW, NCOL):
            return None, f"unexpected_head_shape:{all_heads.shape}"
        heads_ic = np.asarray(all_heads[0], dtype=np.float32)
        heads = np.asarray(all_heads[1:], dtype=np.float32)
        rejection = head_acceptance_reason(heads_ic, heads)
        if rejection is not None:
            return None, rejection

        budget_file = flopy.utils.CellBudgetFile(
            str(workspace / f"{model_name}.cbc")
        )
        river_budget = budget_file.get_data(
            text="RIVER LEAKAGE", full3D=True
        )
        boundary_budget = budget_file.get_data(
            text="CONSTANT HEAD", full3D=True
        )
        budget_file.close()
        if len(river_budget) != 1 + n_transient:
            return None, "river_budget_length_mismatch"
        if len(boundary_budget) != 1 + n_transient:
            return None, "boundary_budget_length_mismatch"

        river_mask = np.zeros((NROW, NCOL), dtype=bool)
        river_mask[:, RIVER_COLUMNS] = True
        river_totals: list[float] = []
        river_cells_by_time: list[np.ndarray] = []
        boundary_totals: list[float] = []
        for river_array, boundary_array in zip(
            river_budget[1:], boundary_budget[1:]
        ):
            river_array = np.asarray(river_array)
            boundary_array = np.asarray(boundary_array)
            if river_array.ndim == 3:
                river_array = river_array[0]
            if boundary_array.ndim == 3:
                boundary_array = boundary_array[0]
            river_values = river_array[river_mask].astype(np.float32)
            river_cells_by_time.append(river_values)
            river_totals.append(float(np.nansum(river_values)))
            boundary_totals.append(float(np.nansum(boundary_array)))
    except Exception as exc:
        return None, f"output_read_failed:{type(exc).__name__}"

    return (
        {
            "heads_ic": heads_ic,
            "heads": heads,
            "flux_riv": np.asarray(river_totals, dtype=np.float32),
            "flux_chd": np.asarray(boundary_totals, dtype=np.float32),
            "flux_riv_cells": np.asarray(
                river_cells_by_time, dtype=np.float32
            ),
        },
        "",
    )


def stack_records(
    records: list[dict[str, np.ndarray | np.float32]], key: str
) -> np.ndarray:
    return np.asarray([record[key] for record in records])


def build_dataset(
    *,
    seed: int,
    conductivity: np.ndarray,
    modes_retained: int,
    accepted_forcings: list[dict[str, np.ndarray | np.float32]],
    simulator_results: list[dict[str, np.ndarray]],
    accepted_attempt_ids: list[int],
    attempt_records: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    n_scenarios = len(accepted_forcings)
    k_geometric_mean = float(np.exp(np.log(conductivity).mean()))
    k_p90 = float(np.percentile(conductivity, 90))
    parameter_rows = np.asarray(
        [
            parameter_vector(
                forcing,
                conductivity_geometric_mean=k_geometric_mean,
                conductivity_p90=k_p90,
            )
            for forcing in accepted_forcings
        ],
        dtype=np.float32,
    )
    normalized_parameters = np.column_stack(
        [
            contract.normalize(parameter_rows[:, column], tuple(bounds))
            for column, bounds in enumerate(PARAMETER_BOUNDS)
        ]
    ).astype(np.float32)

    river_mask = np.zeros((NROW, NCOL), dtype=np.uint8)
    river_mask[:, RIVER_COLUMNS] = 1
    well_mask = np.zeros((NROW, NCOL), dtype=np.uint8)
    for row, column in WELL_LOCATIONS_ROW_COLUMN:
        well_mask[row, column] = 1

    manifest = {
        "schema_version": contract.SCHEMA_VERSION,
        "generator": "recovery.generate_dataset_b_v2",
        "generation_seed": seed,
        "accepted_scenarios": n_scenarios,
        "attempts": len(attempt_records),
        "rejected_attempts": len(attempt_records) - n_scenarios,
        "initial_condition_available_to_primary_models": False,
        "time_normalization_bounds_days": list(contract.TIME_BOUNDS_DAYS),
        "pumping_limit_equation": (
            "Q_limit = s_max * 2*pi*(K*b) / ln(R/r_w), "
            "s_max = drawdown_fraction*b"
        ),
        "pumping_limit_units": "m3/day",
        "kle_modes_retained": modes_retained,
    }

    data: dict[str, np.ndarray] = {
        "schema_version": np.asarray(contract.SCHEMA_VERSION),
        "generation_manifest_json": np.asarray(
            json.dumps(manifest, sort_keys=True)
        ),
        "generation_seed": np.asarray(seed, dtype=np.int64),
        "t_ic": np.asarray(contract.T_IC_DAYS, dtype=np.float32),
        "t_ic_norm": np.asarray(-1.0, dtype=np.float32),
        "times": contract.TRANSIENT_TIMES_DAYS.copy(),
        "times_norm": contract.normalize(
            contract.TRANSIENT_TIMES_DAYS, contract.TIME_BOUNDS_DAYS
        ),
        "perlen": contract.PERLEN_DAYS.copy(),
        "stress_period_start_days": contract.STRESS_PERIOD_START_DAYS.copy(),
        "heads_ic": np.asarray(
            [result["heads_ic"] for result in simulator_results],
            dtype=np.float32,
        ),
        "heads": np.asarray(
            [result["heads"] for result in simulator_results], dtype=np.float32
        ),
        "flux_riv": np.asarray(
            [result["flux_riv"] for result in simulator_results],
            dtype=np.float32,
        ),
        "flux_chd": np.asarray(
            [result["flux_chd"] for result in simulator_results],
            dtype=np.float32,
        ),
        "flux_riv_cells": np.asarray(
            [result["flux_riv_cells"] for result in simulator_results],
            dtype=np.float32,
        ),
        "hk_field": np.repeat(
            conductivity[None], n_scenarios, axis=0
        ).astype(np.float32),
        "well_mask": np.repeat(well_mask[None], n_scenarios, axis=0),
        "river_mask": np.repeat(river_mask[None], n_scenarios, axis=0),
        "well_loc": np.asarray(
            WELL_LOCATIONS_ROW_COLUMN, dtype=np.int32
        ),
        "riv_cols": np.asarray(RIVER_COLUMNS, dtype=np.int32),
        "grid_info": np.asarray(
            [NROW, NCOL, DELR_M, DELC_M, TOP_M, BOTTOM_M], dtype=np.float32
        ),
        "fixed_sy": np.asarray(FIXED_SPECIFIC_YIELD, dtype=np.float32),
        "fixed_rbot": np.asarray(FIXED_RIVER_BOTTOM_M, dtype=np.float32),
        "fixed_cond": np.asarray(
            FIXED_RIVER_CONDUCTANCE_M2_D, dtype=np.float32
        ),
        "n_reaches": np.asarray(N_RIVER_REACHES, dtype=np.int32),
        "params_raw": parameter_rows,
        "params_norm": normalized_parameters,
        "param_names": np.asarray(PARAMETER_NAMES),
        "norm_bounds": PARAMETER_BOUNDS.copy(),
        "accepted_scenario_id": np.arange(n_scenarios, dtype=np.int64),
        "accepted_attempt_id": np.asarray(
            accepted_attempt_ids, dtype=np.int64
        ),
        "attempt_id": np.asarray(
            [record["attempt_id"] for record in attempt_records],
            dtype=np.int64,
        ),
        "attempt_status": np.asarray(
            [record["status"] for record in attempt_records]
        ),
        "rejection_reason": np.asarray(
            [record["rejection_reason"] for record in attempt_records]
        ),
        "attempt_accepted_scenario_id": np.asarray(
            [record["accepted_scenario_id"] for record in attempt_records],
            dtype=np.int64,
        ),
        "attempt_params_raw": np.asarray(
            [record["params_raw"] for record in attempt_records],
            dtype=np.float32,
        ),
    }
    for key in FORCING_ARRAY_KEYS:
        data[key] = stack_records(accepted_forcings, key)
    return data


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    # MODFLOW-2005 is a binary, so it is not committed. Resolve it from the
    # repository's bin/, then MODFLOW_EXE, then PATH.
    default_executable = root / "bin" / ("mf2005.exe" if os.name == "nt" else "mf2005")
    if not default_executable.is_file():
        located = os.environ.get("MODFLOW_EXE") or shutil.which("mf2005")
        if located:
            default_executable = Path(located)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-scenarios", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Default: three times the requested scenario count.",
    )
    parser.add_argument("--exe-path", type=Path, default=default_executable)
    parser.add_argument(
        "--output-dir", type=Path, default=root / "data" / "dataset_B_v2"
    )
    parser.add_argument(
        "--run-dir", type=Path, default=root / ".modflow_scratch_B_v2"
    )
    parser.add_argument(
        "--keep-failed-workspaces",
        action="store_true",
        help="Preserve simulator workspaces for debugging.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Attempt journal and accepted-scenario shard directory.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing journal with the exact same configuration.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.n_scenarios <= 0:
        raise SystemExit("--n-scenarios must be positive")
    max_attempts = (
        args.max_attempts
        if args.max_attempts is not None
        else 3 * args.n_scenarios
    )
    if max_attempts < args.n_scenarios:
        raise SystemExit("--max-attempts cannot be smaller than --n-scenarios")
    executable = args.exe_path.resolve()
    if not executable.is_file():
        raise SystemExit(f"MODFLOW executable not found: {executable}")
    flopy = require_flopy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    conductivity, modes_retained = make_fixed_conductivity(rng)
    well_conductivity = np.asarray(
        [
            conductivity[row, column]
            for row, column in WELL_LOCATIONS_ROW_COLUMN
        ],
        dtype=np.float32,
    )
    pumping_limits = contract.pumping_limit_m3_d(
        well_conductivity, FIXED_SATURATED_THICKNESS_M
    )
    # A physical limit above the design maximum of 5,000 m3/day does not
    # constrain the sampled schedule, so store/use the effective limit.
    pumping_limits = np.minimum(
        pumping_limits, abs(contract.BASE_PUMPING_BOUNDS_M3_D[0])
    ).astype(np.float32)
    k_geometric_mean = float(np.exp(np.log(conductivity).mean()))
    k_p90 = float(np.percentile(conductivity, 90))
    conductivity_sha256 = hashlib.sha256(
        np.ascontiguousarray(conductivity).tobytes()
    ).hexdigest()
    checkpoint_dir = (
        args.checkpoint_dir
        if args.checkpoint_dir is not None
        else args.output_dir / f".generation_checkpoint_{args.n_scenarios}"
    )
    journal = GenerationJournal(checkpoint_dir)
    if args.resume:
        state = journal.load(
            seed=args.seed,
            target_scenarios=args.n_scenarios,
            maximum_attempts=max_attempts,
            schema_version=contract.SCHEMA_VERSION,
            conductivity_sha256=conductivity_sha256,
        )
        rng.bit_generator.state = state.rng_state
        print(
            f"resuming at attempt {state.next_attempt_id}, "
            f"accepted {state.accepted_count}/{args.n_scenarios}"
        )
    else:
        journal.initialize(
            seed=args.seed,
            target_scenarios=args.n_scenarios,
            maximum_attempts=max_attempts,
            schema_version=contract.SCHEMA_VERSION,
            initial_rng_state=rng.bit_generator.state,
            conductivity_sha256=conductivity_sha256,
        )
        state = journal.load(
            seed=args.seed,
            target_scenarios=args.n_scenarios,
            maximum_attempts=max_attempts,
            schema_version=contract.SCHEMA_VERSION,
            conductivity_sha256=conductivity_sha256,
        )

    accepted_count = state.accepted_count
    started = time.time()

    for attempt_id in range(state.next_attempt_id, max_attempts):
        if accepted_count >= args.n_scenarios:
            break
        forcing = contract.sample_forcing(rng, pumping_limits)
        params_raw = parameter_vector(
            forcing,
            conductivity_geometric_mean=k_geometric_mean,
            conductivity_p90=k_p90,
        )
        workspace = args.run_dir / f"attempt_{attempt_id:06d}"
        result, rejection_reason = run_modflow_scenario(
            flopy=flopy,
            executable=executable,
            workspace=workspace,
            model_name=f"dataset_b_v2_{attempt_id:06d}",
            conductivity=conductivity,
            forcing=forcing,
        )
        if result is None:
            journal.record_attempt(
                attempt_id=attempt_id,
                status="rejected",
                rejection_reason=rejection_reason,
                accepted_scenario_id=-1,
                params_raw=params_raw,
                rng_state_after=rng.bit_generator.state,
            )
        else:
            scenario_id = accepted_count
            journal.record_attempt(
                attempt_id=attempt_id,
                status="accepted",
                rejection_reason="",
                accepted_scenario_id=scenario_id,
                params_raw=params_raw,
                rng_state_after=rng.bit_generator.state,
                forcing=forcing,
                simulator_result=result,
            )
            accepted_count += 1
            elapsed_minutes = (time.time() - started) / 60.0
            print(
                f"accepted {accepted_count}/{args.n_scenarios} "
                f"(attempt {attempt_id}, {elapsed_minutes:.1f} min)"
            )
        if result is not None or not args.keep_failed_workspaces:
            shutil.rmtree(workspace, ignore_errors=True)

    if accepted_count != args.n_scenarios:
        raise RuntimeError(
            f"Only accepted {accepted_count} of {args.n_scenarios} "
            f"scenarios in {max_attempts} attempts"
        )

    state = journal.load(
        seed=args.seed,
        target_scenarios=args.n_scenarios,
        maximum_attempts=max_attempts,
        schema_version=contract.SCHEMA_VERSION,
        conductivity_sha256=conductivity_sha256,
    )
    (
        accepted_forcings,
        simulator_results,
        accepted_attempt_ids,
        attempt_records,
    ) = journal.load_accepted(
        state,
        forcing_keys=FORCING_ARRAY_KEYS,
        result_keys=(
            "heads_ic",
            "heads",
            "flux_riv",
            "flux_chd",
            "flux_riv_cells",
        ),
    )
    dataset = build_dataset(
        seed=args.seed,
        conductivity=conductivity,
        modes_retained=modes_retained,
        accepted_forcings=accepted_forcings,
        simulator_results=simulator_results,
        accepted_attempt_ids=accepted_attempt_ids,
        attempt_records=attempt_records,
    )
    contract.validate_dataset_b_v2(dataset)

    output_path = (
        args.output_dir / f"gw_dataset_B_v2_{args.n_scenarios}.npz"
    )
    np.savez(output_path, **dataset)
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest = json.loads(
        str(np.asarray(dataset["generation_manifest_json"]).item())
    )
    manifest.update(
        {
            "dataset_path": output_path.name,
            "dataset_size_bytes": output_path.stat().st_size,
            "dataset_sha256": sha256_file(output_path),
        }
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"saved dataset: {output_path}")
    print(f"saved manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
