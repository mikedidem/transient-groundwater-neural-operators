"""Full-field MODFLOW residual for grid operators (FINO).

The point-operator work sampled 512 collocation cells per update from a
package-stratified panel. That panel over-represents well cells by about 408
times relative to their natural frequency, which forced every residual figure
to be reported under two weightings, and its sampling noise is a candidate
cause of the low-data divergence measured at n=60 and n=120.

A grid operator removes the problem rather than mitigating it. The conditioned
FNO emits the whole 100x100 field in one forward pass, so the cell balance is
evaluated on every variable-head cell, exactly once, at its natural weight.
There is no panel, no stratification and no weighting choice to disclose.

Formulation follows Yan et al. (2025), FV-PIFNO, *Advances in Water
Resources*, which embeds a finite-volume discretisation in the physics loss
specifically to bypass automatic differentiation and preserve flux continuity
across heterogeneous domains. That choice matters more here than it does
there: this domain is non-periodic (constant-head left and right, no-flow rows)
and carries a conductivity discontinuity, which is where spectral
differentiation degrades worst.

Two extensions beyond the reference implementation, both required by this
problem and both already present in ``modflow_discrete_residual``:

* **Transient.** FV-PIFNO solves steady state and states unsteady flow as
  future work. This assembles backward-Euler storage across 93 stress periods,
  so the residual needs heads at the current *and* previous period.
* **Full package set.** WEL, RCH, RIV and CHD in their exact MODFLOW forms,
  rather than a permeability field alone.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from recovery.modflow_discrete_residual import modflow_discrete_terms


class FieldResidualTerms(NamedTuple):
    """Cell balance on every variable-head cell, in m^3/day/cell."""

    residual: torch.Tensor
    storage: torch.Tensor
    net_intercell_inflow: torch.Tensor
    package_source: torch.Tensor


def _scenario_arrays(data, scenario_ids, time_indices, dtype, device):
    """Gather the per-scenario, per-period forcing the cell balance needs."""
    scenarios = np.asarray(scenario_ids, dtype=np.int64)
    times = np.asarray(time_indices, dtype=np.int64)
    if scenarios.shape != times.shape:
        raise ValueError("scenario and time index arrays must align")

    def tensor(values):
        return torch.as_tensor(
            np.asarray(values), dtype=dtype, device=device
        )

    period_length = np.asarray(data["perlen"], dtype=np.float64)[times]
    return {
        "hydraulic_conductivity_m_d": tensor(
            np.asarray(data["hk_field"])[scenarios]
        ),
        "specific_yield": float(np.asarray(data["fixed_sy"])),
        # (B,1): one stress period per sample.
        "period_length_days": tensor(period_length).reshape(-1, 1),
        "recharge_m_d": tensor(
            np.asarray(data["R_t"])[scenarios, times]
        ).reshape(-1, 1),
        # Pumping is (B, wells, T); select this sample's period per well.
        "pumping_m3_d": tensor(
            np.asarray(data["Q_t"])[scenarios][
                np.arange(scenarios.size)[:, None],
                np.arange(np.asarray(data["Q_t"]).shape[1])[None, :],
                times[:, None],
            ]
        ).reshape(scenarios.size, -1, 1),
        "well_locations_row_column": [
            (int(row), int(column))
            for row, column in np.asarray(data["well_loc"], dtype=np.int64)
        ],
        "river_stage_m": tensor(
            np.asarray(data["river_stage"])[scenarios, times]
        ).reshape(-1, 1),
        "river_mask": tensor(np.asarray(data["river_mask"])[scenarios]),
        "river_conductance_m2_d": float(np.asarray(data["fixed_cond"])),
        "river_bottom_m": float(np.asarray(data["fixed_rbot"])),
    }


def field_residual(
    heads_m: torch.Tensor,
    previous_heads_m: torch.Tensor,
    *,
    data,
    scenario_ids,
    time_indices,
) -> FieldResidualTerms:
    """Assemble the cell balance over a batch of predicted head fields.

    ``heads_m`` and ``previous_heads_m`` have shape ``(B, R, C)`` in metres:
    the field at the sampled stress period and at the one before it. Both are
    predictions, so the constraint couples the model to itself across time in
    the same way the point-operator panel did.
    """
    if heads_m.ndim != 3:
        raise ValueError("heads_m must have shape (batch, rows, columns)")
    if previous_heads_m.shape != heads_m.shape:
        raise ValueError("previous_heads_m must match heads_m")
    grid = np.asarray(data["grid_info"], dtype=np.float64)
    arrays = _scenario_arrays(
        data, scenario_ids, time_indices, heads_m.dtype, heads_m.device
    )
    terms = modflow_discrete_terms(
        # (B,T,R,C) with a single stress period per sample.
        heads_m=heads_m.unsqueeze(1),
        previous_heads_m=previous_heads_m.unsqueeze(1),
        delr_m=float(grid[2]),
        delc_m=float(grid[3]),
        aquifer_bottom_m=float(grid[5]),
        **arrays,
    )
    squeeze = lambda values: values.squeeze(1)  # noqa: E731
    return FieldResidualTerms(
        residual=squeeze(terms.residual),
        storage=squeeze(terms.storage),
        net_intercell_inflow=squeeze(terms.net_intercell_inflow),
        package_source=squeeze(terms.package_source),
    )


def previous_time_indices(time_indices) -> np.ndarray:
    """Map positive transient periods to previous transient periods.

    Period 0 is deliberately rejected here. ``predicted_field_residual``
    routes it through ``initial_fno`` before calling this helper, so no ``-1``
    index can accidentally select period 92.
    """
    times = np.asarray(time_indices, dtype=np.int64)
    if np.any(times < 1):
        raise ValueError(
            "period 0 uses the steady initial condition, not a transient index"
        )
    return times - 1


def sample_physics_times(
    rng: np.random.Generator, count: int, period_count: int
) -> np.ndarray:
    """Draw every transient period, including period 0.

    The first transient period uses the steady initial head as its predecessor.
    """
    if count <= 0 or period_count <= 0:
        raise ValueError("count and period_count must be positive")
    return rng.integers(0, period_count, size=count)


def predicted_field_residual(
    model,
    model_name: str,
    batches,
    *,
    split: str,
    scenario_ids,
    time_indices,
    device: torch.device,
) -> tuple[FieldResidualTerms, torch.Tensor]:
    """Residual of the operator's own fields at a period and its predecessor.

    Returns the terms and the current-period head field in metres. A batch
    needs one current-field pass plus one or two predecessor passes depending
    on whether it mixes period 0 with later periods.
    """
    from recovery.models_v2 import field_model_forward

    scenarios = np.asarray(scenario_ids, dtype=np.int64)
    times = np.asarray(time_indices, dtype=np.int64)
    if scenarios.shape != times.shape:
        raise ValueError("scenario and time index arrays must align")
    if np.any(times < 0):
        raise ValueError("transient period indices cannot be negative")
    scaler = batches.target_scaler
    span = float(scaler.maximum - scaler.minimum)
    minimum = float(scaler.minimum)

    def predict(batch) -> torch.Tensor:
        normalized = field_model_forward(model, model_name, batch, device)
        # (B,1,R,C) normalised to [-1,1] -> (B,R,C) in metres.
        return 0.5 * (normalized.squeeze(1) + 1.0) * span + minimum

    current_m = predict(batches.transient_fno(split, scenarios, times))

    # Predict predecessor fields in two batches, then restore the original
    # sample order. This keeps gradients through both the transient and
    # steady-initial forward passes without assigning into a detached tensor.
    predecessor_fields: list[torch.Tensor] = []
    predecessor_positions: list[np.ndarray] = []
    initial_positions = np.flatnonzero(times == 0)
    if initial_positions.size:
        predecessor_fields.append(
            predict(
                batches.initial_fno(
                    split, scenarios[initial_positions]
                )
            )
        )
        predecessor_positions.append(initial_positions)
    transient_positions = np.flatnonzero(times > 0)
    if transient_positions.size:
        predecessor_fields.append(
            predict(
                batches.transient_fno(
                    split,
                    scenarios[transient_positions],
                    previous_time_indices(times[transient_positions]),
                )
            )
        )
        predecessor_positions.append(transient_positions)
    combined = torch.cat(predecessor_fields, dim=0)
    positions = np.concatenate(predecessor_positions)
    restore_order = torch.as_tensor(
        np.argsort(positions), dtype=torch.long, device=combined.device
    )
    previous_m = combined.index_select(0, restore_order)
    terms = field_residual(
        current_m,
        previous_m,
        data=batches.data,
        scenario_ids=scenarios,
        time_indices=times,
    )
    return terms, current_m
