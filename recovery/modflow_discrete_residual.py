"""Differentiable MODFLOW-aligned discrete residual for Dataset B v2.

The implementation follows the single-layer LPF model constructed by
``recovery.generate_dataset_b_v2``:

* convertible saturated thickness ``max(head - bottom, 0)``;
* harmonic-mean interblock transmissivity (LPF ``layavg=0``);
* backward stress-period storage;
* cell recharge, WEL sources, and piecewise RIV exchange;
* prescribed CHD columns and no-flow outer row faces.

Residuals are returned for variable-head cells only (columns 1 through -2).
Positive package flows add water to the groundwater system.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DiscreteWaterBalanceTerms:
    """Variable-head cell terms, all in cubic metres per day."""

    residual: torch.Tensor
    storage: torch.Tensor
    net_intercell_inflow: torch.Tensor
    package_source: torch.Tensor
    recharge_source: torch.Tensor
    pumping_source: torch.Tensor
    river_source: torch.Tensor


def _scenario_grid(
    values: torch.Tensor, batch: int, rows: int, columns: int, name: str
) -> torch.Tensor:
    if values.ndim == 2:
        values = values.unsqueeze(0).expand(batch, -1, -1)
    if values.shape != (batch, rows, columns):
        raise ValueError(
            f"{name} must have shape {(rows, columns)} or "
            f"{(batch, rows, columns)}, got {tuple(values.shape)}"
        )
    return values


def _scenario_time(
    values: torch.Tensor, batch: int, times: int, name: str
) -> torch.Tensor:
    if values.ndim == 1 and values.shape == (times,):
        values = values.unsqueeze(0).expand(batch, -1)
    if values.shape != (batch, times):
        raise ValueError(
            f"{name} must have shape {(times,)} or {(batch, times)}, "
            f"got {tuple(values.shape)}"
        )
    return values


def _scenario_values(
    values: torch.Tensor | float, reference: torch.Tensor, name: str
) -> torch.Tensor:
    result = torch.as_tensor(
        values, dtype=reference.dtype, device=reference.device
    )
    if result.ndim == 0:
        return result.expand(reference.shape[0])
    if result.shape != (reference.shape[0],):
        raise ValueError(
            f"{name} must be scalar or shape {(reference.shape[0],)}"
        )
    return result


def harmonic_mean(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Return a zero-safe harmonic mean."""
    denominator = first + second
    active = denominator > 0.0
    # Avoid 0/0 before masking: torch.where alone does not protect backward.
    safe_denominator = torch.where(active, denominator, torch.ones_like(denominator))
    return torch.where(
        active,
        2.0 * first * second / safe_denominator,
        torch.zeros_like(denominator),
    )


def modflow_discrete_terms(
    *,
    heads_m: torch.Tensor,
    previous_heads_m: torch.Tensor,
    hydraulic_conductivity_m_d: torch.Tensor,
    specific_yield: torch.Tensor | float,
    period_length_days: torch.Tensor,
    recharge_m_d: torch.Tensor,
    pumping_m3_d: torch.Tensor,
    well_locations_row_column: Sequence[tuple[int, int]],
    river_stage_m: torch.Tensor,
    river_mask: torch.Tensor,
    river_conductance_m2_d: torch.Tensor | float,
    river_bottom_m: torch.Tensor | float,
    delr_m: float,
    delc_m: float,
    aquifer_bottom_m: float = 0.0,
) -> DiscreteWaterBalanceTerms:
    """Return cell water-balance terms in cubic metres per day.

    ``heads_m`` and ``previous_heads_m`` have shape ``(B,T,R,C)``. The
    previous array must contain the steady head for the first transient period
    and the preceding period-end head thereafter.
    """
    if heads_m.ndim != 4:
        raise ValueError("heads_m must have shape (B,T,R,C)")
    if previous_heads_m.shape != heads_m.shape:
        raise ValueError("previous_heads_m must match heads_m")
    if not heads_m.is_floating_point():
        raise ValueError("heads_m must be floating point")
    if delr_m <= 0.0 or delc_m <= 0.0:
        raise ValueError("grid spacing must be positive")
    batch, times, rows, columns = heads_m.shape
    if rows < 1 or columns < 3:
        raise ValueError("grid must contain variable-head interior columns")

    conductivity = _scenario_grid(
        hydraulic_conductivity_m_d.to(
            dtype=heads_m.dtype, device=heads_m.device
        ),
        batch,
        rows,
        columns,
        "hydraulic_conductivity_m_d",
    )
    recharge = _scenario_time(
        recharge_m_d.to(dtype=heads_m.dtype, device=heads_m.device),
        batch,
        times,
        "recharge_m_d",
    )
    river_stage = _scenario_time(
        river_stage_m.to(dtype=heads_m.dtype, device=heads_m.device),
        batch,
        times,
        "river_stage_m",
    )
    period_length = _scenario_time(
        period_length_days.to(dtype=heads_m.dtype, device=heads_m.device),
        batch,
        times,
        "period_length_days",
    )
    if torch.any(period_length <= 0.0):
        raise ValueError("period lengths must be positive")

    masks = _scenario_grid(
        river_mask.to(device=heads_m.device),
        batch,
        rows,
        columns,
        "river_mask",
    ).bool()
    sy = _scenario_values(specific_yield, heads_m, "specific_yield")
    river_cond = _scenario_values(
        river_conductance_m2_d, heads_m, "river_conductance_m2_d"
    )
    river_bottom = _scenario_values(
        river_bottom_m, heads_m, "river_bottom_m"
    )

    saturated_thickness = torch.clamp(
        heads_m - float(aquifer_bottom_m), min=0.0
    )
    transmissivity = conductivity[:, None] * saturated_thickness

    # Conductance and oriented flow across each left-to-right column face.
    column_conductance = (
        harmonic_mean(transmissivity[..., :-1], transmissivity[..., 1:])
        * float(delc_m)
        / float(delr_m)
    )
    column_flow_right = column_conductance * (
        heads_m[..., :-1] - heads_m[..., 1:]
    )
    net_intercell = torch.zeros_like(heads_m)
    net_intercell[..., :-1] -= column_flow_right
    net_intercell[..., 1:] += column_flow_right

    # Conductance and oriented flow across each top-to-bottom row face. No
    # external row faces are added, exactly representing the no-flow boundary.
    if rows > 1:
        row_conductance = (
            harmonic_mean(
                transmissivity[..., :-1, :],
                transmissivity[..., 1:, :],
            )
            * float(delr_m)
            / float(delc_m)
        )
        row_flow_down = row_conductance * (
            heads_m[..., :-1, :] - heads_m[..., 1:, :]
        )
        net_intercell[..., :-1, :] -= row_flow_down
        net_intercell[..., 1:, :] += row_flow_down

    cell_area = float(delr_m * delc_m)
    recharge_source = (
        recharge[:, :, None, None] * cell_area
    ).expand_as(heads_m)

    pumping = pumping_m3_d.to(dtype=heads_m.dtype, device=heads_m.device)
    well_count = len(well_locations_row_column)
    if pumping.shape != (batch, well_count, times):
        raise ValueError(
            "pumping_m3_d must have shape "
            f"{(batch, well_count, times)}, got {tuple(pumping.shape)}"
        )
    pumping_source = torch.zeros_like(heads_m)
    for well_index, (row, column) in enumerate(well_locations_row_column):
        if not (0 <= row < rows and 0 < column < columns - 1):
            raise ValueError("well must lie in a variable-head cell")
        pumping_source[:, :, row, column] += pumping[:, well_index]

    effective_river_head = torch.maximum(
        heads_m,
        river_bottom[:, None, None, None],
    )
    river_source = (
        river_cond[:, None, None, None]
        * (
            river_stage[:, :, None, None]
            - effective_river_head
        )
        * masks[:, None]
    )
    package_source = recharge_source + pumping_source + river_source

    storage_rate = (
        sy[:, None, None, None]
        * cell_area
        * (heads_m - previous_heads_m)
        / period_length[:, :, None, None]
    )
    residual = storage_rate - net_intercell - package_source
    variable = (..., slice(1, -1))
    return DiscreteWaterBalanceTerms(
        residual=residual[variable],
        storage=storage_rate[variable],
        net_intercell_inflow=net_intercell[variable],
        package_source=package_source[variable],
        recharge_source=recharge_source[variable],
        pumping_source=pumping_source[variable],
        river_source=river_source[variable],
    )


def modflow_discrete_residual(
    *,
    heads_m: torch.Tensor,
    previous_heads_m: torch.Tensor,
    hydraulic_conductivity_m_d: torch.Tensor,
    specific_yield: torch.Tensor | float,
    period_length_days: torch.Tensor,
    recharge_m_d: torch.Tensor,
    pumping_m3_d: torch.Tensor,
    well_locations_row_column: Sequence[tuple[int, int]],
    river_stage_m: torch.Tensor,
    river_mask: torch.Tensor,
    river_conductance_m2_d: torch.Tensor | float,
    river_bottom_m: torch.Tensor | float,
    delr_m: float,
    delc_m: float,
    aquifer_bottom_m: float = 0.0,
) -> torch.Tensor:
    """Return the variable-head cell residual in cubic metres per day."""
    return modflow_discrete_terms(
        heads_m=heads_m,
        previous_heads_m=previous_heads_m,
        hydraulic_conductivity_m_d=hydraulic_conductivity_m_d,
        specific_yield=specific_yield,
        period_length_days=period_length_days,
        recharge_m_d=recharge_m_d,
        pumping_m3_d=pumping_m3_d,
        well_locations_row_column=well_locations_row_column,
        river_stage_m=river_stage_m,
        river_mask=river_mask,
        river_conductance_m2_d=river_conductance_m2_d,
        river_bottom_m=river_bottom_m,
        delr_m=delr_m,
        delc_m=delc_m,
        aquifer_bottom_m=aquifer_bottom_m,
    ).residual


def previous_period_heads(
    heads_ic_m: torch.Tensor, heads_m: torch.Tensor
) -> torch.Tensor:
    """Construct the period-start head array for transient period-end heads."""
    if heads_m.ndim != 4 or heads_ic_m.shape != (
        heads_m.shape[0],
        heads_m.shape[2],
        heads_m.shape[3],
    ):
        raise ValueError("heads_ic_m or heads_m shape mismatch")
    return torch.cat((heads_ic_m[:, None], heads_m[:, :-1]), dim=1)
