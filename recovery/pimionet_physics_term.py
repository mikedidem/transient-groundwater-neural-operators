"""Finite-volume conservation term for MIONet training."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from recovery.modflow_discrete_residual import harmonic_mean
from recovery.training_batches import DatasetBTrainingBatches


_STENCIL_NAMES = ("center", "left", "right", "up", "down")

_RESIDUAL_CLASS_NAMES = ("well", "river", "row_edge", "ordinary_interior")


def exclusive_residual_classes(
    row_ids: np.ndarray,
    column_ids: np.ndarray,
    *,
    river_grid: np.ndarray,
    well_locations: np.ndarray,
    rows: int,
) -> np.ndarray:
    """Assign each sampled cell to exactly one class.

    Precedence is well > river > no-flow row edge > ordinary interior, so the
    classes partition the sample. Without a precedence rule the river columns
    at rows 0 and row-1 belong to two strata at once and the shares no longer
    sum to one.
    """
    classes = np.full(np.asarray(row_ids).size, 3, dtype=np.int64)
    classes[(row_ids == 0) | (row_ids == rows - 1)] = 2
    classes[np.asarray(river_grid, dtype=bool)[row_ids, column_ids]] = 1
    for well_row, well_column in np.asarray(well_locations, dtype=np.int64):
        classes[(row_ids == well_row) & (column_ids == well_column)] = 0
    return classes

def _batch_arrays(batch) -> dict[str, np.ndarray]:
    return {
        "branch": np.asarray(batch.branch_inputs, dtype=np.float32),
        "query": np.asarray(batch.query_coordinates, dtype=np.float32),
        "local": np.asarray(batch.local_features, dtype=np.float32),
        "left": np.asarray(batch.prescribed_left, dtype=np.float32),
        "right": np.asarray(batch.prescribed_right, dtype=np.float32),
    }

def flatten_field_draw_to_points(sample: dict[str, Any]) -> dict[str, np.ndarray]:
    """Restate a version-4 field draw as one row per residual cell.

    The field arm evaluates 16 whole fields and reads 32 cells out of each, so
    it stores a scenario and period once per field. A point operator has no
    field to read from; it queries a stencil per cell and needs the scenario
    and period repeated alongside every cell.

    This is the join between the two arms. If it repeated wrongly -- tiling
    instead of repeating, say -- both arms would still run, both would report
    512 cells, and the point arm would be constrained at cells paired with the
    wrong scenarios. Nothing downstream would notice.

    It lives here, on the point side, and not beside ``sample_residual_cells``
    where it reads more naturally. ``physics_informed_term`` is inside the
    frozen physics source fingerprint, and the import-closure check pulls in
    anything that module imports, so either placement would move the
    fingerprint and fail certification for the fifteen completed version-4
    runs. The dependency has to point this way: the point arm reads the field
    arm's draw, and the field arm stays untouched.

    Returns original-grid columns, matching ``sample_residual_cells``.
    """

    def values(key: str) -> np.ndarray:
        value = sample[key]
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    rows = values("rows")
    columns = values("columns")
    if rows.ndim != 2 or columns.shape != rows.shape:
        raise ValueError("a field draw stores cells as (fields, cells per field)")
    fields, per_field = rows.shape
    scenario_ids = values("scenario_ids")
    times = values("times")
    if scenario_ids.shape != (fields,) or times.shape != (fields,):
        raise ValueError("a field draw stores one scenario and period per field")
    return {
        "scenario_ids": np.repeat(scenario_ids, per_field).astype(np.int64),
        "period_ids": np.repeat(times, per_field).astype(np.int64),
        "row_ids": rows.reshape(-1).astype(np.int64),
        "column_ids": columns.reshape(-1).astype(np.int64),
    }


def panel_from_draw(
    batches: DatasetBTrainingBatches,
    *,
    scenario_ids: np.ndarray,
    period_ids: np.ndarray,
    row_ids: np.ndarray,
    column_ids: np.ndarray,
    split: str = "train",
    strata: dict[str, int] | None = None,
) -> dict[str, torch.Tensor | dict[str, int]]:
    """Build a stencil residual panel at cells the caller chose.

    Separated from `_discrete_residual_panel` so the matched MIONet arm can
    consume the *same* cells the field arm draws from
    `physics_informed_term.sample_residual_cells`. If each arm drew its own,
    the comparison would confound architecture with residual sampling and the
    experiment could not isolate the operator, which is its only purpose.

    Cells must lie in the variable-head interior: columns 1 to ``columns - 2``.
    The prescribed columns carry no residual, and a caller that passes one is
    asking for a balance that does not exist rather than making a small
    indexing slip.
    """
    data = batches.data
    heads = np.asarray(data["heads"])
    scenarios, times, rows, columns = heads.shape
    river = np.asarray(data["river_mask"])
    if river.ndim == 3:
        if not np.all(river == river[0]):
            raise ValueError("residual panel requires fixed river geometry")
        river_grid = river[0]
    else:
        river_grid = river
    wells = np.asarray(data["well_loc"], dtype=np.int64)

    scenario_ids = np.asarray(scenario_ids, dtype=np.int64)
    period_ids = np.asarray(period_ids, dtype=np.int64)
    row_ids = np.asarray(row_ids, dtype=np.int64)
    column_ids = np.asarray(column_ids, dtype=np.int64)
    point_count = scenario_ids.size
    if not (
        period_ids.size == point_count
        and row_ids.size == point_count
        and column_ids.size == point_count
    ):
        raise ValueError("draw arrays must share one length")
    if point_count == 0:
        raise ValueError("draw is empty")
    split_ids = {
        "train": batches.partition.train,
        "validation": batches.partition.validation,
        "test": batches.partition.test,
    }
    if split not in split_ids:
        raise ValueError("residual panel split must name a partition")
    allowed = np.asarray(split_ids[split], dtype=np.int64)
    if allowed.size == 0:
        raise ValueError("residual panel split must be a non-empty partition")
    if not np.isin(scenario_ids, allowed).all():
        raise ValueError(
            f"draw contains scenarios outside the {split!r} partition; a "
            "residual must never be taken on a held-out scenario"
        )
    if period_ids.min() < 0 or period_ids.max() >= times:
        raise ValueError("draw contains a period outside the transient range")
    if row_ids.min() < 0 or row_ids.max() >= rows:
        raise ValueError("draw contains a row outside the grid")
    if column_ids.min() < 1 or column_ids.max() > columns - 2:
        raise ValueError(
            "draw contains a prescribed-head column; residual cells are the "
            f"variable-head interior, columns 1 to {columns - 2}"
        )

    if strata is None:
        # The stratified sampler reports the counts it *intended*. A supplied
        # draw has no intent, so report what it actually contains, under the
        # same exclusive classes so the two are read the same way.
        classes = exclusive_residual_classes(
            row_ids,
            column_ids,
            river_grid=river_grid,
            well_locations=wells,
            rows=rows,
        )
        strata = {
            "well_stratum": int((classes == 0).sum()),
            "river_stratum": int((classes == 1).sum()),
            "no_flow_row_edge_stratum": int((classes == 2).sum()),
            "general_stratum": int((classes == 3).sum()),
        }

    stencil_rows = np.column_stack(
        (
            row_ids,
            row_ids,
            row_ids,
            np.maximum(row_ids - 1, 0),
            np.minimum(row_ids + 1, rows - 1),
        )
    )
    stencil_columns = np.column_stack(
        (
            column_ids,
            column_ids - 1,
            column_ids + 1,
            column_ids,
            column_ids,
        )
    )
    repeated_scenarios = np.repeat(scenario_ids, len(_STENCIL_NAMES))
    repeated_periods = np.repeat(period_ids, len(_STENCIL_NAMES))
    current = batches.transient_operator(
        split,
        repeated_scenarios,
        stencil_rows.ravel(),
        stencil_columns.ravel(),
        repeated_periods,
    )
    current_arrays = {
        name: values.reshape(point_count, len(_STENCIL_NAMES), -1)
        for name, values in _batch_arrays(current).items()
    }

    previous_arrays: dict[str, np.ndarray] = {}
    transient_mask = period_ids > 0
    initial_mask = ~transient_mask
    for mask, initial in ((transient_mask, False), (initial_mask, True)):
        if not np.any(mask):
            continue
        if initial:
            selected = batches.initial_operator(
                split,
                scenario_ids[mask],
                row_ids[mask],
                column_ids[mask],
            )
        else:
            selected = batches.transient_operator(
                split,
                scenario_ids[mask],
                row_ids[mask],
                column_ids[mask],
                period_ids[mask] - 1,
            )
        for name, values in _batch_arrays(selected).items():
            if name not in previous_arrays:
                previous_arrays[name] = np.empty(
                    (point_count, *values.shape[1:]), dtype=np.float32
                )
            previous_arrays[name][mask] = values

    conductivity = np.asarray(data["hk_field"], dtype=np.float32)
    stencil_k = conductivity[
        scenario_ids[:, None], stencil_rows, stencil_columns
    ]
    recharge = np.asarray(data["R_t"], dtype=np.float32)[
        scenario_ids, period_ids
    ]
    pumping = np.zeros(point_count, dtype=np.float32)
    pumping_series = np.asarray(data["Q_t"], dtype=np.float32)
    for well_index, (well_row, well_column) in enumerate(wells):
        mask = (row_ids == well_row) & (column_ids == well_column)
        pumping[mask] += pumping_series[
            scenario_ids[mask], well_index, period_ids[mask]
        ]
    river_center = np.asarray(river_grid[row_ids, column_ids], dtype=np.float32)
    stage = np.asarray(data["river_stage"], dtype=np.float32)[
        scenario_ids, period_ids
    ]
    period_length = np.asarray(data["perlen"], dtype=np.float32)[period_ids]
    masks = np.column_stack(
        (
            np.ones(point_count, dtype=np.float32),
            np.ones(point_count, dtype=np.float32),
            np.ones(point_count, dtype=np.float32),
            row_ids > 0,
            row_ids < rows - 1,
        )
    ).astype(np.float32)

    panel: dict[str, torch.Tensor | dict[str, int]] = {
        "scenario_ids": torch.from_numpy(scenario_ids.astype(np.int64)),
        "period_ids": torch.from_numpy(period_ids.astype(np.int64)),
        "row_ids": torch.from_numpy(row_ids),
        "column_ids": torch.from_numpy(column_ids),
        "stencil_rows": torch.from_numpy(stencil_rows),
        "stencil_columns": torch.from_numpy(stencil_columns),
        "conductivity_m_d": torch.from_numpy(stencil_k),
        "face_masks": torch.from_numpy(masks),
        "recharge_m_d": torch.from_numpy(recharge),
        "pumping_m3_d": torch.from_numpy(pumping),
        "river_mask": torch.from_numpy(river_center),
        "river_stage_m": torch.from_numpy(stage),
        "period_length_days": torch.from_numpy(period_length),
        "strata": strata,
    }
    for name, values in current_arrays.items():
        panel[f"current_{name}"] = torch.from_numpy(values)
    for name, values in previous_arrays.items():
        panel[f"previous_{name}"] = torch.from_numpy(values)
    return panel


def _predict_panel_heads_m(
    model: torch.nn.Module,
    panel: dict[str, torch.Tensor | dict[str, int]],
    batches: DatasetBTrainingBatches,
) -> tuple[torch.Tensor, torch.Tensor]:
    count = int(panel["scenario_ids"].shape[0])  # type: ignore[union-attr]
    current = model(
        panel["current_branch"].reshape(count * 5, -1),  # type: ignore[union-attr]
        panel["current_query"].reshape(count * 5, -1),  # type: ignore[union-attr]
        panel["current_local"].reshape(count * 5, -1),  # type: ignore[union-attr]
        panel["current_left"].reshape(count * 5, -1),  # type: ignore[union-attr]
        panel["current_right"].reshape(count * 5, -1),  # type: ignore[union-attr]
    ).reshape(count, 5)
    previous = model(
        panel["previous_branch"],  # type: ignore[arg-type]
        panel["previous_query"],  # type: ignore[arg-type]
        panel["previous_local"],  # type: ignore[arg-type]
        panel["previous_left"],  # type: ignore[arg-type]
        panel["previous_right"],  # type: ignore[arg-type]
    )[:, 0]
    scaler = batches.target_scaler
    span = float(scaler.maximum - scaler.minimum)
    current_m = 0.5 * (current + 1.0) * span + float(scaler.minimum)
    previous_m = 0.5 * (previous + 1.0) * span + float(scaler.minimum)
    return current_m, previous_m


def _local_discrete_residual(
    current_heads_m: torch.Tensor,
    previous_center_head_m: torch.Tensor,
    panel: dict[str, torch.Tensor | dict[str, int]],
    batches: DatasetBTrainingBatches,
) -> torch.Tensor:
    conductivity = panel["conductivity_m_d"]  # type: ignore[assignment]
    face_masks = panel["face_masks"]  # type: ignore[assignment]
    grid = np.asarray(batches.data["grid_info"], dtype=np.float64)
    delr_m, delc_m, bottom_m = float(grid[2]), float(grid[3]), float(grid[5])
    transmissivity = conductivity * torch.clamp(  # type: ignore[operator]
        current_heads_m - bottom_m, min=0.0
    )
    center_head = current_heads_m[:, 0]
    center_t = transmissivity[:, 0]
    conductance = harmonic_mean(center_t[:, None], transmissivity[:, 1:])
    geometry = torch.as_tensor(
        [delc_m / delr_m, delc_m / delr_m, delr_m / delc_m, delr_m / delc_m],
        dtype=current_heads_m.dtype,
        device=current_heads_m.device,
    )
    net_inflow = torch.sum(
        conductance
        * geometry[None]
        * (current_heads_m[:, 1:] - center_head[:, None])
        * face_masks[:, 1:],  # type: ignore[index]
        dim=1,
    )
    cell_area = delr_m * delc_m
    sy = float(np.asarray(batches.data["fixed_sy"]))
    storage = (
        sy
        * cell_area
        * (center_head - previous_center_head_m)
        / panel["period_length_days"]  # type: ignore[operator]
    )
    recharge = panel["recharge_m_d"] * cell_area  # type: ignore[operator]
    river_bottom = float(np.asarray(batches.data["fixed_rbot"]))
    river_cond = float(np.asarray(batches.data["fixed_cond"]))
    river = (
        river_cond
        * (
            panel["river_stage_m"]  # type: ignore[operator]
            - torch.maximum(
                center_head,
                torch.full_like(center_head, river_bottom),
            )
        )
        * panel["river_mask"]  # type: ignore[operator]
    )
    source = recharge + panel["pumping_m3_d"] + river  # type: ignore[operator]
    return storage - net_inflow - source


def _physics_residual(
    model: torch.nn.Module,
    panel: dict[str, torch.Tensor | dict[str, int]],
    batches: DatasetBTrainingBatches,
) -> torch.Tensor:
    current, previous = _predict_panel_heads_m(model, panel, batches)
    return _local_discrete_residual(current, previous, panel, batches)


def _truth_residual(
    panel: dict[str, torch.Tensor | dict[str, int]],
    batches: DatasetBTrainingBatches,
) -> torch.Tensor:
    data = batches.data
    scenarios = panel["scenario_ids"].numpy()  # type: ignore[union-attr]
    periods = panel["period_ids"].numpy()  # type: ignore[union-attr]
    stencil_rows = panel["stencil_rows"].numpy()  # type: ignore[union-attr]
    stencil_columns = panel["stencil_columns"].numpy()  # type: ignore[union-attr]
    heads = np.asarray(data["heads"])
    current = heads[
        scenarios[:, None],
        periods[:, None],
        stencil_rows,
        stencil_columns,
    ]
    previous = np.empty(scenarios.size, dtype=np.float32)
    initial = periods == 0
    previous[initial] = np.asarray(data["heads_ic"])[
        scenarios[initial],
        panel["row_ids"].numpy()[initial],  # type: ignore[union-attr]
        panel["column_ids"].numpy()[initial],  # type: ignore[union-attr]
    ]
    previous[~initial] = heads[
        scenarios[~initial],
        periods[~initial] - 1,
        panel["row_ids"].numpy()[~initial],  # type: ignore[union-attr]
        panel["column_ids"].numpy()[~initial],  # type: ignore[union-attr]
    ]
    return _local_discrete_residual(
        torch.from_numpy(current),
        torch.from_numpy(previous),
        panel,
        batches,
    )


def panel_to_device(
    panel: dict[str, Any], device: torch.device
) -> dict[str, Any]:
    """Move a panel's tensors onto the training device.

    The panel is assembled from numpy on the host, so every tensor in it starts
    on the CPU while the model being constrained is on the GPU. Without this the
    first stencil query raises a device mismatch. ``strata`` is a count
    dictionary and is carried across untouched.
    """
    return {
        key: (value.to(device) if isinstance(value, torch.Tensor) else value)
        for key, value in panel.items()
    }


def point_residual_from_field_draw(
    *,
    model: torch.nn.Module,
    batches: DatasetBTrainingBatches,
    sample: dict[str, Any],
    device: torch.device,
    split: str = "train",
) -> torch.Tensor:
    """The point operator's cell-balance residual at a field arm's draw.

    Takes the draw rather than making one. ``physics_residual_sample`` calls
    ``sample_residual_cells`` once and then dispatches, so both arms consume
    the identical draw by construction rather than by two callers agreeing to
    derive it the same way. That is what makes the matched grid an architecture
    comparison; see ``PIMIONET_MATCHED_GRID_DESIGN.md``.

    Returns the residual in m^3/d, differentiable with respect to the model
    parameters through both the current-period and predecessor queries.
    """
    draw = flatten_field_draw_to_points(sample)
    panel = panel_from_draw(batches, split=split, **draw)
    return _physics_residual(model, panel_to_device(panel, device), batches)
