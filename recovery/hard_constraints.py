"""Time-dependent hard Dirichlet constraints for groundwater surrogates."""

from __future__ import annotations

import numpy as np


def interpolate_time_series(
    time_grid_normalized: np.ndarray,
    values: np.ndarray,
    query_time_normalized: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate per-scenario series at arbitrary normalized times.

    ``values`` has shape ``(scenario, time)`` and query arrays have one value
    per sample. Queries before the first transient output may include the
    separately supplied t=0 boundary value by prepending it to both inputs.
    """
    grid = np.asarray(time_grid_normalized, dtype=np.float64)
    series = np.asarray(values, dtype=np.float64)
    query = np.asarray(query_time_normalized, dtype=np.float64)
    if grid.ndim != 1 or grid.size < 2 or not np.all(np.diff(grid) > 0):
        raise ValueError("time grid must be a strictly increasing 1-D array")
    if series.ndim != 2 or series.shape[1] != grid.size:
        raise ValueError("values must have shape (scenario,time)")
    if query.shape != (series.shape[0],):
        raise ValueError("query time must have one value per scenario/sample")
    if np.any(query < grid[0]) or np.any(query > grid[-1]):
        raise ValueError("query time lies outside the supplied boundary series")
    return np.asarray(
        [
            np.interp(query[index], grid, series[index])
            for index in range(series.shape[0])
        ],
        dtype=np.float32,
    )


def apply_dynamic_dirichlet(
    raw_output: np.ndarray,
    x_normalized: np.ndarray,
    prescribed_left: np.ndarray,
    prescribed_right: np.ndarray,
) -> np.ndarray:
    """Enforce left/right heads while retaining a free interior correction.

    All head-valued arguments must use the same units or normalization.
    ``x_normalized`` is -1 at the left edge and +1 at the right edge.
    """
    raw = np.asarray(raw_output)
    x = np.asarray(x_normalized)
    left = np.asarray(prescribed_left)
    right = np.asarray(prescribed_right)
    try:
        raw, x, left, right = np.broadcast_arrays(raw, x, left, right)
    except ValueError as exc:
        raise ValueError("hard-constraint inputs are not broadcast compatible") from exc
    if np.any(x < -1.0 - 1e-6) or np.any(x > 1.0 + 1e-6):
        raise ValueError("x_normalized must lie in [-1, 1]")
    boundary_interpolant = 0.5 * (1.0 - x) * left + 0.5 * (1.0 + x) * right
    interior_gate = 1.0 - x**2
    return boundary_interpolant + interior_gate * raw


def interpolate_time_series_torch(time_grid, values, query_time):
    """Differentiable PyTorch interpolation of per-sample boundary series."""
    import torch

    if time_grid.ndim != 1 or time_grid.numel() < 2:
        raise ValueError("time_grid must be one dimensional with at least 2 values")
    if values.ndim != 2 or values.shape[1] != time_grid.numel():
        raise ValueError("values must have shape (sample,time)")
    if query_time.shape != (values.shape[0],):
        raise ValueError("query_time must have one value per sample")
    if bool(torch.any(time_grid[1:] <= time_grid[:-1])):
        raise ValueError("time_grid must be strictly increasing")
    if bool(torch.any(query_time < time_grid[0])) or bool(
        torch.any(query_time > time_grid[-1])
    ):
        raise ValueError("query time lies outside the supplied boundary series")
    upper = torch.searchsorted(time_grid, query_time, right=True)
    upper = torch.clamp(upper, 1, time_grid.numel() - 1)
    lower = upper - 1
    batch = torch.arange(values.shape[0], device=values.device)
    lower_time = time_grid[lower]
    upper_time = time_grid[upper]
    weight = (query_time - lower_time) / (upper_time - lower_time)
    return values[batch, lower] + weight * (
        values[batch, upper] - values[batch, lower]
    )


def apply_dynamic_dirichlet_torch(
    raw_output, x_normalized, prescribed_left, prescribed_right
):
    """Differentiable PyTorch version of :func:`apply_dynamic_dirichlet`."""
    import torch

    raw, x, left, right = torch.broadcast_tensors(
        raw_output, x_normalized, prescribed_left, prescribed_right
    )
    if bool(torch.any(x < -1.0 - 1e-6)) or bool(torch.any(x > 1.0 + 1e-6)):
        raise ValueError("x_normalized must lie in [-1, 1]")
    boundary_interpolant = 0.5 * (1.0 - x) * left + 0.5 * (1.0 + x) * right
    return boundary_interpolant + (1.0 - x**2) * raw
