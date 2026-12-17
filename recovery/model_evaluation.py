"""Shared full-field inference and evaluation for trusted Dataset B models."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from recovery import evaluation
from recovery.models_v2 import (
    FIELD_MODEL_NAMES,
    POINT_MODEL_NAMES,
    field_model_forward,
    parameter_count,
)
from recovery.training_batches import DatasetBTrainingBatches

ModelName = Literal[
    "mionet_v2",
    "vanilla_deeponet_v2",
    "fno2d_v2",
    "fno2d_conditioned_v2",
]


@dataclass(frozen=True)
class ModelEvaluation:
    """One model's predictions, common metrics, and measured inference cost."""

    model_name: str
    heads_m: np.ndarray
    heads_ic_m: np.ndarray
    metrics: evaluation.HeadEvaluation
    conservation: evaluation.BudgetDiagnostics
    flux_metrics: dict[str, dict[str, np.ndarray | float]]
    parameter_count: int
    inference_seconds: float
    device: str


def _flux_error_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
) -> dict[str, np.ndarray | float]:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError("flux arrays must share shape (scenario,time)")
    error = prediction - target
    target_square_sum = float(np.sum(target**2))
    return {
        "prediction_m3_d": prediction,
        "target_m3_d": target,
        "error_m3_d": error,
        "scenario_rmse_m3_d": np.sqrt(np.mean(error**2, axis=1)),
        "scenario_mae_m3_d": np.mean(np.abs(error), axis=1),
        "temporal_rmse_m3_d": np.sqrt(np.mean(error**2, axis=0)),
        "temporal_mae_m3_d": np.mean(np.abs(error), axis=0),
        "global_rmse_m3_d": float(np.sqrt(np.mean(error**2))),
        "global_mae_m3_d": float(np.mean(np.abs(error))),
        "global_bias_m3_d": float(np.mean(error)),
        "global_relative_l2": float(
            np.sqrt(np.sum(error**2) / max(target_square_sum, 1e-30))
        ),
    }


def _operator_prediction(
    model: torch.nn.Module,
    model_name: ModelName,
    batches: DatasetBTrainingBatches,
    split: str,
    scenario_ids: np.ndarray,
    *,
    device: torch.device,
    point_batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    heads = np.asarray(batches.data["heads"])
    _, time_count, rows, columns = heads.shape
    predicted = np.empty(
        (scenario_ids.size, time_count, rows, columns), dtype=np.float32
    )
    predicted_ic = np.empty(
        (scenario_ids.size, rows, columns), dtype=np.float32
    )

    def infer(
        scenarios: np.ndarray,
        row_ids: np.ndarray,
        column_ids: np.ndarray,
        time_ids: np.ndarray | None,
    ) -> np.ndarray:
        output = np.empty(scenarios.size, dtype=np.float32)
        for start in range(0, scenarios.size, point_batch_size):
            stop = min(start + point_batch_size, scenarios.size)
            selection = slice(start, stop)
            if time_ids is None:
                batch = batches.initial_operator(
                    split,
                    scenarios[selection],
                    row_ids[selection],
                    column_ids[selection],
                )
            else:
                batch = batches.transient_operator(
                    split,
                    scenarios[selection],
                    row_ids[selection],
                    column_ids[selection],
                    time_ids[selection],
                )
            branch = torch.from_numpy(batch.branch_inputs).to(device)
            query = torch.from_numpy(batch.query_coordinates).to(device)
            local = torch.from_numpy(batch.local_features).to(device)
            left = torch.from_numpy(batch.prescribed_left).to(device)
            right = torch.from_numpy(batch.prescribed_right).to(device)
            values = model(branch, query, local, left, right)
            normalized = values.detach().cpu().numpy().reshape(-1)
            output[selection] = batches.target_scaler.inverse_transform(
                normalized
            )
        return output

    row_grid, column_grid = np.indices((rows, columns), dtype=np.int64)
    flat_rows = row_grid.reshape(-1)
    flat_columns = column_grid.reshape(-1)
    for output_index, scenario_id in enumerate(scenario_ids):
        point_count = rows * columns
        scenario_points = np.full(point_count, scenario_id, dtype=np.int64)
        predicted_ic[output_index] = infer(
            scenario_points, flat_rows, flat_columns, None
        ).reshape(rows, columns)
        for time_index in range(time_count):
            predicted[output_index, time_index] = infer(
                scenario_points,
                flat_rows,
                flat_columns,
                np.full(point_count, time_index, dtype=np.int64),
            ).reshape(rows, columns)
    return predicted, predicted_ic


def _fno_prediction(
    model: torch.nn.Module,
    model_name: ModelName,
    batches: DatasetBTrainingBatches,
    split: str,
    scenario_ids: np.ndarray,
    *,
    device: torch.device,
    field_batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    heads = np.asarray(batches.data["heads"])
    _, time_count, rows, columns = heads.shape
    predicted = np.empty(
        (scenario_ids.size, time_count, rows, columns), dtype=np.float32
    )

    def infer(batch) -> np.ndarray:
        values = field_model_forward(model, model_name, batch, device)
        normalized = values.detach().cpu().numpy()[:, 0]
        return batches.target_scaler.inverse_transform(normalized)

    predicted_ic = np.empty(
        (scenario_ids.size, rows, columns), dtype=np.float32
    )
    for start in range(0, scenario_ids.size, field_batch_size):
        stop = min(start + field_batch_size, scenario_ids.size)
        predicted_ic[start:stop] = infer(
            batches.initial_fno(split, scenario_ids[start:stop])
        )
    for time_index in range(time_count):
        for start in range(0, scenario_ids.size, field_batch_size):
            stop = min(start + field_batch_size, scenario_ids.size)
            selected = scenario_ids[start:stop]
            predicted[start:stop, time_index] = infer(
                batches.transient_fno(
                    split,
                    selected,
                    np.full(selected.size, time_index, dtype=np.int64),
                )
            )
    return predicted, predicted_ic


def evaluate_model(
    *,
    model_name: ModelName,
    model: torch.nn.Module,
    batches: DatasetBTrainingBatches,
    split: str,
    scenario_ids: np.ndarray,
    device: str = "cpu",
    point_batch_size: int = 8192,
    field_batch_size: int = 4,
) -> ModelEvaluation:
    """Run full-field inference and the mandatory public evaluator."""
    identifiers = np.asarray(scenario_ids, dtype=np.int64)
    if identifiers.ndim != 1 or identifiers.size == 0:
        raise ValueError("scenario_ids must be a non-empty one-dimensional array")
    # Enforce split membership before any inference work starts.
    batches._checked_scenarios(split, identifiers)
    if point_batch_size <= 0 or field_batch_size <= 0:
        raise ValueError("inference batch sizes must be positive")
    device_object = torch.device(device)
    model = model.to(device_object)
    model.eval()
    started = time.perf_counter()
    with torch.inference_mode():
        if model_name in FIELD_MODEL_NAMES:
            prediction, prediction_ic = _fno_prediction(
                model,
                model_name,
                batches,
                split,
                identifiers,
                device=device_object,
                field_batch_size=field_batch_size,
            )
        elif model_name in POINT_MODEL_NAMES:
            prediction, prediction_ic = _operator_prediction(
                model,
                model_name,
                batches,
                split,
                identifiers,
                device=device_object,
                point_batch_size=point_batch_size,
            )
        else:
            raise ValueError(f"unsupported trusted model: {model_name}")
    elapsed = time.perf_counter() - started
    data = batches.data
    report = evaluation.evaluate_heads(
        scenario_ids=identifiers,
        predicted_heads=prediction,
        target_heads=np.asarray(data["heads"])[identifiers],
        prescribed_left_m=np.asarray(data["chd_left_t"])[identifiers],
        prescribed_right_m=np.asarray(data["chd_right_t"])[identifiers],
        predicted_heads_ic=prediction_ic,
        target_heads_ic=np.asarray(data["heads_ic"])[identifiers],
    )
    grid_info = np.asarray(data["grid_info"], dtype=np.float64)
    conservation = evaluation.prediction_only_conservation(
        predicted_heads=prediction,
        predicted_heads_ic=prediction_ic,
        hydraulic_conductivity_m_d=np.asarray(data["hk_field"])[identifiers],
        specific_yield=np.asarray(data["fixed_sy"]),
        pumping_m3_d=np.asarray(data["Q_t"])[identifiers],
        recharge_m_d=np.asarray(data["R_t"])[identifiers],
        river_stage_m=np.asarray(data["river_stage"])[identifiers],
        prescribed_left_m=np.asarray(data["chd_left_t"])[identifiers],
        prescribed_right_m=np.asarray(data["chd_right_t"])[identifiers],
        river_mask=np.asarray(data["river_mask"])[identifiers],
        river_conductance_m2_d=np.asarray(data["fixed_cond"]),
        river_bottom_m=np.asarray(data["fixed_rbot"]),
        perlen_days=np.asarray(data["perlen"]),
        delr_m=float(grid_info[2]),
        delc_m=float(grid_info[3]),
        aquifer_bottom_m=float(grid_info[5]),
    )
    flux_metrics = {
        "river": _flux_error_metrics(
            conservation.river,
            np.asarray(data["flux_riv"])[identifiers],
        ),
        "constant_head": _flux_error_metrics(
            conservation.constant_head,
            np.asarray(data["flux_chd"])[identifiers],
        ),
    }
    return ModelEvaluation(
        model_name=model_name,
        heads_m=prediction,
        heads_ic_m=prediction_ic,
        metrics=report,
        conservation=conservation,
        flux_metrics=flux_metrics,
        parameter_count=parameter_count(model),
        inference_seconds=elapsed,
        device=str(device_object),
    )
