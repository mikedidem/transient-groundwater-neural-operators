"""Resumable production training and frozen-checkpoint evaluation for Colab."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from recovery.model_evaluation import ModelEvaluation, evaluate_model
from recovery.models_v2 import (
    FIELD_MODEL_NAMES,
    build_capacity_matched_models,
    dimensions_from_data,
    field_model_forward,
    parameter_count,
)
from recovery.scenario_shards import (
    load_assembled_scenarios,
    load_sharded_scenarios,
)
from recovery.split_and_normalization import DataPartition, MinMaxScaler
from recovery.training_batches import DatasetBTrainingBatches
from recovery.training_protocol import (
    ControlledTrainingProtocol,
    EarlyStoppingState,
    ValidationPanel,
    build_optimizer_and_scheduler,
    field_training_batch_draw,
    fixed_validation_panel,
    point_training_draw,
    seed_everything,
)

MODEL_NAMES = (
    "mionet_v2",
    "vanilla_deeponet_v2",
    "fno2d_v2",
    "fno2d_conditioned_v2",
)
SWEEP_TRAINING_COUNTS = (60, 120, 240, 480, 960)

# Both statuses a completed production run may record. The physics arm writes
# its own, and `certify_locked_test_candidates` has always accepted both
# (COMPLETE and PHYSICS_COMPLETE) -- which is why all ninety candidates
# certified while this validator, holding only the supervised string, refused
# every one of the thirty physics cells at evaluation time (DEC-058).
COMPLETED_TRAINING_STATUSES = frozenset({
    "supervised_production_training_complete",
    "physics_informed_production_training_complete",
})
SUBSET_PROVENANCE_BUG_REVISIONS = {
    "ea36a8b9a93036c1c8618acfbc37096133e8cc67",
    # A Colab kernel retained the old writer after the repository advanced.
    # Its checkpoints therefore bear the fixed revision but the old signature.
    "e90b98566c3c214b511cab99c80cce4488ef048e",
}


def _source_revision() -> str:
    repository = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )
    return (
        completed.stdout.strip()
        if completed.returncode == 0
        else "unavailable"
    )


def _resolved_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def _load_split(path: Path) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    required = {"split_id", "seed", "train_indices", "validation_indices", "test_indices"}
    missing = sorted(required - set(record))
    if missing:
        raise KeyError("locked split missing: " + ", ".join(missing))
    train = set(record["train_indices"])
    validation = set(record["validation_indices"])
    test = set(record["test_indices"])
    if train & validation or train & test or validation & test:
        raise ValueError("locked split partitions overlap")
    if len(train) != 960 or len(validation) != 120 or len(test) != 120:
        raise ValueError("production split must contain 960/120/120 scenarios")
    return record


def _production_partition(
    training_count: int,
    validation_count: int,
    split_id: str,
    seed: int,
) -> DataPartition:
    return DataPartition(
        train=np.arange(training_count, dtype=np.int64),
        validation=np.arange(
            training_count,
            training_count + validation_count,
            dtype=np.int64,
        ),
        test=np.asarray([], dtype=np.int64),
        split_id=split_id,
        seed=seed,
    )


def _selected_training_ids(
    split_record: dict[str, Any],
    training_scenario_count: int,
) -> np.ndarray:
    if training_scenario_count not in SWEEP_TRAINING_COUNTS:
        raise ValueError(
            "training scenario count must be one of "
            + ", ".join(map(str, SWEEP_TRAINING_COUNTS))
        )
    available = np.asarray(split_record["train_indices"], dtype=np.int64)
    return available[:training_scenario_count].copy()


def _ids_sha256(values: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(values, dtype=np.int64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _load_requested_scenarios(
    args: argparse.Namespace,
    scenario_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    if args.data_source == "assembled":
        return load_assembled_scenarios(
            assembled_dataset_path=args.assembled_dataset,
            scenario_ids=scenario_ids,
            include_budget_results=True,
        )
    if args.shard_directory is None:
        raise ValueError(
            "--shard-directory is required when --data-source=shards"
        )
    return load_sharded_scenarios(
        shard_directory=args.shard_directory,
        assembled_dataset_path=args.assembled_dataset,
        scenario_ids=scenario_ids,
        include_budget_results=True,
    )


def _operator_training_loss(
    *,
    model: torch.nn.Module,
    batches: DatasetBTrainingBatches,
    protocol: ControlledTrainingProtocol,
    update_index: int,
    device: torch.device,
) -> torch.Tensor:
    heads = np.asarray(batches.data["heads"])
    draw = point_training_draw(
        protocol,
        batches.partition,
        update_index=update_index,
        transient_time_count=heads.shape[1],
        rows=heads.shape[2],
        columns=heads.shape[3],
    )
    transient = batches.transient_operator(
        "train",
        draw.transient_scenarios,
        draw.transient_rows,
        draw.transient_columns,
        draw.transient_times,
    )
    initial = batches.initial_operator(
        "train",
        draw.initial_scenarios,
        draw.initial_rows,
        draw.initial_columns,
    )

    def combined(name: str) -> torch.Tensor:
        values = np.concatenate(
            (getattr(transient, name), getattr(initial, name)),
            axis=0,
        )
        return torch.from_numpy(values).to(device)

    prediction = model(
        combined("branch_inputs"),
        combined("query_coordinates"),
        combined("local_features"),
        combined("prescribed_left"),
        combined("prescribed_right"),
    )
    return torch.mean((prediction - combined("targets")) ** 2)


def _fno_training_loss(
    *,
    model: torch.nn.Module,
    model_name: str,
    batches: DatasetBTrainingBatches,
    protocol: ControlledTrainingProtocol,
    update_index: int,
    device: torch.device,
) -> torch.Tensor:
    transient_time_count = int(np.asarray(batches.data["heads"]).shape[1])
    draw = field_training_batch_draw(
        protocol,
        batches.partition,
        update_index=update_index,
        transient_time_count=transient_time_count,
    )
    batch = (
        batches.initial_fno("train", draw.scenario_ids)
        if draw.target_kind == "initial"
        else batches.transient_fno(
            "train",
            draw.scenario_ids,
            draw.time_indices,
        )
    )
    prediction = field_model_forward(model, model_name, batch, device)
    target = torch.from_numpy(batch.targets).to(device)
    return torch.mean((prediction - target) ** 2)


def _training_loss(
    *,
    model_name: str,
    model: torch.nn.Module,
    batches: DatasetBTrainingBatches,
    protocol: ControlledTrainingProtocol,
    update_index: int,
    device: torch.device,
) -> torch.Tensor:
    if model_name in FIELD_MODEL_NAMES:
        return _fno_training_loss(
            model=model,
            model_name=model_name,
            batches=batches,
            protocol=protocol,
            update_index=update_index,
            device=device,
        )
    return _operator_training_loss(
        model=model,
        batches=batches,
        protocol=protocol,
        update_index=update_index,
        device=device,
    )


def _operator_panel_squared_error(
    *,
    model: torch.nn.Module,
    batches: DatasetBTrainingBatches,
    panel: ValidationPanel,
    device: torch.device,
    chunk_size: int,
) -> tuple[float, int]:
    span = batches.target_scaler.maximum - batches.target_scaler.minimum
    scale = 0.5 * span
    squared = 0.0
    count = 0
    for initial in (False, True):
        selected = np.flatnonzero((panel.time_indices < 0) == initial)
        for start in range(0, selected.size, chunk_size):
            indices = selected[start : start + chunk_size]
            if initial:
                batch = batches.initial_operator(
                    "validation",
                    panel.scenario_ids[indices],
                    panel.row_indices[indices],
                    panel.column_indices[indices],
                )
            else:
                batch = batches.transient_operator(
                    "validation",
                    panel.scenario_ids[indices],
                    panel.row_indices[indices],
                    panel.column_indices[indices],
                    panel.time_indices[indices],
                )
            prediction = model(
                torch.from_numpy(batch.branch_inputs).to(device),
                torch.from_numpy(batch.query_coordinates).to(device),
                torch.from_numpy(batch.local_features).to(device),
                torch.from_numpy(batch.prescribed_left).to(device),
                torch.from_numpy(batch.prescribed_right).to(device),
            )
            target = torch.from_numpy(batch.targets).to(device)
            error_m = (prediction - target) * scale
            squared += float(torch.sum(error_m.square()).detach().cpu())
            count += int(error_m.numel())
    return squared, count


def _fno_panel_squared_error(
    *,
    model: torch.nn.Module,
    model_name: str,
    batches: DatasetBTrainingBatches,
    panel: ValidationPanel,
    device: torch.device,
) -> tuple[float, int]:
    span = batches.target_scaler.maximum - batches.target_scaler.minimum
    scale = 0.5 * span
    squared = 0.0
    count = 0
    blocks = np.unique(
        np.stack((panel.scenario_ids, panel.time_indices), axis=1),
        axis=0,
    )
    for scenario_id, time_index in blocks:
        scenario = np.asarray([scenario_id], dtype=np.int64)
        batch = (
            batches.initial_fno("validation", scenario)
            if time_index < 0
            else batches.transient_fno(
                "validation",
                scenario,
                np.asarray([time_index], dtype=np.int64),
            )
        )
        prediction = field_model_forward(model, model_name, batch, device)[0, 0]
        target = torch.from_numpy(batch.targets).to(device)[0, 0]
        selected = np.flatnonzero(
            (panel.scenario_ids == scenario_id)
            & (panel.time_indices == time_index)
        )
        rows = torch.from_numpy(panel.row_indices[selected]).to(device)
        columns = torch.from_numpy(panel.column_indices[selected]).to(device)
        error_m = (prediction[rows, columns] - target[rows, columns]) * scale
        squared += float(torch.sum(error_m.square()).detach().cpu())
        count += int(error_m.numel())
    return squared, count


def validation_panel_rmse(
    *,
    model_name: str,
    model: torch.nn.Module,
    batches: DatasetBTrainingBatches,
    panel: ValidationPanel,
    device: torch.device,
    chunk_size: int = 8192,
) -> float:
    """Return the frozen official-validation panel RMSE in metres."""
    if chunk_size <= 0:
        raise ValueError("validation chunk size must be positive")
    model.eval()
    with torch.inference_mode():
        if model_name in FIELD_MODEL_NAMES:
            squared, count = _fno_panel_squared_error(
                model=model,
                model_name=model_name,
                batches=batches,
                panel=panel,
                device=device,
            )
        else:
            squared, count = _operator_panel_squared_error(
                model=model,
                batches=batches,
                panel=panel,
                device=device,
                chunk_size=chunk_size,
            )
    if count != panel.target_count:
        raise RuntimeError("validation panel evaluation count mismatch")
    return float(np.sqrt(squared / count))


def _checkpoint_payload(
    *,
    model_name: str,
    model_state_dict: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    protocol: ControlledTrainingProtocol,
    partition_record: dict[str, Any],
    training_original_ids: np.ndarray,
    validation_original_ids: np.ndarray,
    batches: DatasetBTrainingBatches,
    update: int,
    best_update: int,
    best_rmse_m: float,
    best_state_dict: dict[str, torch.Tensor],
    events_without_improvement: int,
    maximum_gradient_norm: float,
    source_revision: str,
    source_revision_history: list[str],
    metadata_migrations: list[dict[str, Any]],
    training_wall_seconds: float,
    history: list[dict[str, float | int]],
) -> dict[str, Any]:
    training_ids = np.asarray(training_original_ids, dtype=np.int64)
    return {
        "schema_version": 1,
        "status": "supervised_production_checkpoint",
        "source_git_revision": source_revision,
        "source_git_revision_history": source_revision_history,
        "model_name": model_name,
        "model_state_dict": model_state_dict,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "protocol": protocol.record(),
        "protocol_sha256": protocol.sha256(),
        "split_id": partition_record["split_id"],
        "split_seed": int(partition_record["seed"]),
        "training_original_scenario_ids": list(
            map(int, training_ids)
        ),
        "training_scenario_count": int(training_ids.size),
        "training_scenario_ids_sha256_int64": _ids_sha256(training_ids),
        "validation_original_scenario_ids": list(
            map(int, validation_original_ids)
        ),
        "test_targets_read": False,
        "target_scaler": {
            "minimum": batches.target_scaler.minimum,
            "maximum": batches.target_scaler.maximum,
            "fitted_original_scenario_ids": list(
                map(int, training_original_ids)
            ),
        },
        "update": update,
        "best_update": best_update,
        "best_validation_panel_rmse_m": best_rmse_m,
        "best_model_state_dict": best_state_dict,
        "events_without_improvement": events_without_improvement,
        "maximum_gradient_norm_before_clip": maximum_gradient_norm,
        "metadata_migrations": metadata_migrations,
        "training_wall_seconds": float(training_wall_seconds),
        "history": history,
    }


def _validate_or_migrate_training_provenance(
    checkpoint: dict[str, Any],
    *,
    expected_training_ids: np.ndarray,
    split_record: dict[str, Any],
    batches: DatasetBTrainingBatches,
) -> bool:
    """Validate subset metadata.

    The one-time migration was retired after the affected MIONet artifacts
    were repaired and verified. Unknown or legacy mismatches now fail closed.
    """
    expected = list(map(int, expected_training_ids))
    stored = list(map(int, checkpoint["training_original_scenario_ids"]))
    scaler_record = checkpoint["target_scaler"]
    scaler_ids = list(map(int, scaler_record["fitted_original_scenario_ids"]))
    if stored == expected and scaler_ids == expected:
        return False
    raise ValueError("resume checkpoint training subset mismatch")


def validate_frozen_checkpoint_provenance(
    checkpoint: dict[str, Any],
    *,
    split_record: dict[str, Any],
    training_summary: dict[str, Any] | None = None,
    require_current_protocol: bool,
    reject_affected_revision: bool,
    expected_protocol_sha256: str | None = None,
) -> int:
    """Fail closed before a frozen checkpoint can be skipped or evaluated."""
    if checkpoint.get("status") != "supervised_production_checkpoint":
        raise ValueError("checkpoint is not a production supervised model")
    if checkpoint.get("split_id") != split_record["split_id"]:
        raise ValueError("checkpoint and requested locked split do not match")
    if checkpoint.get("test_targets_read") is not False:
        raise ValueError("checkpoint test-access state is not sealed")
    if (
        reject_affected_revision
        and checkpoint.get("source_git_revision")
        in SUBSET_PROVENANCE_BUG_REVISIONS
        and training_summary is None
    ):
        # Narrowed under DEC-056. The defect was metadata-only: training and
        # scaler fitting used the requested subset correctly, and only the
        # writer recorded all 960 IDs regardless of size. It is undetectable
        # from the checkpoint alone, because a corrupt n=480 checkpoint records
        # the first 960 IDs, which are a genuine prefix.
        #
        # It is detectable with the summary, which the test path always
        # supplies: the agreement block below requires the summary's
        # training_scenario_count and ID hash to match the checkpoint's own,
        # so a checkpoint claiming 960 beside a summary saying 480 is refused
        # there. The certifier adds a second, independent direction by
        # comparing the summary hash against the frozen value for the cell's
        # own size, keyed by directory.
        #
        # Rejecting by revision alone therefore refused two candidates whose
        # provenance is sound -- the n=960 run, unaffected by construction
        # because its subset is the full split, and the n=480 pair, repaired
        # and independently verified in 2026-07-25's audit. Evidence decides
        # now; the blanket rejection remains wherever that evidence is absent.
        raise ValueError(
            "checkpoint source revision has affected subset provenance and no "
            "training summary is available to corroborate its recorded subset"
        )
    # AUD-026: the stored digest is a claim until it is recomputed from the
    # stored record.  An edited protocol carrying its original hash would
    # otherwise pass every comparison below.
    stored_protocol = checkpoint.get("protocol")
    stored_protocol_sha256 = checkpoint.get("protocol_sha256")
    if stored_protocol is not None and stored_protocol_sha256 is not None:
        recomputed = hashlib.sha256(
            json.dumps(
                stored_protocol, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        if recomputed != stored_protocol_sha256:
            raise ValueError(
                "checkpoint protocol record does not hash to its stored digest"
            )

    expected_protocol = (
        expected_protocol_sha256
        if expected_protocol_sha256 is not None
        else ControlledTrainingProtocol().sha256()
    )
    if (
        require_current_protocol
        and checkpoint.get("protocol_sha256") != expected_protocol
    ):
        raise ValueError("checkpoint protocol is not the frozen protocol")

    training_ids = np.asarray(
        checkpoint.get("training_original_scenario_ids", []),
        dtype=np.int64,
    )
    count = int(training_ids.size)
    locked_training = np.asarray(
        split_record["train_indices"],
        dtype=np.int64,
    )
    if (
        count not in SWEEP_TRAINING_COUNTS
        or not np.array_equal(training_ids, locked_training[:count])
    ):
        raise ValueError("checkpoint training IDs do not match locked split")
    scaler_ids = np.asarray(
        checkpoint.get("target_scaler", {}).get(
            "fitted_original_scenario_ids",
            [],
        ),
        dtype=np.int64,
    )
    if not np.array_equal(scaler_ids, training_ids):
        raise ValueError("checkpoint scaler provenance does not match training IDs")
    ids_hash = _ids_sha256(training_ids)
    stored_hash = checkpoint.get("training_scenario_ids_sha256_int64")
    if stored_hash is not None and stored_hash != ids_hash:
        raise ValueError("checkpoint training-ID hash is inconsistent")
    stored_count = checkpoint.get("training_scenario_count")
    if stored_count is not None and int(stored_count) != count:
        raise ValueError("checkpoint training-scenario count is inconsistent")
    if checkpoint.get("validation_original_scenario_ids") != list(
        map(int, split_record["validation_indices"])
    ):
        raise ValueError("checkpoint validation IDs do not match locked split")

    if training_summary is not None:
        # DEC-058: named disagreements rather than one compound `or`. The
        # undifferentiated message cost an hour of a locked-test pass to
        # attribute, and the failing condition turned out to be the first one.
        disagreements: list[str] = []
        status = training_summary.get("status")
        if status not in COMPLETED_TRAINING_STATUSES:
            disagreements.append(
                f"summary status {status!r} is not a completed production run"
            )
        for field, from_summary, from_checkpoint in (
            ("model_name", training_summary.get("model_name"),
             checkpoint.get("model_name")),
            ("split_id", training_summary.get("split_id"),
             checkpoint.get("split_id")),
            ("protocol_sha256", training_summary.get("protocol_sha256"),
             checkpoint.get("protocol_sha256")),
            ("training_scenario_count",
             int(training_summary.get("training_scenario_count", -1)), count),
            ("training_scenario_ids_sha256_int64",
             training_summary.get("training_scenario_ids_sha256_int64"),
             ids_hash),
            ("best_update", int(training_summary.get("best_update", -1)),
             int(checkpoint.get("best_update", -2))),
        ):
            if from_summary != from_checkpoint:
                disagreements.append(
                    f"{field}: summary {from_summary!r} vs checkpoint "
                    f"{from_checkpoint!r}"
                )
        if int(checkpoint.get("update", -1)) != int(
            checkpoint.get("best_update", -2)
        ):
            disagreements.append(
                "checkpoint update is not its own best_update, so it is not "
                "the frozen best"
            )
        if training_summary.get("locked_test_targets_read") is not False:
            disagreements.append(
                "summary does not report the locked test as sealed"
            )
        if disagreements:
            raise ValueError(
                "training summary and frozen best checkpoint do not agree: "
                + "; ".join(disagreements)
            )
    return count


def _aggregate_evaluation(
    result: ModelEvaluation,
    original_scenario_ids: np.ndarray,
) -> dict[str, Any]:
    metrics = result.metrics
    conservation = result.conservation
    river_flux = result.flux_metrics["river"]
    constant_head_flux = result.flux_metrics["constant_head"]
    return {
        "model_name": result.model_name,
        "device": result.device,
        "parameter_count": result.parameter_count,
        "scenario_count": int(original_scenario_ids.size),
        "original_scenario_ids": list(map(int, original_scenario_ids)),
        "mean_rmse_m": float(np.mean(metrics.scenario["rmse_m"])),
        "maximum_rmse_m": float(np.max(metrics.scenario["rmse_m"])),
        "mean_mae_m": float(np.mean(metrics.scenario["mae_m"])),
        "mean_relative_l2": float(
            np.mean(metrics.scenario["relative_l2"])
        ),
        "mean_r2": float(np.mean(metrics.scenario["r2"])),
        "mean_boundary_mae_m": float(
            np.mean(metrics.boundary["combined_mae_m"])
        ),
        "mean_initial_rmse_m": (
            float(np.mean(metrics.initial_condition["rmse_m"]))
            if metrics.initial_condition is not None
            else None
        ),
        "mean_absolute_water_balance_residual_m3_d": float(
            np.mean(conservation.absolute_error)
        ),
        "p95_absolute_water_balance_residual_m3_d": float(
            np.quantile(conservation.absolute_error, 0.95)
        ),
        "maximum_absolute_water_balance_residual_m3_d": float(
            np.max(conservation.absolute_error)
        ),
        "mean_relative_water_balance_residual": float(
            np.mean(conservation.relative_to_sum_absolute_components)
        ),
        "water_balance_diagnostic_type": conservation.diagnostic_type,
        "river_flux_rmse_m3_d": river_flux["global_rmse_m3_d"],
        "river_flux_mae_m3_d": river_flux["global_mae_m3_d"],
        "river_flux_bias_m3_d": river_flux["global_bias_m3_d"],
        "river_flux_relative_l2": river_flux["global_relative_l2"],
        "constant_head_flux_rmse_m3_d": (
            constant_head_flux["global_rmse_m3_d"]
        ),
        "constant_head_flux_mae_m3_d": (
            constant_head_flux["global_mae_m3_d"]
        ),
        "constant_head_flux_bias_m3_d": (
            constant_head_flux["global_bias_m3_d"]
        ),
        "constant_head_flux_relative_l2": (
            constant_head_flux["global_relative_l2"]
        ),
        "inference_seconds": result.inference_seconds,
    }


def _save_evaluation(
    *,
    result: ModelEvaluation,
    original_scenario_ids: np.ndarray,
    output_directory: Path,
    split_name: str,
) -> dict[str, Any]:
    output_directory.mkdir(parents=True, exist_ok=True)
    metrics = result.metrics
    conservation = result.conservation
    river_flux = result.flux_metrics["river"]
    constant_head_flux = result.flux_metrics["constant_head"]
    arrays: dict[str, np.ndarray] = {
        "original_scenario_ids": original_scenario_ids,
        "scenario_rmse_m": metrics.scenario["rmse_m"],
        "scenario_mae_m": metrics.scenario["mae_m"],
        "scenario_relative_l2": metrics.scenario["relative_l2"],
        "scenario_r2": metrics.scenario["r2"],
        "temporal_rmse_m": metrics.temporal["rmse_m"],
        "temporal_mae_m": metrics.temporal["mae_m"],
        "spatial_rmse_m": metrics.spatial["rmse_m"],
        "spatial_mae_m": metrics.spatial["mae_m"],
        "boundary_left_mae_m": metrics.boundary["left_mae_m"],
        "boundary_right_mae_m": metrics.boundary["right_mae_m"],
        "boundary_combined_mae_m": metrics.boundary["combined_mae_m"],
        "water_balance_storage_rate_m3_d": conservation.storage_rate,
        "water_balance_recharge_m3_d": conservation.recharge,
        "water_balance_pumping_m3_d": conservation.pumping,
        "water_balance_river_m3_d": conservation.river,
        "water_balance_constant_head_m3_d": conservation.constant_head,
        "water_balance_residual_m3_d": conservation.residual,
        "water_balance_absolute_residual_m3_d": conservation.absolute_error,
        "water_balance_relative_residual": (
            conservation.relative_to_sum_absolute_components
        ),
        "river_flux_prediction_m3_d": river_flux["prediction_m3_d"],
        "river_flux_target_m3_d": river_flux["target_m3_d"],
        "river_flux_error_m3_d": river_flux["error_m3_d"],
        "river_flux_scenario_rmse_m3_d": (
            river_flux["scenario_rmse_m3_d"]
        ),
        "river_flux_scenario_mae_m3_d": (
            river_flux["scenario_mae_m3_d"]
        ),
        "river_flux_temporal_rmse_m3_d": (
            river_flux["temporal_rmse_m3_d"]
        ),
        "river_flux_temporal_mae_m3_d": (
            river_flux["temporal_mae_m3_d"]
        ),
        "constant_head_flux_prediction_m3_d": (
            constant_head_flux["prediction_m3_d"]
        ),
        "constant_head_flux_target_m3_d": (
            constant_head_flux["target_m3_d"]
        ),
        "constant_head_flux_error_m3_d": (
            constant_head_flux["error_m3_d"]
        ),
        "constant_head_flux_scenario_rmse_m3_d": (
            constant_head_flux["scenario_rmse_m3_d"]
        ),
        "constant_head_flux_scenario_mae_m3_d": (
            constant_head_flux["scenario_mae_m3_d"]
        ),
        "constant_head_flux_temporal_rmse_m3_d": (
            constant_head_flux["temporal_rmse_m3_d"]
        ),
        "constant_head_flux_temporal_mae_m3_d": (
            constant_head_flux["temporal_mae_m3_d"]
        ),
    }
    if metrics.initial_condition is not None:
        arrays["initial_rmse_m"] = metrics.initial_condition["rmse_m"]
        arrays["initial_mae_m"] = metrics.initial_condition["mae_m"]
    np.savez_compressed(
        output_directory / f"{split_name}_metrics.npz",
        **arrays,
    )
    summary = _aggregate_evaluation(result, original_scenario_ids)
    (output_directory / f"{split_name}_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def train_production(args: argparse.Namespace) -> dict[str, Any]:
    preparation_started = time.perf_counter()
    split_record = _load_split(args.locked_split)
    source_revision = _source_revision()
    training_ids = _selected_training_ids(
        split_record,
        args.training_scenario_count,
    )
    validation_ids = np.asarray(
        split_record["validation_indices"], dtype=np.int64
    )
    original_ids = np.concatenate((training_ids, validation_ids))
    print(
        json.dumps(
            {
                "status": "loading_training_and_validation_shards",
                "model_name": args.model,
                "training_scenario_count": int(training_ids.size),
                "validation_scenario_count": int(validation_ids.size),
                "locked_test_targets_read": False,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    data = _load_requested_scenarios(args, original_ids)
    loaded_array_bytes = sum(
        value.nbytes for value in data.values() if isinstance(value, np.ndarray)
    )
    print(
        json.dumps(
            {
                "status": "training_data_loaded",
                "elapsed_seconds": round(
                    time.perf_counter() - preparation_started, 3
                ),
                "loaded_array_gib": round(loaded_array_bytes / 2**30, 3),
                "data_source": args.data_source,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    partition = _production_partition(
        training_ids.size,
        validation_ids.size,
        str(split_record["split_id"]),
        int(split_record["seed"]),
    )
    batches = DatasetBTrainingBatches(data, partition)
    protocol = ControlledTrainingProtocol(
        seed=args.seed,
        max_updates=args.max_updates,
        validation_every_updates=args.validation_every_updates,
        early_stopping_patience_events=args.patience_events,
        labelled_cells_per_update=args.labelled_cells_per_update,
        fno_field_batch_size=args.fno_field_batch_size,
    )
    protocol.validate()
    seed_everything(args.seed)
    device = _resolved_device(args.device)
    print(
        json.dumps(
            {
                "status": "initializing_training",
                "device": str(device),
                "seed": args.seed,
                "fno_field_batch_size": protocol.fno_field_batch_size,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    model = build_capacity_matched_models(
        dimensions_from_data(data)
    )[args.model].to(device)
    print(
        json.dumps(
            {
                "status": "model_ready",
                "parameter_count": parameter_count(model),
                "cuda_memory_allocated_mib": (
                    round(torch.cuda.memory_allocated(device) / 2**20, 1)
                    if device.type == "cuda"
                    else 0.0
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    # DEC-044: recorded for every run, physics or not, so the physics arm's
    # claim to share its control's initialization is a checked fact. Taken
    # before any calibration or residual stream exists, because the control's
    # weights must not depend on the physics configuration (DEC-045).
    from recovery.physics_extension_protocol import initial_state_sha256

    initial_state = initial_state_sha256(model)
    physics_extension = getattr(args, "physics_extension", None)
    physics_state = None
    # A resume must not recalibrate. Calibration measured against the initial
    # weights; a resumed run continues from different ones, so measuring again
    # would change the objective mid-run. The check is made here, before
    # calibration, so the call is never issued on a resume rather than issued
    # and discarded (DEC-047).
    physics_checkpoint_provenance: dict[str, Any] = {}
    if physics_extension is not None:
        from recovery.physics_extension_protocol import run_configuration_sha256
        from recovery.physics_source_fingerprint import (
            file_digests,
            source_fingerprint,
        )

        physics_checkpoint_provenance = {
            "physics_extension_sha256": physics_extension.sha256(),
            "run_configuration_sha256": run_configuration_sha256(
                protocol, physics_extension
            ),
            "physics_source_fingerprint": source_fingerprint(),
            "physics_source_file_digests": file_digests(),
            "physics_extension_record": physics_extension.record(),
            "seed": args.seed,
            "split_id": split_record["split_id"],
            "training_scenario_ids_sha256_int64": _ids_sha256(training_ids),
        }

    resuming = bool(
        getattr(args, "resume", False)
        and (Path(args.output_directory) / "latest.pt").is_file()
    )
    if physics_extension is not None and not resuming:
        from recovery.physics_informed_term import (
            PhysicsTermState,
            calibrate_normalization,
        )

        physics_state = PhysicsTermState(protocol=physics_extension)
        scale, sample_digest = calibrate_normalization(
            model=model,
            model_name=args.model,
            batches=batches,
            protocol=physics_extension,
            seed=args.seed,
            # ``data`` contains only the requested train+validation scenarios,
            # so DatasetBTrainingBatches is indexed in that local array space.
            # ``training_ids`` are the original Dataset B identifiers and are
            # retained separately for provenance; passing them here makes a
            # valid original ID (for example 983) fail the batch split check.
            training_scenario_ids=partition.train,
            device=device,
        )
        physics_state.normalization_scale = scale
        physics_state.normalization_sample_sha256 = sample_digest
        if initial_state_sha256(model) != initial_state:
            raise RuntimeError(
                "calibration changed the model weights; it must be side-effect "
                "free or the data-only control is no longer paired"
            )
        print(
            json.dumps(
                {
                    "status": "physics_normalization_calibrated",
                    "normalization_scale": scale,
                    "normalization_sample_sha256": sample_digest,
                    "initial_state_sha256": initial_state,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    elif physics_extension is not None:
        from recovery.physics_informed_term import PhysicsTermState

        physics_state = PhysicsTermState(protocol=physics_extension)
        print(
            json.dumps(
                {
                    "status": "physics_normalization_will_be_restored",
                    "reason": "resume checkpoint present; calibration not invoked",
                },
                sort_keys=True,
            ),
            flush=True,
        )

    optimizer, scheduler = build_optimizer_and_scheduler(model, protocol)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    panel = fixed_validation_panel(
        protocol,
        partition,
        transient_time_count=int(np.asarray(data["heads"]).shape[1]),
        rows=int(np.asarray(data["heads"]).shape[2]),
        columns=int(np.asarray(data["heads"]).shape[3]),
    )
    early = EarlyStoppingState(
        patience_events=protocol.early_stopping_patience_events,
        minimum_delta_m=protocol.early_stopping_min_delta_m,
    )
    # Zero without a physics extension, so the data-only path is untouched and
    # the sixty certified controls keep their meaning (DEC-051).
    selection_floor = (
        int(physics_extension.selection_and_patience_floor_updates)
        if physics_extension is not None
        else 0
    )
    history: list[dict[str, float | int]] = []
    best_state = copy.deepcopy(model.state_dict())
    best_update = 0
    best_rmse = float("inf")
    start_update = 0
    previous_training_wall_seconds = 0.0
    source_revision_history = [source_revision]
    metadata_migrations: list[dict[str, Any]] = []
    output_directory = args.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)
    latest_path = output_directory / "latest.pt"
    best_path = output_directory / "best.pt"
    if args.resume and latest_path.is_file():
        resumed = torch.load(
            latest_path,
            map_location=device,
            weights_only=False,
        )
        if resumed["model_name"] != args.model:
            raise ValueError("resume checkpoint model mismatch")
        if resumed["protocol_sha256"] != protocol.sha256():
            raise ValueError("resume checkpoint protocol mismatch")
        if resumed["split_id"] != split_record["split_id"]:
            raise ValueError("resume checkpoint split mismatch")
        if physics_state is not None:
            stored = resumed.get("physics_term_state")
            if stored is None:
                raise ValueError(
                    "resume checkpoint carries no physics term state; the "
                    "normalization scale must be restored, never recomputed, "
                    "or the objective changes mid-run"
                )
            # A checkpoint written under a different physics configuration or a
            # different source tree must not be resumable under the frozen
            # method. Every identity is required to agree exactly.
            for key, expected in physics_checkpoint_provenance.items():
                if resumed.get(key) != expected:
                    raise ValueError(
                        f"resume checkpoint {key} does not match this run; it "
                        "was produced under a different physics configuration "
                        "or source tree"
                    )
            if resumed.get("initial_state_sha256") != initial_state:
                raise ValueError(
                    "resume checkpoint initial state differs; it did not begin "
                    "from this run's control weights"
                )
            physics_state.restore(stored)
        _validate_or_migrate_training_provenance(
            resumed,
            expected_training_ids=training_ids,
            split_record=split_record,
            batches=batches,
        )
        model.load_state_dict(resumed["model_state_dict"])
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        scheduler.load_state_dict(resumed["scheduler_state_dict"])
        start_update = int(resumed["update"])
        best_update = int(resumed["best_update"])
        best_rmse = float(resumed["best_validation_panel_rmse_m"])
        best_state = resumed["best_model_state_dict"]
        history = list(resumed["history"])
        early.best_update = best_update
        early.best_rmse_m = best_rmse
        early.events_without_improvement = int(
            resumed["events_without_improvement"]
        )
        maximum_gradient_norm = float(
            resumed.get("maximum_gradient_norm_before_clip", 0.0)
        )
        previous_training_wall_seconds = float(
            resumed.get("training_wall_seconds", 0.0)
        )
        source_revision_history = list(
            resumed.get(
                "source_git_revision_history",
                [resumed["source_git_revision"]],
            )
        )
        if source_revision not in source_revision_history:
            source_revision_history.append(source_revision)
        metadata_migrations = list(
            resumed.get("metadata_migrations", [])
        )
    else:
        maximum_gradient_norm = 0.0

    started = time.perf_counter()
    last_loss = (
        float(history[-1]["training_loss_normalized_mse"])
        if history
        else float("nan")
    )
    completed_update = start_update
    updates = (
        ()
        if early.should_stop
        else range(start_update + 1, protocol.max_updates + 1)
    )
    for update in updates:
        model.train()
        head_loss = _training_loss(
            model_name=args.model,
            model=model,
            batches=batches,
            protocol=protocol,
            update_index=update - 1,
            device=device,
        )
        loss = head_loss
        physics_diagnostics: dict[str, Any] | None = None
        if physics_state is not None:
            from recovery.physics_informed_term import physics_loss_term

            physics_value, physics_diagnostics = physics_loss_term(
                model=model,
                model_name=args.model,
                batches=batches,
                state=physics_state,
                seed=args.seed,
                update=update,
                # Physics sampling must use the same local scenario-index
                # space as the loaded batches. Original Dataset B identifiers
                # remain recorded in the checkpoint provenance above.
                training_scenario_ids=partition.train,
                device=device,
            )
            # Weighting is updated before the weight is read, so update 1 uses a
            # target-initialized dynamic weight rather than the state's default.
            physics_state.update_weighting(
                update=update,
                head_loss=float(head_loss.detach().cpu()),
                physics_loss=float(physics_value.detach().cpu()),
            )
            effective = physics_state.effective_weight(update)
            physics_state.last_effective_weight = effective
            physics_state.last_physics_loss = float(physics_value.detach().cpu())
            physics_diagnostics["effective_weight"] = effective
            physics_diagnostics["head_loss"] = float(head_loss.detach().cpu())
            loss = head_loss + effective * physics_value
        if physics_diagnostics is not None:
            physics_diagnostics["weighted_physics_loss"] = effective * float(physics_value.detach())
            physics_diagnostics["unclipped_loss_ratio_weight"] = (
                physics_state.protocol.target_physics_weight * physics_state.smoothed_head_loss /
                (physics_state.smoothed_physics_loss + physics_state.protocol.loss_ratio_denominator_epsilon)
            )
            if update % protocol.validation_every_updates == 0:
                from recovery.training_diagnostics import objective_gradient_diagnostics
                physics_diagnostics.update(objective_gradient_diagnostics(
                    head_loss, physics_value, effective, model))
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("production training loss became non-finite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            protocol.gradient_clip_norm,
            error_if_nonfinite=True,
        )
        optimizer.step()
        scheduler.step()
        completed_update = update
        last_loss = float(loss.detach().cpu())
        maximum_gradient_norm = max(
            maximum_gradient_norm,
            float(gradient_norm.detach().cpu()),
        )
        if (
            update % protocol.validation_every_updates != 0
            and update != protocol.max_updates
        ):
            continue
        validation_rmse = validation_panel_rmse(
            model_name=args.model,
            model=model,
            batches=batches,
            panel=panel,
            device=device,
            chunk_size=args.validation_chunk_size,
        )
        # Neither the patience counter nor checkpoint selection may act while the
        # objective is still changing shape. With a physics extension the weight
        # ramps to full strength over physics_ramp_updates; before that, this run
        # is not yet optimizing the objective it will be judged on, and a
        # checkpoint chosen there is not comparable to a control that trained to
        # completion under a fixed one. Under version 3, patience (2,000 updates)
        # expired well inside the ramp (4,000), and four of fifteen runs stopped
        # before it closed (DEC-051).
        #
        # A data-only run has no extension, so the floor is 0 and every update is
        # observed exactly as before -- which is what keeps the sixty certified
        # controls valid and keeps the rule symmetric between the arms.
        below_floor = update < selection_floor
        # Validation still runs and is still recorded below the floor -- the
        # trajectory is evidence and the ramp's effect on it is exactly what
        # DEC-051 needs to be visible. Only the counter and the selector abstain,
        # and checkpointing continues below so an interrupted run can resume.
        improved = False if below_floor else early.observe(update, validation_rmse)
        history.append(
            {
                "update": update,
                "training_loss_normalized_mse": last_loss,
                "validation_panel_rmse_m": validation_rmse,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "gradient_norm_before_clip": float(
                    gradient_norm.detach().cpu()
                ),
                "below_selection_floor": below_floor,
                "physics_diagnostics": physics_diagnostics,
                "physics_weight_state": physics_state.record() if physics_state else None,
            }
        )
        if improved:
            best_update = update
            best_rmse = validation_rmse
            best_state = copy.deepcopy(model.state_dict())
        payload = _checkpoint_payload(
            model_name=args.model,
            model_state_dict=model.state_dict(),
            optimizer=optimizer,
            scheduler=scheduler,
            protocol=protocol,
            partition_record=split_record,
            training_original_ids=training_ids,
            validation_original_ids=validation_ids,
            batches=batches,
            update=update,
            best_update=best_update,
            best_rmse_m=best_rmse,
            best_state_dict=best_state,
            events_without_improvement=early.events_without_improvement,
            maximum_gradient_norm=maximum_gradient_norm,
            source_revision=source_revision,
            source_revision_history=source_revision_history,
            metadata_migrations=metadata_migrations,
            training_wall_seconds=(
                previous_training_wall_seconds
                + time.perf_counter()
                - started
            ),
            history=history,
        )
        if physics_state is not None:
            payload["physics_term_state"] = physics_state.resume_state()
            payload.update(physics_checkpoint_provenance)
            payload["initial_state_sha256"] = initial_state
        torch.save(payload, latest_path)
        if improved:
            best_payload = dict(payload)
            best_payload["model_state_dict"] = best_state
            torch.save(best_payload, best_path)
        print(
            json.dumps(
                {
                    "update": update,
                    "training_loss_normalized_mse": last_loss,
                    "validation_panel_rmse_m": validation_rmse,
                    "best_update": best_update,
                    "best_validation_panel_rmse_m": best_rmse,
                    "events_without_improvement": (
                        early.events_without_improvement
                    ),
                    "cuda_peak_memory_allocated_mib": (
                        round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
                        if device.type == "cuda"
                        else 0.0
                    ),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if early.should_stop:
            break

    if best_update <= 0:
        raise RuntimeError("production training produced no valid checkpoint")
    # Keep the final-update weights before the selected ones are loaded over
    # them, so the diagnostic evaluation has something to evaluate.
    final_update_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    print(
        json.dumps(
            {
                "status": "evaluating_frozen_best_on_official_validation",
                "best_update": best_update,
                "locked_test_targets_read": False,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    validation_result = evaluate_model(
        model_name=args.model,
        model=model,
        batches=batches,
        split="validation",
        scenario_ids=partition.validation,
        device=str(device),
        point_batch_size=args.inference_point_batch_size,
        field_batch_size=args.inference_field_batch_size,
    )
    validation_summary = _save_evaluation(
        result=validation_result,
        original_scenario_ids=validation_ids,
        output_directory=output_directory,
        split_name="official_validation",
    )
    final_update_summary = None
    if physics_state is not None:
        # The paper reports conservation at the head-selected checkpoint. The
        # final-update value is a diagnostic, and the two must never be
        # mistaken for one another, so it is evaluated separately and written
        # under its own filename. This runs after selection is finished and
        # cannot influence it: best_state is already chosen and saved.
        final_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(final_update_state)
        print(
            json.dumps(
                {
                    "status": "evaluating_final_update_diagnostic",
                    "completed_update": completed_update,
                    "affects_checkpoint_selection": False,
                    "locked_test_targets_read": False,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        final_result = evaluate_model(
            model_name=args.model,
            model=model,
            batches=batches,
            split="validation",
            scenario_ids=partition.validation,
            device=str(device),
            point_batch_size=args.inference_point_batch_size,
            field_batch_size=args.inference_field_batch_size,
        )
        final_update_summary = _save_evaluation(
            result=final_result,
            original_scenario_ids=validation_ids,
            output_directory=output_directory,
            split_name="final_update_diagnostic",
        )
        model.load_state_dict(final_state)
    summary = {
        "status": "supervised_production_training_complete",
        "source_git_revision": source_revision,
        "source_git_revision_history": source_revision_history,
        "metadata_migrations": metadata_migrations,
        "model_name": args.model,
        "device": str(device),
        "parameter_count": parameter_count(model),
        "protocol": protocol.record(),
        "protocol_sha256": protocol.sha256(),
        "split_id": split_record["split_id"],
        "training_scenario_count": int(training_ids.size),
        "training_subset_rule": "ordered_prefix_of_locked_training_indices",
        "training_scenario_ids_sha256_int64": _ids_sha256(training_ids),
        "validation_scenario_count": int(validation_ids.size),
        "official_validation_targets_read": True,
        "locked_test_targets_read": False,
        "initial_state_sha256": initial_state,
        "selected_checkpoint_official_validation": validation_summary,
        "final_update_official_validation_diagnostic": final_update_summary,
        "completed_update": completed_update,
        "best_update": best_update,
        "best_validation_panel_rmse_m": best_rmse,
        "final_training_loss_normalized_mse": last_loss,
        "maximum_gradient_norm_before_clip": maximum_gradient_norm,
        "early_stopped": completed_update < protocol.max_updates,
        "wall_seconds": (
            previous_training_wall_seconds
            + time.perf_counter()
            - started
        ),
        "official_validation": validation_summary,
        "history": history,
    }
    (output_directory / "training_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def evaluate_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    split_record = _load_split(args.locked_split)
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    model_name = str(checkpoint["model_name"])
    if args.model is not None and args.model != model_name:
        raise ValueError("requested model does not match checkpoint")
    training_summary: dict[str, Any] | None = None
    if args.split == "test":
        training_summary_path = args.checkpoint.parent / "training_summary.json"
        if not training_summary_path.is_file():
            raise RuntimeError(
                "locked test requires a completed training_summary.json "
                "beside the frozen checkpoint"
            )
        training_summary = json.loads(
            training_summary_path.read_text(encoding="utf-8")
        )
    # AUD-025: `seed` is inside the hashed protocol record, so comparing against
    # the seed-42 default rejected every other seed by construction and blocked
    # the seed-variability requirement for locked-test opening.  Rebuild the
    # expected protocol from the checkpoint's own seed and update budget, with
    # library defaults everywhere else, exactly as `run_supervised_data_sweep`
    # already does.  Any mutation to a non-seed field still fails, because the
    # reconstruction uses defaults rather than the stored values.
    stored_protocol = dict(checkpoint.get("protocol") or {})
    expected_protocol_sha256 = ControlledTrainingProtocol(
        seed=int(stored_protocol.get("seed", ControlledTrainingProtocol.seed)),
        max_updates=int(
            stored_protocol.get(
                "max_updates", ControlledTrainingProtocol.max_updates
            )
        ),
    ).sha256()
    training_count = validate_frozen_checkpoint_provenance(
        checkpoint,
        split_record=split_record,
        training_summary=training_summary,
        require_current_protocol=True,
        reject_affected_revision=args.split == "test",
        expected_protocol_sha256=expected_protocol_sha256,
    )
    key = (
        "validation_indices"
        if args.split == "validation"
        else "test_indices"
    )
    original_ids = np.asarray(split_record[key], dtype=np.int64)
    print(
        json.dumps(
            {
                "status": "loading_frozen_evaluation_partition",
                "split": args.split,
                "scenario_count": int(original_ids.size),
                "locked_test_targets_read": args.split == "test",
            },
            sort_keys=True,
        ),
        flush=True,
    )
    data = _load_requested_scenarios(args, original_ids)
    local_ids = np.arange(original_ids.size, dtype=np.int64)
    partition = DataPartition(
        train=np.asarray([], dtype=np.int64),
        validation=(
            local_ids
            if args.split == "validation"
            else np.asarray([], dtype=np.int64)
        ),
        test=(
            local_ids
            if args.split == "test"
            else np.asarray([], dtype=np.int64)
        ),
        split_id=str(split_record["split_id"]),
        seed=int(split_record["seed"]),
    )
    scaler_record = checkpoint["target_scaler"]
    scaler = MinMaxScaler(
        minimum=float(scaler_record["minimum"]),
        maximum=float(scaler_record["maximum"]),
        fitted_scenario_ids=tuple(
            map(int, scaler_record["fitted_original_scenario_ids"])
        ),
    )
    batches = DatasetBTrainingBatches(
        data,
        partition,
        target_scaler=scaler,
    )
    device = _resolved_device(args.device)
    model = build_capacity_matched_models(
        dimensions_from_data(data)
    )[model_name].to(device)
    state = checkpoint.get(
        "best_model_state_dict",
        checkpoint["model_state_dict"],
    )
    model.load_state_dict(state)
    evaluated = evaluate_model(
        model_name=model_name,
        model=model,
        batches=batches,
        split=args.split,
        scenario_ids=local_ids,
        device=str(device),
        point_batch_size=args.inference_point_batch_size,
        field_batch_size=args.inference_field_batch_size,
    )
    summary = _save_evaluation(
        result=evaluated,
        original_scenario_ids=original_ids,
        output_directory=args.output_directory,
        split_name=(
            "official_validation"
            if args.split == "validation"
            else "locked_test"
        ),
    )
    summary["split_id"] = split_record["split_id"]
    summary["checkpoint"] = str(args.checkpoint)
    summary["checkpoint_source_git_revision"] = checkpoint[
        "source_git_revision"
    ]
    summary["checkpoint_protocol_sha256"] = checkpoint["protocol_sha256"]
    summary["training_scenario_count"] = training_count
    summary["training_scenario_ids_sha256_int64"] = _ids_sha256(
        np.asarray(
            checkpoint["training_original_scenario_ids"],
            dtype=np.int64,
        )
    )
    summary["locked_test_targets_read"] = args.split == "test"
    result_path = args.output_directory / (
        "official_validation_evaluation.json"
        if args.split == "validation"
        else "locked_test_evaluation.json"
    )
    result_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def _common_data_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--shard-directory",
        type=Path,
        default=None,
        help="Directory containing scenario_XXXXXX.npz accepted shards.",
    )
    parser.add_argument(
        "--assembled-dataset",
        type=Path,
        required=True,
        help="Dataset B v2 assembled NPZ or thin metadata NPZ.",
    )
    parser.add_argument(
        "--data-source",
        choices=("assembled", "shards"),
        default="shards",
        help="Load from one assembled archive or selective scenario shards.",
    )
    parser.add_argument(
        "--locked-split",
        type=Path,
        default=Path("project_tracking/phase0/LEGACY_SPLIT.json"),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--inference-point-batch-size", type=int, default=32768)
    parser.add_argument("--inference-field-batch-size", type=int, default=4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train")
    _common_data_arguments(train)
    train.add_argument("--model", choices=MODEL_NAMES, required=True)
    train.add_argument("--output-directory", type=Path, required=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument(
        "--training-scenario-count",
        type=int,
        choices=SWEEP_TRAINING_COUNTS,
        default=960,
        help="Nested ordered-prefix training subset size.",
    )
    train.add_argument("--max-updates", type=int, default=20_000)
    train.add_argument("--labelled-cells-per-update", type=int, default=10_000)
    train.add_argument("--fno-field-batch-size", type=int, default=16)
    train.add_argument("--validation-every-updates", type=int, default=100)
    train.add_argument("--patience-events", type=int, default=20)
    train.add_argument("--validation-chunk-size", type=int, default=32768)
    train.add_argument("--resume", action="store_true")

    evaluate = subparsers.add_parser("evaluate")
    _common_data_arguments(evaluate)
    evaluate.add_argument("--model", choices=MODEL_NAMES)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument(
        "--split",
        choices=("validation", "test"),
        required=True,
    )
    evaluate.add_argument("--output-directory", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = (
        train_production(args)
        if args.command == "train"
        else evaluate_checkpoint(args)
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
