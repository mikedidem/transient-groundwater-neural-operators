"""Frozen, architecture-neutral supervised training protocol for Dataset B v2."""

from __future__ import annotations

import math
import hashlib
import json
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch

from recovery.split_and_normalization import DataPartition


@dataclass(frozen=True)
class ControlledTrainingProtocol:
    seed: int = 42
    optimizer: str = "AdamW"
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    gradient_clip_norm: float = 1.0
    max_updates: int = 20_000
    learning_rate_decay_updates: int = 20_000
    minimum_learning_rate: float = 1.0e-6
    validation_every_updates: int = 100
    early_stopping_patience_events: int = 20
    early_stopping_min_delta_m: float = 1.0e-4
    labelled_cells_per_update: int = 10_000
    fno_field_batch_size: int = 16
    initial_target_fraction: float = 0.10
    validation_scenario_count: int = 24
    validation_time_count: int = 8
    validation_cells_per_scenario_time: int = 512
    checkpoint_metric: str = "validation_head_rmse_m"
    scheduler: str = "cosine_fixed_horizon_then_hold"

    def validate(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.optimizer != "AdamW":
            raise ValueError("controlled protocol requires AdamW")
        if not self.learning_rate > self.minimum_learning_rate > 0:
            raise ValueError("learning rates must satisfy lr > minimum_lr > 0")
        if self.weight_decay < 0 or self.gradient_clip_norm <= 0:
            raise ValueError("weight decay and gradient clipping are invalid")
        if self.learning_rate_decay_updates <= 0:
            raise ValueError("learning-rate decay horizon must be positive")
        if self.max_updates <= 0 or self.validation_every_updates <= 0:
            raise ValueError("update counts must be positive")
        if self.early_stopping_patience_events <= 0:
            raise ValueError("early-stopping patience must be positive")
        if self.early_stopping_min_delta_m < 0:
            raise ValueError("early-stopping minimum delta cannot be negative")
        if self.labelled_cells_per_update <= 0:
            raise ValueError("labelled_cells_per_update must be positive")
        if self.fno_field_batch_size <= 0:
            raise ValueError("fno_field_batch_size must be positive")
        if not 0.0 < self.initial_target_fraction < 1.0:
            raise ValueError("initial_target_fraction must lie in (0,1)")
        if (
            self.validation_scenario_count <= 0
            or self.validation_time_count < 2
            or self.validation_cells_per_scenario_time <= 0
        ):
            raise ValueError("validation panel dimensions are invalid")
        if self.checkpoint_metric != "validation_head_rmse_m":
            raise ValueError("checkpoint selection must use validation head RMSE")

    def record(self) -> dict[str, object]:
        self.validate()
        result = asdict(self)
        result["protocol_id"] = "dataset_b_v2_fixed_lr_horizon_v1"
        result["comparison_policy"] = (
            "architecture_native_minibatches_with_identical_split_optimizer_"
            "validation_and_stopping"
        )
        result["test_set_policy"] = "never_read_during_training_or_model_selection"
        result["validation_policy"] = "fixed_seeded_panel_from_validation_split_only"
        result["fno_update"] = (
            f"{self.fno_field_batch_size} scenario-time full 100x100 fields"
        )
        result["point_operator_update"] = (
            "10000 sampled scenario-time-cell targets with 10 percent t0 targets"
        )
        return result

    def sha256(self) -> str:
        canonical = json.dumps(
            self.record(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class PointTrainingDraw:
    transient_scenarios: np.ndarray
    transient_rows: np.ndarray
    transient_columns: np.ndarray
    transient_times: np.ndarray
    initial_scenarios: np.ndarray
    initial_rows: np.ndarray
    initial_columns: np.ndarray

    @property
    def target_count(self) -> int:
        return self.transient_scenarios.size + self.initial_scenarios.size


@dataclass(frozen=True)
class FieldTrainingDraw:
    scenario_id: int
    time_index: int
    target_kind: str


@dataclass(frozen=True)
class FieldTrainingBatchDraw:
    scenario_ids: np.ndarray
    time_indices: np.ndarray
    target_kind: str


@dataclass(frozen=True)
class ValidationPanel:
    scenario_ids: np.ndarray
    row_indices: np.ndarray
    column_indices: np.ndarray
    time_indices: np.ndarray

    @property
    def target_count(self) -> int:
        return self.scenario_ids.size


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _rng(protocol: ControlledTrainingProtocol, stream: int, index: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence([protocol.seed, stream, index])
    )


def _assert_ids_belong(
    ids: np.ndarray,
    allowed: np.ndarray,
    split_name: str,
) -> None:
    disallowed = set(np.asarray(ids, dtype=np.int64)) - set(
        np.asarray(allowed, dtype=np.int64)
    )
    if disallowed:
        raise ValueError(
            f"sample includes IDs outside the {split_name} split: "
            + ", ".join(map(str, sorted(disallowed)))
        )


def point_training_draw(
    protocol: ControlledTrainingProtocol,
    partition: DataPartition,
    *,
    update_index: int,
    transient_time_count: int,
    rows: int,
    columns: int,
) -> PointTrainingDraw:
    protocol.validate()
    if update_index < 0:
        raise ValueError("update_index cannot be negative")
    if not partition.train.size:
        raise ValueError("training split is empty")
    if transient_time_count <= 0 or rows <= 1 or columns <= 1:
        raise ValueError("dataset dimensions are invalid")
    generator = _rng(protocol, stream=1, index=update_index)
    initial_count = int(
        round(protocol.labelled_cells_per_update * protocol.initial_target_fraction)
    )
    transient_count = protocol.labelled_cells_per_update - initial_count

    def scenarios(count: int) -> np.ndarray:
        return generator.choice(partition.train, size=count, replace=True).astype(
            np.int64
        )

    draw = PointTrainingDraw(
        transient_scenarios=scenarios(transient_count),
        transient_rows=generator.integers(0, rows, size=transient_count),
        transient_columns=generator.integers(0, columns, size=transient_count),
        transient_times=generator.integers(
            0, transient_time_count, size=transient_count
        ),
        initial_scenarios=scenarios(initial_count),
        initial_rows=generator.integers(0, rows, size=initial_count),
        initial_columns=generator.integers(0, columns, size=initial_count),
    )
    _assert_ids_belong(
        np.concatenate((draw.transient_scenarios, draw.initial_scenarios)),
        partition.train,
        "train",
    )
    return draw


def field_training_draw(
    protocol: ControlledTrainingProtocol,
    partition: DataPartition,
    *,
    update_index: int,
    transient_time_count: int,
) -> FieldTrainingDraw:
    protocol.validate()
    if update_index < 0 or transient_time_count <= 0:
        raise ValueError("update or time count is invalid")
    if not partition.train.size:
        raise ValueError("training split is empty")
    generator = _rng(protocol, stream=2, index=update_index)
    scenario = int(generator.choice(partition.train))
    initial_period = max(1, round(1.0 / protocol.initial_target_fraction))
    if update_index % initial_period == 0:
        result = FieldTrainingDraw(scenario, -1, "initial")
    else:
        result = FieldTrainingDraw(
            scenario,
            int(generator.integers(0, transient_time_count)),
            "transient",
        )
    _assert_ids_belong(np.asarray([result.scenario_id]), partition.train, "train")
    return result


def field_training_batch_draw(
    protocol: ControlledTrainingProtocol,
    partition: DataPartition,
    *,
    update_index: int,
    transient_time_count: int,
) -> FieldTrainingBatchDraw:
    """Draw a native FNO batch of complete fields deterministically."""
    protocol.validate()
    if update_index < 0 or transient_time_count <= 0:
        raise ValueError("update or time count is invalid")
    if not partition.train.size:
        raise ValueError("training split is empty")
    generator = _rng(protocol, stream=2, index=update_index)
    scenarios = generator.choice(
        partition.train,
        size=protocol.fno_field_batch_size,
        replace=partition.train.size < protocol.fno_field_batch_size,
    ).astype(np.int64)
    initial_period = max(1, round(1.0 / protocol.initial_target_fraction))
    if update_index % initial_period == 0:
        result = FieldTrainingBatchDraw(
            scenarios,
            np.full(scenarios.size, -1, dtype=np.int64),
            "initial",
        )
    else:
        result = FieldTrainingBatchDraw(
            scenarios,
            generator.integers(
                0,
                transient_time_count,
                size=scenarios.size,
                dtype=np.int64,
            ),
            "transient",
        )
    _assert_ids_belong(result.scenario_ids, partition.train, "train")
    return result


def fixed_validation_panel(
    protocol: ControlledTrainingProtocol,
    partition: DataPartition,
    *,
    transient_time_count: int,
    rows: int,
    columns: int,
) -> ValidationPanel:
    protocol.validate()
    if partition.validation.size < protocol.validation_scenario_count:
        raise ValueError("validation split is smaller than the frozen panel")
    if transient_time_count <= 0 or rows <= 1 or columns <= 1:
        raise ValueError("dataset dimensions are invalid")
    generator = _rng(protocol, stream=3, index=0)
    selected = generator.choice(
        partition.validation,
        size=protocol.validation_scenario_count,
        replace=False,
    ).astype(np.int64)
    transient_slots = np.linspace(
        0,
        transient_time_count - 1,
        protocol.validation_time_count - 1,
        dtype=np.int64,
    )
    time_slots = np.concatenate((np.asarray([-1], dtype=np.int64), transient_slots))
    scenario_ids: list[np.ndarray] = []
    time_indices: list[np.ndarray] = []
    row_indices: list[np.ndarray] = []
    column_indices: list[np.ndarray] = []
    cell_count = protocol.validation_cells_per_scenario_time
    for scenario in selected:
        for time_index in time_slots:
            scenario_ids.append(np.full(cell_count, scenario, dtype=np.int64))
            time_indices.append(np.full(cell_count, time_index, dtype=np.int64))
            sampled_rows = generator.integers(0, rows, size=cell_count)
            sampled_columns = generator.integers(0, columns, size=cell_count)
            # Every scenario-time block checks both prescribed boundaries.
            sampled_columns[:2] = (0, columns - 1)
            row_indices.append(sampled_rows)
            column_indices.append(sampled_columns)
    panel = ValidationPanel(
        scenario_ids=np.concatenate(scenario_ids),
        row_indices=np.concatenate(row_indices),
        column_indices=np.concatenate(column_indices),
        time_indices=np.concatenate(time_indices),
    )
    _assert_ids_belong(panel.scenario_ids, partition.validation, "validation")
    if set(panel.scenario_ids) & set(partition.test):
        raise ValueError("validation panel contains test IDs")
    return panel


@dataclass
class EarlyStoppingState:
    patience_events: int
    minimum_delta_m: float
    best_rmse_m: float = float("inf")
    best_update: int | None = None
    events_without_improvement: int = 0

    def observe(self, update: int, validation_rmse_m: float) -> bool:
        if update < 0 or not np.isfinite(validation_rmse_m):
            raise ValueError("invalid validation observation")
        improved = validation_rmse_m < self.best_rmse_m - self.minimum_delta_m
        if improved:
            self.best_rmse_m = float(validation_rmse_m)
            self.best_update = int(update)
            self.events_without_improvement = 0
        else:
            self.events_without_improvement += 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.events_without_improvement >= self.patience_events


def build_optimizer_and_scheduler(
    model: torch.nn.Module,
    protocol: ControlledTrainingProtocol,
):
    protocol.validate()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=protocol.learning_rate,
        weight_decay=protocol.weight_decay,
    )
    # Keep the decay horizon independent of the run budget; hold at minimum
    # afterwards instead of allowing cosine cycling beyond its first minimum.
    floor = protocol.minimum_learning_rate / protocol.learning_rate
    horizon = protocol.learning_rate_decay_updates
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda update: floor + (1.0 - floor) * 0.5 *
        (1.0 + math.cos(math.pi * min(update, horizon) / horizon)),
    )
    return optimizer, scheduler
