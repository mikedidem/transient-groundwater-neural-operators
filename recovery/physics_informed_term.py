"""The version-3 physics term, as a hook into the supervised training loop.

DEC-044 trains the physics-informed arm under the *unmodified* supervised
protocol so that the fifteen certified data-only runs serve as its controls. The
only intentional difference is the residual added here. Everything else --
optimizer, scheduler, head sampling, validation panel, cadence, early stopping,
checkpoint selection -- comes from ``train_supervised_production`` unchanged.

The term is a hook rather than a fork so that absent a physics extension the
supervised loop is byte-identical to the one that produced the controls. A fork
would have to be kept in sync by hand, and the first thing to drift would be the
thing the comparison depends on.

Ordering matters and is enforced by construction:

1. the model is built through the control path and its weights hashed;
2. only then is the residual stream created, counter-derived from the seed;
3. only then is the normalization scale measured, from the update-0 draw.

Any other order makes the control's initialization depend on the physics
configuration, which is the defect DEC-045 was raised against.

Three corrections applied before the loop was wired, each verified against the
residual implementation rather than assumed:

* **Sixteen fields, not 512.** The budget is 512 residual cells spread over
  ``residual_fields_per_update`` scenario-period fields. An earlier version drew
  512 independent scenario-period pairs, which would have required predicting up
  to 512 fields per update instead of 16 -- a different and far costlier method
  than the one frozen.
* **Every row is a variable-head cell.** ``modflow_discrete_residual`` adds no
  external row faces, which is exactly how it represents the no-flow north and
  south boundaries, and it excludes only the prescribed-head first and last
  columns (``variable = (..., slice(1, -1))``). Excluding rows 0 and 99 would
  drop the no-flow boundary cells and change the objective.
* **Transient period 0 is included.** Its predecessor is the steady initial
  field, a path the verified residual already supports. Excluding it would
  silently drop the period in which storage change is largest.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from recovery.physics_extension_protocol import PhysicsExtensionProtocolV3

# Offset that separates the residual stream from anything the supervised loop
# draws. Counter-derived rather than random so a resumed run reproduces the same
# residual draws from the update index alone.
RESIDUAL_STREAM_OFFSET = 10_000_000

# Update index reserved for the normalization draw. Training begins at 1, so the
# calibration sample is never one of the training draws.
CALIBRATION_UPDATE = 0

# Sentinel for "normalization has not been measured". Must not be a value the
# term could legitimately hold.
UNCALIBRATED = 0.0


def _finite(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} {value!r} is not a number") from error
    if not np.isfinite(number):
        raise ValueError(f"{name} {number!r} is not finite")
    return number


def validated_ema_loss(value: Any, name: str) -> float:
    """A smoothed loss must be finite and non-negative.

    Both EMAs are means of squares. A negative value cannot arise from the
    training loop, so one in a checkpoint means the state was corrupted or
    hand-edited, and continuing from it would silently change the weighting.
    """
    number = _finite(value, name)
    if number < 0.0:
        raise ValueError(f"{name} {number!r} is negative; it is a mean of squares")
    return number


def validated_dynamic_weight(value: Any) -> float:
    """The dynamic weight must be finite and strictly positive.

    Zero is the absorbing state DEC-045 was raised against: restoring it would
    hold the physics term at zero for the remainder of the run.
    """
    number = _finite(value, "dynamic_weight")
    if number <= 0.0:
        raise ValueError(
            f"dynamic_weight {number!r} is not positive; restoring zero would "
            "hold the physics term at zero for the rest of the run (DEC-045)"
        )
    return number


def validated_normalization_scale(value: Any) -> float:
    """Return ``value`` as a scale, or raise if it cannot be one."""
    try:
        scale = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"normalization scale {value!r} is not a number") from error
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            f"normalization scale {scale!r} is not positive and finite; a run "
            "must not train against an unmeasured or degenerate scale"
        )
    return scale


def residual_generator(seed: int, update: int) -> torch.Generator:
    """A stream determined entirely by ``(seed, update)``.

    Deterministic resume falls out of this: update 7,001 draws the same cells
    whether it followed 7,000 in one session or began a resumed one.
    """
    generator = torch.Generator()
    generator.manual_seed(RESIDUAL_STREAM_OFFSET + seed * 1_000_003 + update)
    return generator


def ramp_multiplier(update: int, protocol: PhysicsExtensionProtocolV3) -> float:
    """Rise linearly from the initial multiplier to the final one."""
    if update >= protocol.physics_ramp_updates:
        return protocol.physics_ramp_final_multiplier
    span = (
        protocol.physics_ramp_final_multiplier
        - protocol.physics_ramp_initial_multiplier
    )
    return protocol.physics_ramp_initial_multiplier + span * (
        update / protocol.physics_ramp_updates
    )


def loss_ratio_weight(
    *,
    protocol: PhysicsExtensionProtocolV3,
    smoothed_head_loss: float,
    smoothed_physics_loss: float,
) -> float:
    """``w = target * EMA(head) / EMA(physics)``, clipped relative to target.

    The target is a separate field from the ramp multiplier precisely because
    this rule multiplies by it: a zero target is an absorbing state and would
    hold the weight at zero for the whole run (DEC-045).
    """
    weight = (
        protocol.target_physics_weight
        * smoothed_head_loss
        / (smoothed_physics_loss + protocol.loss_ratio_denominator_epsilon)
    )
    return float(
        np.clip(
            weight,
            protocol.target_physics_weight * protocol.loss_ratio_relative_clip_minimum,
            protocol.target_physics_weight * protocol.loss_ratio_relative_clip_maximum,
        )
    )


@dataclass
class PhysicsTermState:
    """Mutable weighting state, carried across updates and across a resume."""

    protocol: PhysicsExtensionProtocolV3
    # 0.0 means "not calibrated". A default of 1.0 made the fail-closed guard in
    # physics_loss_term dead code: an uncalibrated state passed straight through
    # and trained against an arbitrary scale of one.
    normalization_scale: float = UNCALIBRATED
    normalization_sample_sha256: str = ""
    smoothed_head_loss: float = 0.0
    smoothed_physics_loss: float = 0.0
    dynamic_weight: float = 0.0
    last_effective_weight: float = 0.0
    last_physics_loss: float = 0.0
    last_gradient_norm: float = 0.0
    history: list[dict[str, float]] = field(default_factory=list)

    @property
    def is_calibrated(self) -> bool:
        return (
            np.isfinite(self.normalization_scale)
            and self.normalization_scale > 0.0
            and bool(self.normalization_sample_sha256)
        )

    def resume_state(self) -> dict[str, Any]:
        """Everything a resumed run must restore to continue identically.

        The residual draws come back from ``(seed, update)`` on their own, but
        the normalization scale and the weighting state do not: they are the
        accumulated result of every previous update and must be persisted.

        Refuses to serialise an uncalibrated state, so a checkpoint cannot carry
        a scale that a later resume would silently accept.
        """
        validated_normalization_scale(self.normalization_scale)
        if not self.normalization_sample_sha256:
            raise ValueError(
                "normalization sample digest is empty; the calibration draw was "
                "never recorded and the scale cannot be attributed to it"
            )
        return {
            "normalization_scale": self.normalization_scale,
            "normalization_sample_sha256": self.normalization_sample_sha256,
            "smoothed_head_loss": self.smoothed_head_loss,
            "smoothed_physics_loss": self.smoothed_physics_loss,
            "dynamic_weight": self.dynamic_weight,
        }

    def restore(self, state: dict[str, Any]) -> None:
        """Restore persisted state, refusing anything unusable.

        Normalization is never recomputed on resume: recalibrating against the
        resumed weights would change the objective mid-run. A resume that cannot
        restore it must fail rather than silently measure a new one.
        """
        missing = [
            key
            for key in (
                "normalization_scale",
                "normalization_sample_sha256",
                "smoothed_head_loss",
                "smoothed_physics_loss",
                "dynamic_weight",
            )
            if key not in state
        ]
        if missing:
            raise ValueError(
                f"resume state is missing {sorted(missing)}; normalization must "
                "be restored, never recomputed"
            )
        self.normalization_scale = validated_normalization_scale(
            state["normalization_scale"]
        )
        self.normalization_sample_sha256 = str(state["normalization_sample_sha256"])
        if not self.normalization_sample_sha256:
            raise ValueError("restored normalization sample digest is empty")
        self.smoothed_head_loss = validated_ema_loss(
            state["smoothed_head_loss"], "smoothed_head_loss"
        )
        self.smoothed_physics_loss = validated_ema_loss(
            state["smoothed_physics_loss"], "smoothed_physics_loss"
        )
        self.dynamic_weight = validated_dynamic_weight(state["dynamic_weight"])

    def record(self) -> dict[str, Any]:
        return {
            "normalization_scale": self.normalization_scale,
            "normalization_sample_sha256": self.normalization_sample_sha256,
            "smoothed_head_loss": self.smoothed_head_loss,
            "smoothed_physics_loss": self.smoothed_physics_loss,
            "dynamic_weight": self.dynamic_weight,
            "last_effective_weight": self.last_effective_weight,
            "last_physics_loss": self.last_physics_loss,
        }

    def effective_weight(self, update: int) -> float:
        """Ramp multiplier times the dynamic loss-ratio weight.

        Positive from the first update: the ramp multiplier at update 1 is one
        ``physics_ramp_updates``-th of the span, not zero, and the dynamic
        weight is initialized to the target rather than to zero.

        The dynamic weight holds at the target through update 4,009. Rebalancing
        requires both ``update > physics_ramp_updates`` and a multiple of the
        rebalance interval, so the first rebalance is update 4,010, after which
        the weight may move anywhere in the relative clip band.
        """
        return ramp_multiplier(update, self.protocol) * self.dynamic_weight

    def update_weighting(
        self, *, update: int, head_loss: float, physics_loss: float
    ) -> None:
        decay = self.protocol.loss_ratio_ema_decay
        if update <= 1:
            self.smoothed_head_loss = head_loss
            self.smoothed_physics_loss = physics_loss
            self.dynamic_weight = self.protocol.target_physics_weight
            return
        self.smoothed_head_loss = (
            decay * self.smoothed_head_loss + (1.0 - decay) * head_loss
        )
        self.smoothed_physics_loss = (
            decay * self.smoothed_physics_loss + (1.0 - decay) * physics_loss
        )
        past_ramp = update > self.protocol.physics_ramp_updates
        due = update % self.protocol.loss_ratio_rebalance_interval == 0
        if past_ramp and due:
            self.dynamic_weight = loss_ratio_weight(
                protocol=self.protocol,
                smoothed_head_loss=self.smoothed_head_loss,
                smoothed_physics_loss=self.smoothed_physics_loss,
            )


def sample_residual_cells(
    *,
    protocol: PhysicsExtensionProtocolV3,
    seed: int,
    update: int,
    training_scenario_ids: np.ndarray,
    transient_period_count: int,
    rows: int,
    columns: int,
) -> dict[str, Any]:
    """Draw one update's residual cells: 16 fields, 32 cells in each.

    Field and cell draws are both uniform **with replacement**.

    Scenario positions index the frozen training ID list and are mapped to the
    actual scenario IDs here, so a caller cannot accidentally treat a position
    as an ID.

    Columns are returned in original-grid coordinates, 1 to ``columns - 2``. The
    residual array covers only those columns, so its own index is
    ``column - 1``; that mapping is returned explicitly as ``residual_columns``
    rather than left for a caller to rediscover.
    """
    fields = protocol.residual_fields_per_update
    total = protocol.residual_cells_per_update
    if fields <= 0 or total <= 0:
        raise ValueError("field and cell budgets must be positive")
    if total % fields:
        raise ValueError(
            f"residual_cells_per_update {total} is not divisible by "
            f"residual_fields_per_update {fields}; the per-field count would "
            "not be an integer"
        )
    if columns < 3:
        raise ValueError("a variable-head column population needs at least 3 columns")
    per_field = total // fields
    generator = residual_generator(seed, update)

    identifiers = np.asarray(training_scenario_ids)
    scenario_positions = torch.randint(
        0, int(identifiers.size), (fields,), generator=generator
    )
    times = torch.randint(0, transient_period_count, (fields,), generator=generator)
    cell_rows = torch.randint(0, rows, (fields, per_field), generator=generator)
    cell_columns = torch.randint(
        1, columns - 1, (fields, per_field), generator=generator
    )
    return {
        "scenario_positions": scenario_positions,
        "scenario_ids": identifiers[scenario_positions.numpy()],
        "times": times,
        "rows": cell_rows,
        "columns": cell_columns,
        "residual_columns": cell_columns - 1,
    }


def sample_identity_sha256(sample: dict[str, Any]) -> str:
    """Digest of a draw, covering shape and dtype as well as values.

    Bytes alone are ambiguous: a ``(16, 32)`` draw and a ``(512,)`` draw of the
    same values would hash identically, which is exactly the distinction these
    corrections exist to make.
    """
    digest = hashlib.sha256()
    for key in sorted(sample):
        value = sample[key]
        values = np.asarray(
            value.cpu().numpy() if isinstance(value, torch.Tensor) else value
        )
        digest.update(key.encode("utf-8"))
        digest.update(str(values.shape).encode("utf-8"))
        digest.update(str(values.dtype).encode("utf-8"))
        digest.update(values.astype(np.int64).tobytes())
    return digest.hexdigest()


def measure_normalization_scale(residual_values: torch.Tensor) -> float:
    """Root-mean-square of the deterministic calibration residual sample.

    Fixed once before training so the physics loss is dimensionless and the
    loss-ratio weight is comparable across training sizes; measuring it per
    update would make the weight chase its own denominator.

    Fail-closed. An earlier version returned 1.0 for a non-positive result,
    which would have silently accepted an all-zero or non-finite residual and
    trained on a meaningless objective while reporting a normalization scale.
    """
    if residual_values.numel() == 0:
        raise ValueError("normalization sample is empty")
    if not bool(torch.isfinite(residual_values).all()):
        raise ValueError("normalization sample contains non-finite residuals")
    value = float(torch.sqrt(torch.mean(residual_values.detach().double() ** 2)))
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"normalization scale {value!r} is not positive and finite; the "
            "residual sample is degenerate and must not be normalized away"
        )
    return value


def gather_sampled_residual(
    residual: torch.Tensor, sample: dict[str, Any]
) -> torch.Tensor:
    """Take each field's own 32 cells out of the ``(F, R, C-2)`` residual.

    ``residual_columns`` is already the residual array's own index: the residual
    covers original columns 1 through -2, so original column ``c`` sits at
    ``c - 1`` and residual index ``j`` is original column ``j + 1``. Gathering
    with the original column ``c`` would therefore select original column
    ``c + 1`` -- every sampled cell shifted one column **east**.
    """
    fields = residual.shape[0]
    rows = sample["rows"].to(residual.device)
    columns = sample["residual_columns"].to(residual.device)
    if rows.shape != columns.shape or rows.shape[0] != fields:
        raise ValueError(
            f"sample shape {tuple(rows.shape)} does not match {fields} fields"
        )
    if int(columns.min()) < 0 or int(columns.max()) >= residual.shape[2]:
        raise ValueError("residual column index is outside the variable-head band")
    field_index = torch.arange(fields, device=residual.device).unsqueeze(1)
    return residual[field_index, rows, columns]


def physics_residual_sample(
    *,
    model: torch.nn.Module,
    model_name: str,
    batches: Any,
    protocol: PhysicsExtensionProtocolV3,
    seed: int,
    update: int,
    training_scenario_ids: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Residual at this update's 512 sampled cells, with the draw that made it.

    Predecessor routing is delegated to ``predicted_field_residual``, which
    already sends period 0 to the predicted steady initial field and period
    ``t`` to the predicted transient field at ``t-1``, keeping gradients through
    both passes.

    A point operator cannot be asked for a field, so it takes a different route
    to the same balance: the draw is restated as one row per cell and each cell
    is queried on a five-point stencil. The dispatch sits *after* the draw, so
    the two arms consume the identical residual cells by construction rather
    than by two callers deriving them the same way. That is the precondition
    for reading the comparison as an architecture effect
    (``PIMIONET_MATCHED_GRID_DESIGN.md``); the two routes are held to one
    equation by ``tests/test_point_field_residual_agreement.py``.
    """
    from recovery.models_v2 import FIELD_MODEL_NAMES, POINT_MODEL_NAMES

    data = batches.data
    sample = sample_residual_cells(
        protocol=protocol,
        seed=seed,
        update=update,
        training_scenario_ids=training_scenario_ids,
        transient_period_count=int(np.asarray(data["heads"]).shape[1]),
        rows=int(np.asarray(data["heads"]).shape[2]),
        columns=int(np.asarray(data["heads"]).shape[3]),
    )
    if model_name in POINT_MODEL_NAMES:
        from recovery.pimionet_physics_term import point_residual_from_field_draw

        return (
            point_residual_from_field_draw(
                model=model, batches=batches, sample=sample, device=device
            ),
            sample,
        )
    if model_name not in FIELD_MODEL_NAMES:
        raise ValueError(
            f"model {model_name!r} is neither a point nor a field architecture; "
            "the physics residual has no route for it"
        )

    from recovery.fino_field_residual import predicted_field_residual

    terms, _ = predicted_field_residual(
        model,
        model_name,
        batches,
        split="train",
        scenario_ids=np.asarray(sample["scenario_ids"], dtype=np.int64),
        time_indices=np.asarray(sample["times"], dtype=np.int64),
        device=device,
    )
    return gather_sampled_residual(terms.residual, sample), sample


def calibrate_normalization(
    *,
    model: torch.nn.Module,
    model_name: str,
    batches: Any,
    protocol: PhysicsExtensionProtocolV3,
    seed: int,
    training_scenario_ids: np.ndarray,
    device: torch.device,
) -> tuple[float, str]:
    """Measure the normalization scale from the update-0 draw.

    Side-effect free by construction. It runs under ``no_grad`` so no graph is
    built and no gradient reaches any parameter; it draws from the residual
    stream at ``CALIBRATION_UPDATE``, which no training update ever uses; and it
    touches neither the optimizer, the scheduler, the weighting state nor the
    global random stream. The model's weights are already hashed before this is
    called, and this must not be able to change them.
    """
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            residual, sample = physics_residual_sample(
                model=model,
                model_name=model_name,
                batches=batches,
                protocol=protocol,
                seed=seed,
                update=CALIBRATION_UPDATE,
                training_scenario_ids=training_scenario_ids,
                device=device,
            )
    finally:
        model.train(was_training)
    return measure_normalization_scale(residual), sample_identity_sha256(sample)


def physics_loss_term(
    *,
    model: torch.nn.Module,
    model_name: str,
    batches: Any,
    state: PhysicsTermState,
    seed: int,
    update: int,
    training_scenario_ids: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """The dimensionless physics loss for one update, and its diagnostics."""
    if not state.is_calibrated:
        raise ValueError(
            "normalization has not been calibrated; calibrate_normalization "
            "must run once, before training, and its scale must be restored "
            "rather than recomputed on resume"
        )
    validated_normalization_scale(state.normalization_scale)
    residual, sample = physics_residual_sample(
        model=model,
        model_name=model_name,
        batches=batches,
        protocol=state.protocol,
        seed=seed,
        update=update,
        training_scenario_ids=training_scenario_ids,
        device=device,
    )
    loss = torch.mean((residual / state.normalization_scale) ** 2)
    return loss, {
        "update": update,
        "residual_sample_sha256": sample_identity_sha256(sample),
        "physics_loss": float(loss.detach().cpu()),
    }
