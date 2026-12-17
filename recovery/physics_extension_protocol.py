"""Version-3 physics extension to the frozen supervised training protocol.

DEC-044 replaces the two-operator paired A1/A2 design with a single controlled
experiment: the fifteen certified data-only ``fno2d_conditioned_v2`` models are
reused as controls, and only their fifteen physics-informed counterparts are
trained. Nothing else about the supervised protocol changes.

**The supervised protocol is not modified.** ``ControlledTrainingProtocol``
keeps its eighteen fields and its digest, because the sixty already-certified
candidates are pinned to those digests and altering the record would change what
their certification means. The physics term is declared here instead, in a
separate versioned record with its own digest.

A physics-informed run therefore carries three hashes:

``supervised_protocol_sha256``
    the parent digest, byte-identical to its data-only control's.
``physics_extension_sha256``
    this record, which no data-only run has.
``run_configuration_sha256``
    both records together, which is what actually identifies the run.

The third exists so a physics run cannot certify on the supervised digest alone.
Without it a physics-informed model and its control would be indistinguishable
to ``tools/certify_locked_test_candidates.py``, since the supervised record
contains no physics field to disagree about.

Version 3 repairs two defects found in version 2 before any run executed
(DEC-045). Neither was reachable by the version-2 tests.

* **A zero target weight is an absorbing state.** The loss-ratio rule computes
  ``w = target_weight * EMA(head) / EMA(physics)``. Version 2 froze
  ``physics_weight_initial = 0.0`` against that rule, which holds the physics
  weight at exactly zero forever: fifteen models would have trained without a
  single physics gradient while carrying a physics digest. The ramp multiplier
  and the target weight are now separate fields, and a non-positive target is
  refused.
* **The frozen initial-state digests described the wrong construction path.**
  The controls were built by ``build_capacity_matched_models``, which constructs
  MIONet, DeepONet and the snapshot FNO before the conditioned FNO, each
  consuming random values. Version 2 computed its digests by constructing the
  conditioned FNO alone, so they did not describe the controls and the pairing
  check would have failed every genuine run while passing an unpaired one. The
  digests are now taken through the control path.

Two further properties this record freezes, learned from the superseded design:

* **No head-only warm-up.** The retired design ran the physics arm head-only for
  2,000 updates before enabling the residual. At the smallest size that produced
  a "physics-informed" checkpoint whose weights equalled the control's, so its
  ratio was exactly 1.0000 by construction and the cell was unusable. Here the
  physics weight starts at zero and ramps, so every checkpoint after the first
  update has seen a physics gradient.
* **An independent residual random stream, created after model initialization.**
  Sharing a stream with head sampling would make the physics run's initial
  weights depend on the residual configuration, and the control would no longer
  be a control.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from recovery.training_protocol import ControlledTrainingProtocol

SCHEMA_VERSION = "physics_extension_v4_backward_safe_diagnostic_v1"

# The six branch arrays' widths, read from the production dataset's npz headers
# and cross-checked against the shape declarations in dataset_b_v2_contract.
#
# Version 3 passed ``(674,)`` here. 674 is the *sum* of these six widths -- the
# "674-dimensional history dependence" the manuscript quotes -- and using it as a
# single branch width builds a one-branch MIONet instead of a six-branch one.
# That consumes a different number of random values before the conditioned FNO is
# constructed, so the frozen digests described a model no run has ever built. It
# is the same failure DEC-045 corrected one level up, reached a second way
# (DEC-051).
CONTROL_BRANCH_WIDTHS = (279, 93, 93, 93, 93, 23)

# The residual implementation this protocol is declared against. A change to
# that file changes the physics being applied, so the digest is frozen here and
# checked rather than recomputed silently.
RESIDUAL_SOURCE_PATH = "recovery/modflow_discrete_residual.py"
RESIDUAL_SOURCE_SHA256 = (
    "209bf0bebe56757c7ecf53c02818530e2152fdb5dc9a9fd8df74611dda62d349"
)


@dataclass(frozen=True)
class PhysicsExtensionProtocolV3:  # noqa: N801 - name kept; see below
    # The class name is deliberately left at V3 while SCHEMA_VERSION reads v4.
    # The hashed record carries the schema string, not the Python identifier, so
    # the version that identifies a run is the one in the digest. Renaming the
    # class would touch sixty-three call sites across ten modules and change the
    # source fingerprint for no change in method.
    """Everything the physics-informed arm adds to the supervised protocol."""

    seed: int = 42

    # --- residual identity -------------------------------------------------
    residual_formulation: str = "modflow_discrete_finite_volume"
    residual_source_path: str = RESIDUAL_SOURCE_PATH
    residual_source_sha256: str = RESIDUAL_SOURCE_SHA256
    interblock_transmissivity: str = "harmonic_mean"

    # --- residual budget and sampling -------------------------------------
    residual_cells_per_update: int = 512
    residual_fields_per_update: int = 16
    spatial_sampling_rule: str = "uniform_over_variable_head_cells"
    temporal_sampling_rule: str = "uniform_over_transient_periods"
    domain_weighting: str = "unweighted_cell_balance"

    # --- weighting schedule -----------------------------------------------
    # The ramp multiplier and the target weight are separate quantities. The
    # legacy rule computes w = target_weight * EMA(head) / EMA(physics), so a
    # zero *target* is an absorbing state: the weight stays exactly zero for the
    # whole run whatever the losses do, and every model produced would be
    # data-only while claiming to be physics-informed. Version 2 of this record
    # froze physics_weight_initial = 0.0 against that rule and would have
    # produced fifteen such models (DEC-045).
    physics_weight_rule: str = "loss_ratio"
    target_physics_weight: float = 1.0
    physics_ramp_initial_multiplier: float = 0.0
    physics_ramp_final_multiplier: float = 1.0
    physics_ramp_updates: int = 4_000
    head_only_warmup_updates: int = 0

    # Neither the early-stopping counter nor checkpoint selection may act on an
    # update whose objective is still ramping. Version 3 left both free from
    # update 0 while the ramp ran to 4,000 and patience expired after 2,000, so
    # a run could be stopped, and its reported checkpoint chosen, at a physics
    # weight of 35-55% of target -- then compared against a control that trained
    # to 20,000 under a fixed objective. Four of the fifteen v3 runs terminated
    # before the ramp closed and five selected before it (DEC-051).
    #
    # The rule is stated once and holds for both arms: the counter and the
    # selector only see updates where the objective is in its final form. A
    # data-only run has no ramp, so its floor is 0 and its behaviour is
    # unchanged -- which is why this cannot reintroduce the retired guardrail's
    # asymmetry between the arms.
    selection_and_patience_floor_updates: int = 4_000

    # --- loss-ratio constants, all frozen ---------------------------------
    residual_normalization: str = "deterministic_initial_sample_rms"
    loss_ratio_ema_decay: float = 0.9
    loss_ratio_rebalance_interval: int = 10
    loss_ratio_denominator_epsilon: float = 1.0e-10
    loss_ratio_relative_clip_minimum: float = 0.3
    loss_ratio_relative_clip_maximum: float = 10.0
    gradient_norm_calibration: bool = False

    # --- determinism -------------------------------------------------------
    residual_rng_derivation: str = (
        "independent_stream_seeded_after_model_initialization"
    )
    # The controls were not built by constructing the conditioned FNO alone.
    # build_capacity_matched_models constructs MIONet, DeepONet and the snapshot
    # FNO first, each consuming random values, so a directly constructed model
    # starts from different weights at the same seed. Version 2 froze digests
    # from the direct path and therefore did not describe the controls at all
    # (DEC-045).
    initialization_path: str = (
        "seed_everything_then_build_capacity_matched_models"
    )
    control_source_revision: str = "2dca1ff"

    # --- selection and reporting ------------------------------------------
    checkpoint_metric: str = "validation_head_rmse_m"
    conservation_reporting: str = "at_selected_checkpoint_final_update_as_diagnostic"

    def validate(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.residual_cells_per_update <= 0:
            raise ValueError("residual_cells_per_update must be positive")
        if self.residual_fields_per_update <= 0:
            raise ValueError("residual_fields_per_update must be positive")
        if self.target_physics_weight <= 0.0:
            raise ValueError(
                "target_physics_weight must be positive: the loss-ratio rule "
                "multiplies by it, so a zero target holds the physics weight at "
                "exactly zero for the entire run and yields a data-only model "
                "labelled physics-informed (DEC-045)"
            )
        if self.physics_ramp_initial_multiplier != 0.0:
            raise ValueError(
                "the ramp multiplier starts at zero; a non-zero start "
                "reintroduces the shock the ramp exists to avoid"
            )
        if self.physics_ramp_final_multiplier != 1.0:
            raise ValueError("the ramp must finish at full target weight")
        if not 0.0 < self.loss_ratio_ema_decay < 1.0:
            raise ValueError("loss_ratio_ema_decay must lie in (0,1)")
        if self.loss_ratio_rebalance_interval <= 0:
            raise ValueError("rebalance interval must be positive")
        if not (
            0.0
            < self.loss_ratio_relative_clip_minimum
            < self.loss_ratio_relative_clip_maximum
        ):
            raise ValueError("relative clip bounds are invalid")
        if self.gradient_norm_calibration:
            raise ValueError(
                "the loss-ratio rule uses no gradient information; enabling "
                "gradient-norm calibration changes the method"
            )
        if self.physics_ramp_updates <= 0:
            raise ValueError("physics_ramp_updates must be positive")
        if self.selection_and_patience_floor_updates < self.physics_ramp_updates:
            raise ValueError(
                "the selection and patience floor must not precede the end of "
                "the ramp; a floor below it lets a run be stopped, and its "
                "reported checkpoint chosen, while the physics weight is still "
                "climbing (DEC-051)"
            )
        if self.head_only_warmup_updates != 0:
            raise ValueError(
                "a head-only warm-up produces checkpoints that never received a "
                "physics gradient; the superseded design lost its n=60 cell that "
                "way (DEC-044)"
            )
        if self.checkpoint_metric != ControlledTrainingProtocol.checkpoint_metric:
            raise ValueError(
                "checkpoint selection must match the data-only control, or the "
                "comparison confounds the physics term with the selection rule"
            )
        if self.residual_rng_derivation != (
            "independent_stream_seeded_after_model_initialization"
        ):
            raise ValueError(
                "the residual stream must be independent and created after model "
                "initialization, or the control's weights depend on the physics "
                "configuration"
            )

    def verify_residual_source(self, root: Path) -> None:
        """Raise if the residual implementation has changed under this protocol."""
        path = root / self.residual_source_path
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != self.residual_source_sha256:
            raise ValueError(
                f"{self.residual_source_path} hashes to {digest}, not the frozen "
                f"{self.residual_source_sha256}; the residual has changed and this "
                "protocol no longer describes it"
            )

    def parent_supervised_protocol(self) -> ControlledTrainingProtocol:
        """The unmodified supervised protocol this extension attaches to."""
        return ControlledTrainingProtocol(
            seed=self.seed,
            fno_field_batch_size=self.residual_fields_per_update,
        )

    def parent_supervised_sha256(self) -> str:
        return self.parent_supervised_protocol().sha256()

    def record(self) -> dict[str, object]:
        self.validate()
        result = asdict(self)
        result["schema_version"] = SCHEMA_VERSION
        result["parent_supervised_protocol_sha256"] = self.parent_supervised_sha256()
        result["supersedes"] = "paired_a1_a2_two_operator_design"
        result["control_policy"] = (
            "the data-only fno2d_conditioned_v2 run at the same size and seed is "
            "the control; it is not retrained"
        )
        result["test_set_policy"] = (
            "never_read_during_training_or_model_selection"
        )
        return result

    def sha256(self) -> str:
        canonical = json.dumps(
            self.record(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


def run_configuration_sha256(
    supervised: ControlledTrainingProtocol,
    physics: PhysicsExtensionProtocolV3 | None,
) -> str:
    """Digest over both records, which is what identifies a run.

    ``physics`` is ``None`` for a data-only control. The two arms therefore
    receive different configuration digests even though their supervised digests
    are identical, which is the property certification relies on.
    """
    payload = {
        "supervised_protocol": supervised.record(),
        "supervised_protocol_sha256": supervised.sha256(),
        "physics_extension": physics.record() if physics is not None else None,
        "physics_extension_sha256": physics.sha256() if physics is not None else None,
        "arm": "physics_informed" if physics is not None else "data_only",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(canonical).hexdigest()


def control_path_model(
    seed: int,
    branch_widths: "Sequence[int] | None" = None,
    model_name: str = "fno2d_conditioned_v2",
) -> torch.nn.Module:
    """Construct a control model exactly as the certified controls did.

    ``build_capacity_matched_models`` constructs MIONet, DeepONet and the
    snapshot FNO first, and each draws from the global random stream. Building
    the conditioned FNO on its own therefore yields different weights from the
    same seed, which is why the digests must come through this path and not a
    direct constructor call. The initialization source is unchanged since the
    controls' revision, recorded in ``control_source_revision``.

    The branch widths matter for the same reason the construction order does.
    The runner passes ``dimensions_from_data(data)``, which returns one width per
    entry of ``model_inputs.BRANCH_ARRAYS`` -- six of them. Reconstructing with a
    different number of branches changes MIONet's and DeepONet's parameter counts
    and therefore how many random values they draw before the conditioned FNO is
    built, even though the FNO itself is identical at 376,469 parameters.

    ``model_name`` selects which of the four capacity-matched models to return.
    The matched point-operator arm (DEC-054) pairs against the data-only
    ``mionet_v2`` controls, and MIONet is built *first* in this sequence rather
    than last, so its weights come from a different part of the stream than the
    conditioned FNO's. Defaulting the name would silently compare a MIONet run
    against the FNO's initial state and report a pairing failure that says
    nothing about the run.
    """
    from recovery.models_v2 import ModelDimensions, build_capacity_matched_models
    from recovery.training_protocol import seed_everything

    if branch_widths is None:
        branch_widths = CONTROL_BRANCH_WIDTHS
    seed_everything(seed)
    models = build_capacity_matched_models(
        ModelDimensions(branch_widths=tuple(branch_widths))
    )
    if model_name not in models:
        raise ValueError(
            f"{model_name!r} is not one of the capacity-matched models "
            f"{sorted(models)}"
        )
    return models[model_name]


def verify_control_branch_widths(data: "Mapping[str, object]") -> None:
    """Raise if a loaded dataset disagrees with the frozen branch widths.

    The frozen tuple is only trustworthy while it still describes the data the
    runner builds from. A perturbation test cannot catch this -- the widths came
    from prose rather than from the data, and every test that used them agreed
    with each other because they shared the same wrong constant (DEC-051).
    """
    from recovery.models_v2 import dimensions_from_data

    measured = tuple(dimensions_from_data(data).branch_widths)
    if measured != CONTROL_BRANCH_WIDTHS:
        raise ValueError(
            f"dataset branch widths {measured} disagree with the frozen "
            f"{CONTROL_BRANCH_WIDTHS}; the initial-state digests describe a "
            "model this data does not build"
        )


def initial_state_sha256(model: torch.nn.Module) -> str:
    """Digest of a model's parameters before any optimizer step.

    Recorded by both arms so the claim that they start from identical weights is
    checked rather than asserted. Same seed does not by itself guarantee this: a
    runner that draws from the global stream in a different order before
    constructing the model produces different weights from the same seed.
    """
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        values = tensor.detach()
        # The spectral convolutions hold complex weights, and most of this
        # model's parameters live there. Casting straight to float64 discards
        # the imaginary part, so a digest built that way would not notice a
        # change to the majority of the network.
        if values.is_complex():
            values = torch.view_as_real(values)
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(values.to(torch.float64).cpu().numpy().tobytes())
    return digest.hexdigest()


POINT_SCHEMA_VERSION = "physics_extension_point_v5_backward_safe_diagnostic_v1"


@dataclass(frozen=True)
class PointOperatorPhysicsExtensionV5(PhysicsExtensionProtocolV3):
    """The same constraint, reached by querying an operator point by point.

    A subclass rather than new fields on the shared record, because the field
    arm's digests are frozen against the fifteen version-4 runs. Adding a field
    to ``PhysicsExtensionProtocolV3`` would change what every future field run
    records and quietly separate it from the grid it is meant to extend. Here
    the field record stays byte-identical and the point arm carries its own.

    What genuinely differs is the query path, and it is declared rather than
    left implicit. A field operator predicts a whole field and reads the
    sampled cells out of it; a point operator has no field, so each cell is
    reached by five queries -- itself and its four neighbours -- and the same
    balance is assembled from them. That difference *is* the architecture and
    is the one thing the matched grid measures.

    What must **not** differ is the draw. Both arms consume the same cells from
    ``sample_residual_cells``; see ``PIMIONET_MATCHED_GRID_DESIGN.md``.
    """

    # --- the query path, which is what the architecture changes -----------
    residual_query_path: str = "five_point_stencil_operator_queries"
    stencil_offsets: str = "center_left_right_up_down"
    queries_per_residual_cell: int = 5
    predecessor_query_rule: str = (
        "period_0_to_initial_operator_else_transient_operator_at_t_minus_1"
    )
    no_flow_row_edge_handling: str = "face_masked_at_first_and_last_row"

    # --- the draw, which is what it must not change -----------------------
    residual_draw_source: str = "shared_field_arm_sample_residual_cells"

    # --- the arm this is compared against ---------------------------------
    operator_class: str = "point"
    control_model_name: str = "mionet_v2"

    def validate(self) -> None:
        super().validate()
        if self.residual_draw_source != "shared_field_arm_sample_residual_cells":
            raise ValueError(
                "the point arm must consume the field arm's draw; a private "
                "draw would confound operator architecture with residual "
                "sampling and the comparison could not isolate either"
            )
        if self.spatial_sampling_rule != "uniform_over_variable_head_cells":
            raise ValueError(
                "the shared draw is uniform over variable-head cells; the "
                "stratified diagnostic sampler forces well, river and edge "
                "shares and is a second difference between the arms"
            )
        if self.queries_per_residual_cell != 5:
            raise ValueError(
                "the discrete cell balance needs the centre and its four "
                "neighbours; a different count is a different stencil"
            )
        if self.residual_cells_per_update != 512:
            raise ValueError(
                "the residual budget is shared with the field arm and fixes "
                "which cells are constrained; it cannot differ by arm"
            )
        if self.residual_fields_per_update != 16:
            raise ValueError(
                "the draw is grouped into sixteen scenario-period fields; the "
                "point arm reads the same grouping even though it never "
                "predicts a field"
            )
        if self.control_model_name != "mionet_v2":
            raise ValueError(
                "the point arm's control is the data-only mionet_v2 run at the "
                "same size and seed"
            )

    def record(self) -> dict[str, object]:
        result = super().record()
        result["schema_version"] = POINT_SCHEMA_VERSION
        result["control_policy"] = (
            "the data-only mionet_v2 run at the same size and seed is the "
            "control; it is not retrained"
        )
        result["matched_arm_policy"] = (
            "paired against the version-4 physics-informed "
            "fno2d_conditioned_v2 grid at the same size and seed, under the "
            "same draw, so architecture is the only difference"
        )
        return result
