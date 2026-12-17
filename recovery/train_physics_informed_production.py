"""Entry point for the fifteen DEC-044 physics-informed runs.

This is a thin wrapper, deliberately. It assembles the same arguments the
supervised production entrypoint takes, attaches the frozen version-3 physics
extension, and delegates to ``train_production``. The training loop, validation
panel, cadence, early stopping and checkpoint selection are the supervised ones
unchanged, because the fifteen certified data-only runs are this arm's controls
and any divergence in those would confound the residual with the difference.

What this module adds on top of the loop:

* the frozen physics extension for the run's seed;
* the three digests certification requires, plus the source fingerprint of the
  whole training import path;
* the initial-state digest that makes the pairing claim checkable;
* separate selected-checkpoint and final-update conservation diagnostics;
* refusal to overwrite a completed candidate.

Run one cell::

    python -m recovery.train_physics_informed_production \\
        --training-scenario-count 60 --seed 42 \\
        --assembled-dataset ... --locked-split ... --output-directory ...

``RUN_LOCKED_TEST`` has no equivalent here: this module has no code path that
opens a locked-test target, and ``train_production`` evaluates the official
validation split only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from recovery.physics_extension_protocol import (
    PointOperatorPhysicsExtensionV5,
    PhysicsExtensionProtocolV3,
    run_configuration_sha256,
)
from recovery.physics_source_fingerprint import file_digests, source_fingerprint
from recovery.train_supervised_production import train_production
from recovery.training_protocol import ControlledTrainingProtocol

MODEL_NAME = "fno2d_conditioned_v2"
POINT_MODEL_NAME = "mionet_v2"

# Which record describes each arm. The field arm keeps the version-4 record the
# fifteen completed runs were trained under; the point arm declares its query
# path in the version-5 record (DEC-054). Selecting the wrong one would train a
# real model and certify it against digests describing a method it did not use.
PHYSICS_ARM_EXTENSIONS = {
    MODEL_NAME: PhysicsExtensionProtocolV3,
    POINT_MODEL_NAME: PointOperatorPhysicsExtensionV5,
}
COMPLETE_STATUS = "supervised_production_training_complete"
PHYSICS_STATUS = "physics_informed_production_training_complete"


def _completed(output_directory: Path) -> bool:
    """Whether this cell already holds a finished run."""
    summary_path = output_directory / "training_summary.json"
    if not summary_path.is_file():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return summary.get("status") in {COMPLETE_STATUS, PHYSICS_STATUS}


def physics_provenance(
    *,
    seed: int,
    supervised: ControlledTrainingProtocol,
    model: str = MODEL_NAME,
) -> dict[str, Any]:
    """Everything certification checks, assembled in one place."""
    extension = extension_for(model, seed)
    extension.verify_residual_source(Path(__file__).resolve().parents[1])
    return {
        "physics_extension": extension.record(),
        "physics_extension_sha256": extension.sha256(),
        "supervised_protocol_sha256": supervised.sha256(),
        "run_configuration_sha256": run_configuration_sha256(supervised, extension),
        "physics_source_fingerprint": source_fingerprint(),
        "physics_source_file_digests": file_digests(),
        "arm": "physics_informed",
        "control_results_root": f"{model}_data_sweep",
    }


def extension_for(model: str, seed: int):
    """The extension record frozen for this arm."""
    if model not in PHYSICS_ARM_EXTENSIONS:
        raise ValueError(
            f"{model!r} has no physics extension record; expected one of "
            f"{sorted(PHYSICS_ARM_EXTENSIONS)}"
        )
    return PHYSICS_ARM_EXTENSIONS[model](seed=seed)


def train_physics_informed(args: argparse.Namespace) -> dict[str, Any]:
    """Train one physics-informed cell and write its summary."""
    output_directory = Path(args.output_directory)
    if _completed(output_directory) and not args.overwrite:
        raise SystemExit(
            f"{output_directory} already holds a completed run. Refusing to "
            "overwrite a certified candidate; move it aside deliberately if it "
            "must be redone."
        )

    supervised = ControlledTrainingProtocol(
        seed=args.seed,
        max_updates=args.max_updates,
        labelled_cells_per_update=args.labelled_cells_per_update,
        fno_field_batch_size=args.fno_field_batch_size,
        validation_every_updates=args.validation_every_updates,
        early_stopping_patience_events=args.patience_events,
    )
    model = getattr(args, "model", MODEL_NAME) or MODEL_NAME
    extension = extension_for(model, args.seed)
    provenance = physics_provenance(
        seed=args.seed, supervised=supervised, model=model
    )

    delegated = SimpleNamespace(**vars(args))
    delegated.model = model
    delegated.physics_extension = extension
    summary = train_production(delegated)

    summary.update(provenance)
    summary["status"] = PHYSICS_STATUS
    # Selected-checkpoint conservation is what the paper reports; the
    # final-update value is a diagnostic and is kept under its own key so the
    # two can never be confused for one another.
    summary["conservation_reporting"] = extension.conservation_reporting
    (output_directory / "training_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": PHYSICS_STATUS,
                "run_configuration_sha256": provenance["run_configuration_sha256"],
                "physics_source_fingerprint": provenance[
                    "physics_source_fingerprint"
                ],
                "initial_state_sha256": summary.get("initial_state_sha256"),
                "locked_test_targets_read": False,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-scenario-count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        choices=sorted(PHYSICS_ARM_EXTENSIONS),
        help=(
            "which operator arm to train. The default is the field arm the "
            "fifteen version-4 runs used; mionet_v2 is the matched "
            "point-operator arm (DEC-054)"
        ),
    )
    parser.add_argument("--assembled-dataset", type=Path, required=True)
    parser.add_argument("--locked-split", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--shard-directory", type=Path, default=None)
    parser.add_argument("--data-source", default="assembled")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-updates", type=int, default=20_000)
    parser.add_argument("--labelled-cells-per-update", type=int, default=10_000)
    parser.add_argument("--fno-field-batch-size", type=int, default=16)
    parser.add_argument("--validation-every-updates", type=int, default=100)
    parser.add_argument("--patience-events", type=int, default=20)
    parser.add_argument("--validation-chunk-size", type=int, default=32_768)
    parser.add_argument("--inference-point-batch-size", type=int, default=32_768)
    parser.add_argument("--inference-field-batch-size", type=int, default=16)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="permit replacing a completed candidate; refused by default",
    )
    return parser


def main() -> int:
    train_physics_informed(build_parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
