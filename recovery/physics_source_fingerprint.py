"""Certification-critical fingerprint over the physics training import path.

The frozen ``PhysicsExtensionProtocolV3`` record names the method in words --
512 cells over 16 fields, uniform with replacement, counter-derived residual
stream, deterministic RMS normalization. Words are not the method. The sampling
semantics live in ``physics_informed_term.py``, the residual in
``modflow_discrete_residual.py``, the predecessor routing in
``fino_field_residual.py``, and the loop in ``train_supervised_production.py``.
A change to any of them changes what a physics run actually did while leaving
the protocol digest untouched.

This module closes that gap. Every physics run records the fingerprint, and
certification refuses a candidate whose fingerprint differs from the frozen
value. That makes the whole import path certification-critical rather than only
the record that describes it.

Recompute deliberately with::

    python -m recovery.physics_source_fingerprint

and record the new value in a decision entry. A fingerprint that changes without
a decision behind it means runs are no longer comparable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Ordered so the digest is stable. Every file that can change what a physics
# run does: the term and its protocol, the residual and its predecessor
# routing, the loop and its protocol, the model factory that fixes
# initialization, the batch and split machinery that fixes which scenarios and
# cells are drawn, and the shard reader that supplies them.
FINGERPRINTED_SOURCES = (
    # the physics entrypoint
    "recovery/train_physics_informed_production.py",
    # physics term and its frozen record
    "recovery/physics_informed_term.py",
    "recovery/physics_extension_protocol.py",
    # the residual and its predecessor routing
    "recovery/modflow_discrete_residual.py",
    "recovery/fino_field_residual.py",
    # the point-operator route to the same balance, used by the matched MIONet
    # arm. Extracted from the diagnostic precisely so that adding it here does
    # covers only the training dependencies.
    "recovery/pimionet_physics_term.py",
    # the loop and its protocol
    "recovery/train_supervised_production.py",
    "recovery/training_protocol.py",
    "recovery/training_diagnostics.py",
    # validation metrics and checkpoint selection, which decide which weights
    # are kept and therefore what is compared
    "recovery/model_evaluation.py",
    "recovery/evaluation.py",
    # model construction, which fixes initialization
    "recovery/models_v2.py",
    "recovery/hard_constraints.py",
    # what is drawn, how it is assembled into model inputs, and the contract
    # that defines the information each architecture receives
    "recovery/training_batches.py",
    "recovery/model_inputs.py",
    "recovery/dataset_b_v2_contract.py",
    "recovery/split_and_normalization.py",
    "recovery/scenario_shards.py",
    # the fingerprint definition itself, so a change to what is covered is
    # itself detectable
    "recovery/physics_source_fingerprint.py",
)

# Modules the physics path enters from. The coverage test walks imports from
# these and requires everything reached to be fingerprinted, which is what
# proves the list is complete rather than merely self-consistent. Perturbing
# listed files can only show sensitivity; it can never reveal an omission.
IMPORT_CLOSURE_ENTRY_POINTS = (
    "train_physics_informed_production",
    "train_supervised_production",
    "physics_informed_term",
    "physics_extension_protocol",
    "physics_source_fingerprint",
)


def recovery_import_closure(
    entry_points: tuple[str, ...] = IMPORT_CLOSURE_ENTRY_POINTS,
    root: Path | None = None,
) -> set[str]:
    """Every ``recovery`` module reachable from the physics entry points."""
    import ast

    base = (root or ROOT) / "recovery"

    def imported_by(module: str) -> set[str]:
        path = base / f"{module}.py"
        if not path.is_file():
            return set()
        found: set[str] = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "recovery":
                    found |= {alias.name for alias in node.names}
                elif node.module.startswith("recovery."):
                    found.add(node.module.split(".", 1)[1])
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("recovery."):
                        found.add(alias.name.split(".", 1)[1])
        return {name for name in found if (base / f"{name}.py").is_file()}

    closure: set[str] = set()
    queue = list(entry_points)
    while queue:
        module = queue.pop()
        if module in closure:
            continue
        closure.add(module)
        queue.extend(imported_by(module) - closure)
    return closure


def file_digests(root: Path | None = None) -> dict[str, str]:
    """Per-file SHA-256, so a mismatch names the file that moved."""
    base = root or ROOT
    digests: dict[str, str] = {}
    for relative in FINGERPRINTED_SOURCES:
        path = base / relative
        if not path.is_file():
            raise FileNotFoundError(
                f"{relative} is fingerprinted but absent; the physics import "
                "path is incomplete"
            )
        digests[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def source_fingerprint(root: Path | None = None) -> str:
    """One digest over the whole physics training import path."""
    canonical = json.dumps(
        file_digests(root), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def changed_files(expected: dict[str, str], root: Path | None = None) -> list[str]:
    """Which fingerprinted files differ from a recorded set of digests."""
    actual = file_digests(root)
    return sorted(
        name
        for name in set(expected) | set(actual)
        if expected.get(name) != actual.get(name)
    )


def main() -> int:
    digests = file_digests()
    width = max(len(name) for name in digests)
    for name, digest in digests.items():
        print(f"  {name:{width}}  {digest}")
    print(f"\n  fingerprint: {source_fingerprint()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
