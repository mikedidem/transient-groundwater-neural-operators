"""Atomic attempt journal and accepted-scenario shards for long generation runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _write_json_atomic(path: Path, record: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_npz_atomic(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


@dataclass(frozen=True)
class JournalState:
    next_attempt_id: int
    accepted_count: int
    rng_state: dict[str, Any]
    attempt_records: tuple[dict[str, Any], ...]


class GenerationJournal:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.metadata_path = root / "metadata.json"
        self.attempts_dir = root / "attempts"
        self.shards_dir = root / "accepted_shards"

    def initialize(
        self,
        *,
        seed: int,
        target_scenarios: int,
        maximum_attempts: int,
        schema_version: str,
        initial_rng_state: Mapping[str, Any],
        conductivity_sha256: str,
    ) -> None:
        if self.metadata_path.exists():
            raise FileExistsError(
                f"Generation journal already exists: {self.metadata_path}"
            )
        self.attempts_dir.mkdir(parents=True, exist_ok=False)
        self.shards_dir.mkdir(parents=True, exist_ok=False)
        _write_json_atomic(
            self.metadata_path,
            {
                "journal_version": 1,
                "seed": int(seed),
                "target_scenarios": int(target_scenarios),
                "maximum_attempts": int(maximum_attempts),
                "schema_version": schema_version,
                "initial_rng_state": dict(initial_rng_state),
                "conductivity_sha256": conductivity_sha256,
            },
        )

    def load(
        self,
        *,
        seed: int,
        target_scenarios: int,
        maximum_attempts: int,
        schema_version: str,
        conductivity_sha256: str,
    ) -> JournalState:
        if not self.metadata_path.is_file():
            raise FileNotFoundError(
                f"Generation journal metadata not found: {self.metadata_path}"
            )
        metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        expected = {
            "seed": int(seed),
            "target_scenarios": int(target_scenarios),
            "maximum_attempts": int(maximum_attempts),
            "schema_version": schema_version,
            "conductivity_sha256": conductivity_sha256,
        }
        mismatches = {
            key: (metadata.get(key), value)
            for key, value in expected.items()
            if metadata.get(key) != value
        }
        if mismatches:
            raise ValueError(f"Generation journal configuration mismatch: {mismatches}")

        records = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(self.attempts_dir.glob("attempt_*.json"))
        ]
        attempt_ids = [int(record["attempt_id"]) for record in records]
        if attempt_ids != list(range(len(records))):
            raise ValueError("Generation journal attempt IDs are not contiguous")
        accepted = [
            record for record in records if record["status"] == "accepted"
        ]
        accepted_ids = [int(record["accepted_scenario_id"]) for record in accepted]
        if accepted_ids != list(range(len(accepted))):
            raise ValueError("Accepted scenario IDs are not contiguous")
        for accepted_id in accepted_ids:
            shard = self.shard_path(accepted_id)
            if not shard.is_file():
                raise FileNotFoundError(f"Accepted shard is missing: {shard}")
        rng_state = (
            records[-1]["rng_state_after"]
            if records
            else metadata["initial_rng_state"]
        )
        return JournalState(
            next_attempt_id=len(records),
            accepted_count=len(accepted),
            rng_state=rng_state,
            attempt_records=tuple(records),
        )

    def shard_path(self, scenario_id: int) -> Path:
        return self.shards_dir / f"scenario_{scenario_id:06d}.npz"

    def record_attempt(
        self,
        *,
        attempt_id: int,
        status: str,
        rejection_reason: str,
        accepted_scenario_id: int,
        params_raw: np.ndarray,
        rng_state_after: Mapping[str, Any],
        forcing: Mapping[str, np.ndarray | np.float32] | None = None,
        simulator_result: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        expected_attempt = len(list(self.attempts_dir.glob("attempt_*.json")))
        if attempt_id != expected_attempt:
            raise ValueError(
                f"attempt_id {attempt_id} does not match next journal ID "
                f"{expected_attempt}"
            )
        if status not in {"accepted", "rejected"}:
            raise ValueError("status must be accepted or rejected")
        if status == "accepted":
            if forcing is None or simulator_result is None or accepted_scenario_id < 0:
                raise ValueError("accepted attempts require a scenario shard")
            arrays = {
                **{key: np.asarray(value) for key, value in forcing.items()},
                **{
                    f"result__{key}": np.asarray(value)
                    for key, value in simulator_result.items()
                },
            }
            _write_npz_atomic(self.shard_path(accepted_scenario_id), arrays)
        elif accepted_scenario_id != -1:
            raise ValueError("rejected attempts must use accepted_scenario_id=-1")
        _write_json_atomic(
            self.attempts_dir / f"attempt_{attempt_id:06d}.json",
            {
                "attempt_id": int(attempt_id),
                "status": status,
                "rejection_reason": rejection_reason,
                "accepted_scenario_id": int(accepted_scenario_id),
                "params_raw": np.asarray(params_raw, dtype=np.float32).tolist(),
                "rng_state_after": dict(rng_state_after),
            },
        )

    def load_accepted(
        self,
        state: JournalState,
        *,
        forcing_keys: Sequence[str],
        result_keys: Sequence[str],
    ) -> tuple[
        list[dict[str, np.ndarray | np.float32]],
        list[dict[str, np.ndarray]],
        list[int],
        list[dict[str, Any]],
    ]:
        accepted_records = [
            record
            for record in state.attempt_records
            if record["status"] == "accepted"
        ]
        forcings: list[dict[str, np.ndarray | np.float32]] = []
        results: list[dict[str, np.ndarray]] = []
        accepted_attempt_ids: list[int] = []
        for record in accepted_records:
            scenario_id = int(record["accepted_scenario_id"])
            with np.load(self.shard_path(scenario_id), allow_pickle=False) as shard:
                forcings.append(
                    {key: np.asarray(shard[key]) for key in forcing_keys}
                )
                results.append(
                    {
                        key: np.asarray(shard[f"result__{key}"])
                        for key in result_keys
                    }
                )
            accepted_attempt_ids.append(int(record["attempt_id"]))
        attempts = [
            {
                "attempt_id": int(record["attempt_id"]),
                "status": str(record["status"]),
                "rejection_reason": str(record["rejection_reason"]),
                "accepted_scenario_id": int(record["accepted_scenario_id"]),
                "params_raw": np.asarray(record["params_raw"], dtype=np.float32),
            }
            for record in state.attempt_records
        ]
        return forcings, results, accepted_attempt_ids, attempts
