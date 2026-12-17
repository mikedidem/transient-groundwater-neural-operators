"""Paired analysis for the causal-history versus complete-schedule FNOs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _metrics_path(root: Path, count: int, seed: int) -> Path:
    return root / f"n{count:04d}_seed{seed}" / "locked_test_metrics.npz"


def _load_scenario_rmse(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        return (
            np.asarray(archive["original_scenario_ids"], dtype=np.int64),
            np.asarray(archive["scenario_rmse_m"], dtype=np.float64),
        )


def analyze_causal_history_comparison(
    *,
    causal_root: Path,
    complete_root: Path,
    counts: Sequence[int] = (60, 240, 960),
    seeds: Sequence[int] = (42, 43, 44),
    bootstrap_seed: int = 20260903,
    bootstrap_resamples: int = 10_000,
) -> dict[str, Any]:
    """Write paired scenario effects and return the frozen comparison record."""

    if bootstrap_resamples <= 0:
        raise ValueError("bootstrap_resamples must be positive")
    causal_root = Path(causal_root)
    complete_root = Path(complete_root)
    rows: list[dict[str, float | int]] = []
    summaries: list[dict[str, Any]] = []
    rng = np.random.default_rng(bootstrap_seed)

    for count in counts:
        seed_effects: list[np.ndarray] = []
        reference_ids: np.ndarray | None = None
        per_seed: list[dict[str, float | int]] = []
        for seed in seeds:
            complete_ids, complete_rmse = _load_scenario_rmse(
                _metrics_path(complete_root, count, seed)
            )
            causal_ids, causal_rmse = _load_scenario_rmse(
                _metrics_path(causal_root, count, seed)
            )
            if not np.array_equal(causal_ids, complete_ids):
                raise RuntimeError(
                    f"test scenario order differs at n={count}, seed={seed}"
                )
            if reference_ids is None:
                reference_ids = causal_ids
            elif not np.array_equal(reference_ids, causal_ids):
                raise RuntimeError(f"test scenario order differs across seeds at n={count}")
            effect = causal_rmse - complete_rmse
            seed_effects.append(effect)
            per_seed.append(
                {
                    "seed": int(seed),
                    "mean_causal_minus_complete_rmse_m": float(effect.mean()),
                }
            )
            rows.extend(
                {
                    "training_scenario_count": int(count),
                    "seed": int(seed),
                    "scenario_id": int(scenario_id),
                    "complete_schedule_rmse_m": float(full_value),
                    "causal_history_rmse_m": float(causal_value),
                    "causal_minus_complete_rmse_m": float(delta),
                }
                for scenario_id, full_value, causal_value, delta in zip(
                    causal_ids, complete_rmse, causal_rmse, effect
                )
            )

        effects = np.stack(seed_effects, axis=0)
        scenario_paired_effect = effects.mean(axis=0)
        indices = rng.integers(
            0,
            scenario_paired_effect.size,
            size=(bootstrap_resamples, scenario_paired_effect.size),
        )
        bootstrap = scenario_paired_effect[indices].mean(axis=1)
        interval = np.quantile(bootstrap, [0.025, 0.975])
        seed_means = effects.mean(axis=1)
        summaries.append(
            {
                "training_scenario_count": int(count),
                "scenario_count": int(scenario_paired_effect.size),
                "pooled_mean_causal_minus_complete_rmse_m": float(
                    scenario_paired_effect.mean()
                ),
                "paired_bootstrap_95_interval_m": [
                    float(interval[0]),
                    float(interval[1]),
                ],
                "same_sign_across_initializations": bool(
                    np.all(seed_means > 0.0) or np.all(seed_means < 0.0)
                ),
                "per_seed": per_seed,
            }
        )

    causal_root.mkdir(parents=True, exist_ok=True)
    csv_path = causal_root / "causal_history_paired_scenario_effects.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report: dict[str, Any] = {
        "status": "causal_history_comparison_complete",
        "comparison": "fno2d_causal_conditioned_v1_minus_fno2d_conditioned_v2",
        "effect_definition": (
            "positive values mean the past-to-present-only FNO has larger head RMSE"
        ),
        "pairing_unit": "identical test scenario within training size and initialization",
        "bootstrap_unit": "complete test scenario after averaging paired effects over seeds",
        "bootstrap_seed": int(bootstrap_seed),
        "bootstrap_resamples": int(bootstrap_resamples),
        "counts": list(map(int, counts)),
        "seeds": list(map(int, seeds)),
        "results": summaries,
    }
    (causal_root / "causal_history_comparison.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
