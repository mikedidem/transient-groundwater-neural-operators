"""Plot one Dataset B v2 scenario for the Gate 1 visual check."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from recovery.dataset_b_v2_contract import validate_dataset_b_v2


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        type=Path,
        nargs="?",
        default=root / "data" / "dataset_B_v2" / "gw_dataset_B_v2_1.npz",
    )
    parser.add_argument("--scenario", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            root
            / "project_tracking"
            / "phase1"
            / "figures"
            / "dataset_b_v2_scenario.png"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with np.load(args.dataset, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    validate_dataset_b_v2(data)
    scenario = args.scenario
    if not 0 <= scenario < data["heads"].shape[0]:
        raise SystemExit(f"scenario outside [0, {data['heads'].shape[0]})")

    times = data["times"]
    time_with_ic = np.concatenate(([float(data["t_ic"])], times))
    left_with_ic = np.concatenate(
        ([data["chd_left_ic"][scenario]], data["chd_left_t"][scenario])
    )
    right_with_ic = np.concatenate(
        ([data["chd_right_ic"][scenario]], data["chd_right_t"][scenario])
    )
    heads_ic = data["heads_ic"][scenario]
    heads_final = data["heads"][scenario, -1]
    head_min = min(float(heads_ic.min()), float(heads_final.min()))
    head_max = max(float(heads_ic.max()), float(heads_final.max()))

    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    boundary_axis, pumping_axis, forcing_axis = axes[0]
    ic_axis, final_axis, flux_axis = axes[1]

    boundary_axis.plot(time_with_ic, left_with_ic, label="left CHD", linewidth=2)
    boundary_axis.plot(time_with_ic, right_with_ic, label="right CHD", linewidth=2)
    boundary_axis.scatter(
        [0.0],
        [left_with_ic[0]],
        marker="o",
        color="C0",
        label="physical IC time",
    )
    boundary_axis.set(
        title="Prescribed dynamic boundaries",
        xlabel="time (days)",
        ylabel="head (m)",
    )
    boundary_axis.legend(fontsize=8)
    boundary_axis.grid(alpha=0.25)

    for well_index, schedule in enumerate(data["Q_t"][scenario]):
        pumping_axis.step(
            times,
            schedule,
            where="post",
            label=f"well {well_index}",
        )
    pumping_axis.set(
        title="Final schedules supplied to MODFLOW",
        xlabel="time (days)",
        ylabel="pumping (m³/day)",
    )
    pumping_axis.legend(fontsize=8)
    pumping_axis.grid(alpha=0.25)

    forcing_axis.plot(times, data["R_t"][scenario], color="C2", label="recharge")
    forcing_axis.set(
        title="Recharge and river forcing",
        xlabel="time (days)",
        ylabel="recharge (m/day)",
    )
    river_axis = forcing_axis.twinx()
    river_axis.plot(
        times,
        data["river_stage"][scenario],
        color="C3",
        label="river stage",
    )
    river_axis.set_ylabel("river stage (m)")
    forcing_axis.grid(alpha=0.25)
    handles_a, labels_a = forcing_axis.get_legend_handles_labels()
    handles_b, labels_b = river_axis.get_legend_handles_labels()
    forcing_axis.legend(handles_a + handles_b, labels_a + labels_b, fontsize=8)

    image_ic = ic_axis.imshow(
        heads_ic, origin="upper", vmin=head_min, vmax=head_max, cmap="viridis"
    )
    ic_axis.set(title="True steady-state head at t=0", xlabel="column", ylabel="row")
    figure.colorbar(image_ic, ax=ic_axis, label="head (m)", shrink=0.85)

    image_final = final_axis.imshow(
        heads_final, origin="upper", vmin=head_min, vmax=head_max, cmap="viridis"
    )
    final_axis.set(
        title=f"Transient target at t={float(times[-1]):g} days",
        xlabel="column",
        ylabel="row",
    )
    figure.colorbar(image_final, ax=final_axis, label="head (m)", shrink=0.85)

    flux_axis.axhline(0.0, color="black", linewidth=0.8)
    flux_axis.plot(times, data["flux_riv"][scenario], label="river leakage")
    flux_axis.plot(times, data["flux_chd"][scenario], label="constant-head flow")
    flux_axis.set(
        title="Raw MODFLOW budget terms",
        xlabel="time (days)",
        ylabel="flow (m³/day; + into groundwater)",
    )
    flux_axis.legend(fontsize=8)
    flux_axis.grid(alpha=0.25)

    figure.suptitle(
        f"Dataset B v2 contract check — scenario {scenario}, "
        f"seed {int(data['generation_seed'])}",
        fontsize=14,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=170)
    plt.close(figure)
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
