"""Create the preregistered agreement/conflict figure from archived outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
import numpy as np


PRIMARY_GROUPS = (
    "primary_river",
    "primary_well_neighbourhood",
    "primary_near_constant_head",
    "primary_no_flow_row_edge",
    "primary_other_interior",
)


def _symmetric_limit(values: np.ndarray) -> float:
    finite = np.abs(np.asarray(values)[np.isfinite(values)])
    if finite.size == 0:
        return 1.0
    return max(float(np.quantile(finite, 0.98)), 1e-12)


def create_agreement_conflict_figure(
    *,
    maps_path: Path,
    group_summary_path: Path,
    output_png: Path,
    output_pdf: Path | None = None,
    title: str,
    difference_label: str = "A2 − A1",
) -> None:
    """Render six population-level panels without reading target arrays."""

    with np.load(maps_path) as record:
        maps = {name: np.asarray(record[name]) for name in record.files}
    groups = json.loads(group_summary_path.read_text(encoding="utf-8"))

    head = maps["head_absolute_error_change_median_m"]
    balance = maps["cell_balance_absolute_error_change_median_m3_d"]
    category = maps["agreement_conflict_category"]
    time_head = maps["temporal_head_change_scenario_median_m"]
    time_head_q25 = maps["temporal_head_change_scenario_q25_m"]
    time_head_q75 = maps["temporal_head_change_scenario_q75_m"]
    time_balance = maps["temporal_balance_change_scenario_median_m3_d"]
    time_balance_q25 = maps["temporal_balance_change_scenario_q25_m3_d"]
    time_balance_q75 = maps["temporal_balance_change_scenario_q75_m3_d"]

    figure, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), constrained_layout=True)
    figure.suptitle(title, fontsize=14, fontweight="bold")

    head_limit = _symmetric_limit(head)
    image = axes[0, 0].imshow(
        head,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-head_limit, vcenter=0.0, vmax=head_limit),
        origin="upper",
    )
    axes[0, 0].set_title("(a) Median change in absolute head error")
    figure.colorbar(image, ax=axes[0, 0], label=f"{difference_label} (m)", extend="both")

    balance_limit = _symmetric_limit(balance)
    image = axes[0, 1].imshow(
        balance,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(
            vmin=-balance_limit,
            vcenter=0.0,
            vmax=balance_limit,
        ),
        origin="upper",
    )
    axes[0, 1].set_title("(b) Median change in cell-scale finite-volume residual")
    figure.colorbar(image, ax=axes[0, 1], label=f"{difference_label} (m³ d⁻¹)", extend="both")

    category_colormap = ListedColormap(
        ("#d9d9d9", "#2ca25f", "#3182bd", "#fdae6b", "#de2d26")
    )
    axes[0, 2].imshow(
        category,
        cmap=category_colormap,
        norm=BoundaryNorm(np.arange(-0.5, 5.5), category_colormap.N),
        origin="upper",
    )
    axes[0, 2].set_title("(c) Agreement and conflict")
    legend_labels = (
        "residual not evaluated",
        "both improve",
        "head only improves",
        "residual only improves",
        "both worsen",
    )
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            linestyle="",
            color=category_colormap(index),
            label=label,
        )
        for index, label in enumerate(legend_labels)
    ]
    axes[0, 2].legend(handles=handles, fontsize=8, loc="lower right")

    periods = np.arange(time_head.size)
    axes[1, 0].fill_between(periods, time_head_q25, time_head_q75, alpha=0.25)
    axes[1, 0].plot(periods, time_head, color="#54278f", linewidth=1.8)
    axes[1, 0].axhline(0.0, color="black", linewidth=0.8)
    axes[1, 0].set_title("(d) When head error changes")
    axes[1, 0].set_xlabel("Stress period")
    axes[1, 0].set_ylabel(f"Median {difference_label} absolute error (m)")

    axes[1, 1].fill_between(
        periods,
        time_balance_q25,
        time_balance_q75,
        alpha=0.25,
        color="#238b45",
    )
    axes[1, 1].plot(periods, time_balance, color="#006d2c", linewidth=1.8)
    axes[1, 1].axhline(0.0, color="black", linewidth=0.8)
    axes[1, 1].set_title("(e) When the cell-scale residual changes")
    axes[1, 1].set_xlabel("Stress period")
    axes[1, 1].set_ylabel(f"Median {difference_label} error (m³ d⁻¹)")

    labels: list[str] = []
    head_differences: list[float] = []
    balance_differences: list[float] = []
    for name in PRIMARY_GROUPS:
        group = groups.get(name, {})
        head_record = group.get("head_rmse_m", {})
        balance_record = group.get("cell_balance_mae_m3_d", {})
        if not head_record or not balance_record:
            continue
        labels.append(name.removeprefix("primary_").replace("_", " "))
        head_differences.append(head_record["mean_difference_a2_minus_a1"])
        balance_differences.append(balance_record["mean_difference_a2_minus_a1"])
    positions = np.arange(len(labels))
    colors = ["#2ca25f" if value < 0.0 else "#f16913" for value in balance_differences]
    axes[1, 2].barh(positions, head_differences, color=colors, alpha=0.85)
    axes[1, 2].axvline(0.0, color="black", linewidth=0.8)
    axes[1, 2].set_yticks(positions, labels)
    axes[1, 2].invert_yaxis()
    axes[1, 2].set_xlabel("Mean change in scenario head RMSE (m)")
    axes[1, 2].set_title("(f) Hydrological zones")
    for position, balance_value in zip(positions, balance_differences):
        axes[1, 2].text(
            0.98,
            position,
            f"FV resid. Δ {balance_value:+.2g}",
            transform=axes[1, 2].get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8,
        )
    axes[1, 2].text(
        0.02,
        0.02,
        "Green: mean cell-scale residual improved\nOrange: mean cell-scale residual worsened",
        transform=axes[1, 2].transAxes,
        fontsize=8,
        va="bottom",
    )

    for axis in axes[:1].flat:
        axis.set_xlabel("Column")
        axis.set_ylabel("Row")
    output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_png, dpi=300, bbox_inches="tight")
    if output_pdf is not None:
        figure.savefig(output_pdf, bbox_inches="tight")
    plt.close(figure)
