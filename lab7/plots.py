"""CPU-safe plotting utilities for Task 7.

Saves figures (`dpi=150`, `bbox_inches="tight"`) when `save_path` is provided,
places legends above panels, and renders detection and cross-variant comparison charts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluation import classify_detections
from experiment_utils import order_variants, summarize_seeds

MIN_SCORE = 0.3
IOU_THRESHOLD = 0.5
N_VISUAL = 4

VARIANT_COLORS = {
    "baseline": "#4b5563",
    "patch_a_dn": "#2563eb",
    "patch_b_iou_loss": "#d97706",
    "patch_c_spatial_refine": "#059669",
}


def finalize_figure(
    fig: plt.Figure,
    *,
    title: str = "",
    save_path: Path | str | None = None,
    handles: list | None = None,
) -> Path | None:
    """Place legend above subplots, save to disk, show inline, and close."""
    if handles:
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.93),
            ncol=min(4, len(handles)),
            fontsize=9.0,
            frameon=False,
        )

    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.84))

    saved = None
    if save_path is not None:
        saved = Path(save_path)
        saved.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return saved


def _draw_scene_detections(
    ax: plt.Axes,
    image: torch.Tensor,
    ground_truth: tuple,
    image_detections: dict,
) -> dict:
    """Render one scene with ground-truth boxes and color-coded detection classifications."""
    ax.imshow(image.permute(1, 2, 0).detach().cpu())
    ax.set_xticks([])
    ax.set_yticks([])
    for x0, y0, x1, y1 in ground_truth[0].detach().cpu().tolist():
        ax.add_patch(
            mpatches.Rectangle(
                (x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#ffffff", linestyle="--", linewidth=1.0
            )
        )

    classified = classify_detections(
        image_detections,
        ground_truth,
        min_score=MIN_SCORE,
        iou_threshold=IOU_THRESHOLD,
    )
    style_map = {
        "false_positive": ("#f97316", ":", 1.3, 2),
        "duplicate": ("#ef4444", "-", 1.6, 3),
        "primary": ("#22c55e", "-", 1.8, 4),  # Draw primary last so green sits on top of duplicates.
    }
    for det_idx in sorted(range(classified["n_kept"]), key=lambda idx: style_map[classified["status"][idx]][3]):
        x0, y0, x1, y1 = classified["boxes"][det_idx].tolist()
        color, linestyle, linewidth, zorder = style_map[classified["status"][det_idx]]
        ax.add_patch(
            mpatches.Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=color,
                linestyle=linestyle,
                linewidth=linewidth,
                zorder=zorder,
            )
        )
        ax.text(
            max(1.0, x0),
            max(5.0, y0 - 1.5),
            f"{float(classified['scores'][det_idx]):.2f}",
            color=color,
            fontsize=6.8,
            fontweight="bold",
            va="bottom",
            zorder=zorder + 1,
        )
    return classified


def plot_detections(
    images: torch.Tensor,
    objects: list,
    rows: list,
    *,
    title: str = "",
    save_path: Path | str | None = None,
) -> Path | None:
    """Render aligned test scenes across 1+ comparison rows.

    Args:
        rows: Sequence of ``(row_label, detections_list)`` pairs, one row per model.
    """
    n_rows = len(rows)
    num_scenes = min(N_VISUAL, len(images), len(objects), *(len(split_detections) for _, split_detections in rows))
    fig, axes = plt.subplots(n_rows, num_scenes, figsize=(3.9 * num_scenes, 4.2 * n_rows), squeeze=False)
    for row_idx, (row_label, split_detections) in enumerate(rows):
        for col_idx in range(num_scenes):
            ax = axes[row_idx, col_idx]
            classified = _draw_scene_detections(ax, images[col_idx], objects[col_idx], split_detections[col_idx])
            ax.set_title(
                f"{classified['n_objects']} obj · {classified['n_kept']} det ({classified['n_duplicates']} dup)",
                fontsize=9.5,
            )
            if row_label and col_idx == 0:
                ax.set_ylabel(row_label, fontsize=10.5, fontweight="bold", labelpad=8)

    handles = [
        mpatches.Patch(edgecolor="#111827", facecolor="none", linestyle="--", linewidth=1.3, label="True box"),
        mpatches.Patch(edgecolor="#22c55e", facecolor="none", linewidth=1.8, label="Primary match"),
        mpatches.Patch(edgecolor="#ef4444", facecolor="none", linewidth=1.8, label="Duplicate box"),
        mpatches.Patch(edgecolor="#f97316", facecolor="none", linestyle=":", linewidth=1.6, label="False positive"),
    ]
    return finalize_figure(fig, title=title, save_path=save_path, handles=handles)


def plot_all_variants_comparison(
    summaries_by_variant: dict,
    *,
    save_path: Path | str | None = None,
) -> Path | None:
    """Compare all available Task 7 variants side by side (mAP, NMS gap, and duplicate rate)."""
    if not summaries_by_variant:
        raise ValueError("No summaries provided for cross-variant comparison.")

    ordered = order_variants(summaries_by_variant)
    variant_stats_list = [summarize_seeds(summaries_by_variant[variant_name]) for variant_name in ordered]
    colors = [VARIANT_COLORS.get(variant_name, "#7c3aed") for variant_name in ordered]
    labels = [f"{stats['variant']}\n(n={stats['n_seeds']})" for stats in variant_stats_list]
    bar_positions = np.arange(len(labels))

    def _finish_axis(ax: plt.Axes, ylabel: str, title: str, ylim: tuple) -> None:
        """Apply shared tick labels, axis limits, title, and subtle horizontal grid."""
        ax.set_xticks(bar_positions, labels, rotation=15, ha="right")
        ax.set_ylim(*ylim)
        ax.set(ylabel=ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    fig, axes = plt.subplots(1, 3, figsize=(max(14.5, 3.6 * len(ordered)), 5.0))
    for idx, (map_key, nms_map_key, title) in enumerate(
        (
            ("scattered_mAP", "scattered_mAP_nms07", "Scattered mAP@0.5 (%)"),
            ("flock_mAP", "flock_mAP_nms07", "Flock mAP@0.5 (%)"),
        )
    ):
        ax = axes[idx]
        map_means = [stats[map_key][0] for stats in variant_stats_list]
        map_stds = [stats[map_key][1] for stats in variant_stats_list]
        nms_map_means = [stats[nms_map_key][0] for stats in variant_stats_list]
        bars = ax.bar(bar_positions, map_means, width=0.55, yerr=map_stds, capsize=4, color=colors, alpha=0.9)
        ax.scatter(
            bar_positions,
            nms_map_means,
            marker="D",
            s=46,
            facecolor="#ffffff",
            edgecolor="#111827",
            linewidth=1.4,
            zorder=5,
        )
        for bar, map_mean, map_std, nms_mean in zip(bars, map_means, map_stds, nms_map_means):
            # Place bar value above both the error bar cap and NMS diamond marker to avoid collisions.
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                max(map_mean + map_std, nms_mean) + 2.0,
                f"{map_mean:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
            )
        _finish_axis(ax, "mAP@0.5 (%)", title, (0, 114))

    scattered_dup_rates = [stats["scattered_dup_rate"][0] for stats in variant_stats_list]
    flock_dup_rates = [stats["flock_dup_rate"][0] for stats in variant_stats_list]
    for offset, dup_rates, color in ((-0.175, scattered_dup_rates, "#0ea5e9"), (0.175, flock_dup_rates, "#f43f5e")):
        bars = axes[2].bar(bar_positions + offset, dup_rates, 0.35, color=color, alpha=0.9)
        for bar, dup_rate in zip(bars, dup_rates):
            axes[2].text(
                bar.get_x() + bar.get_width() / 2,
                dup_rate + 0.012,
                f"{dup_rate:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )
    _finish_axis(
        axes[2],
        "Duplicate fraction (score >= 0.3)",
        "Duplicate Rate at >= 0.3",
        (0, min(1.05, max([0.1, *scattered_dup_rates, *flock_dup_rates]) * 1.26)),
    )

    handles = [
        mpatches.Patch(color="#4b5563", label="Bars: mAP (no NMS, mean ± SD)"),
        mlines.Line2D(
            [],
            [],
            marker="D",
            markersize=7,
            linestyle="none",
            markerfacecolor="#ffffff",
            markeredgecolor="#111827",
            label="Diamond: mAP (NMS@0.7)",
        ),
        mpatches.Patch(color="#0ea5e9", label="Scattered dup@0.3"),
        mpatches.Patch(color="#f43f5e", label="Flock dup@0.3"),
    ]
    return finalize_figure(
        fig,
        title="Task 7 — Cross-Variant Comparison (mAP@0.5 & Duplicate Suppression)",
        save_path=save_path,
        handles=handles,
    )
