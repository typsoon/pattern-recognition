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
    show: bool = True,
    handles: list | None = None,
) -> Path | None:
    """Place legend above subplots, save to disk if requested, and optionally display."""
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
    if show:
        plt.show()
    plt.close(fig)
    return saved


def _draw_scene_detections(
    ax: plt.Axes,
    image: torch.Tensor,
    obj: tuple,
    det: dict,
    *,
    min_score: float = 0.3,
    iou_threshold: float = 0.5,
) -> dict:
    """Render one scene with ground-truth boxes and color-coded detection classifications."""
    ax.imshow(image.permute(1, 2, 0).detach().cpu())
    ax.set_xticks([])
    ax.set_yticks([])
    for x0, y0, x1, y1 in obj[0].detach().cpu().tolist():
        ax.add_patch(
            mpatches.Rectangle(
                (x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#ffffff", linestyle="--", linewidth=1.0
            )
        )

    info = classify_detections(det, obj, min_score=min_score, iou_threshold=iou_threshold)
    style_map = {
        "false_positive": ("#f97316", ":", 1.3, 2),
        "duplicate": ("#ef4444", "-", 1.6, 3),
        "primary": ("#22c55e", "-", 1.8, 4),  # Draw primary last so green sits on top of duplicates.
    }
    for idx in sorted(range(info["n_kept"]), key=lambda k: style_map[info["status"][k]][3]):
        x0, y0, x1, y1 = info["boxes"][idx].tolist()
        color, ls, lw, zorder = style_map[info["status"][idx]]
        ax.add_patch(
            mpatches.Rectangle(
                (x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, linestyle=ls, linewidth=lw, zorder=zorder
            )
        )
        ax.text(
            max(1.0, x0),
            max(5.0, y0 - 1.5),
            f"{float(info['scores'][idx]):.2f}",
            color=color,
            fontsize=6.8,
            fontweight="bold",
            va="bottom",
            zorder=zorder + 1,
        )
    return info


def plot_detections(
    images: torch.Tensor,
    objects: list,
    rows: list,
    *,
    title: str = "",
    min_score: float = 0.3,
    iou_threshold: float = 0.5,
    n: int = 4,
    save_path: Path | str | None = None,
    show: bool = True,
) -> Path | None:
    """Render 1 or more rows of detection visualizations on aligned test scenes."""
    n_rows = len(rows)
    n = min(n, len(images), len(objects), *(len(dets) for _, dets in rows))
    fig, axes = plt.subplots(n_rows, n, figsize=(3.9 * n, 4.2 * n_rows), squeeze=False)
    for r_idx, (row_label, dets) in enumerate(rows):
        for c_idx in range(n):
            ax = axes[r_idx, c_idx]
            info = _draw_scene_detections(
                ax,
                images[c_idx],
                objects[c_idx],
                dets[c_idx],
                min_score=min_score,
                iou_threshold=iou_threshold,
            )
            ax.set_title(
                f"{info['n_objects']} obj · {info['n_kept']} det ({info['n_duplicates']} dup)",
                fontsize=9.5,
            )
            if row_label and c_idx == 0:
                ax.set_ylabel(row_label, fontsize=10.5, fontweight="bold", labelpad=8)

    handles = [
        mpatches.Patch(edgecolor="#111827", facecolor="none", linestyle="--", linewidth=1.3, label="True box"),
        mpatches.Patch(edgecolor="#22c55e", facecolor="none", linewidth=1.8, label="Primary match"),
        mpatches.Patch(edgecolor="#ef4444", facecolor="none", linewidth=1.8, label="Duplicate box"),
        mpatches.Patch(edgecolor="#f97316", facecolor="none", linestyle=":", linewidth=1.6, label="False positive"),
    ]
    return finalize_figure(fig, title=title, save_path=save_path, show=show, handles=handles)


def plot_all_variants_comparison(
    summaries_by_variant: dict,
    *,
    baseline_key: str = "baseline",
    save_path: Path | str | None = None,
    show: bool = True,
) -> Path | None:
    """Compare all available Task 7 variants side by side (mAP, NMS gap, and duplicate rate)."""
    if not summaries_by_variant:
        raise ValueError("No summaries provided for cross-variant comparison.")

    ordered = order_variants(summaries_by_variant, baseline_key=baseline_key)
    aggs = [summarize_seeds(summaries_by_variant[k]) for k in ordered]
    colors = [VARIANT_COLORS.get(k, "#7c3aed") for k in ordered]
    labels = [f"{a['variant']}\n(n={a['n_seeds']})" for a in aggs]
    x = np.arange(len(labels))

    def _finish_axis(ax: plt.Axes, ylabel: str, title: str, ylim: tuple) -> None:
        ax.set_xticks(x, labels, rotation=15, ha="right")
        ax.set_ylim(*ylim)
        ax.set(ylabel=ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    fig, axes = plt.subplots(1, 3, figsize=(max(14.5, 3.6 * len(ordered)), 5.0))
    for idx, (mkey, nms_key, title) in enumerate(
        (
            ("scattered_mAP", "scattered_mAP_nms07", "Scattered mAP@0.5 (%)"),
            ("flock_mAP", "flock_mAP_nms07", "Flock mAP@0.5 (%)"),
        )
    ):
        ax = axes[idx]
        vals = [a[mkey][0] for a in aggs]
        errs = [a[mkey][1] for a in aggs]
        nms_vals = [a[nms_key][0] for a in aggs]
        bars = ax.bar(x, vals, width=0.55, yerr=errs, capsize=4, color=colors, alpha=0.9)
        ax.scatter(x, nms_vals, marker="D", s=46, facecolor="#ffffff", edgecolor="#111827", linewidth=1.4, zorder=5)
        for bar, val, err, nms_v in zip(bars, vals, errs, nms_vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                max(val + err, nms_v) + 2.0,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
            )
        _finish_axis(ax, "mAP@0.5 (%)", title, (0, 114))

    s_vals = [a["scattered_dup_rate"][0] for a in aggs]
    f_vals = [a["flock_dup_rate"][0] for a in aggs]
    for offset, vals, color in ((-0.175, s_vals, "#0ea5e9"), (0.175, f_vals, "#f43f5e")):
        bars = axes[2].bar(x + offset, vals, 0.35, color=color, alpha=0.9)
        for bar, val in zip(bars, vals):
            axes[2].text(
                bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=8.0
            )
    _finish_axis(
        axes[2],
        "Duplicate fraction (score >= 0.3)",
        "Duplicate Rate at >= 0.3",
        (0, min(1.05, max([0.1, *s_vals, *f_vals]) * 1.26)),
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
        show=show,
        handles=handles,
    )
