"""CPU-safe plotting utilities for Task 7.

Saves figures cleanly (`dpi=150`, `bbox_inches="tight"`) when `save_path` is provided,
places legends outside panel areas, and pairs variant curves/detections with baseline.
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
FALLBACK_COLORS = ("#7c3aed", "#dc2626", "#0891b2", "#db2777", "#65a30d")


def _variant_color(variant: str, idx: int = 0) -> str:
    """Return a consistent hex color for known or fallback Task 7 variant names."""
    return VARIANT_COLORS.get(variant, FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])


def save_and_show(
    fig: plt.Figure,
    save_path: Path | str | None = None,
    *,
    show: bool = True,
    close: bool = True,
    dpi: int = 150,
) -> Path | None:
    """Save figure to disk (creating parent folders) and optionally show/close it."""
    saved = None
    if save_path is not None:
        saved = Path(save_path)
        saved.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    if close:
        plt.close(fig)
    return saved


def finalize_figure(
    fig: plt.Figure,
    legend_axes: list | tuple = (),
    *,
    title: str = "",
    save_path: Path | str | None = None,
    show: bool = True,
    extra_handles: list | None = None,
    ncol: int = 4,
    legend_y: float = 0.92,
    rect_top: float = 0.82,
    fontsize: float = 9.0,
    dark_legend: bool = False,
) -> Path | None:
    """Deduplicate legend handles across axes, place legend outside panels, and save/show."""
    candidates = [(h, h.get_label()) for h in (extra_handles or [])]
    for ax in legend_axes:
        candidates.extend(zip(*ax.get_legend_handles_labels()))

    seen, handles, labels = set(), [], []
    for h, lbl in candidates:
        if lbl and lbl not in seen:
            seen.add(lbl)
            handles.append(h)
            labels.append(lbl)

    if handles:
        leg_kwargs = (
            dict(frameon=True, facecolor="#1e293b", edgecolor="none")
            if dark_legend
            else dict(frameon=False)
        )
        leg = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, legend_y),
            ncol=min(ncol, len(handles)),
            fontsize=fontsize,
            **leg_kwargs,
        )
        if dark_legend:
            for txt in leg.get_texts():
                txt.set_color("#f8fafc")

    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, rect_top))
    return save_and_show(fig, save_path, show=show)


def plot_grouped_bars(
    ax: plt.Axes,
    labels: list,
    series: list,
    *,
    ylabel: str = "",
    title: str = "",
    fmt: str = "{:.2f}",
    offset: float = 0.015,
    ylim: tuple | None = None,
    xtick_rotation: float = 0,
    fontsize: float = 8.3,
    show_values: bool = True,
) -> None:
    """Plot 1..K grouped bar series with optional error bars, diamond markers, and bar labels."""
    x = np.arange(len(labels))
    n = len(series)
    width = min(0.55, 0.72 / n)
    offsets = (np.arange(n) - (n - 1) / 2) * width
    max_top = 0.0

    for idx, spec in enumerate(series):
        pos = x + offsets[idx]
        vals = [float(v) for v in spec["values"]]
        yerr, markers = spec.get("yerr"), spec.get("markers")
        bars = ax.bar(
            pos,
            vals,
            width,
            yerr=yerr,
            capsize=4 if yerr is not None else 0,
            color=spec["color"],
            alpha=spec.get("alpha", 0.9),
            label=spec.get("label"),
        )
        errs = [float(e) for e in yerr] if yerr is not None else [0.0] * len(vals)
        tops = [v + e for v, e in zip(vals, errs)]
        if markers is not None:
            ax.scatter(
                pos,
                markers,
                marker="D",
                s=46,
                facecolor="#ffffff",
                edgecolor="#111827",
                linewidth=1.4,
                zorder=5,
                label=spec.get("marker_label"),
            )
            tops = [max(t, float(m)) for t, m in zip(tops, markers)]
        if show_values:
            weight = "bold" if spec.get("bold", False) else "normal"
            for bar, top, val in zip(bars, tops, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    float(top) + offset,
                    fmt.format(val),
                    ha="center",
                    va="bottom",
                    fontsize=fontsize,
                    fontweight=weight,
                )
        max_top = max([max_top, *tops])

    ax.set_xticks(x, labels, rotation=xtick_rotation, ha="right" if xtick_rotation else "center")
    ax.set_ylim(*(ylim if ylim is not None else (0, max(max_top * 1.26, 1e-3))))
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)


def _detection_legend_handles() -> list:
    """Build legend patches describing ground truth, primary, duplicate, and FP boxes."""
    return [
        mpatches.Patch(edgecolor="#ffffff", facecolor="none", linestyle="--", linewidth=1.3, label="True box"),
        mpatches.Patch(edgecolor="#22c55e", facecolor="none", linewidth=1.8, label="Primary match"),
        mpatches.Patch(edgecolor="#ef4444", facecolor="none", linewidth=1.8, label="Duplicate box"),
        mpatches.Patch(edgecolor="#f97316", facecolor="none", linestyle=":", linewidth=1.6, label="False positive"),
    ]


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
        "primary": ("#22c55e", "-", 1.8, 4),  # Draw highest-scoring primary last so green sits on top.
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
            bbox=dict(boxstyle="round,pad=0.1", facecolor="#111827", edgecolor="none", alpha=0.65),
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
    fig, axes = plt.subplots(
        n_rows,
        n,
        figsize=(3.9 * n, 4.4 if n_rows == 1 else 4.0 * n_rows),
        squeeze=False,
        facecolor="#f8fafc",
    )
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
                fontsize=9.5 if n_rows > 1 else 10.0,
                pad=5 if n_rows > 1 else 6,
            )
            if row_label and c_idx == 0:
                ax.set_ylabel(row_label, fontsize=10.5, fontweight="bold", labelpad=8)

    legend_y = (0.93 if title else 0.98) if n_rows == 1 else (0.945 if title else 0.985)
    rect_top = (0.84 if title else 0.89) if n_rows == 1 else (0.89 if title else 0.93)
    return finalize_figure(
        fig,
        title=title,
        save_path=save_path,
        show=show,
        extra_handles=_detection_legend_handles(),
        ncol=4,
        legend_y=legend_y,
        rect_top=rect_top,
        dark_legend=True,
    )


def _normalize_histories(histories: dict | list) -> dict:
    """Normalize a single epoch list or ``{seed: list}`` mapping into ``{seed: rows}``."""
    if isinstance(histories, list):
        return {0: histories} if histories else {}
    if isinstance(histories, dict):
        return {seed: rows for seed, rows in histories.items() if rows}
    raise TypeError("histories must be a list of epoch dicts or a {seed: list[dict]} mapping.")


def _plot_curve_family(
    ax: plt.Axes,
    by_seed: dict,
    key: str,
    *,
    color: str,
    label: str,
    linestyle: str = "-",
    show_seeds: bool = True,
) -> bool:
    """Plot mean ± SD curves (and optional individual seeds) for one metric on ``ax``."""
    matrix = []
    for seed in sorted(by_seed):
        rows = by_seed[seed]
        if key not in rows[0]:
            continue
        vals = [float(row[key]) for row in rows]
        ep = [int(row["epoch"]) for row in rows]
        matrix.append((ep, vals))
        if show_seeds and len(by_seed) > 1:
            ax.plot(ep, vals, color=color, alpha=0.25, linewidth=1.1, linestyle=linestyle)
    if not matrix:
        return False

    min_len = min(len(v) for _, v in matrix)
    x = matrix[0][0][:min_len]
    arr = np.array([v[:min_len] for _, v in matrix], dtype=float)
    mean = arr.mean(axis=0)
    ax.plot(x, mean, color=color, linewidth=2.2, linestyle=linestyle, label=label)
    if arr.shape[0] > 1:
        sd = arr.std(axis=0, ddof=1)
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.14)
    return True


def plot_training_curves(
    histories: dict | list,
    *,
    variant_label: str = "Variant",
    variant_key: str | None = None,
    baseline_histories: dict | list | None = None,
    baseline_label: str = "Baseline",
    metrics: list | None = None,
    title: str | None = None,
    save_path: Path | str | None = None,
    show: bool = True,
) -> Path | None:
    """Plot epoch training curves (standalone or overlaid against baseline)."""
    by_seed = _normalize_histories(histories)
    if not by_seed:
        raise ValueError("Cannot plot empty training history.")
    base_by_seed = _normalize_histories(baseline_histories) if baseline_histories else {}

    if metrics is None:
        sample_row = next(iter(by_seed.values()))[0]
        skip = {"epoch", "lr", "elapsed_sec", "loss"}
        metrics = ["loss"] + [k for k, v in sample_row.items() if k not in skip and isinstance(v, (int, float))]

    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.2), squeeze=False)
    v_color = _variant_color(variant_key or "patch_a_dn")
    b_color = VARIANT_COLORS["baseline"]
    v_lbl = f"{variant_label} (mean ± SD)" if len(by_seed) > 1 else variant_label
    b_lbl = f"{baseline_label} (mean ± SD)" if len(base_by_seed) > 1 else baseline_label

    for idx, key in enumerate(metrics):
        ax = axes[0, idx]
        _plot_curve_family(ax, by_seed, key, color=v_color, label=v_lbl)
        if base_by_seed:
            _plot_curve_family(
                ax,
                base_by_seed,
                key,
                color=b_color,
                label=b_lbl,
                linestyle="--",
                show_seeds=False,
            )
        ax.set_title(key.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set(xlabel="Epoch", ylabel=key.replace("_", " "))
        ax.grid(True, alpha=0.25)

    extra = (
        [mlines.Line2D([], [], color=v_color, alpha=0.35, linewidth=1.2, label="Individual seeds")]
        if len(by_seed) > 1
        else None
    )
    return finalize_figure(
        fig,
        [axes[0, 0]],
        title=title or "",
        save_path=save_path,
        show=show,
        extra_handles=extra,
        ncol=4,
        legend_y=0.92 if title else 0.98,
        rect_top=0.83 if title else 0.88,
        fontsize=9.5,
    )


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
    colors = [_variant_color(k, idx) for idx, k in enumerate(ordered)]
    labels = [f"{a['variant']}\n(n={a['n_seeds']})" for a in aggs]

    fig, axes = plt.subplots(1, 3, figsize=(max(14.5, 3.6 * len(ordered)), 5.0))
    for idx, (mkey, nms_key, title) in enumerate(
        (
            ("scattered_mAP", "scattered_mAP_nms07", "Scattered mAP@0.5 (%)"),
            ("flock_mAP", "flock_mAP_nms07", "Flock mAP@0.5 (%)"),
        )
    ):
        plot_grouped_bars(
            axes[idx],
            labels,
            [
                {
                    "values": [a[mkey][0] for a in aggs],
                    "yerr": [a[mkey][1] for a in aggs],
                    "markers": [a[nms_key][0] for a in aggs],
                    "color": colors,
                    "bold": True,
                }
            ],
            ylabel="mAP@0.5 (%)",
            title=title,
            fmt="{:.1f}",
            offset=2.0,
            ylim=(0, 114),
            xtick_rotation=15,
            fontsize=8.8,
        )

    plot_grouped_bars(
        axes[2],
        labels,
        [
            {"values": [a["scattered_dup_rate"][0] for a in aggs], "color": "#0ea5e9", "label": "Scattered dup@0.3"},
            {"values": [a["flock_dup_rate"][0] for a in aggs], "color": "#f43f5e", "label": "Flock dup@0.3"},
        ],
        ylabel="Duplicate fraction (score >= 0.3)",
        title="Duplicate Rate at >= 0.3",
        fmt="{:.2f}",
        offset=0.012,
        xtick_rotation=15,
        fontsize=8.0,
    )
    axes[2].set_ylim(0, min(1.05, axes[2].get_ylim()[1]))

    extra_handles = [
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
        extra_handles=extra_handles,
        ncol=4,
        legend_y=0.92,
        rect_top=0.84,
        fontsize=9.0,
    )


def plot_method_report(
    output_dir: Path | str,
    *,
    variant: str,
    variant_label: str | None = None,
    variant_histories: dict | list,
    test_sets: dict,
    variant_detections: dict | None = None,
    baseline_histories: dict | list | None = None,
    baseline_detections: dict | None = None,
    n_visual: int = 4,
    show: bool = True,
) -> list:
    """Generate baseline-paired (when available) or standalone curves and detection figures."""
    figures_dir = Path(output_dir) / "figures"
    label = variant_label or variant
    curves_path = figures_dir / f"{variant}_curves_{'vs_baseline' if baseline_histories else 'clear'}.png"
    plot_training_curves(
        variant_histories,
        variant_label=label,
        variant_key=variant,
        baseline_histories=baseline_histories,
        baseline_label="Baseline",
        title=f"{label} vs Baseline — Training Curves" if baseline_histories else f"{label} — Training Curves",
        save_path=curves_path,
        show=show,
    )
    saved = [curves_path]

    if variant_detections:
        for split in ("scattered", "flock"):
            if split not in variant_detections or split not in test_sets:
                continue
            images, objects = test_sets[split]
            has_base = bool(baseline_detections and split in baseline_detections)
            rows = (
                [("Baseline", baseline_detections[split]), (label, variant_detections[split])]
                if has_base
                else [("", variant_detections[split])]
            )
            det_path = figures_dir / f"{variant}_detections_{split}_{'vs_baseline' if has_base else 'clear'}.png"
            det_title = (
                f"{label} vs Baseline — {split.title()} Test Scenes (no NMS, score >= 0.3)"
                if has_base
                else f"{label} — {split.title()} Test Scenes (no NMS, score >= 0.3)"
            )
            plot_detections(
                images,
                objects,
                rows,
                title=det_title,
                n=n_visual,
                save_path=det_path,
                show=show,
            )
            saved.append(det_path)
    return saved
