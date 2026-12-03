"""CPU-safe plotting and detection-classification utilities for Task 7.

Every public plotting function:
1. Saves cleanly to disk (`dpi=150`, `bbox_inches="tight"`) when `save_path` is provided
   and displays inline (`plt.show()`).
2. Places legends outside the axes/image panels so labels never clutter curves, bars, or boxes.
3. Supports both standalone ("clear") views and direct baseline-comparison views.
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


def label_bars(
    ax: plt.Axes,
    bars: object,
    tops: list,
    values: list,
    *,
    fmt: str = "{:.1f}",
    offset: float = 2.0,
    fontsize: float = 8.5,
    bold: bool = False,
) -> None:
    """Annotate each bar cleanly above ``tops + offset``.

    Args:
        ax: Matplotlib axes containing ``bars``.
        bars: BarContainer returned by ``ax.bar(...)``.
        tops: Y-reference heights (e.g., bar + SD + marker) above which labels sit.
        values: Numeric values formatted into each label string.
        fmt: Format template applied to each value.
        offset: Vertical padding above ``tops``.
        fontsize: Text size passed to ``ax.text``.
        bold: Render labels in bold weight when ``True``.
    """
    weight = "bold" if bold else "normal"
    for bar, top, val in zip(bars, tops, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            float(top) + offset,
            fmt.format(val),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight=weight,
        )


def save_and_show(
    fig: plt.Figure,
    save_path: Path | str | None = None,
    *,
    show: bool = True,
    close: bool = True,
    dpi: int = 150,
) -> Path | None:
    """Save figure to disk (creating parent folders) and optionally show/close it.

    Args:
        fig: Matplotlib figure instance to persist and/or display.
        save_path: Optional destination image path.
        show: Whether to call ``plt.show()``.
        close: Whether to close ``fig`` after displaying/saving to avoid memory leaks.
        dpi: Rasterization resolution passed to ``fig.savefig``.

    Returns:
        Resolved ``Path`` if saved, otherwise ``None``.
    """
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
    """Deduplicate legend handles across axes, place legend cleanly outside panels, and save/show."""
    seen = set()
    handles, labels = [], []
    for h in extra_handles or []:
        lbl = h.get_label()
        if lbl and lbl not in seen:
            seen.add(lbl)
            handles.append(h)
            labels.append(lbl)
    for ax in legend_axes:
        for h, lbl in zip(*ax.get_legend_handles_labels()):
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
        yerr = spec.get("yerr")
        markers = spec.get("markers")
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
            label_bars(ax, bars, tops, vals, fmt=fmt, offset=offset, fontsize=fontsize, bold=spec.get("bold", False))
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
    """Render one scene with ground-truth boxes and color-coded detection classifications.

    Args:
        ax: Target Matplotlib axes.
        image: Image tensor in ``(3, H, W)`` format.
        obj: Ground-truth ``(boxes, labels)`` tuple.
        det: Detection dictionary for this image.
        min_score: Confidence threshold forwarded to ``classify_detections``.
        iou_threshold: IoU match threshold forwarded to ``classify_detections``.

    Returns:
        Classification dictionary produced by ``classify_detections``.
    """
    ax.imshow(image.permute(1, 2, 0).detach().cpu())
    ax.set_xticks([])
    ax.set_yticks([])

    true_boxes = obj[0].detach().cpu().tolist()
    for x0, y0, x1, y1 in true_boxes:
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
    draw_order = sorted(range(info["n_kept"]), key=lambda idx: style_map[info["status"][idx]][3])
    for idx in draw_order:
        x0, y0, x1, y1 = info["boxes"][idx].tolist()
        score = float(info["scores"][idx])
        tag = info["status"][idx]
        color, ls, lw, zorder = style_map[tag]
        ax.add_patch(
            mpatches.Rectangle(
                (x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, linestyle=ls, linewidth=lw, zorder=zorder
            )
        )
        ax.text(
            max(1.0, x0),
            max(5.0, y0 - 1.5),
            f"{score:.2f}",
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
        n_rows, n, figsize=(3.9 * n, 4.4 if n_rows == 1 else 4.0 * n_rows), squeeze=False, facecolor="#f8fafc"
    )
    for r_idx, (row_label, dets) in enumerate(rows):
        for c_idx in range(n):
            ax = axes[r_idx, c_idx]
            info = _draw_scene_detections(
                ax, images[c_idx], objects[c_idx], dets[c_idx], min_score=min_score, iou_threshold=iou_threshold
            )
            ax.set_title(
                f"{info['n_objects']} obj · {info['n_kept']} det ({info['n_duplicates']} dup)",
                fontsize=9.5 if n_rows > 1 else 10.0,
                pad=5 if n_rows > 1 else 6,
            )
            if row_label and c_idx == 0:
                ax.set_ylabel(row_label, fontsize=10.5, fontweight="bold", labelpad=8)

    if n_rows == 1:
        legend_y = 0.93 if title else 0.98
        rect_top = 0.84 if title else 0.89
    else:
        legend_y = 0.945 if title else 0.985
        rect_top = 0.89 if title else 0.93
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


def plot_detections_clear(
    images: torch.Tensor,
    objects: list,
    detections: list,
    *,
    title: str = "",
    min_score: float = 0.3,
    iou_threshold: float = 0.5,
    n: int = 4,
    save_path: Path | str | None = None,
    show: bool = True,
) -> Path | None:
    """Render a standalone row of ``n`` test images with color-coded detection boxes."""
    return plot_detections(
        images, objects, [("", detections)],
        title=title, min_score=min_score, iou_threshold=iou_threshold, n=n, save_path=save_path, show=show,
    )


def plot_detections_vs_baseline(
    images: torch.Tensor,
    objects: list,
    variant_detections: list,
    baseline_detections: list,
    *,
    variant_label: str,
    baseline_label: str = "Baseline",
    title: str = "",
    min_score: float = 0.3,
    iou_threshold: float = 0.5,
    n: int = 4,
    save_path: Path | str | None = None,
    show: bool = True,
) -> Path | None:
    """Render a 2-row visual comparison (Baseline top row, Variant bottom row) on identical scenes."""
    return plot_detections(
        images,
        objects,
        [(baseline_label, baseline_detections), (variant_label, variant_detections)],
        title=title, min_score=min_score, iou_threshold=iou_threshold, n=n, save_path=save_path, show=show,
    )


def _normalize_histories(histories: dict | list) -> dict:
    """Normalize a single epoch list or ``{seed: list}`` mapping into a clean ``{seed: rows}`` dict."""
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
    """Plot mean ± SD curves (and faint individual seeds) for one metric on ``ax``."""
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
    """Plot epoch training curves (clear or overlaid against baseline) with zero legend overlap.

    Args:
        histories: Single training history list or ``{seed: history}`` mapping.
        variant_label: Legend name for the variant curve.
        variant_key: Variant identifier used to choose curve color.
        baseline_histories: Optional baseline history mapping for dashed overlay curves.
        baseline_label: Legend name for the baseline curve.
        metrics: Optional metric keys to plot; inferred from numeric history keys if omitted.
        title: Optional figure super-title.
        save_path: Optional destination image path.
        show: Whether to call ``plt.show()``.

    Returns:
        Saved figure ``Path`` or ``None``.
    """
    by_seed = _normalize_histories(histories)
    if not by_seed:
        raise ValueError("Cannot plot empty training history.")
    base_by_seed = _normalize_histories(baseline_histories) if baseline_histories else {}

    if metrics is None:
        sample_row = next(iter(by_seed.values()))[0]
        skip = {"epoch", "lr", "elapsed_sec"}
        extra_keys = [k for k, v in sample_row.items() if k not in skip and k != "loss" and isinstance(v, (int, float))]
        metrics = ["loss"] + extra_keys

    n_panels = len(metrics)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.2), squeeze=False)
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
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key.replace("_", " "))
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


def plot_training_curves_pair(
    variant_histories: dict | list,
    baseline_histories: dict | list | None = None,
    *,
    variant_label: str,
    variant_key: str | None = None,
    output_dir: Path | str,
    prefix: str,
    metrics: list | None = None,
    show: bool = True,
) -> list:
    """Save and display both clear training curves and baseline-comparison training curves.

    Args:
        variant_histories: Variant histories keyed by seed (or a single history list).
        baseline_histories: Optional baseline histories keyed by seed.
        variant_label: Human-readable display label.
        variant_key: Variant identifier used to pick colors.
        output_dir: Shared artifact directory containing ``figures/``.
        prefix: Output filename stem prefix.
        metrics: Optional subset of epoch metric keys to plot.
        show: Whether to call ``plt.show()``.

    Returns:
        List of saved figure ``Path`` objects.
    """
    figures_dir = Path(output_dir) / "figures"
    saved = []
    clear_path = figures_dir / f"{prefix}_curves_clear.png"
    plot_training_curves(
        variant_histories,
        variant_label=variant_label,
        variant_key=variant_key,
        metrics=metrics,
        title=f"{variant_label} — Training Curves",
        save_path=clear_path,
        show=show,
    )
    saved.append(clear_path)

    if baseline_histories:
        vs_path = figures_dir / f"{prefix}_curves_vs_baseline.png"
        plot_training_curves(
            variant_histories,
            variant_label=variant_label,
            variant_key=variant_key,
            baseline_histories=baseline_histories,
            baseline_label="Baseline",
            metrics=metrics,
            title=f"{variant_label} vs Baseline — Training Curves",
            save_path=vs_path,
            show=show,
        )
        saved.append(vs_path)
    return saved


def _plot_layer_panel(
    ax: plt.Axes,
    v_agg: dict,
    b_agg: dict | None,
    *,
    variant_label: str,
    baseline_label: str,
    v_color: str,
    b_color: str,
) -> None:
    """Plot per-decoder-layer mAP@0.5 progression for scattered and flock splits."""
    max_layers = 3
    for split, ls, marker in (("scattered", "-", "o"), ("flock", "--", "s")):
        if split in v_agg["layer_mAP_no_nms"]:
            v_layer_means = [m for m, _ in v_agg["layer_mAP_no_nms"][split]]
            max_layers = max(max_layers, len(v_layer_means))
            lx = np.arange(1, len(v_layer_means) + 1)
            ax.plot(lx, v_layer_means, color=v_color, linestyle=ls, marker=marker, linewidth=2.1, label=f"{variant_label} · {split}")
        if b_agg and split in b_agg["layer_mAP_no_nms"]:
            b_layer_means = [m for m, _ in b_agg["layer_mAP_no_nms"][split]]
            max_layers = max(max_layers, len(b_layer_means))
            lx = np.arange(1, len(b_layer_means) + 1)
            ax.plot(lx, b_layer_means, color=b_color, linestyle=ls, marker=marker, linewidth=1.8, alpha=0.85, label=f"{baseline_label} · {split}")

    layer_ticks = list(range(1, max_layers + 1))
    ax.set_xticks(layer_ticks, [f"Layer {k}" for k in layer_ticks])
    ax.set_ylim(0, 108)
    ax.set_ylabel("mAP@0.5 (%)")
    ax.set_title("Decoder Layer Progression (no NMS)", fontweight="bold")
    ax.grid(True, alpha=0.25)


def plot_variant_vs_baseline_metrics(
    variant_summaries: list,
    baseline_summaries: list | None = None,
    *,
    variant_label: str,
    variant_key: str | None = None,
    baseline_label: str = "Baseline",
    save_path: Path | str | None = None,
    show: bool = True,
) -> Path | None:
    """Compare multi-seed mAP (no NMS vs NMS@0.7), duplicate rate, and layer progression."""
    v_agg = summarize_seeds(variant_summaries)
    b_agg = summarize_seeds(baseline_summaries) if baseline_summaries else None
    v_color = _variant_color(variant_key or v_agg["variant"])
    b_color = VARIANT_COLORS["baseline"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    splits = ["Scattered", "Flock"]
    map_series = [
        {
            "values": [v_agg["scattered_mAP"][0], v_agg["flock_mAP"][0]],
            "yerr": [v_agg["scattered_mAP"][1], v_agg["flock_mAP"][1]],
            "markers": [v_agg["scattered_mAP_nms07"][0], v_agg["flock_mAP_nms07"][0]],
            "marker_label": "With NMS@0.7",
            "color": v_color,
            "label": f"{variant_label} (no NMS)",
            "bold": True,
        }
    ]
    dup_series = [
        {
            "values": [v_agg["scattered_dup_rate"][0], v_agg["flock_dup_rate"][0]],
            "yerr": [v_agg["scattered_dup_rate"][1], v_agg["flock_dup_rate"][1]],
            "color": v_color,
            "bold": True,
        }
    ]
    if b_agg:
        map_series.insert(
            0,
            {
                "values": [b_agg["scattered_mAP"][0], b_agg["flock_mAP"][0]],
                "yerr": [b_agg["scattered_mAP"][1], b_agg["flock_mAP"][1]],
                "markers": [b_agg["scattered_mAP_nms07"][0], b_agg["flock_mAP_nms07"][0]],
                "color": b_color,
                "alpha": 0.88,
                "label": f"{baseline_label} (no NMS)",
            },
        )
        dup_series.insert(
            0,
            {
                "values": [b_agg["scattered_dup_rate"][0], b_agg["flock_dup_rate"][0]],
                "yerr": [b_agg["scattered_dup_rate"][1], b_agg["flock_dup_rate"][1]],
                "color": b_color,
                "alpha": 0.88,
            },
        )

    plot_grouped_bars(
        axes[0], splits, map_series, ylabel="mAP@0.5 (%)", title="Detection mAP (no NMS vs NMS@0.7)",
        fmt="{:.1f}", offset=2.0, ylim=(0, 114), fontsize=8.5,
    )
    plot_grouped_bars(
        axes[1], splits, dup_series, ylabel="Duplicate fraction (score >= 0.3)", title="Duplicate Rate (lower is better)",
        fmt="{:.2f}", offset=0.015, fontsize=8.5,
    )
    axes[1].set_ylim(0, min(1.05, axes[1].get_ylim()[1]))
    _plot_layer_panel(
        axes[2], v_agg, b_agg,
        variant_label=variant_label, baseline_label=baseline_label, v_color=v_color, b_color=b_color,
    )

    title = (
        f"{variant_label} vs {baseline_label} — Multi-seed Summary (n={v_agg['n_seeds']})"
        if b_agg
        else f"{variant_label} — Multi-seed Summary (n={v_agg['n_seeds']})"
    )
    return finalize_figure(
        fig, [axes[0], axes[2]], title=title, save_path=save_path, show=show,
        ncol=4, legend_y=0.92, rect_top=0.80, fontsize=8.8,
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
    for idx, (mkey, nms_key, title) in enumerate((
        ("scattered_mAP", "scattered_mAP_nms07", "Scattered mAP@0.5 (%)"),
        ("flock_mAP", "flock_mAP_nms07", "Flock mAP@0.5 (%)"),
    )):
        plot_grouped_bars(
            axes[idx],
            labels,
            [{
                "values": [a[mkey][0] for a in aggs],
                "yerr": [a[mkey][1] for a in aggs],
                "markers": [a[nms_key][0] for a in aggs],
                "color": colors,
                "bold": True,
            }],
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
        mlines.Line2D([], [], marker="D", markersize=7, linestyle="none", markerfacecolor="#ffffff", markeredgecolor="#111827", label="Diamond: mAP (NMS@0.7)"),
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


def _plot_split_detections(
    figures_dir: Path,
    *,
    split: str,
    label: str,
    variant: str,
    variant_detections: dict,
    baseline_detections: dict | None,
    test_sets: dict,
    n_visual: int,
    show: bool,
) -> list:
    """Save clear and optional baseline-comparison detection grids for one test split."""
    if split not in variant_detections or split not in test_sets:
        return []

    images, objects = test_sets[split]
    clear_det_path = figures_dir / f"{variant}_detections_{split}_clear.png"
    plot_detections_clear(
        images,
        objects,
        variant_detections[split],
        title=f"{label} — {split.title()} Test Scenes (no NMS, score >= 0.3)",
        n=n_visual,
        save_path=clear_det_path,
        show=show,
    )
    paths = [clear_det_path]

    if baseline_detections and split in baseline_detections:
        vs_det_path = figures_dir / f"{variant}_detections_{split}_vs_baseline.png"
        plot_detections_vs_baseline(
            images,
            objects,
            variant_detections[split],
            baseline_detections[split],
            variant_label=label,
            baseline_label="Baseline",
            title=f"{label} vs Baseline — {split.title()} Test Scenes (no NMS, score >= 0.3)",
            n=n_visual,
            save_path=vs_det_path,
            show=show,
        )
        paths.append(vs_det_path)
    return paths


def plot_method_report(
    output_dir: Path | str,
    *,
    variant: str,
    variant_label: str | None = None,
    variant_histories: dict | list,
    variant_summaries: list,
    test_sets: dict,
    variant_detections: dict | None = None,
    baseline_histories: dict | list | None = None,
    baseline_summaries: list | None = None,
    baseline_detections: dict | None = None,
    n_visual: int = 4,
    show: bool = True,
) -> list:
    """Generate the standard clear + baseline-comparison figures for one Task 7 variant.

    Args:
        output_dir: Shared artifact directory containing ``figures/``.
        variant: Variant slug used for filenames.
        variant_label: Display label for titles and legends (defaults to ``variant``).
        variant_histories: Variant epoch histories keyed by seed.
        variant_summaries: Variant per-seed summary dicts.
        test_sets: Test split dictionary ``{split: (images, objects)}``.
        variant_detections: Optional ``{split: detections}`` from the representative seed.
        baseline_histories: Optional baseline histories for overlay plots.
        baseline_summaries: Optional baseline summaries for metric comparison bars.
        baseline_detections: Optional baseline detections for 2-row visual comparisons.
        n_visual: Number of sample test images plotted per detection figure.
        show: Whether to display figures inline via ``plt.show()``.

    Returns:
        List of generated figure ``Path`` objects.
    """
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    label = variant_label or variant
    saved = list(
        plot_training_curves_pair(
            variant_histories,
            baseline_histories=baseline_histories,
            variant_label=label,
            variant_key=variant,
            output_dir=output_dir,
            prefix=variant,
            show=show,
        )
    )

    if variant_summaries:
        metrics_name = f"{variant}_vs_baseline_metrics.png" if baseline_summaries else f"{variant}_metrics_clear.png"
        metrics_path = figures_dir / metrics_name
        plot_variant_vs_baseline_metrics(
            variant_summaries,
            baseline_summaries=baseline_summaries,
            variant_label=label,
            variant_key=variant,
            save_path=metrics_path,
            show=show,
        )
        saved.append(metrics_path)

    if variant_detections:
        for split in ("scattered", "flock"):
            saved.extend(
                _plot_split_detections(
                    figures_dir,
                    split=split,
                    label=label,
                    variant=variant,
                    variant_detections=variant_detections,
                    baseline_detections=baseline_detections,
                    test_sets=test_sets,
                    n_visual=n_visual,
                    show=show,
                )
            )

    return saved
