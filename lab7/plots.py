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
from torchvision.ops import box_iou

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


@torch.no_grad()
def classify_detections(
    det: dict,
    obj: tuple,
    *,
    min_score: float = 0.3,
    iou_threshold: float = 0.5,
) -> dict:
    """Classify one image's detections into primary, duplicate, and false_positive.

    Follows the Task 7 card & ``average_precision()`` convention:
    - Filter detections to ``scores >= min_score`` and process by descending score.
    - Check each detection against same-class ground-truth boxes.
    - Tag the highest-scoring match (``IoU >= iou_threshold``) as ``"primary"``,
      subsequent hits on an already-matched object as ``"duplicate"``, and misses as
      ``"false_positive"``.

    Args:
        det: Single-image detection dictionary with ``boxes``, ``scores``, and ``labels``.
        obj: Single-image ground-truth ``(boxes, labels)`` tuple.
        min_score: Confidence threshold below which predictions are ignored.
        iou_threshold: IoU cutoff required to associate a prediction with a ground-truth box.

    Returns:
        Dictionary with filtered/sorted tensors, ``status`` tags, ``source_indices``,
        ``matched_gt_indices``, ``matched_ious``, and category counts.
    """
    true_boxes = obj[0].detach().cpu().float()
    true_labels = obj[1].detach().cpu().long()
    boxes = det["boxes"].detach().cpu().float()
    scores = det["scores"].detach().cpu().float()
    labels = det["labels"].detach().cpu().long()

    keep = scores >= min_score
    source_indices = keep.nonzero(as_tuple=False).flatten()
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    order = torch.argsort(scores, descending=True)
    source_indices = source_indices[order]
    boxes, scores, labels = boxes[order], scores[order], labels[order]

    matched = torch.zeros(len(true_boxes), dtype=torch.bool)
    status = []
    matched_gt_indices = []
    matched_ious = []
    n_primary = 0
    n_duplicates = 0
    n_false_positives = 0

    for k in range(len(scores)):
        lbl = int(labels[k])
        same_class = (true_labels == lbl).nonzero(as_tuple=False).flatten()
        if len(same_class) == 0:
            status.append("false_positive")
            matched_gt_indices.append(-1)
            matched_ious.append(0.0)
            n_false_positives += 1
            continue

        ious = box_iou(boxes[k : k + 1], true_boxes[same_class])[0]
        best_iou, local_idx = ious.max(0)
        iou_val = float(best_iou)
        if iou_val < iou_threshold:
            status.append("false_positive")
            matched_gt_indices.append(-1)
            matched_ious.append(iou_val)
            n_false_positives += 1
            continue

        true_idx = int(same_class[local_idx])
        matched_gt_indices.append(true_idx)
        matched_ious.append(iou_val)
        if not matched[true_idx]:
            matched[true_idx] = True
            status.append("primary")
            n_primary += 1
        else:
            status.append("duplicate")
            n_duplicates += 1

    return {
        "boxes": boxes,
        "scores": scores,
        "labels": labels,
        "source_indices": source_indices,
        "status": status,
        "matched_gt_indices": matched_gt_indices,
        "matched_ious": matched_ious,
        "n_objects": len(true_boxes),
        "n_kept": len(scores),
        "n_primary": n_primary,
        "n_duplicates": n_duplicates,
        "n_false_positives": n_false_positives,
    }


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


def _finalize_detection_figure(
    fig: plt.Figure,
    title: str,
    *,
    legend_y_titled: float,
    legend_y_plain: float,
    rect_titled: tuple,
    rect_plain: tuple,
) -> None:
    """Place a high-contrast legend strip cleanly above image panels so boxes never get occluded."""
    leg = fig.legend(
        handles=_detection_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y_titled if title else legend_y_plain),
        ncol=4,
        frameon=True,
        facecolor="#1e293b",  # Dark strip keeps the white dashed "True box" indicator legible.
        edgecolor="none",
        fontsize=9,
    )
    for txt in leg.get_texts():
        txt.set_color("#f8fafc")

    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=rect_titled)
    else:
        fig.tight_layout(rect=rect_plain)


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
    """Render a standalone row of ``n`` test images with color-coded detection boxes.

    Args:
        images: Image batch tensor ``(N, 3, H, W)``.
        objects: List of ground-truth ``(boxes, labels)`` tuples.
        detections: List of per-image detection dictionaries.
        title: Optional figure super-title.
        min_score: Confidence threshold used for display/classification.
        iou_threshold: IoU match threshold used for primary vs duplicate tagging.
        n: Maximum number of scenes to render horizontally.
        save_path: Optional output image path.
        show: Whether to call ``plt.show()``.

    Returns:
        Saved figure ``Path`` or ``None``.
    """
    n = min(n, len(images), len(objects), len(detections))
    fig, axes = plt.subplots(1, n, figsize=(3.9 * n, 4.4), squeeze=False, facecolor="#f8fafc")
    for idx in range(n):
        ax = axes[0, idx]
        info = _draw_scene_detections(
            ax, images[idx], objects[idx], detections[idx], min_score=min_score, iou_threshold=iou_threshold
        )
        ax.set_title(
            f"{info['n_objects']} obj · {info['n_kept']} det ({info['n_duplicates']} dup)",
            fontsize=10,
            pad=6,
        )

    _finalize_detection_figure(
        fig,
        title,
        legend_y_titled=0.93,
        legend_y_plain=0.98,
        rect_titled=(0, 0, 1, 0.84),
        rect_plain=(0, 0, 1, 0.89),
    )
    return save_and_show(fig, save_path, show=show)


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
    """Render a 2-row visual comparison (Baseline top row, Variant bottom row) on identical scenes.

    Args:
        images: Image batch tensor ``(N, 3, H, W)``.
        objects: List of ground-truth ``(boxes, labels)`` tuples.
        variant_detections: Variant model detections matching ``images``.
        baseline_detections: Baseline model detections matching ``images``.
        variant_label: Row label for the variant model.
        baseline_label: Row label for the baseline model.
        title: Optional figure super-title.
        min_score: Confidence threshold used for display/classification.
        iou_threshold: IoU match threshold used for primary vs duplicate tagging.
        n: Number of scenes rendered side-by-side.
        save_path: Optional output image path.
        show: Whether to call ``plt.show()``.

    Returns:
        Saved figure ``Path`` or ``None``.
    """
    n = min(n, len(images), len(objects), len(variant_detections), len(baseline_detections))
    fig, axes = plt.subplots(2, n, figsize=(3.9 * n, 8.0), squeeze=False, facecolor="#f8fafc")
    rows = [
        (baseline_label, baseline_detections),
        (variant_label, variant_detections),
    ]
    for r_idx, (row_label, dets) in enumerate(rows):
        for c_idx in range(n):
            ax = axes[r_idx, c_idx]
            info = _draw_scene_detections(
                ax, images[c_idx], objects[c_idx], dets[c_idx], min_score=min_score, iou_threshold=iou_threshold
            )
            ax.set_title(
                f"{info['n_objects']} obj · {info['n_kept']} det ({info['n_duplicates']} dup)",
                fontsize=9.5,
                pad=5,
            )
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=10.5, fontweight="bold", labelpad=8)

    _finalize_detection_figure(
        fig,
        title,
        legend_y_titled=0.945,
        legend_y_plain=0.985,
        rect_titled=(0, 0, 1, 0.89),
        rect_plain=(0, 0, 1, 0.93),
    )
    return save_and_show(fig, save_path, show=show)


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

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if len(by_seed) > 1:
        handles.append(mlines.Line2D([], [], color=v_color, alpha=0.35, linewidth=1.2, label="Individual seeds"))
        labels.append("Individual seeds")

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92 if title else 0.98),
        ncol=len(labels),
        frameon=False,
        fontsize=9.5,
    )
    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=(0, 0, 1, 0.83))
    else:
        fig.tight_layout(rect=(0, 0, 1, 0.88))
    return save_and_show(fig, save_path, show=show)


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


def _plot_map_panel(
    ax: plt.Axes,
    v_agg: dict,
    b_agg: dict | None,
    *,
    variant_label: str,
    baseline_label: str,
    v_color: str,
    b_color: str,
) -> tuple:
    """Plot mAP@0.5 bars (no NMS) overlaid with NMS@0.7 diamond markers on ``ax``."""
    x = np.arange(2)
    width = 0.34 if b_agg else 0.45
    if b_agg:
        b_means = [b_agg["scattered_mAP"][0], b_agg["flock_mAP"][0]]
        b_stds = [b_agg["scattered_mAP"][1], b_agg["flock_mAP"][1]]
        b_nms = [b_agg["scattered_mAP_nms07"][0], b_agg["flock_mAP_nms07"][0]]
        bars_b = ax.bar(
            x - width / 2, b_means, width, yerr=b_stds, capsize=4, color=b_color, alpha=0.88,
            label=f"{baseline_label} (no NMS)",
        )
        ax.scatter(
            x - width / 2, b_nms, marker="D", s=46, facecolor="#ffffff",
            edgecolor="#111827", linewidth=1.4, zorder=5, label="With NMS@0.7",
        )
        label_bars(
            ax,
            bars_b,
            [max(val + sd, nms_val) for val, sd, nms_val in zip(b_means, b_stds, b_nms)],
            b_means,
            fmt="{:.1f}",
            offset=2.0,
            fontsize=8.5,
        )
        v_pos = x + width / 2
    else:
        v_pos = x

    v_means = [v_agg["scattered_mAP"][0], v_agg["flock_mAP"][0]]
    v_stds = [v_agg["scattered_mAP"][1], v_agg["flock_mAP"][1]]
    v_nms = [v_agg["scattered_mAP_nms07"][0], v_agg["flock_mAP_nms07"][0]]
    bars_v = ax.bar(
        v_pos, v_means, width, yerr=v_stds, capsize=4, color=v_color, alpha=0.9,
        label=f"{variant_label} (no NMS)",
    )
    ax.scatter(
        v_pos, v_nms, marker="D", s=46, facecolor="#ffffff",
        edgecolor="#111827", linewidth=1.4, zorder=5, label="With NMS@0.7" if not b_agg else None,
    )
    label_bars(
        ax,
        bars_v,
        [max(val + sd, nms_val) for val, sd, nms_val in zip(v_means, v_stds, v_nms)],
        v_means,
        fmt="{:.1f}",
        offset=2.0,
        fontsize=8.5,
        bold=True,
    )

    ax.set_xticks(x, ["Scattered", "Flock"])
    ax.set_ylim(0, 114)
    ax.set_ylabel("mAP@0.5 (%)")
    ax.set_title("Detection mAP (no NMS vs NMS@0.7)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    return x, width, v_pos


def _plot_duplicate_panel(
    ax: plt.Axes,
    v_agg: dict,
    b_agg: dict | None,
    *,
    x: np.ndarray,
    width: float,
    v_pos: np.ndarray,
    v_color: str,
    b_color: str,
) -> None:
    """Plot duplicate rates at ``score >= 0.3`` for variant and optional baseline."""
    b_dups, b_dup_sd = [], []
    if b_agg:
        b_dups = [b_agg["scattered_dup_rate"][0], b_agg["flock_dup_rate"][0]]
        b_dup_sd = [b_agg["scattered_dup_rate"][1], b_agg["flock_dup_rate"][1]]
        bars_b = ax.bar(x - width / 2, b_dups, width, yerr=b_dup_sd, capsize=4, color=b_color, alpha=0.88)
        label_bars(
            ax, bars_b, [d + s for d, s in zip(b_dups, b_dup_sd)], b_dups,
            fmt="{:.2f}", offset=0.015, fontsize=8.5,
        )

    v_dups = [v_agg["scattered_dup_rate"][0], v_agg["flock_dup_rate"][0]]
    v_dup_sd = [v_agg["scattered_dup_rate"][1], v_agg["flock_dup_rate"][1]]
    bars_v = ax.bar(v_pos, v_dups, width, yerr=v_dup_sd, capsize=4, color=v_color, alpha=0.9)
    label_bars(
        ax, bars_v, [d + s for d, s in zip(v_dups, v_dup_sd)], v_dups,
        fmt="{:.2f}", offset=0.015, fontsize=8.5, bold=True,
    )

    max_dup = max([0.25] + [d + s for d, s in zip(v_dups, v_dup_sd)] + [d + s for d, s in zip(b_dups, b_dup_sd)])
    ax.set_xticks(x, ["Scattered", "Flock"])
    ax.set_ylim(0, min(1.05, max_dup * 1.28))
    ax.set_ylabel("Duplicate fraction (score >= 0.3)")
    ax.set_title("Duplicate Rate (lower is better)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)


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
    """Compare multi-seed mAP (no NMS vs NMS@0.7), duplicate rate, and layer progression.

    Args:
        variant_summaries: Non-empty list of per-seed summary dicts for the variant.
        baseline_summaries: Optional list of per-seed baseline summary dicts.
        variant_label: Display name shown in titles and legends.
        variant_key: Variant identifier used for color selection.
        baseline_label: Display name for the baseline reference.
        save_path: Optional destination image path.
        show: Whether to call ``plt.show()``.

    Returns:
        Saved figure ``Path`` or ``None``.
    """
    v_agg = summarize_seeds(variant_summaries)
    b_agg = summarize_seeds(baseline_summaries) if baseline_summaries else None
    v_color = _variant_color(variant_key or v_agg["variant"])
    b_color = VARIANT_COLORS["baseline"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    x, width, v_pos = _plot_map_panel(
        axes[0],
        v_agg,
        b_agg,
        variant_label=variant_label,
        baseline_label=baseline_label,
        v_color=v_color,
        b_color=b_color,
    )
    _plot_duplicate_panel(
        axes[1],
        v_agg,
        b_agg,
        x=x,
        width=width,
        v_pos=v_pos,
        v_color=v_color,
        b_color=b_color,
    )
    _plot_layer_panel(
        axes[2],
        v_agg,
        b_agg,
        variant_label=variant_label,
        baseline_label=baseline_label,
        v_color=v_color,
        b_color=b_color,
    )

    seen = set()
    legend_handles = []
    for axis in (axes[0], axes[2]):
        for handle, lbl in zip(*axis.get_legend_handles_labels()):
            if lbl and lbl not in seen:
                seen.add(lbl)
                legend_handles.append(handle)
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=min(4, len(legend_handles)),
        frameon=False,
        fontsize=8.8,
    )
    title = (
        f"{variant_label} vs {baseline_label} — Multi-seed Summary (n={v_agg['n_seeds']})"
        if b_agg
        else f"{variant_label} — Multi-seed Summary (n={v_agg['n_seeds']})"
    )
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    return save_and_show(fig, save_path, show=show)


def _plot_comparison_map_panel(
    ax: plt.Axes,
    aggs: list,
    *,
    metric_key: str,
    nms_key: str,
    title: str,
    x: np.ndarray,
    labels: list,
    colors: list,
) -> None:
    """Plot cross-variant mAP@0.5 bars (no NMS) and NMS@0.7 markers for one split."""
    means = [a[metric_key][0] for a in aggs]
    stds = [a[metric_key][1] for a in aggs]
    nms_means = [a[nms_key][0] for a in aggs]
    bars = ax.bar(x, means, width=0.55, yerr=stds, capsize=4, color=colors, alpha=0.9)
    ax.scatter(x, nms_means, marker="D", s=48, facecolor="#ffffff", edgecolor="#111827", linewidth=1.5, zorder=5)
    label_bars(
        ax,
        bars,
        [max(val + sd, nms_val) for val, sd, nms_val in zip(means, stds, nms_means)],
        means,
        fmt="{:.1f}",
        offset=2.0,
        fontsize=8.8,
        bold=True,
    )
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0, 114)
    ax.set_ylabel("mAP@0.5 (%)")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)


def _plot_comparison_dup_panel(ax: plt.Axes, aggs: list, *, x: np.ndarray, labels: list) -> None:
    """Plot cross-variant duplicate rate bars for scattered and flock splits."""
    w = 0.35
    s_dups = [a["scattered_dup_rate"][0] for a in aggs]
    f_dups = [a["flock_dup_rate"][0] for a in aggs]
    b1 = ax.bar(x - w / 2, s_dups, width=w, color="#0ea5e9", alpha=0.9)
    b2 = ax.bar(x + w / 2, f_dups, width=w, color="#f43f5e", alpha=0.9)
    label_bars(ax, b1, s_dups, s_dups, fmt="{:.2f}", offset=0.012, fontsize=8.0)
    label_bars(ax, b2, f_dups, f_dups, fmt="{:.2f}", offset=0.012, fontsize=8.0)
    max_d = max([0.25] + s_dups + f_dups)
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0, min(1.05, max_d * 1.28))
    ax.set_ylabel("Duplicate fraction (score >= 0.3)")
    ax.set_title("Duplicate Rate at >= 0.3", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)


def plot_all_variants_comparison(
    summaries_by_variant: dict,
    *,
    baseline_key: str = "baseline",
    save_path: Path | str | None = None,
    show: bool = True,
) -> Path | None:
    """Compare all available Task 7 variants side by side (mAP, NMS gap, and duplicate rate).

    Args:
        summaries_by_variant: Mapping ``{variant: list[summary_dict]}``.
        baseline_key: Key placed first in the bar chart when present.
        save_path: Optional output image path.
        show: Whether to call ``plt.show()``.

    Returns:
        Saved figure ``Path`` or ``None``.
    """
    if not summaries_by_variant:
        raise ValueError("No summaries provided for cross-variant comparison.")

    ordered = order_variants(summaries_by_variant, baseline_key=baseline_key)

    aggs = [summarize_seeds(summaries_by_variant[k]) for k in ordered]
    colors = [_variant_color(k, idx) for idx, k in enumerate(ordered)]
    x = np.arange(len(ordered))
    labels = [f"{a['variant']}\n(n={a['n_seeds']})" for a in aggs]

    fig, axes = plt.subplots(1, 3, figsize=(max(14.5, 3.6 * len(ordered)), 5.0))
    _plot_comparison_map_panel(
        axes[0], aggs, metric_key="scattered_mAP", nms_key="scattered_mAP_nms07",
        title="Scattered mAP@0.5 (%)", x=x, labels=labels, colors=colors,
    )
    _plot_comparison_map_panel(
        axes[1], aggs, metric_key="flock_mAP", nms_key="flock_mAP_nms07",
        title="Flock mAP@0.5 (%)", x=x, labels=labels, colors=colors,
    )
    _plot_comparison_dup_panel(axes[2], aggs, x=x, labels=labels)

    legend_handles = [
        mpatches.Patch(color="#4b5563", label="Bars: mAP (no NMS, mean ± SD)"),
        mlines.Line2D([], [], marker="D", markersize=7, linestyle="none", markerfacecolor="#ffffff", markeredgecolor="#111827", label="Diamond: mAP (NMS@0.7)"),
        mpatches.Patch(color="#0ea5e9", label="Scattered dup@0.3"),
        mpatches.Patch(color="#f43f5e", label="Flock dup@0.3"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Task 7 — Cross-Variant Comparison (mAP@0.5 & Duplicate Suppression)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    return save_and_show(fig, save_path, show=show)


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
