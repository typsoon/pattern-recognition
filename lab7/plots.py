"""CPU-safe plotting and detection-classification utilities for Task 7.

Every public plotting function:
1. Saves cleanly to disk (`dpi=150`, `bbox_inches="tight"`) when `save_path` is provided
   and displays inline (`plt.show()`).
2. Places legends outside the axes/image panels so labels never clutter curves, bars, or boxes.
3. Supports both standalone ("clear") views and direct baseline-comparison views.
"""

from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.ops import box_iou

from experiment_utils import summarize_seeds

VARIANT_COLORS = {
    "baseline": "#4b5563",
    "patch_a_dn": "#2563eb",
    "patch_b_iou_loss": "#d97706",
    "patch_c_spatial_refine": "#059669",
}
FALLBACK_COLORS = ("#7c3aed", "#dc2626", "#0891b2", "#db2777", "#65a30d")


def _variant_color(variant, idx=0):
    return VARIANT_COLORS.get(variant, FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])


def save_and_show(fig, save_path=None, *, show=True, close=True, dpi=150):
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


@torch.no_grad()
def classify_detections(det, obj, *, min_score=0.3, iou_threshold=0.5):
    """Classify one image's detections into primary, duplicate, and false_positive.

    Follows the Task 7 card & `average_precision()` convention:
    - Filter detections to `scores >= min_score` and process by descending score.
    - For each detection, check its best-overlapping same-class ground-truth box.
    - If `best_iou >= iou_threshold` and that true object is not yet matched, tag
      `"primary"` and mark the true object matched; if already matched, tag `"duplicate"`.
    - Otherwise tag `"false_positive"`.
    """
    true_boxes = obj[0].detach().cpu().float()
    true_labels = obj[1].detach().cpu().long()
    boxes = det["boxes"].detach().cpu().float()
    scores = det["scores"].detach().cpu().float()
    labels = det["labels"].detach().cpu().long()

    keep = scores >= min_score
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    order = torch.argsort(scores, descending=True)
    boxes, scores, labels = boxes[order], scores[order], labels[order]

    matched = torch.zeros(len(true_boxes), dtype=torch.bool)
    status = []
    n_primary = 0
    n_duplicates = 0
    n_false_positives = 0

    for k in range(len(scores)):
        lbl = int(labels[k])
        same_class = (true_labels == lbl).nonzero(as_tuple=False).flatten()
        if len(same_class) > 0:
            ious = box_iou(boxes[k : k + 1], true_boxes[same_class])[0]
            best_iou, local_idx = ious.max(0)
            true_idx = int(same_class[local_idx])
            if float(best_iou) >= iou_threshold:
                if not matched[true_idx]:
                    matched[true_idx] = True
                    status.append("primary")
                    n_primary += 1
                    continue
                status.append("duplicate")
                n_duplicates += 1
                continue
        status.append("false_positive")
        n_false_positives += 1

    return {
        "boxes": boxes,
        "scores": scores,
        "labels": labels,
        "status": status,
        "n_objects": len(true_boxes),
        "n_kept": len(scores),
        "n_primary": n_primary,
        "n_duplicates": n_duplicates,
        "n_false_positives": n_false_positives,
    }


def _detection_legend_handles():
    return [
        mpatches.Patch(edgecolor="#ffffff", facecolor="none", linestyle="--", linewidth=1.3, label="True box"),
        mpatches.Patch(edgecolor="#22c55e", facecolor="none", linewidth=1.8, label="Primary match"),
        mpatches.Patch(edgecolor="#ef4444", facecolor="none", linewidth=1.8, label="Duplicate box"),
        mpatches.Patch(edgecolor="#f97316", facecolor="none", linestyle=":", linewidth=1.6, label="False positive"),
    ]


def _draw_scene_detections(ax, image, obj, det, *, min_score=0.3, iou_threshold=0.5):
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


def _finalize_detection_figure(fig, title, *, legend_y_titled, legend_y_plain, rect_titled, rect_plain):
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
    images,
    objects,
    detections,
    *,
    title="",
    min_score=0.3,
    iou_threshold=0.5,
    n=4,
    save_path=None,
    show=True,
):
    """Render a standalone row of `n` test images with color-coded primary/duplicate/FP boxes."""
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
    images,
    objects,
    variant_detections,
    baseline_detections,
    *,
    variant_label,
    baseline_label="Baseline",
    title="",
    min_score=0.3,
    iou_threshold=0.5,
    n=4,
    save_path=None,
    show=True,
):
    """Render a 2-row visual comparison (Baseline top row, Variant bottom row) on identical scenes."""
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


def _normalize_histories(histories):
    if isinstance(histories, list):
        return {0: histories} if histories else {}
    if isinstance(histories, dict):
        return {seed: rows for seed, rows in histories.items() if rows}
    raise TypeError("histories must be a list of epoch dicts or a {seed: list[dict]} mapping.")


def _plot_curve_family(ax, by_seed, key, *, color, label, linestyle="-", show_seeds=True):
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
    histories,
    *,
    variant_label="Variant",
    variant_key=None,
    baseline_histories=None,
    baseline_label="Baseline",
    metrics=None,
    title=None,
    save_path=None,
    show=True,
):
    """Plot epoch training curves (clear or overlaid against baseline) with zero legend overlap."""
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
    variant_histories,
    baseline_histories=None,
    *,
    variant_label,
    variant_key=None,
    output_dir,
    prefix,
    metrics=None,
    show=True,
):
    """Save and display both clear training curves and baseline-comparison training curves."""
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


def plot_variant_vs_baseline_metrics(
    variant_summaries,
    baseline_summaries=None,
    *,
    variant_label,
    variant_key=None,
    baseline_label="Baseline",
    save_path=None,
    show=True,
):
    """Compare multi-seed mAP (no NMS vs NMS@0.7), duplicate rate, and layer progression."""
    v_agg = summarize_seeds(variant_summaries)
    b_agg = summarize_seeds(baseline_summaries) if baseline_summaries else None
    v_color = _variant_color(variant_key or v_agg["variant"])
    b_color = VARIANT_COLORS["baseline"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    splits = ("scattered", "flock")
    x = np.arange(len(splits))

    # Panel 1: mAP@0.5 (bars show evaluate() without NMS; diamond markers expose the NMS@0.7 gap)
    ax = axes[0]
    width = 0.34 if b_agg else 0.45
    if b_agg:
        b_means = [b_agg["scattered_mAP"][0], b_agg["flock_mAP"][0]]
        b_stds = [b_agg["scattered_mAP"][1], b_agg["flock_mAP"][1]]
        b_nms = [b_agg["scattered_mAP_nms07"][0], b_agg["flock_mAP_nms07"][0]]
        bars_b = ax.bar(x - width / 2, b_means, width, yerr=b_stds, capsize=4, color=b_color, alpha=0.88, label=f"{baseline_label} (no NMS)")
        ax.scatter(x - width / 2, b_nms, marker="D", s=46, facecolor="#ffffff", edgecolor="#111827", linewidth=1.4, zorder=5, label="With NMS@0.7")
        for bar, val, sd, nms_val in zip(bars_b, b_means, b_stds, b_nms):
            ax.text(bar.get_x() + bar.get_width() / 2, max(val + sd, nms_val) + 2.0, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5)
        v_pos = x + width / 2
    else:
        v_pos = x

    v_means = [v_agg["scattered_mAP"][0], v_agg["flock_mAP"][0]]
    v_stds = [v_agg["scattered_mAP"][1], v_agg["flock_mAP"][1]]
    v_nms = [v_agg["scattered_mAP_nms07"][0], v_agg["flock_mAP_nms07"][0]]
    bars_v = ax.bar(v_pos, v_means, width, yerr=v_stds, capsize=4, color=v_color, alpha=0.9, label=f"{variant_label} (no NMS)")
    ax.scatter(v_pos, v_nms, marker="D", s=46, facecolor="#ffffff", edgecolor="#111827", linewidth=1.4, zorder=5, label="With NMS@0.7" if not b_agg else None)
    for bar, val, sd, nms_val in zip(bars_v, v_means, v_stds, v_nms):
        ax.text(bar.get_x() + bar.get_width() / 2, max(val + sd, nms_val) + 2.0, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x, ["Scattered", "Flock"])
    ax.set_ylim(0, 114)
    ax.set_ylabel("mAP@0.5 (%)")
    ax.set_title("Detection mAP (no NMS vs NMS@0.7)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Duplicate rate at score >= 0.3
    ax = axes[1]
    if b_agg:
        b_dups = [b_agg["scattered_dup_rate"][0], b_agg["flock_dup_rate"][0]]
        b_dup_sd = [b_agg["scattered_dup_rate"][1], b_agg["flock_dup_rate"][1]]
        bars_b2 = ax.bar(x - width / 2, b_dups, width, yerr=b_dup_sd, capsize=4, color=b_color, alpha=0.88)
        for bar, val, sd in zip(bars_b2, b_dups, b_dup_sd):
            ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)
    v_dups = [v_agg["scattered_dup_rate"][0], v_agg["flock_dup_rate"][0]]
    v_dup_sd = [v_agg["scattered_dup_rate"][1], v_agg["flock_dup_rate"][1]]
    bars_v2 = ax.bar(v_pos, v_dups, width, yerr=v_dup_sd, capsize=4, color=v_color, alpha=0.9)
    for bar, val, sd in zip(bars_v2, v_dups, v_dup_sd):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    max_dup = max([0.25] + [d + s for d, s in zip(v_dups, v_dup_sd)] + ([d + s for d, s in zip(b_dups, b_dup_sd)] if b_agg else []))
    ax.set_xticks(x, ["Scattered", "Flock"])
    ax.set_ylim(0, min(1.05, max_dup * 1.28))
    ax.set_ylabel("Duplicate fraction (score >= 0.3)")
    ax.set_title("Duplicate Rate (lower is better)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Layer-by-layer mAP progression (no NMS)
    ax = axes[2]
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

    # Gather unique legend handles outside above all 3 panels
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


def plot_all_variants_comparison(
    summaries_by_variant,
    *,
    baseline_key="baseline",
    save_path=None,
    show=True,
):
    """Compare all available Task 7 variants side by side (mAP, NMS gap, and duplicate rate)."""
    if not summaries_by_variant:
        raise ValueError("No summaries provided for cross-variant comparison.")

    ordered = []
    if baseline_key in summaries_by_variant:
        ordered.append(baseline_key)
    for key in sorted(summaries_by_variant):
        if key != baseline_key:
            ordered.append(key)

    aggs = [summarize_seeds(summaries_by_variant[k]) for k in ordered]
    colors = [_variant_color(k, idx) for idx, k in enumerate(ordered)]
    x = np.arange(len(ordered))
    labels = [f"{a['variant']}\n(n={a['n_seeds']})" for a in aggs]

    fig, axes = plt.subplots(1, 3, figsize=(max(14.5, 3.6 * len(ordered)), 5.0))

    # Panel 1 & 2: Scattered and Flock mAP
    for p_idx, (metric_key, nms_key, title) in enumerate(
        (
            ("scattered_mAP", "scattered_mAP_nms07", "Scattered mAP@0.5 (%)"),
            ("flock_mAP", "flock_mAP_nms07", "Flock mAP@0.5 (%)"),
        )
    ):
        ax = axes[p_idx]
        means = [a[metric_key][0] for a in aggs]
        stds = [a[metric_key][1] for a in aggs]
        nms_means = [a[nms_key][0] for a in aggs]
        bars = ax.bar(x, means, width=0.55, yerr=stds, capsize=4, color=colors, alpha=0.9, label="Evaluate (no NMS)")
        ax.scatter(
            x,
            nms_means,
            marker="D",
            s=48,
            facecolor="#ffffff",
            edgecolor="#111827",
            linewidth=1.5,
            zorder=5,
            label="With NMS@0.7",
        )
        for bar, val, sd, nms_val in zip(bars, means, stds, nms_means):
            top = max(val + sd, nms_val)
            ax.text(bar.get_x() + bar.get_width() / 2, top + 2.0, f"{val:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.set_xticks(x, labels, rotation=15, ha="right")
        ax.set_ylim(0, 114)
        ax.set_ylabel("mAP@0.5 (%)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    # Panel 3: Duplicate rates
    ax = axes[2]
    w = 0.35
    s_dups = [a["scattered_dup_rate"][0] for a in aggs]
    f_dups = [a["flock_dup_rate"][0] for a in aggs]
    b1 = ax.bar(x - w / 2, s_dups, width=w, color="#0ea5e9", alpha=0.9, label="Scattered dup@0.3")
    b2 = ax.bar(x + w / 2, f_dups, width=w, color="#f43f5e", alpha=0.9, label="Flock dup@0.3")
    for bar, val in zip(b1, s_dups):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(b2, f_dups):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    max_d = max([0.25] + s_dups + f_dups)
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0, min(1.05, max_d * 1.28))
    ax.set_ylabel("Duplicate fraction (score >= 0.3)")
    ax.set_title("Duplicate Rate at >= 0.3", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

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


def plot_method_report(
    output_dir,
    *,
    variant,
    variant_label=None,
    variant_histories,
    variant_summaries,
    test_sets,
    variant_detections=None,
    baseline_histories=None,
    baseline_summaries=None,
    baseline_detections=None,
    n_visual=4,
    show=True,
):
    """Generate the standard clear + baseline-comparison figures for one Task 7 variant."""
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    label = variant_label or variant
    saved = []

    saved.extend(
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
            if split not in variant_detections or split not in test_sets:
                continue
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
            saved.append(clear_det_path)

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
                saved.append(vs_det_path)

    return saved
