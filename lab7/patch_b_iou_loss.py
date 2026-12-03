"""Part 2, Person B — IoU-Aware Classification Loss and Matching Cost (`patch_b_iou_loss`).

Replaces the `C+1`-way softmax cross-entropy head/loss with:
1. Independent `C`-class sigmoid classification logits initialized with a sparse
   focal prior bias (`prior_prob = 0.01`).
2. Varifocal Loss (VFL) where matched positives take continuous localization quality
   targets `y_c = IoU(pred_box, true_box)` and unmatched/duplicate queries are
   penalized toward `0` independently of any background class logit.
3. Aligned binary focal + L1 + GIoU Hungarian matching cost.
4. Matching `custom_detect(...)` scoring via `logits.float().sigmoid().max(-1)`
   (strictly <= 1 detection per query, zero cross-query post-processing).
5. Post-run calibration diagnostics measuring score-vs-IoU Pearson correlation `r`
   and Primary vs. Duplicate confidence separation against the baseline.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms, box_iou, generalized_box_iou

from checkpointing import load_eval_model
from common import C, SIZE, corners, device, load_datasets
from evaluation import batched_forward, detect as baseline_detect, summarize_detections
from experiment_utils import atomic_json_save
from network import TinyDETR
from plots import VARIANT_COLORS, finalize_figure, plot_grouped_bars
from runner import run_variant_experiment

VARIANT = "patch_b_iou_loss"
VARIANT_LABEL = "Patch B (IoU-Aware VFL)"
DEFAULT_CONFIG = {
    "d": 128,
    "n_queries": 40,
    "n_encoder": 3,
    "n_decoder": 3,
    "prior_prob": 0.01,
    "loss_type": "vfl_iou_aware",
    "alpha": 0.75,
    "gamma": 2.0,
    "w_cls": 2.0,
    "w_l1": 5.0,
    "w_giou": 2.0,
    "match_w_cls": 2.0,
    "match_alpha": 0.25,
    "match_gamma": 2.0,
}


def build_model(
    d: int = DEFAULT_CONFIG["d"],
    n_queries: int = DEFAULT_CONFIG["n_queries"],
    prior_prob: float = DEFAULT_CONFIG["prior_prob"],
) -> nn.Module:
    """Construct TinyDETR with C independent sigmoid logits initialized at a low foreground prior.

    Args:
        d: Transformer hidden dimension.
        n_queries: Number of decoder object queries.
        prior_prob: Initial sigmoid foreground probability set on classification biases.

    Returns:
        Initialized ``TinyDETR`` instance whose final head outputs ``(B, Q, C)`` logits.
    """
    model = TinyDETR(d=d, n_queries=n_queries)
    # Drop the explicit C+1 "no object" logit so each class can be suppressed independently via sigmoid.
    model.class_head = nn.Linear(d, C)
    # Start biases near -4.595 so epoch-1 sigmoid probs (~0.01) avoid an immediate background loss spike.
    prior_bias = -math.log((1.0 - prior_prob) / prior_prob)
    nn.init.constant_(model.class_head.bias, prior_bias)
    return model


def _sigmoid_focal_cost(
    probs: torch.Tensor,
    labels: torch.Tensor,
    *,
    alpha: float,
    gamma: float,
) -> torch.Tensor:
    """Compute relative binary focal classification cost ``(pos_cost - neg_cost)`` for matching.

    Args:
        probs: Clamped sigmoid probabilities of shape ``(B * Q, C)`` in fp32.
        labels: Concatenated ground-truth class indices of shape ``(N_obj,)``.
        alpha: Focal balancing factor between positive and negative terms.
        gamma: Focusing exponent downweighting well-classified negatives.

    Returns:
        Classification cost matrix of shape ``(B * Q, N_obj)``.
    """
    pos_cost = alpha * ((1.0 - probs) ** gamma) * (-torch.log(probs))
    neg_cost = (1.0 - alpha) * (probs ** gamma) * (-torch.log(1.0 - probs))
    return (pos_cost - neg_cost)[:, labels]


@torch.no_grad()
def iou_aware_match(
    logits: torch.Tensor,
    boxes: torch.Tensor,
    targets: list,
    *,
    w_class: float = 2.0,
    w_l1: float = 5.0,
    w_giou: float = 2.0,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> list:
    """Perform Hungarian matching using binary focal cost aligned with sigmoid inference.

    Args:
        logits: Layer classification logits of shape ``(B, Q, C)``.
        boxes: Layer predicted boxes ``(cx, cy, w, h)`` of shape ``(B, Q, 4)``.
        targets: Batch list of ``(labels, true_boxes)`` tuples.
        w_class: Weight applied to binary focal classification cost.
        w_l1: Weight applied to L1 coordinate distance cost.
        w_giou: Weight applied to negative GIoU cost.
        alpha: Matching focal balance parameter.
        gamma: Matching focal modulating exponent.

    Returns:
        Three 1D index tensors ``[image_idx, query_idx, object_idx]`` on ``device``.
    """
    labels = torch.cat([t[0] for t in targets])
    true_boxes = torch.cat([t[1] for t in targets])
    if len(labels) == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return [empty, empty.clone(), empty.clone()]

    # Cast logits and boxes to fp32 before sigmoid/cdist/GIoU to avoid fp16 underflow or NaN costs.
    probs = logits.float().flatten(0, 1).sigmoid().clamp(1e-6, 1.0 - 1e-6)
    pred_boxes = boxes.float().flatten(0, 1)
    cost = (
        w_class * _sigmoid_focal_cost(probs, labels, alpha=alpha, gamma=gamma)
        + w_l1 * torch.cdist(pred_boxes, true_boxes, p=1)
        - w_giou * generalized_box_iou(corners(pred_boxes), corners(true_boxes))
    )
    cost = torch.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=-1e6).view(*logits.shape[:2], -1).cpu()

    image_idx, query_idx, object_idx = [], [], []
    offset = 0
    for i, image_cost in enumerate(cost.split([len(t[0]) for t in targets], -1)):
        if image_cost.shape[-1] == 0:
            continue
        query, obj = linear_sum_assignment(image_cost[i].numpy())
        image_idx.append(torch.full((len(query),), i, dtype=torch.long))
        query_idx.append(torch.as_tensor(query, dtype=torch.long))
        object_idx.append(torch.as_tensor(obj, dtype=torch.long) + offset)
        offset += image_cost.shape[-1]

    return [torch.cat(x).to(device) for x in (image_idx, query_idx, object_idx)]


def _vfl_classification_loss(
    logits: torch.Tensor,
    image_idx: torch.Tensor,
    query_idx: torch.Tensor,
    target_labels: torch.Tensor,
    matched_ious: torch.Tensor,
    *,
    alpha: float,
    gamma: float,
    num_boxes: int,
) -> torch.Tensor:
    """Compute IoU-aware Varifocal Loss (VFL) over all ``B * Q * C`` sigmoid logits.

    Args:
        logits: Layer logits of shape ``(B, Q, C)`` in fp32.
        image_idx: Matched batch indices.
        query_idx: Matched query indices.
        target_labels: Matched ground-truth class labels.
        matched_ious: Detached IoU quality targets in ``[0, 1]`` for matched pairs.
        alpha: Negative focal scale coefficient.
        gamma: Negative focal exponent suppressing easy background predictions.
        num_boxes: Positive object denominator keeping sparse scenes properly scaled.

    Returns:
        Scalar normalized VFL classification loss.
    """
    target_score = torch.zeros_like(logits)
    pos_mask = torch.zeros_like(logits)
    if len(image_idx) > 0:
        target_score[image_idx, query_idx, target_labels] = matched_ious
        pos_mask[image_idx, query_idx, target_labels] = 1.0

    # Detach weights so VFL optimizes clean BCE against continuous IoU targets without weight-gradient feedback.
    pred_prob = logits.sigmoid().detach()
    focal_weight = target_score * pos_mask + alpha * (pred_prob ** gamma) * (1.0 - pos_mask)
    bce = F.binary_cross_entropy_with_logits(logits, target_score, reduction="none")
    return (bce * focal_weight).sum() / max(num_boxes, 1)


def iou_aware_loss(
    model_out: list,
    targets: list,
    *,
    alpha: float = DEFAULT_CONFIG["alpha"],
    gamma: float = DEFAULT_CONFIG["gamma"],
    w_cls: float = DEFAULT_CONFIG["w_cls"],
    w_l1: float = DEFAULT_CONFIG["w_l1"],
    w_giou: float = DEFAULT_CONFIG["w_giou"],
    match_w_cls: float = DEFAULT_CONFIG["match_w_cls"],
    match_alpha: float = DEFAULT_CONFIG["match_alpha"],
    match_gamma: float = DEFAULT_CONFIG["match_gamma"],
) -> tuple:
    """Compute total multi-layer IoU-aware Varifocal + L1 + GIoU loss and log extra metrics."""
    labels = torch.cat([t[0] for t in targets])
    true_boxes = torch.cat([t[1] for t in targets])
    num_boxes = max(len(labels), 1)

    total_loss = model_out[0][0].float().sum() * 0.0
    total_cls = 0.0
    last_mean_iou = 0.0

    for logits, boxes in model_out:
        logits_fp32, boxes_fp32 = logits.float(), boxes.float()
        image_idx, query_idx, obj_idx = iou_aware_match(
            logits_fp32,
            boxes_fp32,
            targets,
            w_class=match_w_cls,
            w_l1=w_l1,
            w_giou=w_giou,
            alpha=match_alpha,
            gamma=match_gamma,
        )
        if len(image_idx) > 0:
            matched_boxes = boxes_fp32[image_idx, query_idx]
            true_matched = true_boxes[obj_idx]
            matched_labels = labels[obj_idx]
            pred_xyxy, true_xyxy = corners(matched_boxes), corners(true_matched)
            matched_ious = box_iou(pred_xyxy, true_xyxy).diag().detach().nan_to_num(0.0).clamp(0.0, 1.0)
            l1_loss = (matched_boxes - true_matched).abs().sum() / num_boxes
            giou_loss = (1.0 - generalized_box_iou(pred_xyxy, true_xyxy).diag()).sum() / num_boxes
            last_mean_iou = float(matched_ious.mean().item())
        else:
            matched_labels = labels[:0]
            matched_ious = boxes_fp32.new_zeros(0)
            l1_loss = giou_loss = boxes_fp32.sum() * 0.0
            last_mean_iou = 0.0

        cls_loss = _vfl_classification_loss(
            logits_fp32, image_idx, query_idx, matched_labels, matched_ious,
            alpha=alpha, gamma=gamma, num_boxes=num_boxes,
        )
        total_loss = total_loss + w_cls * cls_loss + w_l1 * l1_loss + w_giou * giou_loss
        total_cls += float(cls_loss.item())

    return total_loss, {"cls_loss": total_cls, "mean_iou": last_mean_iou}


@torch.no_grad()
def custom_detect(
    model: nn.Module,
    images: torch.Tensor,
    layer: int = -1,
    nms_iou: float | None = None,
    min_score: float = 0.01,
) -> list:
    """Convert ``model`` sigmoid logits into per-query detections matching starter schema."""
    results = []
    for logits, boxes in batched_forward(model, images, layer=layer):
        scores, labels = logits.float().sigmoid().max(-1)
        boxes = corners(boxes.float()) * SIZE
        for b, s, l in zip(boxes, scores, labels):
            keep = s >= min_score
            b, s, l = b[keep], s[keep], l[keep]
            if nms_iou is not None:
                keep = batched_nms(b, s, l, nms_iou)
                b, s, l = b[keep], s[keep], l[keep]
            results.append({"boxes": b.cpu(), "scores": s.cpu(), "labels": l.cpu()})
    return results


def _pearson_r(xs: np.ndarray, ys: np.ndarray) -> float:
    """Compute sample Pearson correlation ``r``, returning ``0.0`` when variance is degenerate."""
    if len(xs) < 2:
        return 0.0
    xs_centered = xs - xs.mean()
    ys_centered = ys - ys.mean()
    denom = float(np.sqrt(np.sum(xs_centered ** 2) * np.sum(ys_centered ** 2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(xs_centered * ys_centered) / denom)


def _best_gt_ious(det: dict, obj: tuple, *, min_score: float) -> tuple:
    """Pair each kept detection in one image with its highest same-class GT box IoU."""
    scores = det["scores"].detach().cpu().float()
    keep = scores >= min_score
    scores = scores[keep]
    boxes = det["boxes"].detach().cpu().float()[keep]
    labels = det["labels"].detach().cpu().long()[keep]

    true_boxes = obj[0].detach().cpu().float()
    true_labels = obj[1].detach().cpu().long()
    ious = torch.zeros(len(scores), dtype=torch.float32)

    for idx in range(len(scores)):
        same_class = (true_labels == int(labels[idx])).nonzero(as_tuple=False).flatten()
        if len(same_class) == 0:
            continue
        ious[idx] = float(box_iou(boxes[idx : idx + 1], true_boxes[same_class])[0].max())
    return scores.numpy(), ious.numpy()


def _score_distribution_stats(scores: list) -> tuple:
    """Compute ``(mean, std, count)`` summary for a list of confidence scores."""
    if not scores:
        return 0.0, 0.0, 0
    arr = np.asarray(scores, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), std, len(arr)


def _collect_calibration_records(
    detections: list,
    objects: list,
    *,
    min_score: float = 0.01,
    dup_score: float = 0.3,
    iou_threshold: float = 0.5,
) -> dict:
    """Measure score-vs-IoU calibration correlation and Primary/Duplicate score separation."""
    all_scores, all_ious = [], []
    for det, obj in zip(detections, objects):
        img_scores, img_ious = _best_gt_ious(det, obj, min_score=min_score)
        if len(img_scores) > 0:
            all_scores.append(img_scores)
            all_ious.append(img_ious)

    summary = summarize_detections(detections, objects, min_score=dup_score, iou_threshold=iou_threshold)
    score_arr = np.concatenate(all_scores) if all_scores else np.zeros(0, dtype=float)
    iou_arr = np.concatenate(all_ious) if all_ious else np.zeros(0, dtype=float)
    p_mean, p_std, p_n = _score_distribution_stats(summary["primary_scores"])
    d_mean, d_std, d_n = _score_distribution_stats(summary["dup_scores"])
    fp_mean, fp_std, fp_n = _score_distribution_stats(summary["fp_scores"])

    return {
        "pearson_r": round(_pearson_r(score_arr, iou_arr), 4),
        "n_points": int(len(score_arr)),
        "primary_mean_score": round(p_mean, 4),
        "primary_std_score": round(p_std, 4),
        "n_primary": p_n,
        "duplicate_mean_score": round(d_mean, 4),
        "duplicate_std_score": round(d_std, 4),
        "n_duplicates": d_n,
        "fp_mean_score": round(fp_mean, 4),
        "fp_std_score": round(fp_std, 4),
        "n_false_positives": fp_n,
        "score_gap": round(p_mean - d_mean, 4),
        "_arrays": {"scores": score_arr, "ious": iou_arr},
    }


def _plot_calibration_panel(
    ax: plt.Axes,
    patch_rec: dict,
    base_rec: dict | None,
    *,
    title: str,
) -> None:
    """Plot predicted confidence vs. true same-class GT IoU on ``ax``."""
    rng = np.random.default_rng(0)
    series = [
        (base_rec, VARIANT_COLORS["baseline"], "Baseline", 10, 0.25),
        (patch_rec, VARIANT_COLORS[VARIANT], "Patch B", 11, 0.35),
    ]
    for rec, color, name, size, alpha in series:
        if rec is None or len(rec["_arrays"]["scores"]) == 0:
            continue
        scores, ious = rec["_arrays"]["scores"], rec["_arrays"]["ious"]
        if len(scores) > 1500:
            idx = rng.choice(len(scores), size=1500, replace=False)
            scores, ious = scores[idx], ious[idx]
        ax.scatter(
            ious,
            scores,
            s=size,
            alpha=alpha,
            color=color,
            label=f"{name} (r={rec['pearson_r']:.2f})",
        )

    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#111827", linewidth=1.3, label="Ideal y = x")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Best Same-Class GT IoU")
    ax.set_ylabel("Predicted Confidence Score")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.25)


def _strip_arrays(records: dict) -> dict:
    """Drop raw NumPy plotting arrays before serializing calibration summary stats to JSON."""
    return {
        split: {k: v for k, v in rec.items() if k != "_arrays"}
        for split, rec in records.items()
    }


def run_iou_calibration_diagnostics(
    output_dir: Path | str,
    *,
    seed: int = 0,
    test_sets: dict | None = None,
    show: bool = True,
) -> dict:
    """Measure score-vs-IoU calibration correlation and Primary/Duplicate score gap."""
    output_dir = Path(output_dir)
    if test_sets is None:
        _, _, _, test_sets = load_datasets()

    patch_model = load_eval_model(output_dir, VARIANT, seed, build_model)
    if patch_model is None:
        raise FileNotFoundError(f"Missing Patch B checkpoint for seed={seed} under {output_dir}")
    patch_records = {
        split: _collect_calibration_records(custom_detect(patch_model, imgs), objs)
        for split, (imgs, objs) in test_sets.items()
    }

    base_model = load_eval_model(output_dir, "baseline", seed, TinyDETR)
    base_records = (
        {
            split: _collect_calibration_records(baseline_detect(base_model, imgs), objs)
            for split, (imgs, objs) in test_sets.items()
        }
        if base_model is not None
        else None
    )

    print(f"\n[{VARIANT} calibration diagnostics (seed={seed})]")
    for split in ("scattered", "flock"):
        pr = patch_records[split]
        base_txt = ""
        if base_records is not None:
            br = base_records[split]
            base_txt = (
                f" | baseline r={br['pearson_r']:.3f}, "
                f"gap={br['score_gap']:.3f} ({br['primary_mean_score']:.3f} vs {br['duplicate_mean_score']:.3f})"
            )
        print(
            f"  {split:<9}: r={pr['pearson_r']:.3f} | "
            f"primary={pr['primary_mean_score']:.3f} (n={pr['n_primary']}), "
            f"dup={pr['duplicate_mean_score']:.3f} (n={pr['n_duplicates']}), "
            f"gap={pr['score_gap']:.3f}{base_txt}"
        )

    json_payload = {"variant": VARIANT, "seed": int(seed), "patch_b": _strip_arrays(patch_records)}
    if base_records is not None:
        json_payload["baseline"] = _strip_arrays(base_records)
    atomic_json_save(output_dir / f"{VARIANT}_calibration_seed{int(seed)}.json", json_payload)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    for r_idx, split in enumerate(("scattered", "flock")):
        p_rec = patch_records[split]
        b_rec = base_records[split] if base_records is not None else None
        _plot_calibration_panel(
            axes[r_idx, 0],
            p_rec,
            b_rec,
            title=f"{split.title()} — Score vs. GT IoU (Patch B r={p_rec['pearson_r']:.2f})",
        )
        bar_series = [
            {
                "values": [p_rec["primary_mean_score"], p_rec["duplicate_mean_score"]],
                "yerr": [p_rec["primary_std_score"], p_rec["duplicate_std_score"]],
                "color": VARIANT_COLORS[VARIANT],
                "bold": True,
            }
        ]
        if b_rec is not None:
            bar_series.insert(
                0,
                {
                    "values": [b_rec["primary_mean_score"], b_rec["duplicate_mean_score"]],
                    "yerr": [b_rec["primary_std_score"], b_rec["duplicate_std_score"]],
                    "color": VARIANT_COLORS["baseline"],
                    "alpha": 0.85,
                },
            )
        plot_grouped_bars(
            axes[r_idx, 1],
            ["Primary Match", "Duplicate Box"],
            bar_series,
            ylabel="Mean Score ± SD (score >= 0.3)",
            title=f"{split.title()} — Primary vs. Duplicate Confidence",
            fmt="{:.2f}",
            offset=0.02,
            ylim=(0.0, 1.15),
            fontsize=8.5,
        )

    legend_handles = [
        mpatches.Patch(color=VARIANT_COLORS[VARIANT], label=VARIANT_LABEL),
        mlines.Line2D([], [], linestyle="--", color="#111827", linewidth=1.3, label="Ideal y = x"),
    ]
    if base_records is not None:
        legend_handles.insert(1, mpatches.Patch(color=VARIANT_COLORS["baseline"], label="Baseline"))
    fig_path = output_dir / "figures" / f"{VARIANT}_calibration_diagnostics.png"
    finalize_figure(
        fig,
        title=f"{VARIANT_LABEL} — IoU Calibration & Duplicate Score Gap (seed={seed})",
        save_path=fig_path,
        show=show,
        extra_handles=legend_handles,
        ncol=len(legend_handles),
        legend_y=0.94,
        rect_top=0.90,
        fontsize=9.5,
    )
    print(f"Saved {VARIANT} calibration figure: {fig_path}")
    return json_payload


def main(argv: list | None = None) -> None:
    """Run standardized multi-seed training, evaluation, and calibration diagnostics for Patch B.

    Args:
        argv: Optional CLI argument list overriding ``sys.argv``.
    """
    run_variant_experiment(
        variant=VARIANT,
        variant_label=VARIANT_LABEL,
        model_fn=build_model,
        loss_fn=iou_aware_loss,
        detect_fn=custom_detect,
        post_run_fn=lambda out_dir, args, test_sets: run_iou_calibration_diagnostics(
            out_dir,
            seed=args.seeds[0] if args.seeds else 0,
            test_sets=test_sets,
        ),
        config=DEFAULT_CONFIG,
        argv=argv,
    )


if __name__ == "__main__":
    main()
