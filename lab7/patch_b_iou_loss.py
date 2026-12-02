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

import argparse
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

from checkpointing import checkpoint_paths, load_checkpoint
from common import C, SIZE, corners, device, load_datasets
from evaluation import detect as baseline_detect
from experiment_utils import add_output_arguments, atomic_json_save, tee_logs
from network import TinyDETR
from plots import VARIANT_COLORS, classify_detections, save_and_show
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


def build_model(d: int = 128, n_queries: int = 40, prior_prob: float = 0.01) -> nn.Module:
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

    if not image_idx:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return [empty, empty.clone(), empty.clone()]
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


def _layer_iou_aware_loss(
    logits: torch.Tensor,
    boxes: torch.Tensor,
    targets: list,
    labels: torch.Tensor,
    true_boxes: torch.Tensor,
    *,
    alpha: float,
    gamma: float,
    w_cls: float,
    w_l1: float,
    w_giou: float,
    match_w_cls: float,
    match_alpha: float,
    match_gamma: float,
) -> tuple:
    """Evaluate total loss, VFL classification term, and mean matched IoU for one decoder layer."""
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
    num_boxes = max(len(labels), 1)

    if len(image_idx) > 0:
        matched_boxes = boxes_fp32[image_idx, query_idx]
        true_matched = true_boxes[obj_idx]
        matched_labels = labels[obj_idx]
        pred_xyxy = corners(matched_boxes)
        true_xyxy = corners(true_matched)

        # Detach IoU targets so classification learns box quality rather than shrinking boxes trivially.
        matched_ious = box_iou(pred_xyxy, true_xyxy).diag().detach().nan_to_num(0.0).clamp(0.0, 1.0)
        l1_loss = (matched_boxes - true_matched).abs().sum() / num_boxes
        giou_loss = (1.0 - generalized_box_iou(pred_xyxy, true_xyxy).diag()).sum() / num_boxes
        mean_iou = float(matched_ious.mean().item())
    else:
        matched_labels = labels[:0]
        matched_ious = boxes_fp32.new_zeros(0)
        l1_loss = boxes_fp32.sum() * 0.0
        giou_loss = boxes_fp32.sum() * 0.0
        mean_iou = 0.0

    cls_loss = _vfl_classification_loss(
        logits_fp32,
        image_idx,
        query_idx,
        matched_labels,
        matched_ious,
        alpha=alpha,
        gamma=gamma,
        num_boxes=num_boxes,
    )
    total_layer_loss = w_cls * cls_loss + w_l1 * l1_loss + w_giou * giou_loss
    return total_layer_loss, float(cls_loss.item()), mean_iou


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
    """Compute total multi-layer IoU-aware Varifocal + L1 + GIoU loss and log extra metrics.

    Args:
        model_out: List of ``(logits, boxes)`` tuples returned across decoder layers.
        targets: Batch list of ``(labels, boxes)`` target tuples.
        alpha: Negative focal balance factor for VFL.
        gamma: Focusing exponent for VFL negative weighting.
        w_cls: Weight on VFL classification loss.
        w_l1: Weight on L1 bounding-box regression loss.
        w_giou: Weight on GIoU bounding-box loss.
        match_w_cls: Classification weight inside Hungarian matching.
        match_alpha: Matching focal balance factor.
        match_gamma: Matching focal modulating exponent.

    Returns:
        Tuple ``(total_loss, {"cls_loss": total_cls, "mean_iou": last_mean_iou})``.
    """
    labels = torch.cat([t[0] for t in targets])
    true_boxes = torch.cat([t[1] for t in targets])

    total_loss = model_out[0][0].float().sum() * 0.0
    total_cls = 0.0
    last_mean_iou = 0.0

    for logits, boxes in model_out:
        layer_loss, layer_cls, layer_iou = _layer_iou_aware_loss(
            logits,
            boxes,
            targets,
            labels,
            true_boxes,
            alpha=alpha,
            gamma=gamma,
            w_cls=w_cls,
            w_l1=w_l1,
            w_giou=w_giou,
            match_w_cls=match_w_cls,
            match_alpha=match_alpha,
            match_gamma=match_gamma,
        )
        total_loss = total_loss + layer_loss
        total_cls += layer_cls
        last_mean_iou = layer_iou

    return total_loss, {"cls_loss": total_cls, "mean_iou": last_mean_iou}


@torch.no_grad()
def custom_detect(
    model: nn.Module,
    images: torch.Tensor,
    layer: int = -1,
    nms_iou: float | None = None,
    min_score: float = 0.01,
) -> list:
    """Convert ``model`` sigmoid logits into per-query detections matching starter schema.

    Args:
        model: Trained Patch B model returning ``list[(logits, boxes)]``.
        images: Image batch tensor ``(N, 3, H, W)``.
        layer: Decoder layer index to decode (``-1`` for final layer).
        nms_iou: Optional NMS threshold used only by diagnostic checks (must stay ``None`` in eval).
        min_score: Minimum confidence threshold for kept predictions.

    Returns:
        List with one CPU dict per image (``boxes`` pixel xyxy, ``scores``, ``labels``).
    """
    model.eval()
    results = []
    for start in range(0, len(images), 256):
        with torch.autocast("cuda", dtype=torch.float16):
            logits, boxes = model(images[start : start + 256])[layer]
        # Score each query independently via sigmoid over C classes (at most one detection per query).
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
    """Measure score-vs-IoU calibration correlation and Primary/Duplicate score separation.

    Args:
        detections: Per-image detection dictionaries for one test split.
        objects: Per-image ground-truth ``(boxes, labels)`` tuples.
        min_score: Minimum confidence for including a detection in calibration correlation.
        dup_score: Confidence threshold used for Primary vs. Duplicate box classification.
        iou_threshold: IoU threshold distinguishing Primary/Duplicate hits from false positives.

    Returns:
        Dictionary of summary stats plus raw NumPy arrays for scatter/bar plotting.
    """
    all_scores, all_ious = [], []
    primary_scores, duplicate_scores, fp_scores = [], [], []

    for det, obj in zip(detections, objects):
        img_scores, img_ious = _best_gt_ious(det, obj, min_score=min_score)
        if len(img_scores) > 0:
            all_scores.append(img_scores)
            all_ious.append(img_ious)

        info = classify_detections(det, obj, min_score=dup_score, iou_threshold=iou_threshold)
        for tag, score in zip(info["status"], info["scores"].tolist()):
            if tag == "primary":
                primary_scores.append(score)
            elif tag == "duplicate":
                duplicate_scores.append(score)
            else:
                fp_scores.append(score)

    score_arr = np.concatenate(all_scores) if all_scores else np.zeros(0, dtype=float)
    iou_arr = np.concatenate(all_ious) if all_ious else np.zeros(0, dtype=float)
    p_mean, p_std, p_n = _score_distribution_stats(primary_scores)
    d_mean, d_std, d_n = _score_distribution_stats(duplicate_scores)
    fp_mean, fp_std, fp_n = _score_distribution_stats(fp_scores)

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
    if base_rec is not None and len(base_rec["_arrays"]["scores"]) > 0:
        bs, bi = base_rec["_arrays"]["scores"], base_rec["_arrays"]["ious"]
        if len(bs) > 1500:
            idx = rng.choice(len(bs), size=1500, replace=False)
            bs, bi = bs[idx], bi[idx]
        ax.scatter(
            bi, bs, s=10, alpha=0.25, color=VARIANT_COLORS["baseline"],
            label=f"Baseline (r={base_rec['pearson_r']:.2f})",
        )

    ps, pi = patch_rec["_arrays"]["scores"], patch_rec["_arrays"]["ious"]
    if len(ps) > 0:
        if len(ps) > 1500:
            idx = rng.choice(len(ps), size=1500, replace=False)
            ps, pi = ps[idx], pi[idx]
        ax.scatter(
            pi, ps, s=11, alpha=0.35, color=VARIANT_COLORS[VARIANT],
            label=f"Patch B (r={patch_rec['pearson_r']:.2f})",
        )
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#111827", linewidth=1.3, label="Ideal y = x")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Best Same-Class GT IoU")
    ax.set_ylabel("Predicted Confidence Score")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.25)


def _plot_score_gap_panel(
    ax: plt.Axes,
    patch_rec: dict,
    base_rec: dict | None,
    *,
    title: str,
) -> None:
    """Plot Primary vs. Duplicate mean confidence scores at threshold 0.3 on ``ax``."""
    x = np.arange(2)
    width = 0.34 if base_rec is not None else 0.45
    v_means = [patch_rec["primary_mean_score"], patch_rec["duplicate_mean_score"]]
    v_stds = [patch_rec["primary_std_score"], patch_rec["duplicate_std_score"]]
    v_pos = x + width / 2 if base_rec is not None else x

    if base_rec is not None:
        b_means = [base_rec["primary_mean_score"], base_rec["duplicate_mean_score"]]
        b_stds = [base_rec["primary_std_score"], base_rec["duplicate_std_score"]]
        bars_b = ax.bar(
            x - width / 2, b_means, width, yerr=b_stds, capsize=4,
            color=VARIANT_COLORS["baseline"], alpha=0.85,
        )
        for bar, val, sd in zip(bars_b, b_means, b_stds):
            ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)

    bars_v = ax.bar(
        v_pos, v_means, width, yerr=v_stds, capsize=4,
        color=VARIANT_COLORS[VARIANT], alpha=0.9,
    )
    for bar, val, sd in zip(bars_v, v_means, v_stds):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x, ["Primary Match", "Duplicate Box"])
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Mean Score ± SD (score >= 0.3)")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)


def _evaluate_variant_calibration(
    ckpt_path: Path,
    model_fn: Callable,
    detect_fn: Callable,
    test_sets: dict,
) -> dict | None:
    """Load a checkpoint if present and return calibration records across test splits."""
    if not ckpt_path.is_file():
        return None
    model, _ = load_checkpoint(ckpt_path, model_fn)
    model.eval()
    return {
        split: _collect_calibration_records(detect_fn(model, images), objects)
        for split, (images, objects) in test_sets.items()
    }


def run_iou_calibration_diagnostics(
    output_dir: Path | str,
    *,
    seed: int = 0,
    test_sets: dict | None = None,
    show: bool = True,
) -> dict:
    """Measure score-vs-IoU calibration correlation and Primary/Duplicate score gap.

    Saves JSON diagnostics to ``{output_dir}/{VARIANT}_calibration_seed{seed}.json`` and
    saves/displays ``{output_dir}/figures/{VARIANT}_calibration_diagnostics.png``.

    Args:
        output_dir: Prepared artifact root directory.
        seed: Checkpoint seed to inspect (default ``0``).
        test_sets: Optional preloaded ``{split: (images, objects)}`` dictionary.
        show: Whether to call ``plt.show()``.

    Returns:
        JSON-serializable dictionary with per-split calibration stats for Patch B (and Baseline).
    """
    output_dir = Path(output_dir)
    if test_sets is None:
        _, _, _, test_sets = load_datasets()

    patch_ckpt = checkpoint_paths(output_dir, VARIANT, seed)["ckpt"]
    patch_records = _evaluate_variant_calibration(patch_ckpt, build_model, custom_detect, test_sets)
    if patch_records is None:
        raise FileNotFoundError(f"Missing Patch B checkpoint for calibration diagnostics: {patch_ckpt}")

    base_ckpt = checkpoint_paths(output_dir, "baseline", seed)["ckpt"]
    base_records = _evaluate_variant_calibration(base_ckpt, TinyDETR, baseline_detect, test_sets)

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

    json_payload = {
        "variant": VARIANT,
        "seed": int(seed),
        "patch_b": {
            s: {k: v for k, v in rec.items() if k != "_arrays"}
            for s, rec in patch_records.items()
        },
    }
    if base_records is not None:
        json_payload["baseline"] = {
            s: {k: v for k, v in rec.items() if k != "_arrays"}
            for s, rec in base_records.items()
        }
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
        _plot_score_gap_panel(
            axes[r_idx, 1],
            p_rec,
            b_rec,
            title=f"{split.title()} — Primary vs. Duplicate Confidence",
        )

    legend_handles = [
        mpatches.Patch(color=VARIANT_COLORS[VARIANT], label=VARIANT_LABEL),
        mlines.Line2D([], [], linestyle="--", color="#111827", linewidth=1.3, label="Ideal y = x"),
    ]
    if base_records is not None:
        legend_handles.insert(1, mpatches.Patch(color=VARIANT_COLORS["baseline"], label="Baseline"))
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=9.5,
    )
    fig.suptitle(f"{VARIANT_LABEL} — IoU Calibration & Duplicate Score Gap (seed={seed})", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig_path = output_dir / "figures" / f"{VARIANT}_calibration_diagnostics.png"
    save_and_show(fig, fig_path, show=show)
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
        config=DEFAULT_CONFIG,
        argv=argv,
    )

    parser = argparse.ArgumentParser(add_help=False)
    add_output_arguments(parser)
    args, _ = parser.parse_known_args(argv)
    output_dir = Path(args.output_dir).expanduser()
    diag_seed = args.seeds[0] if args.seeds else 0
    with tee_logs(output_dir / "logs" / f"{VARIANT}.log"):
        run_iou_calibration_diagnostics(output_dir, seed=diag_seed)


if __name__ == "__main__":
    main()
