"""Part 2, Person B — IoU-Aware Classification Loss and Matching Cost (`patch_b_iou_loss`).

Replaces `C+1` softmax CE with independent `C`-class sigmoid logits, Varifocal Loss (VFL)
with continuous `y_c = IoU` targets, aligned binary focal Hungarian matching, sigmoid
per-query `custom_detect(...)`, and score-vs-IoU calibration diagnostics.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms, box_iou, generalized_box_iou

from common import C, SIZE, corners, device, load_datasets
from evaluation import (
    batched_forward,
    classify_detections,
    detect as baseline_detect,
    summarize_detections,
)
from experiment_utils import _mean_std, atomic_json_save, load_eval_model
from network import TinyDETR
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
    """Construct TinyDETR with C independent sigmoid logits initialized at a sparse prior."""
    model = TinyDETR(d=d, n_queries=n_queries)
    # Drop the explicit C+1 "no object" logit so each class can be suppressed independently via sigmoid.
    model.class_head = nn.Linear(d, C)
    # Start biases near -4.595 so epoch-1 sigmoid probs (~0.01) avoid a background loss spike.
    nn.init.constant_(model.class_head.bias, -math.log((1.0 - prior_prob) / prior_prob))
    return model


def _sigmoid_focal_cost(probs: torch.Tensor, labels: torch.Tensor, *, alpha: float, gamma: float) -> torch.Tensor:
    """Compute relative binary focal classification cost ``(pos_cost - neg_cost)`` for matching."""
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
    """Perform Hungarian matching using binary focal cost aligned with sigmoid inference."""
    labels = torch.cat([t[0] for t in targets])
    true_boxes = torch.cat([t[1] for t in targets])
    if len(labels) == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return [empty, empty.clone(), empty.clone()]

    # Cast to fp32 before sigmoid/cdist/GIoU to prevent fp16 underflow or NaN matching costs.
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
    """Compute IoU-aware Varifocal Loss (VFL) over all ``B * Q * C`` sigmoid logits."""
    target_score = torch.zeros_like(logits)
    pos_mask = torch.zeros_like(logits)
    if len(image_idx) > 0:
        target_score[image_idx, query_idx, target_labels] = matched_ious
        pos_mask[image_idx, query_idx, target_labels] = 1.0

    # Detach focal weights so VFL optimizes clean BCE against continuous IoU targets.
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
    total_cls, last_mean_iou = 0.0, 0.0

    for logits, boxes in model_out:
        logits_fp32, boxes_fp32 = logits.float(), boxes.float()
        image_idx, query_idx, obj_idx = iou_aware_match(
            logits_fp32, boxes_fp32, targets,
            w_class=match_w_cls, w_l1=w_l1, w_giou=w_giou, alpha=match_alpha, gamma=match_gamma,
        )
        if len(image_idx) > 0:
            matched_boxes, true_matched = boxes_fp32[image_idx, query_idx], true_boxes[obj_idx]
            matched_labels = labels[obj_idx]
            pred_xyxy, true_xyxy = corners(matched_boxes), corners(true_matched)
            # Detach IoU targets so classification learns box quality rather than shrinking boxes.
            matched_ious = box_iou(pred_xyxy, true_xyxy).diag().detach().nan_to_num(0.0).clamp(0.0, 1.0)
            l1_loss = (matched_boxes - true_matched).abs().sum() / num_boxes
            giou_loss = (1.0 - generalized_box_iou(pred_xyxy, true_xyxy).diag()).sum() / num_boxes
            last_mean_iou = float(matched_ious.mean().item())
        else:
            matched_labels, matched_ious = labels[:0], boxes_fp32.new_zeros(0)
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


def _collect_calibration_records(detections: list, objects: list) -> tuple:
    """Compute score-vs-IoU correlation and Primary/Duplicate score stats for one split."""
    per_img = [classify_detections(det, obj, min_score=0.01) for det, obj in zip(detections, objects)]
    scores = np.concatenate([r["scores"].numpy() for r in per_img if r["n_kept"] > 0] or [np.zeros(0)])
    ious = np.concatenate([np.asarray(r["matched_ious"], dtype=float) for r in per_img if r["n_kept"] > 0] or [np.zeros(0)])
    pearson_r = float(np.corrcoef(scores, ious)[0, 1]) if len(scores) >= 2 and scores.std() > 1e-12 and ious.std() > 1e-12 else 0.0

    summary = summarize_detections(detections, objects, min_score=0.3, iou_threshold=0.5)
    p_mean, p_std = _mean_std(summary["primary_scores"])
    d_mean, d_std = _mean_std(summary["dup_scores"])
    fp_mean, fp_std = _mean_std(summary["fp_scores"])
    record = {
        "pearson_r": round(pearson_r, 4),
        "n_points": int(len(scores)),
        "primary_mean_score": round(p_mean, 4),
        "primary_std_score": round(p_std, 4),
        "n_primary": len(summary["primary_scores"]),
        "duplicate_mean_score": round(d_mean, 4),
        "duplicate_std_score": round(d_std, 4),
        "n_duplicates": len(summary["dup_scores"]),
        "fp_mean_score": round(fp_mean, 4),
        "fp_std_score": round(fp_std, 4),
        "n_false_positives": len(summary["fp_scores"]),
        "score_gap": round(p_mean - d_mean, 4),
    }
    return record, scores, ious


def run_iou_calibration_diagnostics(
    output_dir: Path | str,
    *,
    seed: int = 0,
    test_sets: dict | None = None,
) -> dict:
    """Measure score-vs-IoU calibration correlation and Primary/Duplicate score gap."""
    output_dir = Path(output_dir)
    if test_sets is None:
        _, _, _, test_sets = load_datasets()

    patch_model = load_eval_model(output_dir, VARIANT, seed, build_model)
    if patch_model is None:
        raise FileNotFoundError(f"Missing Patch B checkpoint for seed={seed} under {output_dir}")
    patch_data = {
        s: _collect_calibration_records(custom_detect(patch_model, imgs), objs)
        for s, (imgs, objs) in test_sets.items()
    }

    base_model = load_eval_model(output_dir, "baseline", seed, TinyDETR)
    base_data = (
        {
            s: _collect_calibration_records(baseline_detect(base_model, imgs), objs)
            for s, (imgs, objs) in test_sets.items()
        }
        if base_model is not None
        else None
    )

    print(f"\n[{VARIANT} calibration diagnostics (seed={seed})]")
    for split in ("scattered", "flock"):
        pr = patch_data[split][0]
        base_txt = ""
        if base_data is not None:
            br = base_data[split][0]
            base_txt = (
                f" | baseline r={br['pearson_r']:.3f}, gap={br['score_gap']:.3f} "
                f"({br['primary_mean_score']:.3f} vs {br['duplicate_mean_score']:.3f})"
            )
        print(
            f"  {split:<9}: r={pr['pearson_r']:.3f} | primary={pr['primary_mean_score']:.3f} "
            f"(n={pr['n_primary']}), dup={pr['duplicate_mean_score']:.3f} "
            f"(n={pr['n_duplicates']}), gap={pr['score_gap']:.3f}{base_txt}"
        )

    json_payload = {"variant": VARIANT, "seed": int(seed), "patch_b": {s: v[0] for s, v in patch_data.items()}}
    if base_data is not None:
        json_payload["baseline"] = {s: v[0] for s, v in base_data.items()}
    atomic_json_save(output_dir / f"{VARIANT}_calibration_seed{int(seed)}.json", json_payload)
    return json_payload


def main(argv: list | None = None) -> None:
    """Run standardized multi-seed training, evaluation, and calibration diagnostics for Patch B."""
    run_variant_experiment(
        variant=VARIANT, variant_label=VARIANT_LABEL,
        model_fn=build_model, loss_fn=iou_aware_loss, detect_fn=custom_detect,
        post_run_fn=lambda out_dir, args, test_sets: run_iou_calibration_diagnostics(
            out_dir, seed=args.seeds[0] if args.seeds else 0, test_sets=test_sets,
        ),
        config=DEFAULT_CONFIG, argv=argv,
    )


if __name__ == "__main__":
    main()
