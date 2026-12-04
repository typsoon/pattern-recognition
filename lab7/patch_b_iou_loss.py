"""Part 2, Person B — IoU-Aware Classification Loss and Matching Cost (`patch_b_iou_loss`).

Replaces `C+1` softmax CE with independent `C`-class sigmoid logits, Varifocal Loss (VFL)
with continuous `y_c = IoU` targets, aligned binary focal Hungarian matching, and sigmoid
per-query `custom_detect(...)`.
"""

from __future__ import annotations

import math

from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou, generalized_box_iou

from common import C, SIZE, corners, device
from evaluation import batched_forward
from network import TinyDETR
from runner import run_variant_experiment

VARIANT = "patch_b_iou_loss"
VARIANT_LABEL = "Patch B (IoU-Aware VFL)"
PRIOR_PROB = 0.01
VFL_ALPHA = 0.75
VFL_GAMMA = 2.0
MATCH_ALPHA = 0.25
MATCH_GAMMA = 2.0
W_CLS = 2.0
W_L1 = 5.0
W_GIOU = 2.0


def build_model() -> nn.Module:
    """Construct TinyDETR with C independent sigmoid logits initialized at a sparse prior."""
    model = TinyDETR(d=128, n_queries=40)
    # Drop the explicit C+1 "no object" logit so each class is suppressed independently via sigmoid.
    model.class_head = nn.Linear(128, C)
    # Start biases near -4.595 so epoch-1 sigmoid probs (~0.01) avoid a background loss spike.
    nn.init.constant_(model.class_head.bias, -math.log((1.0 - PRIOR_PROB) / PRIOR_PROB))
    return model


@torch.no_grad()
def iou_aware_match(logits: torch.Tensor, boxes: torch.Tensor, targets: list) -> list:
    """Perform Hungarian matching using binary focal cost aligned with sigmoid inference."""
    labels = torch.cat([t[0] for t in targets])
    true_boxes = torch.cat([t[1] for t in targets])

    # Cast to fp32 before sigmoid/cdist/GIoU to prevent fp16 underflow or NaN matching costs.
    probs = logits.float().flatten(0, 1).sigmoid().clamp(1e-6, 1.0 - 1e-6)
    pred_boxes = boxes.float().flatten(0, 1)
    pos_cost = MATCH_ALPHA * ((1.0 - probs) ** MATCH_GAMMA) * (-torch.log(probs))
    neg_cost = (1.0 - MATCH_ALPHA) * (probs ** MATCH_GAMMA) * (-torch.log(1.0 - probs))
    cost = (
        W_CLS * (pos_cost - neg_cost)[:, labels]
        + W_L1 * torch.cdist(pred_boxes, true_boxes, p=1)
        - W_GIOU * generalized_box_iou(corners(pred_boxes), corners(true_boxes))
    )
    cost = torch.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=-1e6).view(*logits.shape[:2], -1).cpu()

    image_idx, query_idx, object_idx = [], [], []
    offset = 0
    for i, image_cost in enumerate(cost.split([len(t[0]) for t in targets], -1)):
        query, obj = linear_sum_assignment(image_cost[i].numpy())
        image_idx.append(torch.full((len(query),), i, dtype=torch.long))
        query_idx.append(torch.as_tensor(query, dtype=torch.long))
        object_idx.append(torch.as_tensor(obj, dtype=torch.long) + offset)
        offset += image_cost.shape[-1]

    return [torch.cat(x).to(device) for x in (image_idx, query_idx, object_idx)]


def iou_aware_loss(model_out: list, targets: list) -> tuple:
    """Compute multi-layer IoU-aware Varifocal + L1 + GIoU loss and log auxiliary metrics."""
    labels = torch.cat([t[0] for t in targets])
    true_boxes = torch.cat([t[1] for t in targets])
    num_boxes = len(labels)
    total_loss = model_out[0][0].float().sum() * 0.0
    total_cls, last_mean_iou = 0.0, 0.0

    for logits, boxes in model_out:
        logits_fp32, boxes_fp32 = logits.float(), boxes.float()
        image_idx, query_idx, obj_idx = iou_aware_match(logits_fp32, boxes_fp32, targets)
        matched_boxes, true_matched = boxes_fp32[image_idx, query_idx], true_boxes[obj_idx]
        matched_labels = labels[obj_idx]
        pred_xyxy, true_xyxy = corners(matched_boxes), corners(true_matched)

        # Detach IoU targets so classification learns box quality rather than shrinking boxes.
        matched_ious = box_iou(pred_xyxy, true_xyxy).diag().detach().nan_to_num(0.0).clamp(0.0, 1.0)
        l1_loss = (matched_boxes - true_matched).abs().sum() / num_boxes
        giou_loss = (1.0 - generalized_box_iou(pred_xyxy, true_xyxy).diag()).sum() / num_boxes

        target_score = torch.zeros_like(logits_fp32)
        pos_mask = torch.zeros_like(logits_fp32)
        target_score[image_idx, query_idx, matched_labels] = matched_ious
        pos_mask[image_idx, query_idx, matched_labels] = 1.0

        # Detach focal weights so VFL optimizes clean BCE against continuous IoU targets.
        pred_prob = logits_fp32.sigmoid().detach()
        focal_weight = target_score * pos_mask + VFL_ALPHA * (pred_prob ** VFL_GAMMA) * (1.0 - pos_mask)
        cls_loss = (F.binary_cross_entropy_with_logits(logits_fp32, target_score, reduction="none") * focal_weight).sum() / num_boxes

        total_loss = total_loss + W_CLS * cls_loss + W_L1 * l1_loss + W_GIOU * giou_loss
        total_cls += float(cls_loss.item())
        last_mean_iou = float(matched_ious.mean().item())

    return total_loss, {"cls_loss": total_cls, "mean_iou": last_mean_iou}


@torch.no_grad()
def custom_detect(
    model: nn.Module,
    images: torch.Tensor,
    layer: int = -1,
    min_score: float = 0.01,
) -> list:
    """Convert ``model`` sigmoid logits into per-query detections matching starter schema."""
    results = []
    for logits, boxes in batched_forward(model, images, layer=layer):
        scores, labels = logits.float().sigmoid().max(-1)
        boxes = corners(boxes.float()) * SIZE
        for b, s, l in zip(boxes, scores, labels):
            keep = s >= min_score
            results.append({"boxes": b[keep].cpu(), "scores": s[keep].cpu(), "labels": l[keep].cpu()})
    return results


def main(argv: list | None = None) -> None:
    """Run standardized multi-seed training and evaluation for Patch B."""
    run_variant_experiment(
        variant=VARIANT,
        variant_label=VARIANT_LABEL,
        model_fn=build_model,
        loss_fn=iou_aware_loss,
        detect_fn=custom_detect,
        config={
            "d": 128,
            "n_queries": 40,
            "prior_prob": PRIOR_PROB,
            "alpha": VFL_ALPHA,
            "gamma": VFL_GAMMA,
            "w_cls": W_CLS,
            "w_l1": W_L1,
            "w_giou": W_GIOU,
        },
        argv=argv,
    )


if __name__ == "__main__":
    main()
