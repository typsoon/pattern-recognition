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
    """Match predicted queries to GT objects via binary focal + L1 + GIoU Hungarian cost.

    Returns:
        Tuple-like list ``[batch_image_indices, batch_query_indices, batch_object_indices]`` on ``device``.
    """
    labels = torch.cat([target[0] for target in targets])
    true_boxes = torch.cat([target[1] for target in targets])

    # Compute binary focal matching cost (pos_cost - neg_cost) in fp32 to prevent fp16 underflow.
    probs = logits.float().flatten(0, 1).sigmoid().clamp(1e-6, 1.0 - 1e-6)
    pred_boxes = boxes.float().flatten(0, 1)
    pos_cost = MATCH_ALPHA * ((1.0 - probs) ** MATCH_GAMMA) * (-torch.log(probs))
    neg_cost = (1.0 - MATCH_ALPHA) * (probs ** MATCH_GAMMA) * (-torch.log(1.0 - probs))
    cost = (
        W_CLS * (pos_cost - neg_cost)[:, labels]
        + W_L1 * torch.cdist(pred_boxes, true_boxes, p=1)
        - W_GIOU * generalized_box_iou(corners(pred_boxes), corners(true_boxes))
    )
    # Guard scipy linear_sum_assignment against inf/NaN early in training.
    cost = torch.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=-1e6).view(*logits.shape[:2], -1).cpu()

    batch_image_indices, batch_query_indices, batch_object_indices = [], [], []
    offset = 0
    for image_idx, image_cost in enumerate(cost.split([len(target[0]) for target in targets], -1)):
        matched_queries, matched_objects = linear_sum_assignment(image_cost[image_idx].numpy())
        batch_image_indices.append(torch.full((len(matched_queries),), image_idx, dtype=torch.long))
        batch_query_indices.append(torch.as_tensor(matched_queries, dtype=torch.long))
        batch_object_indices.append(torch.as_tensor(matched_objects, dtype=torch.long) + offset)
        offset += image_cost.shape[-1]

    return [
        torch.cat(index_chunks).to(device)
        for index_chunks in (batch_image_indices, batch_query_indices, batch_object_indices)
    ]


def iou_aware_loss(model_out: list, targets: list) -> tuple:
    """Compute multi-layer Varifocal (continuous ``y_c = IoU`` target) + L1 + GIoU loss.

    Returns:
        Tuple ``(total_loss, {"cls_loss": ..., "mean_iou": ...})``.
    """
    labels = torch.cat([target[0] for target in targets])
    true_boxes = torch.cat([target[1] for target in targets])
    num_gt_boxes = len(labels)
    total_loss = model_out[0][0].float().sum() * 0.0
    total_cls_loss, last_mean_iou = 0.0, 0.0

    for logits, boxes in model_out:
        logits_fp32, boxes_fp32 = logits.float(), boxes.float()
        image_idx, query_idx, obj_idx = iou_aware_match(logits_fp32, boxes_fp32, targets)
        matched_boxes = boxes_fp32[image_idx, query_idx]
        matched_true_boxes = true_boxes[obj_idx]
        matched_labels = labels[obj_idx]
        pred_xyxy, true_xyxy = corners(matched_boxes), corners(matched_true_boxes)

        # Detach IoU targets so classification learns box quality rather than shrinking boxes.
        matched_ious = box_iou(pred_xyxy, true_xyxy).diag().detach().nan_to_num(0.0).clamp(0.0, 1.0)
        l1_loss = (matched_boxes - matched_true_boxes).abs().sum() / num_gt_boxes
        giou_loss = (1.0 - generalized_box_iou(pred_xyxy, true_xyxy).diag()).sum() / num_gt_boxes

        target_score = torch.zeros_like(logits_fp32)
        pos_mask = torch.zeros_like(logits_fp32)
        target_score[image_idx, query_idx, matched_labels] = matched_ious
        pos_mask[image_idx, query_idx, matched_labels] = 1.0

        # Asymmetric Varifocal Loss: y_c * BCE on positives, alpha * p^gamma * BCE on negatives.
        pred_prob = logits_fp32.sigmoid().detach()
        focal_weight = target_score * pos_mask + VFL_ALPHA * (pred_prob ** VFL_GAMMA) * (1.0 - pos_mask)
        cls_loss = (
            F.binary_cross_entropy_with_logits(logits_fp32, target_score, reduction="none") * focal_weight
        ).sum() / num_gt_boxes

        total_loss = total_loss + W_CLS * cls_loss + W_L1 * l1_loss + W_GIOU * giou_loss
        total_cls_loss += float(cls_loss.item())
        last_mean_iou = float(matched_ious.mean().item())

    return total_loss, {"cls_loss": total_cls_loss, "mean_iou": last_mean_iou}


@torch.no_grad()
def custom_detect(
    model: nn.Module,
    images: torch.Tensor,
    layer: int = -1,
    min_score: float = 0.01,
) -> list:
    """Convert C-class sigmoid logits into pixel-space ``xyxy`` detections matching starter schema."""
    results = []
    for logits, boxes in batched_forward(model, images, layer=layer):
        scores, labels = logits.float().sigmoid().max(-1)
        boxes_px = corners(boxes.float()) * SIZE
        for img_boxes, img_scores, img_labels in zip(boxes_px, scores, labels):
            keep = img_scores >= min_score
            results.append(
                {
                    "boxes": img_boxes[keep].cpu(),
                    "scores": img_scores[keep].cpu(),
                    "labels": img_labels[keep].cpu(),
                }
            )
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
