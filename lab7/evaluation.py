"""Immutable starter evaluation (`detect`, `average_precision`, `evaluate`) and shared diagnostics.

DO NOT MODIFY `detect`, `average_precision`, or `evaluate`. Personas with custom
scoring (e.g., sigmoid focal logits instead of softmax) should pass `detect=custom_detect`
to `evaluate(model, detect=custom_detect)` and `evaluate_full_suite(model, detect=custom_detect)`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import weakref

import numpy as np
import torch
import torch.nn as nn
from torchvision.ops import batched_nms, box_iou

from common import C, SIZE, corners, load_datasets
from loss import match


@torch.no_grad()
def detect(model, images, layer=-1, nms_iou=None, min_score=.01):
    # returns: a list with one dict per image: "boxes" (k, 4) in pixels as x0, y0, x1, y1, "scores" (k,), "labels" (k,), on the CPU
    model.eval()
    results = []
    for start in range(0, len(images), 256):
        with torch.autocast("cuda", dtype=torch.float16):
            logits, boxes = model(images[start : start + 256])[layer]
        scores, labels = logits.float().softmax(-1)[..., :C].max(-1)
        boxes = corners(boxes.float()) * SIZE
        for b, s, l in zip(boxes, scores, labels):
            keep = s >= min_score
            b, s, l = b[keep], s[keep], l[keep]  # (Q, 4), (Q,), (Q,) -> (N, 4), (N,), (N,); N passes the score threshold.
            if nms_iou is not None:
                keep = batched_nms(b, s, l, nms_iou)
                b, s, l = b[keep], s[keep], l[keep]  # (N, 4), (N,), (N,) -> (K, 4), (K,), (K,); K = len(keep) survives NMS.
            results.append({"boxes": b.cpu(), "scores": s.cpu(), "labels": l.cpu()})
    return results


def average_precision(detections, objects, label, iou_threshold=.5):
    # AP of one class: rank all detections by score; a detection is a hit if it overlaps a not yet matched
    # true box of that class by IoU >= 0.5; AP = area under the precision-recall curve (PASCAL VOC style)
    scored_hits, n_true = [], 0
    for found, (boxes, labels) in zip(detections, objects):
        true_boxes = boxes[labels == label]
        n_true += len(true_boxes)
        mine = found["labels"] == label
        scores, order = found["scores"][mine].sort(descending=True)
        matched = torch.zeros(len(true_boxes), dtype=torch.bool)
        ious = box_iou(found["boxes"][mine][order], true_boxes)
        for k, score in enumerate(scores.tolist()):
            hit = False
            if len(true_boxes):
                best_iou, j = ious[k].max(0)
                if best_iou >= iou_threshold and not matched[j]:
                    matched[j] = hit = True
            scored_hits.append((score, hit))
    scored_hits.sort(key=lambda sh: -sh[0])
    hits = np.array([h for _, h in scored_hits], dtype=float)
    recall = np.cumsum(hits) / max(n_true, 1)
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall, prepend=0) * precision))


def evaluate(model, detect=detect, test_sets=None):
    # The fixed evaluation for task 7. Do not change it; report exactly what it returns.
    # returns: {"scattered": mAP, "flock": mAP} in %
    if test_sets is None:
        _, _, _, test_sets = load_datasets()
    result = {}
    for kind, (images, objects) in test_sets.items():
        detections = detect(model, images)
        result[kind] = round(100 * float(np.mean([average_precision(detections, objects, c) for c in range(C)])), 1)
    return result


def mAP_from_detections(detections: list, objects: list) -> float:
    """Compute mean AP@0.5 percentage across all classes from precomputed detections."""
    return round(100 * float(np.mean([average_precision(detections, objects, c) for c in range(C)])), 1)


@torch.no_grad()
def batched_forward(
    model: nn.Module,
    images: torch.Tensor,
    *,
    layer: int | None = None,
    batch_size: int = 256,
) -> Iterator:
    """Yield fp16-autocast ``model`` outputs over ``images`` in ``batch_size`` chunks."""
    model.eval()
    for start in range(0, len(images), batch_size):
        with torch.autocast("cuda", dtype=torch.float16):
            layer_outputs = model(images[start : start + batch_size])
        yield layer_outputs if layer is None else layer_outputs[layer]


@torch.no_grad()
def classify_detections(
    image_detections: dict,
    ground_truth: tuple,
    *,
    min_score: float = 0.3,
    iou_threshold: float = 0.5,
) -> dict:
    """Classify one image's score-filtered detections into primary, duplicate, and false_positive.

    Matches score-sorted detections greedily against same-class ground-truth boxes:
    the highest-scoring match per GT box becomes ``primary``, subsequent hits become
    ``duplicate``, and unmatched or low-IoU predictions become ``false_positive``.
    """
    true_boxes = ground_truth[0].detach().cpu().float()
    true_labels = ground_truth[1].detach().cpu().long()
    boxes = image_detections["boxes"].detach().cpu().float()
    scores = image_detections["scores"].detach().cpu().float()
    labels = image_detections["labels"].detach().cpu().long()

    keep = scores >= min_score
    source_indices = keep.nonzero(as_tuple=False).flatten()
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    order = torch.argsort(scores, descending=True)
    source_indices = source_indices[order]
    boxes, scores, labels = boxes[order], scores[order], labels[order]

    # Compute the full detection-vs-GT IoU matrix once and mask out cross-class pairs.
    if len(scores) > 0 and len(true_boxes) > 0:
        iou_mat = box_iou(boxes, true_boxes).masked_fill(
            labels[:, None] != true_labels[None, :],
            -1.0,
        )
        best_ious, best_gt = iou_mat.max(dim=1)
    else:
        best_ious = torch.zeros(len(scores))
        best_gt = torch.full((len(scores),), -1, dtype=torch.long)

    gt_matched = torch.zeros(len(true_boxes), dtype=torch.bool)
    status, matched_gt_indices = [], []
    n_primary = n_duplicates = 0

    for best_iou, gt_box_idx in zip(best_ious.tolist(), best_gt.tolist()):
        if gt_box_idx < 0 or best_iou < iou_threshold:
            status.append("false_positive")
            matched_gt_indices.append(-1)
        elif not gt_matched[gt_box_idx]:
            gt_matched[gt_box_idx] = True
            status.append("primary")
            matched_gt_indices.append(gt_box_idx)
            n_primary += 1
        else:
            status.append("duplicate")
            matched_gt_indices.append(gt_box_idx)
            n_duplicates += 1

    return {
        "boxes": boxes,
        "scores": scores,
        "source_indices": source_indices,
        "status": status,
        "matched_gt_indices": matched_gt_indices,
        "n_objects": len(true_boxes),
        "n_kept": len(scores),
        "n_primary": n_primary,
        "n_duplicates": n_duplicates,
    }


@torch.no_grad()
def summarize_detections(
    detections: list,
    objects: list,
    *,
    min_score: float = 0.3,
    iou_threshold: float = 0.5,
) -> dict:
    """Aggregate duplicate counts, primary/duplicate scores, and per-object query hits."""
    n_objects = n_primary = n_duplicates = 0
    primary_scores, dup_scores, per_image_hits = [], [], []

    for image_detections, ground_truth in zip(detections, objects):
        classified = classify_detections(
            image_detections,
            ground_truth,
            min_score=min_score,
            iou_threshold=iou_threshold,
        )
        n_objects += classified["n_objects"]
        n_primary += classified["n_primary"]
        n_duplicates += classified["n_duplicates"]

        hits: dict[int, list] = {}
        for query_idx, match_status, gt_box_idx, score in zip(
            classified["source_indices"].tolist(),
            classified["status"],
            classified["matched_gt_indices"],
            classified["scores"].tolist(),
        ):
            if match_status == "false_positive":
                continue
            hits.setdefault(gt_box_idx, []).append(query_idx)
            (primary_scores if match_status == "primary" else dup_scores).append(float(score))
        per_image_hits.append(hits)

    return {
        "duplicate_rate": round(n_duplicates / max(n_primary + n_duplicates, 1), 4),
        "duplicates_per_object": round(n_duplicates / max(n_objects, 1), 4),
        "n_objects": n_objects,
        "n_primary": n_primary,
        "n_duplicates": n_duplicates,
        "primary_scores": primary_scores,
        "dup_scores": dup_scores,
        "per_image_hits": per_image_hits,
    }


@torch.no_grad()
def apply_nms_to_detections(detections: list, nms_iou: float = 0.7) -> list:
    """Apply ``batched_nms`` to returned detections."""
    filtered = []
    for image_detections in detections:
        keep = batched_nms(image_detections["boxes"], image_detections["scores"], image_detections["labels"], nms_iou)
        filtered.append({field: image_detections[field][keep] for field in ("boxes", "scores", "labels")})
    return filtered


def make_flip_rate_hook(*, probe_size: int = 32) -> Callable:
    """Create a per-epoch callback tracking Hungarian assignment flips on a fixed probe batch."""
    tracked_model_ref, prev_assignments, probe_batch = None, None, None

    @torch.no_grad()
    def on_epoch_end(epoch_1based: int, model: nn.Module, entry: dict) -> dict:
        """Compute assignment flip rate vs the previous epoch on the probe batch."""
        nonlocal tracked_model_ref, prev_assignments, probe_batch
        # Accept (epoch_1based, entry) to conform to train_detr's on_epoch_end hook contract.
        del epoch_1based, entry
        if probe_batch is None:
            images, _, targets, _ = load_datasets()
            probe_batch = (images[:probe_size], targets[:probe_size])

        # Reset previous assignments when a new model instance starts training (e.g., next seed).
        if tracked_model_ref is None or tracked_model_ref() is not model:
            tracked_model_ref, prev_assignments = weakref.ref(model), None

        images, targets = probe_batch
        was_training = model.training
        try:
            model.eval()
            with torch.autocast("cuda", dtype=torch.float16):
                logits, boxes = model(images)[-1]
            _, matched_queries, matched_objects = match(logits.float(), boxes.float(), targets)
            num_probe_objects = sum(len(target[0]) for target in targets)
            curr_assignments = torch.full((num_probe_objects,), -1, dtype=torch.long, device=logits.device)
            curr_assignments[matched_objects] = matched_queries

            metrics: dict[str, int | float] = {"assignment_probe_objects": curr_assignments.numel()}
            if prev_assignments is not None:
                valid = (prev_assignments >= 0) & (curr_assignments >= 0)
                flips = (curr_assignments != prev_assignments) & valid
                metrics["assignment_flip_rate"] = (
                    float(flips[valid].float().mean().item()) if valid.any() else 0.0
                )
            prev_assignments = curr_assignments
            return metrics
        finally:
            model.train(was_training)

    return on_epoch_end


@torch.no_grad()
def evaluate_full_suite(
    model: nn.Module,
    detect: Callable = detect,
    test_sets: dict | None = None,
    *,
    n_layers: int = 3,
    min_score_dup: float = 0.3,
    nms_iou: float = 0.7,
) -> dict:
    """Run standard evaluation, NMS@0.7 comparison, duplicate rate, and per-layer mAP."""
    if test_sets is None:
        _, _, _, test_sets = load_datasets()

    mAP_no_nms, mAP_nms_07, duplicate_rate_at_03, layer_mAP_no_nms = {}, {}, {}, {}
    for split_name, (images, objects) in test_sets.items():
        final_layer_detections = detect(model, images)
        map_no_nms = mAP_from_detections(final_layer_detections, objects)
        dup_rate = summarize_detections(final_layer_detections, objects, min_score=min_score_dup)["duplicate_rate"]
        layer_maps = [
            mAP_from_detections(detect(model, images, layer=layer_idx), objects)
            for layer_idx in range(max(n_layers - 1, 0))
        ]
        # Reuse final_layer_detections for the last decoder layer instead of running a duplicate pass.
        layer_maps.append(map_no_nms)

        mAP_no_nms[split_name] = map_no_nms
        mAP_nms_07[split_name] = mAP_from_detections(
            apply_nms_to_detections(final_layer_detections, nms_iou=nms_iou),
            objects,
        )
        duplicate_rate_at_03[split_name] = dup_rate
        layer_mAP_no_nms[split_name] = layer_maps

    return {
        "mAP_no_nms": mAP_no_nms,
        "mAP_nms_07": mAP_nms_07,
        "duplicate_rate_at_03": duplicate_rate_at_03,
        "layer_mAP_no_nms": layer_mAP_no_nms,
    }

