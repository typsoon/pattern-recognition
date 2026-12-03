"""Immutable starter evaluation (`detect`, `average_precision`, `evaluate`) and shared diagnostics.

DO NOT MODIFY `detect`, `average_precision`, or `evaluate`. Personas with custom
scoring (e.g., sigmoid focal logits instead of softmax) should pass `detect=custom_detect`
to `evaluate(model, detect=custom_detect)` and `evaluate_full_suite(model, detect=custom_detect)`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn
from torchvision.ops import batched_nms, box_iou

from common import C, SIZE, corners, load_datasets
from plots import classify_detections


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
    """Compute mean AP@0.5 percentage across all classes from precomputed detections.

    Args:
        detections: Per-image prediction dictionaries returned by ``detect``.
        objects: Per-image ground-truth ``(boxes, labels)`` tuples.

    Returns:
        Mean average precision percentage rounded to one decimal place.
    """
    return round(100 * float(np.mean([average_precision(detections, objects, c) for c in range(C)])), 1)


_mAP_from_detections = mAP_from_detections


@torch.no_grad()
def duplicate_stats(
    detections: list,
    objects: list,
    *,
    min_score: float = 0.3,
    iou_threshold: float = 0.5,
) -> dict:
    """Aggregate duplicate detection statistics across a dataset split at ``min_score``.

    Args:
        detections: Per-image prediction dictionaries returned by ``detect``.
        objects: Per-image ground-truth ``(boxes, labels)`` tuples.
        min_score: Minimum confidence threshold for kept predictions.
        iou_threshold: Minimum IoU required to match a prediction to a ground-truth box.

    Returns:
        Dictionary containing ``duplicate_rate``, ``duplicates_per_object``, and raw counts.
    """
    n_objects = 0
    n_kept = 0
    n_primary = 0
    n_duplicates = 0
    n_false_positives = 0

    # Uses `classify_detections()` so duplicate counts mirror `average_precision`'s greedy matching.
    for det, obj in zip(detections, objects):
        info = classify_detections(det, obj, min_score=min_score, iou_threshold=iou_threshold)
        n_objects += info["n_objects"]
        n_kept += info["n_kept"]
        n_primary += info["n_primary"]
        n_duplicates += info["n_duplicates"]
        n_false_positives += info["n_false_positives"]

    return {
        "duplicate_rate": round(n_duplicates / max(n_primary + n_duplicates, 1), 4),
        "duplicates_per_object": round(n_duplicates / max(n_objects, 1), 4),
        "n_objects": n_objects,
        "n_kept": n_kept,
        "n_primary": n_primary,
        "n_duplicates": n_duplicates,
        "n_false_positives": n_false_positives,
    }


@torch.no_grad()
def apply_nms_to_detections(detections: list, nms_iou: float = 0.7) -> list:
    """Apply ``batched_nms`` to returned detections.

    Args:
        detections: Per-image prediction dictionaries returned by any detect callable.
        nms_iou: IoU suppression threshold passed to ``batched_nms``.

    Returns:
        Filtered per-image detection dictionaries in the same schema as ``detect``.
    """
    filtered = []
    for det in detections:
        keep = batched_nms(det["boxes"], det["scores"], det["labels"], nms_iou)
        filtered.append(
            {
                "boxes": det["boxes"][keep],
                "scores": det["scores"][keep],
                "labels": det["labels"][keep],
            }
        )
    return filtered


@torch.no_grad()
def evaluate_with_nms(
    model: nn.Module,
    detect: Callable = detect,
    test_sets: dict | None = None,
    nms_iou: float = 0.7,
) -> dict:
    """Compute diagnostic-only mAP with NMS applied (never replaces ``evaluate()``).

    Args:
        model: Trained detection model under evaluation.
        detect: Detection callable matching the starter ``detect(model, images)`` signature.
        test_sets: Optional mapping from split name to ``(images, objects)``. Loaded if omitted.
        nms_iou: IoU suppression threshold passed to ``apply_nms_to_detections``.

    Returns:
        Mapping from split name to mAP@0.5 percentage after NMS.
    """
    if test_sets is None:
        _, _, _, test_sets = load_datasets()
    result = {}
    for kind, (images, objects) in test_sets.items():
        detections = apply_nms_to_detections(detect(model, images), nms_iou=nms_iou)
        result[kind] = mAP_from_detections(detections, objects)
    return result


@torch.no_grad()
def layer_mAP(
    model: nn.Module,
    detect: Callable = detect,
    test_sets: dict | None = None,
    n_layers: int = 3,
) -> dict:
    """Evaluate no-NMS mAP@0.5 across every decoder layer ``0 .. n_layers - 1``.

    Args:
        model: Trained detection model supporting ``detect(model, images, layer=...)``.
        detect: Detection callable accepting an optional ``layer`` keyword argument.
        test_sets: Optional mapping from split name to ``(images, objects)``. Loaded if omitted.
        n_layers: Number of decoder layers to probe.

    Returns:
        Mapping from split name to lists of per-layer mAP@0.5 percentages.
    """
    if test_sets is None:
        _, _, _, test_sets = load_datasets()
    out = {}
    for kind, (images, objects) in test_sets.items():
        out[kind] = [
            mAP_from_detections(detect(model, images, layer=layer_idx), objects)
            for layer_idx in range(n_layers)
        ]
    return out


@torch.no_grad()
def _evaluate_split(
    model: nn.Module,
    images: torch.Tensor,
    objects: list,
    *,
    detect_fn: Callable,
    n_layers: int,
    min_score_dup: float,
    nms_iou: float,
) -> dict:
    """Compute primary and diagnostic metrics for a single dataset split.

    Args:
        model: Model under evaluation.
        images: Image tensor batch for one split.
        objects: Ground-truth ``(boxes, labels)`` list for the split.
        detect_fn: Detection callable used for inference.
        n_layers: Number of decoder layers to evaluate.
        min_score_dup: Minimum confidence score used for duplicate statistics.
        nms_iou: IoU threshold for the NMS diagnostic pass.

    Returns:
        Dictionary containing ``map_no_nms``, ``map_nms``, ``dup_stats``, and ``per_layer_map``.
    """
    # Reuse final-layer predictions for no-NMS mAP, NMS@0.7 diagnostic, dup stats, and last layer mAP.
    last_dets = detect_fn(model, images)
    map_no_nms = mAP_from_detections(last_dets, objects)
    map_nms = mAP_from_detections(apply_nms_to_detections(last_dets, nms_iou=nms_iou), objects)
    dup_stats = duplicate_stats(last_dets, objects, min_score=min_score_dup)

    per_layer = [
        mAP_from_detections(detect_fn(model, images, layer=layer_idx), objects)
        for layer_idx in range(max(n_layers - 1, 0))
    ]
    per_layer.append(map_no_nms)
    return {
        "map_no_nms": map_no_nms,
        "map_nms": map_nms,
        "dup_stats": dup_stats,
        "per_layer_map": per_layer,
    }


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
    """Run standard evaluation + NMS comparison + duplicate stats + per-layer mAP in one pass.

    Args:
        model: Trained detection model under evaluation.
        detect: Detection callable matching ``detect(model, images, layer=...)``.
        test_sets: Optional mapping from split name to ``(images, objects)``. Loaded if omitted.
        n_layers: Number of decoder layers to evaluate.
        min_score_dup: Minimum confidence score used for duplicate statistics.
        nms_iou: IoU threshold used for the NMS diagnostic metric.

    Returns:
        Standard suite dictionary consumed by ``train_or_load`` and ``save_summary``.
    """
    if test_sets is None:
        _, _, _, test_sets = load_datasets()

    mAP_no_nms = {}
    mAP_nms_07 = {}
    duplicate_rate_at_03 = {}
    duplicate_details_at_03 = {}
    layer_mAP_no_nms = {}

    for kind, (images, objects) in test_sets.items():
        split_metrics = _evaluate_split(
            model,
            images,
            objects,
            detect_fn=detect,
            n_layers=n_layers,
            min_score_dup=min_score_dup,
            nms_iou=nms_iou,
        )
        mAP_no_nms[kind] = split_metrics["map_no_nms"]
        mAP_nms_07[kind] = split_metrics["map_nms"]
        duplicate_rate_at_03[kind] = split_metrics["dup_stats"]["duplicate_rate"]
        duplicate_details_at_03[kind] = split_metrics["dup_stats"]
        layer_mAP_no_nms[kind] = split_metrics["per_layer_map"]

    return {
        "mAP_no_nms": mAP_no_nms,
        "mAP_nms_07": mAP_nms_07,
        "duplicate_rate_at_03": duplicate_rate_at_03,
        "duplicate_details_at_03": duplicate_details_at_03,
        "layer_mAP_no_nms": layer_mAP_no_nms,
    }

