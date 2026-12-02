"""Immutable starter evaluation (`detect`, `average_precision`, `evaluate`) and shared diagnostics.

DO NOT MODIFY `detect`, `average_precision`, or `evaluate`. Personas with custom
scoring (e.g., sigmoid focal logits instead of softmax) should pass `detect=custom_detect`
to `evaluate(model, detect=custom_detect)` and `evaluate_full_suite(model, detect=custom_detect)`.
"""

import numpy as np
import torch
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
            b, s, l = b[keep], s[keep], l[keep]
            if nms_iou is not None:
                keep = batched_nms(b, s, l, nms_iou)
                b, s, l = b[keep], s[keep], l[keep]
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


@torch.no_grad()
def duplicate_stats(detections, objects, *, min_score=0.3, iou_threshold=0.5):
    """Aggregate duplicate detection statistics across a dataset split at `min_score`."""
    n_objects = 0
    n_kept = 0
    n_primary = 0
    n_duplicates = 0
    n_false_positives = 0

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
def apply_nms_to_detections(detections, nms_iou=0.7):
    """Apply `batched_nms` to an existing list of detections (diagnostic comparisons only)."""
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
def evaluate_with_nms(model, detect=detect, test_sets=None, nms_iou=0.7):
    """Diagnostic-only mAP with NMS applied to detections (never replaces `evaluate()`)."""
    if test_sets is None:
        _, _, _, test_sets = load_datasets()
    result = {}
    for kind, (images, objects) in test_sets.items():
        detections = apply_nms_to_detections(detect(model, images), nms_iou=nms_iou)
        result[kind] = round(100 * float(np.mean([average_precision(detections, objects, c) for c in range(C)])), 1)
    return result


@torch.no_grad()
def layer_mAP(model, detect=detect, test_sets=None, n_layers=3):
    """Evaluate no-NMS mAP@0.5 across every decoder layer `0 .. n_layers - 1`."""
    if test_sets is None:
        _, _, _, test_sets = load_datasets()
    out = {}
    for kind, (images, objects) in test_sets.items():
        scores = []
        for layer_idx in range(n_layers):
            dets = detect(model, images, layer=layer_idx)
            scores.append(round(100 * float(np.mean([average_precision(dets, objects, c) for c in range(C)])), 1))
        out[kind] = scores
    return out


@torch.no_grad()
def evaluate_full_suite(
    model,
    detect=detect,
    test_sets=None,
    *,
    n_layers=3,
    min_score_dup=0.3,
    nms_iou=0.7,
):
    """Run standard evaluation + NMS comparison + duplicate stats + per-layer mAP in one pass."""
    if test_sets is None:
        _, _, _, test_sets = load_datasets()

    mAP_no_nms = {}
    mAP_nms_07 = {}
    duplicate_rate_at_03 = {}
    duplicate_details_at_03 = {}
    layer_mAP_no_nms = {}

    for kind, (images, objects) in test_sets.items():
        last_dets = detect(model, images, layer=-1)
        mAP_no_nms[kind] = round(
            100 * float(np.mean([average_precision(last_dets, objects, c) for c in range(C)])),
            1,
        )
        nms_dets = apply_nms_to_detections(last_dets, nms_iou=nms_iou)
        mAP_nms_07[kind] = round(
            100 * float(np.mean([average_precision(nms_dets, objects, c) for c in range(C)])),
            1,
        )
        stats = duplicate_stats(last_dets, objects, min_score=min_score_dup)
        duplicate_rate_at_03[kind] = stats["duplicate_rate"]
        duplicate_details_at_03[kind] = stats

        per_layer = []
        for layer_idx in range(max(n_layers - 1, 0)):
            layer_dets = detect(model, images, layer=layer_idx)
            per_layer.append(
                round(100 * float(np.mean([average_precision(layer_dets, objects, c) for c in range(C)])), 1)
            )
        per_layer.append(mAP_no_nms[kind])
        layer_mAP_no_nms[kind] = per_layer

    return {
        "mAP_no_nms": mAP_no_nms,
        "mAP_nms_07": mAP_nms_07,
        "duplicate_rate_at_03": duplicate_rate_at_03,
        "duplicate_details_at_03": duplicate_details_at_03,
        "layer_mAP_no_nms": layer_mAP_no_nms,
    }

