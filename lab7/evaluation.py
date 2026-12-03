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
    """Compute mean AP@0.5 percentage across all classes from precomputed detections.

    Args:
        detections: Per-image prediction dictionaries returned by ``detect``.
        objects: Per-image ground-truth ``(boxes, labels)`` tuples.

    Returns:
        Mean average precision percentage rounded to one decimal place.
    """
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
            out = model(images[start : start + batch_size])
        yield out if layer is None else out[layer]


@torch.no_grad()
def classify_detections(
    det: dict,
    obj: tuple,
    *,
    min_score: float = 0.3,
    iou_threshold: float = 0.5,
) -> dict:
    """Classify one image's detections into primary, duplicate, and false_positive."""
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
    status, matched_gt_indices, matched_ious = [], [], []
    n_primary = n_duplicates = n_false_positives = 0

    for k in range(len(scores)):
        same_class = (true_labels == int(labels[k])).nonzero(as_tuple=False).flatten()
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


@torch.no_grad()
def summarize_detections(
    detections: list,
    objects: list,
    *,
    min_score: float = 0.3,
    iou_threshold: float = 0.5,
) -> dict:
    """Aggregate classification counts, scores, IoUs, and per-object query hits across a split."""
    n_objects = n_kept = n_primary = n_duplicates = n_false_positives = 0
    primary_scores, primary_ious, dup_scores, dup_ious, fp_scores = [], [], [], [], []
    per_image_hits, per_image_ordered_qs = [], []

    for det, obj in zip(detections, objects):
        info = classify_detections(det, obj, min_score=min_score, iou_threshold=iou_threshold)
        n_objects += info["n_objects"]
        n_kept += info["n_kept"]
        n_primary += info["n_primary"]
        n_duplicates += info["n_duplicates"]
        n_false_positives += info["n_false_positives"]

        ordered_qs = info["source_indices"].tolist()
        per_image_ordered_qs.append(ordered_qs)
        hits: dict[int, list] = {}
        for q_idx, tag, gt_idx, score, iou_val in zip(
            ordered_qs,
            info["status"],
            info["matched_gt_indices"],
            info["scores"].tolist(),
            info["matched_ious"],
        ):
            if tag == "false_positive":
                fp_scores.append(float(score))
                continue
            hits.setdefault(gt_idx, []).append(q_idx)
            if tag == "primary":
                primary_scores.append(float(score))
                primary_ious.append(float(iou_val))
            else:
                dup_scores.append(float(score))
                dup_ious.append(float(iou_val))
        per_image_hits.append(hits)

    return {
        "duplicate_rate": round(n_duplicates / max(n_primary + n_duplicates, 1), 4),
        "duplicates_per_object": round(n_duplicates / max(n_objects, 1), 4),
        "n_objects": n_objects,
        "n_kept": n_kept,
        "n_primary": n_primary,
        "n_duplicates": n_duplicates,
        "n_false_positives": n_false_positives,
        "primary_scores": primary_scores,
        "primary_ious": primary_ious,
        "dup_scores": dup_scores,
        "dup_ious": dup_ious,
        "fp_scores": fp_scores,
        "per_image_hits": per_image_hits,
        "per_image_ordered_qs": per_image_ordered_qs,
    }


@torch.no_grad()
def duplicate_stats(
    detections: list,
    objects: list,
    *,
    min_score: float = 0.3,
    iou_threshold: float = 0.5,
) -> dict:
    """Aggregate duplicate detection counts and rates across a dataset split at ``min_score``."""
    summary = summarize_detections(detections, objects, min_score=min_score, iou_threshold=iou_threshold)
    keys = (
        "duplicate_rate",
        "duplicates_per_object",
        "n_objects",
        "n_kept",
        "n_primary",
        "n_duplicates",
        "n_false_positives",
    )
    return {k: summary[k] for k in keys}


@torch.no_grad()
def apply_nms_to_detections(detections: list, nms_iou: float = 0.7) -> list:
    """Apply ``batched_nms`` to returned detections."""
    filtered = []
    for det in detections:
        keep = batched_nms(det["boxes"], det["scores"], det["labels"], nms_iou)
        filtered.append({k: det[k][keep] for k in ("boxes", "scores", "labels")})
    return filtered


def make_flip_rate_hook(
    probe_images: torch.Tensor | None = None,
    probe_targets: list | None = None,
    *,
    probe_size: int = 32,
    split_mask: torch.Tensor | None = None,
    test_sets: dict | None = None,
    eval_epochs: set | None = None,
    min_score: float = 0.3,
) -> Callable:
    """Create a per-epoch callback tracking Hungarian assignment flips (and optional checkpoint evals)."""
    prev_model, previous = None, None
    probe = None if probe_images is None or probe_targets is None else (probe_images, probe_targets)

    @torch.no_grad()
    def on_epoch_end(epoch_1based: int, model: nn.Module, entry: dict) -> dict:
        nonlocal prev_model, previous, probe
        del entry
        if probe is None:
            images, _, targets, _ = load_datasets()
            norm_targets = [(t["labels"], t["boxes"]) if isinstance(t, dict) else t for t in targets[:probe_size]]
            probe = (images[:probe_size], norm_targets)
        if prev_model is None or prev_model() is not model:
            prev_model, previous = weakref.ref(model), None

        images, targets = probe
        was_training = model.training
        metrics = {}
        try:
            model.eval()
            with torch.autocast("cuda", dtype=torch.float16):
                logits, boxes = model(images)[-1]
            _, query, obj = match(logits.float(), boxes.float(), targets)
            n_obj = sum(len(t[0]) for t in targets)
            current = torch.full((n_obj,), -1, dtype=torch.long, device=logits.device)
            current[obj] = query

            if split_mask is None:
                metrics["assignment_probe_objects"] = current.numel()
            if previous is not None:
                valid = (previous >= 0) & (current >= 0)
                flips = (current != previous) & valid
                if split_mask is not None:
                    sc_valid = valid & split_mask
                    fl_valid = valid & (~split_mask)
                    metrics["flip_rate_all"] = round(float(flips[valid].float().mean().item()), 4) if valid.any() else 0.0
                    metrics["flip_rate_scattered"] = round(float(flips[sc_valid].float().mean().item()), 4) if sc_valid.any() else 0.0
                    metrics["flip_rate_flock"] = round(float(flips[fl_valid].float().mean().item()), 4) if fl_valid.any() else 0.0
                else:
                    metrics["assignment_flip_rate"] = float(flips[valid].float().mean().item()) if valid.any() else 0.0
            previous = current

            if test_sets and eval_epochs and epoch_1based in eval_epochs:
                for split, (imgs, objs) in test_sets.items():
                    dets = detect(model, imgs)
                    dets_nms = apply_nms_to_detections(dets, nms_iou=0.7)
                    metrics[f"{split}_mAP"] = mAP_from_detections(dets, objs)
                    metrics[f"{split}_mAP_nms07"] = mAP_from_detections(dets_nms, objs)
                    metrics[f"{split}_dup_rate"] = duplicate_stats(dets, objs, min_score=min_score)["duplicate_rate"]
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
    """Run standard evaluation + NMS comparison + duplicate stats + per-layer mAP in one pass."""
    if test_sets is None:
        _, _, _, test_sets = load_datasets()

    mAP_no_nms, mAP_nms_07, duplicate_rate_at_03, duplicate_details_at_03, layer_mAP_no_nms = {}, {}, {}, {}, {}
    for kind, (images, objects) in test_sets.items():
        last_dets = detect(model, images)
        map_no_nms = mAP_from_detections(last_dets, objects)
        dup_stats = duplicate_stats(last_dets, objects, min_score=min_score_dup)
        per_layer = [
            mAP_from_detections(detect(model, images, layer=layer_idx), objects)
            for layer_idx in range(max(n_layers - 1, 0))
        ]
        per_layer.append(map_no_nms)

        mAP_no_nms[kind] = map_no_nms
        mAP_nms_07[kind] = mAP_from_detections(apply_nms_to_detections(last_dets, nms_iou=nms_iou), objects)
        duplicate_rate_at_03[kind] = dup_stats["duplicate_rate"]
        duplicate_details_at_03[kind] = dup_stats
        layer_mAP_no_nms[kind] = per_layer

    return {
        "mAP_no_nms": mAP_no_nms,
        "mAP_nms_07": mAP_nms_07,
        "duplicate_rate_at_03": duplicate_rate_at_03,
        "duplicate_details_at_03": duplicate_details_at_03,
        "layer_mAP_no_nms": layer_mAP_no_nms,
    }

