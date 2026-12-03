"""Part 1 — Shared Diagnostic Protocol (Duplicate Failure Mode Investigation).

Investigates why starter TinyDETR (without NMS) emits duplicate predictions:
1. Query specialization & spatial overlap (`scattered` and `flock` test splits).
2. Decoder layer-by-layer suppression (`detect(..., layer=k)`) + self/cross-attention probe.
3. Hungarian assignment flip rate across epochs & `no_object_weight=0.1` gradient starvation.
4. Scale-induced limits vs. fundamental DETR dynamics (+ optional 90-epoch run with
   `allow_long_part1=True`).

Run directly via `%run part1_diagnostics.py` in Colab (or locally with
`--no-drive-mount --output-dir <dir>`). Does not modify `results.csv` or top-level
`*_seed*.json` files consumed by `summary.py`.
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou

from checkpointing import checkpoint_paths, load_checkpoint, save_checkpoint, train_or_load
from common import C, SIZE, corners, load_datasets, make_set
from evaluation import (
    apply_nms_to_detections,
    detect,
    duplicate_stats,
    evaluate_full_suite,
    mAP_from_detections,
)
from experiment_utils import (
    add_output_arguments,
    atomic_json_save,
    load_summary,
    prepare_output_dir,
    tee_logs,
)
from loss import detr_loss, match
from network import TinyDETR
from plots import VARIANT_COLORS, classify_detections, label_bars, save_and_show
from training import train_detr

DEFAULT_MIN_SCORE = 0.3
DEFAULT_IOU_THRESHOLD = 0.5
DEFAULT_PROBE_SIZE = 64
DEFAULT_LONG_EPOCHS = 90
STRIDE_PX = 8.0

SIZE_BINS = (
    (12.0, "6-11 px\n(Flock)"),
    (22.0, "14-22 px\n(Medium)"),
    (float("inf"), "22-36 px\n(Large)"),
)
SPACING_BINS = (
    (1.0, "<1 cell\n(<8 px)"),
    (2.0, "1-2 cells\n(8-16 px)"),
    (4.0, "2-4 cells\n(16-32 px)"),
    (float("inf"), ">4 cells\n(>32 px)"),
)
DENSITY_BINS = (
    (3, "2-3 obj"),
    (6, "4-6 obj"),
    (14, "6-14 obj"),
    (float("inf"), "15+ obj"),
)


def _safe_mean(values: list) -> float:
    """Return the arithmetic mean of ``values``, or ``0.0`` when empty."""
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _assign_bin(value: float, bins: tuple) -> str:
    """Return the label of the first ``(upper_bound, label)`` threshold matching ``value``."""
    for upper, label in bins:
        if value <= upper:
            return label
    return bins[-1][1]


def _load_or_train_baseline(
    output_dir: Path,
    *,
    seed: int,
    epochs: int,
    force_retrain: bool,
    train_images: torch.Tensor,
    train_targets: list,
    test_sets: dict,
) -> tuple:
    """Load cached baseline weights for ``seed`` or train/cache via shared helpers."""
    paths = checkpoint_paths(output_dir, "baseline", seed)
    if not force_retrain and paths["ckpt"].is_file():
        model, _ = load_checkpoint(paths["ckpt"], TinyDETR)
        model.eval()
        summary = load_summary(output_dir, "baseline", seed)
        return model, summary

    model, _, summary = train_or_load(
        output_dir,
        variant="baseline",
        seed=seed,
        model_fn=TinyDETR,
        train_fn=lambda: train_detr(
            train_images=train_images,
            train_targets=train_targets,
            model_fn=TinyDETR,
            loss_fn=detr_loss,
            epochs=min(epochs, 30),
            seed=seed,
            label="baseline",
        ),
        eval_fn=lambda m: evaluate_full_suite(m, detect=detect, test_sets=test_sets),
        config={"d": 128, "n_queries": 40, "n_encoder": 3, "n_decoder": 3},
        force_retrain=force_retrain,
        note=f"epochs={min(epochs, 30)}",
    )
    model.eval()
    return model, summary


@torch.no_grad()
def _collect_layer_predictions(
    model: nn.Module,
    images: torch.Tensor,
    *,
    layer: int = -1,
    batch_size: int = 128,
) -> tuple:
    """Run ``model`` in eval mode on ``images`` and return fp32 CPU tensors for one layer.

    Args:
        model: Trained ``TinyDETR`` instance.
        images: Image batch tensor ``(N, 3, H, W)`` on CUDA/device.
        layer: Decoder layer index (``0..2`` or ``-1`` for final layer).
        batch_size: Mini-batch chunk size to bound VRAM usage.

    Returns:
        Tuple ``(scores, labels, boxes_xyxy, boxes_cxcywh)`` on CPU in ``float32``.
    """
    model.eval()
    all_scores, all_labels, all_xyxy, all_cxcywh = [], [], [], []
    for start in range(0, len(images), batch_size):
        with torch.autocast("cuda", dtype=torch.float16):
            logits, boxes = model(images[start : start + batch_size])[layer]
        probs_fg = logits.float().softmax(-1)[..., :C]
        scores, labels = probs_fg.max(-1)
        boxes_cxcywh = boxes.float()
        boxes_xyxy = corners(boxes_cxcywh) * SIZE
        all_scores.append(scores.cpu())
        all_labels.append(labels.cpu())
        all_xyxy.append(boxes_xyxy.cpu())
        all_cxcywh.append(boxes_cxcywh.cpu())
    return (
        torch.cat(all_scores, dim=0),
        torch.cat(all_labels, dim=0),
        torch.cat(all_xyxy, dim=0),
        torch.cat(all_cxcywh, dim=0),
    )


def _match_image_queries(
    img_scores: torch.Tensor,
    img_labels: torch.Tensor,
    img_boxes_xyxy: torch.Tensor,
    obj: tuple,
    *,
    min_score: float,
    iou_threshold: float,
) -> dict:
    """Classify one image's queries via ``plots.classify_detections`` and group hits by GT object."""
    det = {"boxes": img_boxes_xyxy, "scores": img_scores, "labels": img_labels}
    info = classify_detections(det, obj, min_score=min_score, iou_threshold=iou_threshold)
    ordered_qs = info["source_indices"].tolist()

    object_hits = {}
    primary_scores, primary_ious = [], []
    dup_scores, dup_ious, fp_scores = [], [], []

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
        object_hits.setdefault(gt_idx, []).append(q_idx)
        if tag == "primary":
            primary_scores.append(float(score))
            primary_ious.append(float(iou_val))
        else:
            dup_scores.append(float(score))
            dup_ious.append(float(iou_val))

    return {
        "ordered_qs": ordered_qs,
        "object_hits": object_hits,
        "n_objects": info["n_objects"],
        "primary_scores": primary_scores,
        "primary_ious": primary_ious,
        "dup_scores": dup_scores,
        "dup_ious": dup_ious,
        "fp_scores": fp_scores,
    }


def _summarize_query_fields(
    scores: torch.Tensor,
    boxes_cxcywh: torch.Tensor,
    *,
    min_score: float,
) -> list:
    """Compute per-query mean `(cx, cy)` receptive field centers and firing rates in pixels."""
    n_queries = scores.shape[1]
    per_query = []
    for q in range(n_queries):
        active = scores[:, q] >= min_score
        active_count = int(active.sum().item())
        cx_px = boxes_cxcywh[:, q, 0] * SIZE
        cy_px = boxes_cxcywh[:, q, 1] * SIZE
        # Fall back to all predictions when a query never exceeds `min_score` so centers stay finite.
        sample_cx = cx_px[active] if active_count > 0 else cx_px
        sample_cy = cy_px[active] if active_count > 0 else cy_px
        per_query.append(
            {
                "query_idx": q,
                "active_rate": round(active_count / max(len(scores), 1), 4),
                "mean_cx_px": round(float(sample_cx.mean().item()), 2),
                "mean_cy_px": round(float(sample_cy.mean().item()), 2),
                "std_cx_px": round(float(sample_cx.std(unbiased=False).item()), 2),
                "std_cy_px": round(float(sample_cy.std(unbiased=False).item()), 2),
                "mean_score": round(float(scores[:, q].mean().item()), 4),
                "mean_active_score": round(float(scores[active, q].mean().item()), 4) if active_count > 0 else 0.0,
            }
        )
    return per_query


def _analyze_split_specialization(
    model: nn.Module,
    images: torch.Tensor,
    objects: list,
    *,
    min_score: float,
    iou_threshold: float,
) -> dict:
    """Measure per-query receptive fields and co-firing frequency on one split."""
    scores, labels, boxes_xyxy, boxes_cxcywh = _collect_layer_predictions(model, images, layer=-1)
    n_queries = scores.shape[1]
    per_query = _summarize_query_fields(scores, boxes_cxcywh, min_score=min_score)

    cofire = np.zeros((n_queries, n_queries), dtype=np.int64)
    primary_scores, primary_ious = [], []
    dup_scores, dup_ious, fp_scores = [], [], []
    n_objects_total, n_hit_objects, n_multi_query_objects = 0, 0, 0
    total_hits_on_objects = 0

    for idx in range(len(objects)):
        info = _match_image_queries(
            scores[idx], labels[idx], boxes_xyxy[idx], objects[idx],
            min_score=min_score, iou_threshold=iou_threshold,
        )
        n_objects_total += info["n_objects"]
        primary_scores.extend(info["primary_scores"])
        primary_ious.extend(info["primary_ious"])
        dup_scores.extend(info["dup_scores"])
        dup_ious.extend(info["dup_ious"])
        fp_scores.extend(info["fp_scores"])

        for hit_qs in info["object_hits"].values():
            n_hit_objects += 1
            total_hits_on_objects += len(hit_qs)
            if len(hit_qs) < 2:
                continue
            n_multi_query_objects += 1
            for qa, qb in combinations(hit_qs, 2):
                cofire[qa, qb] += 1
                cofire[qb, qa] += 1

    centers = np.array([[q["mean_cx_px"], q["mean_cy_px"]] for q in per_query], dtype=float)
    dist_mat = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    iu_a, iu_b = np.triu_indices(n_queries, k=1)
    pair_weights = cofire[iu_a, iu_b]
    all_pair_dist = float(dist_mat[iu_a, iu_b].mean())
    cofire_dist = (
        float((dist_mat[iu_a, iu_b] * pair_weights).sum() / pair_weights.sum())
        if pair_weights.sum() > 0
        else 0.0
    )

    order = np.argsort(-pair_weights)
    top_pairs = [
        {
            "q_a": int(iu_a[idx]),
            "q_b": int(iu_b[idx]),
            "cofire_count": int(pair_weights[idx]),
            "center_dist_px": round(float(dist_mat[iu_a[idx], iu_b[idx]]), 2),
        }
        for idx in order[:12]
        if pair_weights[idx] > 0
    ]

    return {
        "n_objects": n_objects_total,
        "n_hit_objects": n_hit_objects,
        "n_multi_query_objects": n_multi_query_objects,
        "multi_query_object_fraction": round(n_multi_query_objects / max(n_hit_objects, 1), 4),
        "mean_queries_per_hit_object": round(total_hits_on_objects / max(n_hit_objects, 1), 3),
        "duplicate_rate": round(len(dup_scores) / max(len(primary_scores) + len(dup_scores), 1), 4),
        "primary_mean_score": round(_safe_mean(primary_scores), 4),
        "duplicate_mean_score": round(_safe_mean(dup_scores), 4),
        "fp_mean_score": round(_safe_mean(fp_scores), 4),
        "primary_mean_iou": round(_safe_mean(primary_ious), 4),
        "duplicate_mean_iou": round(_safe_mean(dup_ious), 4),
        "all_pair_mean_center_dist_px": round(all_pair_dist, 2),
        "cofiring_pair_mean_center_dist_px": round(cofire_dist, 2),
        "per_query": per_query,
        "top_cofiring_pairs": top_pairs,
    }


def analyze_query_specialization(
    model: nn.Module,
    test_sets: dict,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict:
    """Run Diagnostic 1: query receptive-field specialization and co-firing overlap.

    Args:
        model: Trained baseline ``TinyDETR`` model.
        test_sets: Test split dictionary ``{split: (images, objects)}``.
        min_score: Minimum confidence cutoff for active query firings.
        iou_threshold: Minimum IoU cutoff to assign a query firing to a GT object.

    Returns:
        Dictionary keyed by split (``scattered``, ``flock``) with per-query and pair stats.
    """
    return {
        split: _analyze_split_specialization(
            model, images, objects, min_score=min_score, iou_threshold=iou_threshold
        )
        for split, (images, objects) in test_sets.items()
    }


@torch.no_grad()
def _probe_decoder_attention(
    model: nn.Module,
    images: torch.Tensor,
    objects: list,
    *,
    min_score: float,
    iou_threshold: float,
    probe_limit: int = 64,
) -> list:
    """Measure per-layer self-attention entropy and duplicate vs non-duplicate attention overlap."""
    model.eval()
    sub_images = images[:probe_limit]
    sub_objects = objects[:probe_limit]
    tokens = model.backbone(sub_images.float() / 255 - 0.5).flatten(2).transpose(1, 2)
    memory = model.encoder(tokens + model.position)
    h = model.queries.expand(len(sub_images), -1, -1)
    q_count = h.shape[1]
    log_q = math.log(max(q_count, 2))
    layer_stats = []

    for layer_idx, layer in enumerate(model.decoder):
        # Match TinyDETR.decode (norm_first=False, eval mode dropout=identity) while capturing attn weights.
        sa_out, sa_w = layer.self_attn(h, h, h, need_weights=True, average_attn_weights=True)
        x_post_sa = layer.norm1(h + sa_out)
        _, ca_w = layer.multihead_attn(x_post_sa, memory, memory, need_weights=True, average_attn_weights=True)
        h = layer(h, memory)
        z = model.norm(h)
        logits = model.class_head(z).float().cpu()
        boxes_cxcywh = model.box_head(z).sigmoid().float().cpu()

        probs_fg = logits.softmax(-1)[..., :C]
        scores, labels = probs_fg.max(-1)
        boxes_xyxy = corners(boxes_cxcywh) * SIZE
        sa_cpu = sa_w.float().cpu()
        ca_norm = F.normalize(ca_w.float().cpu(), p=2, dim=-1)

        entropies = -(sa_cpu * sa_cpu.clamp_min(1e-12).log()).sum(dim=-1) / log_q
        diag_weights = sa_cpu.diagonal(dim1=1, dim2=2)

        dup_sa, dup_ca, other_sa, other_ca = [], [], [], []
        for idx, obj in enumerate(sub_objects):
            info = _match_image_queries(
                scores[idx], labels[idx], boxes_xyxy[idx], obj,
                min_score=min_score, iou_threshold=iou_threshold,
            )
            dup_pair_set = set()
            for hit_qs in info["object_hits"].values():
                for pair in combinations(hit_qs, 2):
                    qa, qb = sorted(pair)
                    dup_pair_set.add((qa, qb))
                    dup_sa.append(0.5 * float(sa_cpu[idx, qa, qb] + sa_cpu[idx, qb, qa]))
                    dup_ca.append(float((ca_norm[idx, qa] * ca_norm[idx, qb]).sum().item()))

            for pair in combinations(info["ordered_qs"], 2):
                qa, qb = sorted(pair)
                if (qa, qb) in dup_pair_set:
                    continue
                other_sa.append(0.5 * float(sa_cpu[idx, qa, qb] + sa_cpu[idx, qb, qa]))
                other_ca.append(float((ca_norm[idx, qa] * ca_norm[idx, qb]).sum().item()))

        layer_stats.append(
            {
                "layer": layer_idx + 1,
                "self_attn_norm_entropy": round(float(entropies.mean().item()), 4),
                "self_attn_diag_weight": round(float(diag_weights.mean().item()), 4),
                "n_dup_pairs": len(dup_sa),
                "dup_pair_self_attn": round(_safe_mean(dup_sa), 4),
                "other_pair_self_attn": round(_safe_mean(other_sa), 4),
                "dup_pair_cross_attn_cos": round(_safe_mean(dup_ca), 4),
                "other_pair_cross_attn_cos": round(_safe_mean(other_ca), 4),
            }
        )
    return layer_stats


def _summarize_layer_scores(detections: list, objects: list, *, min_score: float, iou_threshold: float) -> tuple:
    """Compute mean primary and duplicate detection confidence scores for one split."""
    prim, dups = [], []
    for det, obj in zip(detections, objects):
        info = classify_detections(det, obj, min_score=min_score, iou_threshold=iou_threshold)
        for score, tag in zip(info["scores"].tolist(), info["status"]):
            if tag == "primary":
                prim.append(float(score))
            elif tag == "duplicate":
                dups.append(float(score))
    return round(_safe_mean(prim), 4), round(_safe_mean(dups), 4)


def analyze_layer_suppression(
    model: nn.Module,
    test_sets: dict,
    *,
    n_layers: int = 3,
    min_score: float = DEFAULT_MIN_SCORE,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict:
    """Run Diagnostic 2: decoder layer-by-layer mAP, duplicate counts, and attention probes.

    Args:
        model: Trained baseline ``TinyDETR`` model.
        test_sets: Test split dictionary ``{split: (images, objects)}``.
        n_layers: Number of decoder layers to probe.
        min_score: Minimum score cutoff used for duplicate statistics.
        iou_threshold: IoU match cutoff for duplicate classification.

    Returns:
        Dictionary with per-split ``layers`` detection metrics and ``attention`` probe metrics.
    """
    results = {}
    for split, (images, objects) in test_sets.items():
        layer_rows = []
        for layer_idx in range(n_layers):
            dets = detect(model, images, layer=layer_idx)
            dets_nms = apply_nms_to_detections(dets, nms_iou=0.7)
            map_no_nms = mAP_from_detections(dets, objects)
            map_nms = mAP_from_detections(dets_nms, objects)
            dstats = duplicate_stats(dets, objects, min_score=min_score, iou_threshold=iou_threshold)
            prim_s, dup_s = _summarize_layer_scores(dets, objects, min_score=min_score, iou_threshold=iou_threshold)
            layer_rows.append(
                {
                    "layer": layer_idx + 1,
                    "mAP_no_nms": map_no_nms,
                    "mAP_nms_07": map_nms,
                    "nms_gap": round(map_nms - map_no_nms, 1),
                    "duplicate_rate": dstats["duplicate_rate"],
                    "duplicates_per_object": dstats["duplicates_per_object"],
                    "n_primary": dstats["n_primary"],
                    "n_duplicates": dstats["n_duplicates"],
                    "primary_mean_score": prim_s,
                    "duplicate_mean_score": dup_s,
                }
            )
        results[split] = {
            "layers": layer_rows,
            "attention": _probe_decoder_attention(
                model, images, objects, min_score=min_score, iou_threshold=iou_threshold
            ),
        }
    return results


@torch.no_grad()
def _compute_ce_bucket_stats(
    probs_flat: torch.Tensor,
    target_flat: torch.Tensor,
    bucket_masks: dict,
    *,
    no_object_weight: float,
) -> dict:
    """Compute exact weighted softmax CE logit gradient norms `||dL/dz||_2` per query bucket."""
    class_weight = torch.ones(C + 1, device=probs_flat.device)
    class_weight[C] = no_object_weight
    one_hot = F.one_hot(target_flat, num_classes=C + 1).float()
    w_slot = class_weight[target_flat]
    denom = w_slot.sum().clamp_min(1e-8)

    # Exact gradient of PyTorch weighted cross_entropy(reduction="mean") w.r.t. query logits.
    grad_norms = (w_slot / denom) * (probs_flat - one_hot).norm(dim=-1)
    nll = -probs_flat.gather(1, target_flat[:, None]).squeeze(1).clamp_min(1e-12).log()
    loss_contrib = (w_slot / denom) * nll
    total_grad = float(grad_norms.sum().item())

    out = {}
    for name, mask in bucket_masks.items():
        cnt = int(mask.sum().item())
        if cnt == 0:
            out[name] = {"count": 0, "mean_grad_norm": 0.0, "grad_share": 0.0, "mean_loss": 0.0}
            continue
        out[name] = {
            "count": cnt,
            "mean_grad_norm": float(grad_norms[mask].mean().item()),
            "grad_share": float(grad_norms[mask].sum().item() / max(total_grad, 1e-12)),
            "mean_loss": float(loss_contrib[mask].mean().item()),
        }
    return out


@torch.no_grad()
def analyze_gradient_starvation(
    model: nn.Module,
    probe_images: torch.Tensor,
    probe_targets: list,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict:
    """Run Diagnostic 3a: quantify ``no_object_weight=0.1`` gradient starvation on duplicates.

    Args:
        model: Trained baseline ``TinyDETR`` model.
        probe_images: Fixed batch of diagnostic images ``(B, 3, H, W)`` on CUDA.
        probe_targets: Corresponding list of ``(labels, boxes_cxcywh)`` tuples on CUDA.
        min_score: Confidence cutoff defining active unmatched duplicate queries.
        iou_threshold: IoU cutoff against same-class GT boxes for identifying duplicates.

    Returns:
        Dictionary comparing per-slot CE gradient norms under ``no_object_weight=0.1`` vs ``1.0``.
    """
    model.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        logits, boxes = model(probe_images)[-1]
    logits, boxes = logits.float(), boxes.float()

    image_idx, query_idx, obj_idx = match(logits, boxes, probe_targets)
    labels_cat = torch.cat([t[0] for t in probe_targets])
    target_class = torch.full(logits.shape[:2], C, dtype=torch.long, device=logits.device)
    target_class[image_idx, query_idx] = labels_cat[obj_idx]

    is_matched = torch.zeros(logits.shape[:2], dtype=torch.bool, device=logits.device)
    is_matched[image_idx, query_idx] = True

    probs_all = logits.softmax(-1)
    fg_scores, fg_labels = probs_all[..., :C].max(-1)
    is_dup = torch.zeros(logits.shape[:2], dtype=torch.bool, device=logits.device)

    for idx, (gt_labels, gt_boxes) in enumerate(probe_targets):
        if len(gt_labels) == 0:
            continue
        ious = box_iou(corners(boxes[idx]), corners(gt_boxes.float()))
        same_cls = fg_labels[idx][:, None] == gt_labels[None, :]
        best_same_iou = ious.masked_fill(~same_cls, 0.0).max(dim=1).values
        is_dup[idx] = (~is_matched[idx]) & (best_same_iou >= iou_threshold) & (fg_scores[idx] >= min_score)

    is_bg = (~is_matched) & (~is_dup)
    probs_flat = probs_all.flatten(0, 1)
    target_flat = target_class.flatten()
    fg_flat = fg_scores.flatten()
    masks = {
        "matched_positive": is_matched.flatten(),
        "unmatched_duplicate": is_dup.flatten(),
        "unmatched_background": is_bg.flatten(),
    }

    stats_w01 = _compute_ce_bucket_stats(probs_flat, target_flat, masks, no_object_weight=0.1)
    stats_w10 = _compute_ce_bucket_stats(probs_flat, target_flat, masks, no_object_weight=1.0)
    buckets = {}
    for name, mask in masks.items():
        buckets[name] = {
            "count": stats_w01[name]["count"],
            "mean_fg_prob": round(float(fg_flat[mask].mean().item()), 4) if int(mask.sum().item()) > 0 else 0.0,
            "mean_grad_norm_w01": stats_w01[name]["mean_grad_norm"],
            "mean_grad_norm_w10": stats_w10[name]["mean_grad_norm"],
            "grad_share_w01": round(stats_w01[name]["grad_share"], 4),
            "grad_share_w10": round(stats_w10[name]["grad_share"], 4),
            "mean_loss_w01": stats_w01[name]["mean_loss"],
        }

    pos_g01 = buckets["matched_positive"]["mean_grad_norm_w01"]
    dup_g01 = buckets["unmatched_duplicate"]["mean_grad_norm_w01"]
    pos_g10 = buckets["matched_positive"]["mean_grad_norm_w10"]
    dup_g10 = buckets["unmatched_duplicate"]["mean_grad_norm_w10"]
    return {
        "probe_images": len(probe_images),
        "total_slots": int(logits.shape[0] * logits.shape[1]),
        "buckets": buckets,
        "matched_to_dup_grad_ratio_w01": round(pos_g01 / max(dup_g01, 1e-12), 2) if dup_g01 > 0 else 0.0,
        "matched_to_dup_grad_ratio_w10": round(pos_g10 / max(dup_g10, 1e-12), 2) if dup_g10 > 0 else 0.0,
    }


def _eval_checkpoints_for_epochs(epochs: int) -> set:
    """Return epoch indices at which full test evaluation is run during trajectory logging."""
    if epochs <= 30:
        points = {1, 5, 10, 15, 20, 25, 30, epochs}
    else:
        points = {1, 5, 10, 20, 30, 45, 60, 75, 90, epochs}
    return {ep for ep in points if 1 <= ep <= epochs}


def _make_diagnostic_epoch_hook(
    probe_images: torch.Tensor,
    probe_targets: list,
    test_sets: dict,
    *,
    epochs: int,
    min_score: float,
) -> object:
    """Create a per-epoch callback logging Hungarian flip rate and checkpoint test metrics."""
    obj_is_scattered = torch.cat(
        [torch.full((len(t[0]),), (idx % 2 == 0), dtype=torch.bool, device=probe_images.device)
         for idx, t in enumerate(probe_targets)]
    )
    eval_epochs = _eval_checkpoints_for_epochs(epochs)
    previous = None

    @torch.no_grad()
    def on_epoch_end(epoch_1based: int, model: nn.Module, entry: dict) -> dict:
        nonlocal previous
        was_training = model.training
        metrics = {}
        try:
            model.eval()
            with torch.autocast("cuda", dtype=torch.float16):
                logits, boxes = model(probe_images)[-1]
            _, query, obj = match(logits.float(), boxes.float(), probe_targets)
            current = torch.full((len(obj_is_scattered),), -1, dtype=torch.long, device=probe_images.device)
            current[obj] = query

            if previous is not None:
                valid = (previous >= 0) & (current >= 0)
                flips = (current != previous) & valid
                sc_valid = valid & obj_is_scattered
                fl_valid = valid & (~obj_is_scattered)
                metrics["flip_rate_all"] = round(float(flips[valid].float().mean().item()), 4) if valid.any() else 0.0
                metrics["flip_rate_scattered"] = round(
                    float(flips[sc_valid].float().mean().item()), 4
                ) if sc_valid.any() else 0.0
                metrics["flip_rate_flock"] = round(
                    float(flips[fl_valid].float().mean().item()), 4
                ) if fl_valid.any() else 0.0
            previous = current

            if epoch_1based in eval_epochs:
                for split, (imgs, objs) in test_sets.items():
                    dets = detect(model, imgs)
                    dets_nms = apply_nms_to_detections(dets, nms_iou=0.7)
                    dstats = duplicate_stats(dets, objs, min_score=min_score)
                    metrics[f"{split}_mAP"] = mAP_from_detections(dets, objs)
                    metrics[f"{split}_mAP_nms07"] = mAP_from_detections(dets_nms, objs)
                    metrics[f"{split}_dup_rate"] = dstats["duplicate_rate"]
            return metrics
        finally:
            model.train(was_training)

    return on_epoch_end


def run_or_load_flip_trajectory(
    output_dir: Path,
    *,
    train_images: torch.Tensor,
    train_targets: list,
    test_sets: dict,
    probe_size: int,
    epochs: int,
    seed: int,
    min_score: float,
    force_retrain: bool,
    cache_name: str,
    run_label: str,
    save_long_ckpt: bool = False,
) -> list | None:
    """Train or load a cached epoch-by-epoch Hungarian flip-rate and mAP trajectory.

    Stores artifacts under ``output_dir / "checkpoints"`` so ``summary.py`` never confuses
    Part 1 diagnostic probes with Part 2 comparison variants.
    """
    cache_path = output_dir / "checkpoints" / cache_name
    if not force_retrain and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    probe_images = train_images[:probe_size]
    probe_targets = train_targets[:probe_size]
    hook = _make_diagnostic_epoch_hook(
        probe_images, probe_targets, test_sets, epochs=epochs, min_score=min_score
    )
    run = train_detr(
        train_images=train_images,
        train_targets=train_targets,
        model_fn=TinyDETR,
        loss_fn=detr_loss,
        on_epoch_end=hook,
        epochs=epochs,
        seed=seed,
        allow_long_part1=(epochs > 30),
        label=run_label,
    )
    atomic_json_save(cache_path, run["history"])
    if save_long_ckpt:
        ckpt_path = output_dir / "checkpoints" / f"part1_long{epochs}_seed{seed}.pt"
        save_checkpoint(
            ckpt_path,
            run["model"],
            variant=f"part1_long{epochs}",
            seed=seed,
            config={"d": 128, "n_queries": 40, "n_encoder": 3, "n_decoder": 3, "epochs": epochs},
            extra={"epochs": epochs, "train_time_sec": run["train_time_sec"]},
        )
    return run["history"]


def _aggregate_object_bins(records: list, bin_order: list, key_field: str) -> list:
    """Aggregate recall and duplicate-hit rate over labeled object diagnostic bins."""
    grouped = {label: [] for label in bin_order}
    for rec in records:
        grouped[rec[key_field]].append(rec)

    rows = []
    for label in bin_order:
        items = grouped[label]
        n_obj = len(items)
        n_det = sum(1 for item in items if item["hits"] >= 1)
        n_dup_obj = sum(1 for item in items if item["hits"] >= 2)
        total_dups = sum(max(item["hits"] - 1, 0) for item in items)
        rows.append(
            {
                "bin": label,
                "n_objects": n_obj,
                "recall": round(n_det / max(n_obj, 1), 4),
                "dup_hit_rate": round(n_dup_obj / max(n_det, 1), 4),
                "dups_per_detected": round(total_dups / max(n_det, 1), 4),
            }
        )
    return rows


def _analyze_density_probe(model: nn.Module, *, min_score: float, iou_threshold: float) -> list:
    """Probe recall and duplicates across object density bins using fresh diagnostic scenes."""
    sc_imgs, sc_objs = make_set(["scattered"], 120, seed=999)
    fl_imgs, fl_objs = make_set(["flock"], 120, seed=1000)
    probe_imgs = torch.cat([sc_imgs, fl_imgs], dim=0)
    probe_objs = sc_objs + fl_objs

    scores, labels, boxes_xyxy, _ = _collect_layer_predictions(model, probe_imgs, layer=-1)
    bin_order = [label for _, label in DENSITY_BINS]
    buckets = {b: {"n_images": 0, "n_obj": 0, "prim": 0, "dup": 0} for b in bin_order}

    for idx, obj in enumerate(probe_objs):
        n_obj = len(obj[0])
        bname = _assign_bin(n_obj, DENSITY_BINS)
        info = _match_image_queries(
            scores[idx], labels[idx], boxes_xyxy[idx], obj,
            min_score=min_score, iou_threshold=iou_threshold,
        )
        buckets[bname]["n_images"] += 1
        buckets[bname]["n_obj"] += n_obj
        buckets[bname]["prim"] += len(info["primary_scores"])
        buckets[bname]["dup"] += len(info["dup_scores"])

    return [
        {
            "bin": bname,
            "n_images": buckets[bname]["n_images"],
            "n_objects": buckets[bname]["n_obj"],
            "recall": round(buckets[bname]["prim"] / max(buckets[bname]["n_obj"], 1), 4),
            "duplicate_rate": round(
                buckets[bname]["dup"] / max(buckets[bname]["prim"] + buckets[bname]["dup"], 1), 4
            ),
            "duplicates_per_object": round(buckets[bname]["dup"] / max(buckets[bname]["n_obj"], 1), 4),
        }
        for bname in bin_order
    ]


def analyze_scale_vs_fundamental(
    model: nn.Module,
    test_sets: dict,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict:
    """Run Diagnostic 4a: separate stride-8 scale/crowding limits from duplicate formation.

    Args:
        model: Trained baseline ``TinyDETR`` model.
        test_sets: Test split dictionary ``{split: (images, objects)}``.
        min_score: Confidence cutoff used for active query matching.
        iou_threshold: IoU cutoff used for GT association.

    Returns:
        Dictionary with ``size_bins``, ``spacing_bins`` (in 8px stride-8 cells), and ``density_probe``.
    """
    records = []
    for _, (images, objects) in test_sets.items():
        scores, labels, boxes_xyxy, _ = _collect_layer_predictions(model, images, layer=-1)
        for idx, obj in enumerate(objects):
            true_boxes = obj[0].detach().cpu().float()
            n_obj = len(true_boxes)
            if n_obj == 0:
                continue
            info = _match_image_queries(
                scores[idx], labels[idx], boxes_xyxy[idx], obj,
                min_score=min_score, iou_threshold=iou_threshold,
            )
            centers = torch.stack(
                [0.5 * (true_boxes[:, 0] + true_boxes[:, 2]), 0.5 * (true_boxes[:, 1] + true_boxes[:, 3])],
                dim=-1,
            )
            if n_obj > 1:
                dists = torch.cdist(centers, centers, p=2)
                dists.fill_diagonal_(float("inf"))
                nn_cells = (dists.min(dim=1).values / STRIDE_PX).tolist()
            else:
                nn_cells = [float("inf")]

            sizes_px = (0.5 * ((true_boxes[:, 2] - true_boxes[:, 0]) + (true_boxes[:, 3] - true_boxes[:, 1]))).tolist()
            for j in range(n_obj):
                records.append(
                    {
                        "size_bin": _assign_bin(sizes_px[j], SIZE_BINS),
                        "spacing_bin": _assign_bin(nn_cells[j], SPACING_BINS),
                        "hits": len(info["object_hits"].get(j, [])),
                    }
                )

    size_order = [label for _, label in SIZE_BINS]
    spacing_order = [label for _, label in SPACING_BINS]
    return {
        "size_bins": _aggregate_object_bins(records, size_order, "size_bin"),
        "spacing_bins": _aggregate_object_bins(records, spacing_order, "spacing_bin"),
        "density_probe": _analyze_density_probe(model, min_score=min_score, iou_threshold=iou_threshold),
    }


def _finalize_figure(
    fig: plt.Figure,
    legend_axes: list | tuple,
    *,
    title: str,
    save_path: Path,
    extra_handles: list | None = None,
    ncol: int = 4,
    legend_y: float = 0.925,
    rect_top: float = 0.78,
    fontsize: float = 8.4,
) -> None:
    """Deduplicate legend handles across axes, place legend outside panels, and save/show."""
    seen = set()
    handles, labels = [], []
    for handle in (extra_handles or []):
        lbl = handle.get_label()
        if lbl and lbl not in seen:
            seen.add(lbl)
            handles.append(handle)
            labels.append(lbl)
    for axis in legend_axes:
        for handle, lbl in zip(*axis.get_legend_handles_labels()):
            if lbl and lbl not in seen:
                seen.add(lbl)
                handles.append(handle)
                labels.append(lbl)

    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, legend_y),
            ncol=min(ncol, len(handles)),
            frameon=False,
            fontsize=fontsize,
        )
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, rect_top))
    save_and_show(fig, save_path)


def _plot_trajectory_metrics_panel(
    ax: plt.Axes,
    traj: list,
    *,
    title: str,
    xlabel: str,
    show_budget_line: bool = False,
) -> None:
    """Plot scattered/flock mAP (no NMS vs NMS@0.7) and duplicate rate across checkpoint epochs."""
    eval_rows = [r for r in traj if "scattered_mAP" in r]
    ep = [r["epoch"] for r in eval_rows]
    ax.plot(ep, [r["scattered_mAP"] for r in eval_rows], color="#2563eb", marker="o", lw=2.0, label="Scattered mAP")
    ax.plot(ep, [r["scattered_mAP_nms07"] for r in eval_rows], color="#2563eb", marker="D", ls="--", lw=1.6, label="Scattered NMS@0.7")
    ax.plot(ep, [r["flock_mAP"] for r in eval_rows], color="#d97706", marker="s", lw=2.0, label="Flock mAP")
    ax.plot(ep, [r["scattered_dup_rate"] * 100 for r in eval_rows], color="#ef4444", marker="^", ls=":", lw=1.8, label="Scattered dup@0.3 (%)")
    if show_budget_line:
        ax.axvline(30, color="#6b7280", ls="--", lw=1.2, label="Part 2 budget (30 ep)")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("mAP (%) / Duplicate rate (%)")
    ax.set_ylim(0, 108)
    ax.grid(True, alpha=0.25)


def _plot_recall_dup_bars(
    ax: plt.Axes,
    rows: list,
    *,
    dup_key: str,
    title: str,
    add_legend_labels: bool = False,
) -> None:
    """Plot grouped object-recall and duplicate percentages over diagnostic bins."""
    x = np.arange(len(rows))
    w = 0.35
    rec = [r["recall"] * 100 for r in rows]
    dup = [r[dup_key] * 100 for r in rows]
    b1 = ax.bar(x - w / 2, rec, width=w, color="#2563eb", alpha=0.9, label="Object recall (%)" if add_legend_labels else None)
    b2 = ax.bar(x + w / 2, dup, width=w, color="#ef4444", alpha=0.9, label="Duplicate share (%)" if add_legend_labels else None)
    label_bars(ax, b1, rec, rec, fmt="{:.0f}", offset=1.8, fontsize=8.3)
    label_bars(ax, b2, dup, dup, fmt="{:.0f}", offset=1.8, fontsize=8.3)
    ax.set_xticks(x, [r["bin"] for r in rows], fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)


def _plot_query_specialization(query_diag: dict, save_path: Path) -> None:
    """Plot 2D query receptive fields, top co-firing duplicate pairs, and score separation."""
    sc = query_diag["scattered"]
    fl = query_diag["flock"]
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))

    ax = axes[0]
    pq = sc["per_query"]
    cx = [q["mean_cx_px"] for q in pq]
    cy = [q["mean_cy_px"] for q in pq]
    rates = [q["active_rate"] * 100.0 for q in pq]
    for pair in sc["top_cofiring_pairs"][:10]:
        qa, qb = pair["q_a"], pair["q_b"]
        ax.plot([cx[qa], cx[qb]], [cy[qa], cy[qb]], color="#ef4444", alpha=0.55, linewidth=1.6, zorder=2)
    sc_plot = ax.scatter(cx, cy, c=rates, cmap="viridis", s=58, edgecolor="#111827", linewidth=0.8, zorder=3)
    for q in pq:
        ax.text(q["mean_cx_px"] + 1.4, q["mean_cy_px"] - 1.4, str(q["query_idx"]), fontsize=6.5, color="#111827")
    cbar = fig.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Active firing rate (%)", fontsize=8.5)
    ax.set_xlim(0, SIZE)
    ax.set_ylim(SIZE, 0)
    ax.set_title("Query Receptive Fields (Scattered)", fontweight="bold")
    ax.set_xlabel("Mean predicted cx (px)")
    ax.set_ylabel("Mean predicted cy (px)")
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    pairs = sc["top_cofiring_pairs"][:10]
    if pairs:
        y_pos = np.arange(len(pairs))
        counts = [p["cofire_count"] for p in pairs]
        labels_p = [f"q{p['q_a']}-q{p['q_b']} ({p['center_dist_px']:.0f}px)" for p in pairs]
        ax.barh(y_pos, counts, color="#ef4444", alpha=0.88)
        ax.set_yticks(y_pos, labels_p, fontsize=8.5)
        ax.invert_yaxis()
        for yp, cnt in zip(y_pos, counts):
            ax.text(cnt + 0.3, yp, str(cnt), va="center", fontsize=8.2)
        ax.set_xlim(0, max(counts) * 1.18)
    ax.set_title("Top Co-firing Pairs (IoU>=0.5)", fontweight="bold")
    ax.set_xlabel("Co-firing count across 400 scattered images")
    ax.grid(axis="x", alpha=0.25)

    ax = axes[2]
    cats = ["Scattered\nPrimary", "Scattered\nDuplicate", "Flock\nPrimary", "Flock\nDuplicate"]
    scores_v = [sc["primary_mean_score"], sc["duplicate_mean_score"], fl["primary_mean_score"], fl["duplicate_mean_score"]]
    ious_v = [sc["primary_mean_iou"], sc["duplicate_mean_iou"], fl["primary_mean_iou"], fl["duplicate_mean_iou"]]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, scores_v, width=w, color="#2563eb", alpha=0.9, label="Mean confidence score")
    b2 = ax.bar(x + w / 2, ious_v, width=w, color="#059669", alpha=0.9, label="Mean true-box IoU")
    label_bars(ax, b1, scores_v, scores_v, fmt="{:.2f}", offset=0.015, fontsize=8.0)
    label_bars(ax, b2, ious_v, ious_v, fmt="{:.2f}", offset=0.015, fontsize=8.0)
    ax.axhline(DEFAULT_MIN_SCORE, color="#6b7280", linestyle=":", linewidth=1.2, label="Display threshold (0.30)")
    ax.set_xticks(x, cats, fontsize=8.8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Mean value (0..1)")
    ax.set_title("Primary vs Duplicate Score & IoU", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    _finalize_figure(
        fig,
        [axes[2]],
        title="Part 1 — Diagnostic 1: Query Specialization & Spatial Co-firing Overlap",
        save_path=save_path,
        extra_handles=[mlines.Line2D([], [], color="#ef4444", linewidth=1.8, label="Red links: top co-firing pairs")],
        ncol=4,
        legend_y=0.92,
        rect_top=0.83,
        fontsize=9.0,
    )


def _plot_layer_suppression(layer_diag: dict, save_path: Path) -> None:
    """Plot decoder layer-by-layer mAP, duplicate counts, and attention overlap probes."""
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4))
    layers = [1, 2, 3]
    sc_l = layer_diag["scattered"]["layers"]
    fl_l = layer_diag["flock"]["layers"]
    sc_a = layer_diag["scattered"]["attention"]

    ax = axes[0]
    ax.plot(layers, [r["mAP_no_nms"] for r in sc_l], color="#2563eb", marker="o", lw=2.1, label="Scattered (no NMS)")
    ax.plot(layers, [r["mAP_nms_07"] for r in sc_l], color="#2563eb", marker="D", ls="--", lw=1.7, label="Scattered (NMS@0.7)")
    ax.plot(layers, [r["mAP_no_nms"] for r in fl_l], color="#d97706", marker="s", lw=2.1, label="Flock (no NMS)")
    ax.plot(layers, [r["mAP_nms_07"] for r in fl_l], color="#d97706", marker="D", ls="--", lw=1.7, label="Flock (NMS@0.7)")
    ax.set_xticks(layers, [f"Layer {k}" for k in layers])
    ax.set_ylim(0, 108)
    ax.set_ylabel("mAP@0.5 (%)")
    ax.set_title("Per-Layer mAP (No NMS vs NMS@0.7)", fontweight="bold")
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    ax.plot(layers, [r["duplicates_per_object"] for r in sc_l], color="#2563eb", marker="o", lw=2.1, label="Scattered dups / obj")
    ax.plot(layers, [r["duplicates_per_object"] for r in fl_l], color="#d97706", marker="s", lw=2.1, label="Flock dups / obj")
    ax.plot(layers, [r["duplicate_rate"] for r in sc_l], color="#2563eb", marker="^", ls=":", lw=1.7, label="Scattered dup rate")
    ax.plot(layers, [r["duplicate_rate"] for r in fl_l], color="#d97706", marker="^", ls=":", lw=1.7, label="Flock dup rate")
    ax.set_xticks(layers, [f"Layer {k}" for k in layers])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction / count per GT object")
    ax.set_title("Duplicate Persistence Across Layers", fontweight="bold")
    ax.grid(True, alpha=0.25)

    ax = axes[2]
    ax.plot(layers, [r["self_attn_norm_entropy"] for r in sc_a], color="#4b5563", marker="o", lw=2.1, label="Self-attn entropy (norm.)")
    ax.plot(layers, [r["dup_pair_cross_attn_cos"] for r in sc_a], color="#ef4444", marker="s", lw=2.1, label="Cross-attn cos (dup pairs)")
    ax.plot(layers, [r["other_pair_cross_attn_cos"] for r in sc_a], color="#059669", marker="^", ls="--", lw=1.9, label="Cross-attn cos (other pairs)")
    ax.set_xticks(layers, [f"Layer {k}" for k in layers])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Entropy / Cosine similarity")
    ax.set_title("Attention Probe (Scattered Subset)", fontweight="bold")
    ax.grid(True, alpha=0.25)

    _finalize_figure(
        fig,
        axes,
        title="Part 1 — Diagnostic 2: Decoder Layer-by-Layer Suppression & Attention",
        save_path=save_path,
        ncol=4,
        legend_y=0.925,
        rect_top=0.74,
    )


def _plot_matching_and_starvation(starvation_diag: dict, flip_traj: list | None, save_path: Path) -> None:
    """Plot Hungarian flip rate across epochs alongside `no_object_weight=0.1` gradient starvation."""
    has_traj = bool(flip_traj)
    n_cols = 3 if has_traj else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(5.4 * n_cols, 5.2), squeeze=False)

    if has_traj:
        ax = axes[0, 0]
        ep_f = [r["epoch"] for r in flip_traj if "flip_rate_all" in r]
        ax.plot(ep_f, [r["flip_rate_all"] * 100 for r in flip_traj if "flip_rate_all" in r], color="#111827", lw=2.1, label="All probe objs")
        ax.plot(ep_f, [r["flip_rate_scattered"] * 100 for r in flip_traj if "flip_rate_scattered" in r], color="#2563eb", lw=1.8, ls="--", label="Scattered objs")
        ax.plot(ep_f, [r["flip_rate_flock"] * 100 for r in flip_traj if "flip_rate_flock" in r], color="#d97706", lw=1.8, ls=":", label="Flock objs")
        ax.set_title("Hungarian Assignment Flip Rate", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Objects switching query (%)")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.25)

        _plot_trajectory_metrics_panel(
            axes[0, 1],
            flip_traj,
            title="mAP & Duplicate Rate Over Training",
            xlabel="Epoch",
        )

    ax = axes[0, -1]
    b = starvation_diag["buckets"]
    keys = ("matched_positive", "unmatched_duplicate", "unmatched_background")
    names = ["Matched\nPositive", "Unmatched\nDuplicate", "Unmatched\nBackground"]
    g01 = [b[k]["mean_grad_norm_w01"] * 1e4 for k in keys]
    g10 = [b[k]["mean_grad_norm_w10"] * 1e4 for k in keys]
    x = np.arange(len(keys))
    w = 0.35
    bars1 = ax.bar(x - w / 2, g01, width=w, color="#ef4444", alpha=0.9, label="no_object_weight=0.1 (starter)")
    bars2 = ax.bar(x + w / 2, g10, width=w, color=VARIANT_COLORS["baseline"], alpha=0.85, label="no_object_weight=1.0 (ref)")
    label_bars(ax, bars1, g01, g01, fmt="{:.2f}", offset=0.12, fontsize=8.0, bold=True)
    label_bars(ax, bars2, g10, g10, fmt="{:.2f}", offset=0.12, fontsize=8.0)
    ax.set_xticks(x, names, fontsize=9.0)
    ax.set_ylim(0, max([1.0] + g01 + g10) * 1.28)
    ax.set_ylabel("Mean logit grad norm (×1e-4)")
    ax.set_title("Per-Slot Logit Gradient Starvation", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    _finalize_figure(
        fig,
        axes[0],
        title="Part 1 — Diagnostic 3: Matching Instability & Gradient Starvation",
        save_path=save_path,
        ncol=5,
        legend_y=0.925,
        rect_top=0.77,
        fontsize=8.3,
    )


def _plot_scale_vs_fundamental(
    scale_diag: dict,
    long_traj: list | None,
    base_30_summary: dict | None,
    save_path: Path,
) -> None:
    """Plot object-size recall/duplicate split, stride-8 spacing effects, and 30 vs 90 epochs."""
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2))
    _plot_recall_dup_bars(
        axes[0],
        scale_diag["size_bins"],
        dup_key="dup_hit_rate",
        title="Recall vs Duplicates by Object Size",
        add_legend_labels=True,
    )
    _plot_recall_dup_bars(
        axes[1],
        scale_diag["spacing_bins"],
        dup_key="dup_hit_rate",
        title="Effect of Stride-8 Neighbor Spacing",
    )

    eval_long = [r for r in (long_traj or []) if "scattered_mAP" in r]
    if eval_long:
        _plot_trajectory_metrics_panel(
            axes[2],
            eval_long,
            title="90-Epoch Convergence Check",
            xlabel="Epoch (allow_long_part1=True)",
            show_budget_line=True,
        )
    else:
        subtitle = "Scene Density Probe (make_scene)"
        if base_30_summary:
            subtitle = f"Scene Density Probe (30ep base sc={base_30_summary['mAP_no_nms']['scattered']:.1f})"
        _plot_recall_dup_bars(
            axes[2],
            scale_diag["density_probe"],
            dup_key="duplicate_rate",
            title=subtitle,
        )

    _finalize_figure(
        fig,
        [axes[0], axes[2]],
        title="Part 1 — Diagnostic 4: Scale-Induced Limits vs. Fundamental Dynamics",
        save_path=save_path,
        ncol=4,
        legend_y=0.925,
        rect_top=0.78,
    )


def _print_part1_report(report: dict) -> None:
    """Print structured, slide-ready Part 1 diagnostic findings to stdout and Drive logs."""
    print("\n" + "=" * 72)
    print(f"TASK 7 PART 1 — FAILURE MODE DIAGNOSTICS (baseline seed={report['seed']})")
    print("=" * 72)

    q_sc = report["query_specialization"]["scattered"]
    q_fl = report["query_specialization"]["flock"]
    print(
        f"[1] Query overlap: scattered multi-query objs={q_sc['multi_query_object_fraction']*100:.1f}%, "
        f"dup@0.3={q_sc['duplicate_rate']:.3f}, co-firing dist={q_sc['cofiring_pair_mean_center_dist_px']:.1f}px "
        f"(vs all={q_sc['all_pair_mean_center_dist_px']:.1f}px) | "
        f"scores primary={q_sc['primary_mean_score']:.3f} vs dup={q_sc['duplicate_mean_score']:.3f}"
    )
    print(
        f"    flock multi-query objs={q_fl['multi_query_object_fraction']*100:.1f}%, "
        f"dup@0.3={q_fl['duplicate_rate']:.3f}, scores primary={q_fl['primary_mean_score']:.3f} vs dup={q_fl['duplicate_mean_score']:.3f}"
    )

    print("[2] Layer-by-layer suppression (scattered / flock):")
    for sc_r, fl_r, att_r in zip(
        report["layer_suppression"]["scattered"]["layers"],
        report["layer_suppression"]["flock"]["layers"],
        report["layer_suppression"]["scattered"]["attention"],
    ):
        print(
            f"    L{sc_r['layer']}: sc mAP={sc_r['mAP_no_nms']:.1f} (NMS {sc_r['mAP_nms_07']:.1f}, dups/obj={sc_r['duplicates_per_object']:.3f}) | "
            f"fl mAP={fl_r['mAP_no_nms']:.1f} (dups/obj={fl_r['duplicates_per_object']:.3f}) | "
            f"SA_ent={att_r['self_attn_norm_entropy']:.3f}, CA_cos dup={att_r['dup_pair_cross_attn_cos']:.3f} vs other={att_r['other_pair_cross_attn_cos']:.3f}"
        )

    st = report["gradient_starvation"]
    bk = st["buckets"]
    print(
        f"[3] Starvation (no_object_weight=0.1 on {st['probe_images']} probe imgs): "
        f"pos grad={bk['matched_positive']['mean_grad_norm_w01']*1e4:.2f}e-4 ({bk['matched_positive']['count']} slots), "
        f"dup grad={bk['unmatched_duplicate']['mean_grad_norm_w01']*1e4:.2f}e-4 ({bk['unmatched_duplicate']['count']} slots), "
        f"ratio={st['matched_to_dup_grad_ratio_w01']:.2f}x (vs {st['matched_to_dup_grad_ratio_w10']:.2f}x at w=1.0)"
    )
    if report["flip_trajectory_summary"]:
        ft = report["flip_trajectory_summary"]
        print(
            f"    Hungarian flip rate: ep2={ft['epoch2_flip_rate']*100:.1f}% -> "
            f"ep{ft['mid_epoch']}={ft['mid_flip_rate']*100:.1f}% -> ep{ft['final_epoch']}={ft['final_flip_rate']*100:.1f}%"
        )

    sc_bins = report["scale_vs_fundamental"]["size_bins"]
    print(
        "[4] Scale vs fundamental: "
        + " | ".join(f"{r['bin'].replace(chr(10), ' ')}: recall={r['recall']*100:.1f}%, dup_hit={r['dup_hit_rate']*100:.1f}%" for r in sc_bins)
    )
    if report.get("long_run_summary"):
        lr = report["long_run_summary"]
        print(
            f"    Long run ({lr['epochs']} ep): scattered={lr['scattered_mAP']:.1f} (NMS {lr['scattered_mAP_nms07']:.1f}, dup {lr['scattered_dup_rate']:.3f}), "
            f"flock={lr['flock_mAP']:.1f} (NMS {lr['flock_mAP_nms07']:.1f})"
        )
    print("=" * 72 + "\n")


def _summarize_flip_trajectory(history: list | None) -> dict | None:
    """Extract headline flip-rate milestones from an epoch trajectory list."""
    if not history:
        return None
    flips = [row for row in history if "flip_rate_all" in row]
    if not flips:
        return None
    mid = flips[len(flips) // 2]
    last = flips[-1]
    return {
        "final_epoch": int(last["epoch"]),
        "epoch2_flip_rate": flips[0]["flip_rate_all"],
        "mid_epoch": int(mid["epoch"]),
        "mid_flip_rate": mid["flip_rate_all"],
        "final_flip_rate": last["flip_rate_all"],
    }


def _summarize_long_run(history: list | None) -> dict | None:
    """Extract final-epoch mAP and duplicate rates from an optional 90-epoch trajectory."""
    if not history:
        return None
    eval_rows = [row for row in history if "scattered_mAP" in row]
    if not eval_rows:
        return None
    last = eval_rows[-1]
    return {
        "epochs": int(last["epoch"]),
        "scattered_mAP": last["scattered_mAP"],
        "scattered_mAP_nms07": last["scattered_mAP_nms07"],
        "scattered_dup_rate": last["scattered_dup_rate"],
        "flock_mAP": last["flock_mAP"],
        "flock_mAP_nms07": last["flock_mAP_nms07"],
        "flock_dup_rate": last["flock_dup_rate"],
    }


def run_diagnostics(output_dir: Path, args: argparse.Namespace) -> None:
    """Run all Part 1 failure-mode diagnostics, save JSON report, and render diagnostic plots.

    Args:
        output_dir: Prepared artifact root directory containing ``checkpoints/`` and ``figures/``.
        args: Parsed CLI namespace containing seed, epoch, probe, and long-run options.
    """
    seed = int(args.seeds[0]) if args.seeds else 0
    min_score = float(args.min_score)
    probe_size = int(args.probe_size)
    train_images, _, train_targets, test_sets = load_datasets()

    model, base_summary = _load_or_train_baseline(
        output_dir,
        seed=seed,
        epochs=int(args.epochs),
        force_retrain=bool(args.force_retrain),
        train_images=train_images,
        train_targets=train_targets,
        test_sets=test_sets,
    )

    query_diag = analyze_query_specialization(model, test_sets, min_score=min_score)
    layer_diag = analyze_layer_suppression(model, test_sets, min_score=min_score)
    starvation_diag = analyze_gradient_starvation(
        model, train_images[:probe_size], train_targets[:probe_size], min_score=min_score
    )

    flip_cache = f"part1_flip_trajectory_seed{seed}.json"
    flip_cache_path = output_dir / "checkpoints" / flip_cache
    flip_traj = None
    if not args.skip_flip_train or (not args.force_retrain and flip_cache_path.is_file()):
        flip_traj = run_or_load_flip_trajectory(
            output_dir,
            train_images=train_images,
            train_targets=train_targets,
            test_sets=test_sets,
            probe_size=probe_size,
            epochs=min(int(args.epochs), 30),
            seed=seed,
            min_score=min_score,
            force_retrain=bool(args.force_retrain),
            cache_name=flip_cache,
            run_label="part1_flip",
        )

    scale_diag = analyze_scale_vs_fundamental(model, test_sets, min_score=min_score)

    long_epochs = int(args.long_epochs)
    long_cache = f"part1_long{long_epochs}_seed{seed}_history.json"
    long_cache_path = output_dir / "checkpoints" / long_cache
    long_traj = None
    if args.run_long_90 or (not args.force_retrain and long_cache_path.is_file()):
        long_traj = run_or_load_flip_trajectory(
            output_dir,
            train_images=train_images,
            train_targets=train_targets,
            test_sets=test_sets,
            probe_size=probe_size,
            epochs=long_epochs,
            seed=seed,
            min_score=min_score,
            force_retrain=bool(args.force_retrain) and bool(args.run_long_90),
            cache_name=long_cache,
            run_label=f"part1_long{long_epochs}",
            save_long_ckpt=True,
        )

    report = {
        "seed": seed,
        "min_score": min_score,
        "probe_size": probe_size,
        "baseline_summary": base_summary,
        "query_specialization": query_diag,
        "layer_suppression": layer_diag,
        "gradient_starvation": starvation_diag,
        "flip_trajectory": flip_traj,
        "flip_trajectory_summary": _summarize_flip_trajectory(flip_traj),
        "scale_vs_fundamental": scale_diag,
        "long_run_summary": _summarize_long_run(long_traj),
    }
    report_path = output_dir / "part1_diagnostics.json"
    atomic_json_save(report_path, report)
    _print_part1_report(report)

    figs_dir = output_dir / "figures"
    fig_paths = [
        figs_dir / "part1_query_specialization.png",
        figs_dir / "part1_layer_suppression.png",
        figs_dir / "part1_matching_and_starvation.png",
        figs_dir / "part1_scale_vs_fundamental.png",
    ]
    _plot_query_specialization(query_diag, fig_paths[0])
    _plot_layer_suppression(layer_diag, fig_paths[1])
    _plot_matching_and_starvation(starvation_diag, flip_traj, fig_paths[2])
    _plot_scale_vs_fundamental(scale_diag, long_traj, base_summary, fig_paths[3])
    print("Saved Part 1 report:", report_path)
    print("Saved Part 1 figures:", [str(p) for p in fig_paths])


def main(argv: list | None = None) -> None:
    """Parse CLI arguments, prepare Drive/log output paths, and launch Part 1 diagnostics.

    Args:
        argv: Optional CLI argument list overriding ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Task 7 Part 1: Duplicate detection diagnostics.")
    add_output_arguments(parser, default_seeds=(0,))
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE, help="Score cutoff for duplicate probes.")
    parser.add_argument("--probe-size", type=int, default=DEFAULT_PROBE_SIZE, help="Fixed batch size for flip/gradient probes.")
    parser.add_argument("--skip-flip-train", action="store_true", help="Skip 30-epoch flip-rate training if not cached.")
    parser.add_argument("--run-long-90", action="store_true", help="Run optional 90-epoch check with allow_long_part1=True.")
    parser.add_argument("--long-epochs", type=int, default=DEFAULT_LONG_EPOCHS, help="Epoch count for optional convergence check.")
    args = parser.parse_args(argv)

    output_dir = prepare_output_dir(args.output_dir, mount_drive=not args.no_drive_mount)
    with tee_logs(output_dir / "logs" / "part1_diagnostics.log"):
        run_diagnostics(output_dir, args)


if __name__ == "__main__":
    main()
