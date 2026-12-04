"""Part 1 — Shared Diagnostic Protocol (Duplicate Failure Mode Investigation).

Diagnoses why baseline TinyDETR (without NMS) emits duplicate predictions:
1. Query specialization & spatial co-firing overlap (`scattered` and `flock`).
2. Decoder layer-by-layer non-suppression (`mAP_no_nms` vs `NMS@0.7`).
3. `no_object_weight=0.1` gradient starvation on unmatched duplicate queries.
4. Object size breakdown (`6-11 px` vs medium vs large).
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou

from common import C, corners, load_datasets
from evaluation import apply_nms_to_detections, detect, mAP_from_detections, summarize_detections
from experiment_utils import (
    _mean_std,
    add_output_arguments,
    load_eval_model,
    prepare_output_dir,
    save_json,
)
from loss import match
from network import TinyDETR

MIN_SCORE = 0.3
IOU_THRESHOLD = 0.5
PROBE_SIZE = 64
N_LAYERS = 3

SIZE_BINS = (
    (12.0, "6-11 px (Flock)"),
    (22.0, "14-22 px (Medium)"),
    (float("inf"), "22-36 px (Large)"),
)


def _assign_size_bin(size_px: float) -> str:
    """Return the label of the first size threshold matching ``size_px``."""
    for upper, label in SIZE_BINS:
        if size_px <= upper:
            return label
    return SIZE_BINS[-1][1]


def analyze_query_specialization(model: nn.Module, test_sets: dict) -> dict:
    """Run Diagnostic 1: query receptive-field overlap and co-firing distance per split.

    Computes each query slot's mean predicted center, fraction of objects hit by 2+
    queries, duplicate rate, and mean Euclidean center distance across co-firing pairs.
    """
    results = {}
    for split, (images, objects) in test_sets.items():
        # min_score=0.0 retains all Q queries per image in fixed index order 0..Q-1.
        detections = detect(model, images, layer=-1, min_score=0.0)
        scores = torch.stack([image_det["scores"] for image_det in detections])
        boxes_xyxy = torch.stack([image_det["boxes"] for image_det in detections])
        n_queries = scores.shape[1]

        # Average each query's predicted center across active firings (or all firings if silent).
        active = scores >= MIN_SCORE
        weights = torch.where(active.any(dim=0, keepdim=True), active.float(), torch.ones_like(scores))
        weights = weights / weights.sum(dim=0, keepdim=True)
        cx_px = (0.5 * (boxes_xyxy[..., 0] + boxes_xyxy[..., 2]) * weights).sum(dim=0)
        cy_px = (0.5 * (boxes_xyxy[..., 1] + boxes_xyxy[..., 3]) * weights).sum(dim=0)

        summary = summarize_detections(detections, objects, min_score=MIN_SCORE, iou_threshold=IOU_THRESHOLD)
        cofire = np.zeros((n_queries, n_queries), dtype=np.int64)
        num_detected_objects = num_multi_query_objects = 0
        for object_hits in summary["per_image_hits"]:
            for hitting_queries in object_hits.values():
                num_detected_objects += 1
                if len(hitting_queries) >= 2:
                    num_multi_query_objects += 1
                    for query_a, query_b in combinations(hitting_queries, 2):
                        cofire[query_a, query_b] += 1
                        cofire[query_b, query_a] += 1

        # Compare mean pairwise center distance across all pairs vs co-firing query pairs.
        centers = np.stack([cx_px.numpy(), cy_px.numpy()], axis=-1)
        dist_mat = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
        pair_row_idx, pair_col_idx = np.triu_indices(n_queries, k=1)
        pair_cofire_counts = cofire[pair_row_idx, pair_col_idx]
        all_pair_mean_dist = float(dist_mat[pair_row_idx, pair_col_idx].mean())
        cofire_weighted_mean_dist = (
            float((dist_mat[pair_row_idx, pair_col_idx] * pair_cofire_counts).sum() / pair_cofire_counts.sum())
            if pair_cofire_counts.sum() > 0
            else 0.0
        )

        results[split] = {
            "n_objects": summary["n_objects"],
            "multi_query_object_fraction": round(num_multi_query_objects / max(num_detected_objects, 1), 4),
            "duplicate_rate": summary["duplicate_rate"],
            "primary_mean_score": round(_mean_std(summary["primary_scores"])[0], 4),
            "duplicate_mean_score": round(_mean_std(summary["dup_scores"])[0], 4),
            "all_pair_mean_center_dist_px": round(all_pair_mean_dist, 2),
            "cofiring_pair_mean_center_dist_px": round(cofire_weighted_mean_dist, 2),
        }
    return results


def analyze_layer_suppression(model: nn.Module, test_sets: dict) -> dict:
    """Run Diagnostic 2: measure mAP and duplicate rates at each decoder layer."""
    results = {}
    for split, (images, objects) in test_sets.items():
        layer_rows = []
        for layer_idx in range(N_LAYERS):
            detections = detect(model, images, layer=layer_idx)
            map_no_nms = mAP_from_detections(detections, objects)
            map_nms = mAP_from_detections(apply_nms_to_detections(detections, nms_iou=0.7), objects)
            dup_summary = summarize_detections(detections, objects, min_score=MIN_SCORE, iou_threshold=IOU_THRESHOLD)
            layer_rows.append(
                {
                    "layer": layer_idx + 1,
                    "mAP_no_nms": map_no_nms,
                    "mAP_nms_07": map_nms,
                    "nms_gap": round(map_nms - map_no_nms, 1),
                    "duplicate_rate": dup_summary["duplicate_rate"],
                    "duplicates_per_object": dup_summary["duplicates_per_object"],
                }
            )
        results[split] = {"layers": layer_rows}
    return results


@torch.no_grad()
def analyze_gradient_starvation(model: nn.Module, probe_images: torch.Tensor, probe_targets: list) -> dict:
    """Run Diagnostic 3: quantify ``no_object_weight=0.1`` gradient starvation on duplicates.

    Compares closed-form logit gradient norms ``||dL/dz||_2`` across ``matched_positive``,
    ``unmatched_duplicate``, and ``unmatched_background`` slots at ``w=0.1`` vs ``w=1.0``.
    """
    model.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        logits, boxes = model(probe_images)[-1]
    logits, boxes = logits.float(), boxes.float()

    image_idx, query_idx, obj_idx = match(logits, boxes, probe_targets)
    labels_cat = torch.cat([target[0] for target in probe_targets])
    target_class = torch.full(logits.shape[:2], C, dtype=torch.long, device=logits.device)
    target_class[image_idx, query_idx] = labels_cat[obj_idx]
    is_matched = torch.zeros(logits.shape[:2], dtype=torch.bool, device=logits.device)
    is_matched[image_idx, query_idx] = True

    # Flag unmatched foreground slots with same-class IoU >= 0.5 and score >= 0.3 as duplicates.
    probs_all = logits.softmax(-1)
    foreground_scores, foreground_labels = probs_all[..., :C].max(-1)
    is_dup = torch.zeros(logits.shape[:2], dtype=torch.bool, device=logits.device)
    for img_idx, (gt_labels, gt_boxes) in enumerate(probe_targets):
        ious = box_iou(corners(boxes[img_idx]), corners(gt_boxes.float()))
        best_same_iou = (
            ious.masked_fill(foreground_labels[img_idx][:, None] != gt_labels[None, :], 0.0).max(dim=1).values
        )
        is_dup[img_idx] = (
            (~is_matched[img_idx]) & (best_same_iou >= IOU_THRESHOLD) & (foreground_scores[img_idx] >= MIN_SCORE)
        )

    probs_flat, target_flat = probs_all.flatten(0, 1), target_class.flatten()
    one_hot = F.one_hot(target_flat, num_classes=C + 1).float()
    masks = {
        "matched_positive": is_matched.flatten(),
        "unmatched_duplicate": is_dup.flatten(),
        "unmatched_background": ((~is_matched) & (~is_dup)).flatten(),
    }

    # Exact logit gradient ||dL/dz||_2 = (w_i / sum(w)) * ||p_i - e_{y_i}||_2 for PyTorch weighted CE.
    grad_norms = {}
    for weight_key, no_object_weight in (("w01", 0.1), ("w10", 1.0)):
        class_weight = torch.ones(C + 1, device=probs_flat.device)
        class_weight[C] = no_object_weight
        slot_weights = class_weight[target_flat]
        grad_norms[weight_key] = (slot_weights / slot_weights.sum().clamp_min(1e-8)) * (probs_flat - one_hot).norm(dim=-1)

    buckets = {
        name: {
            "count": int(mask.sum()),
            "mean_grad_norm_w01": float(grad_norms["w01"][mask].mean()) if mask.any() else 0.0,
            "mean_grad_norm_w10": float(grad_norms["w10"][mask].mean()) if mask.any() else 0.0,
        }
        for name, mask in masks.items()
    }
    pos_grad_w01 = buckets["matched_positive"]["mean_grad_norm_w01"]
    dup_grad_w01 = buckets["unmatched_duplicate"]["mean_grad_norm_w01"]
    pos_grad_w10 = buckets["matched_positive"]["mean_grad_norm_w10"]
    dup_grad_w10 = buckets["unmatched_duplicate"]["mean_grad_norm_w10"]
    return {
        "probe_images": len(probe_images),
        "buckets": buckets,
        "matched_to_dup_grad_ratio_w01": round(pos_grad_w01 / max(dup_grad_w01, 1e-12), 2) if dup_grad_w01 > 0 else 0.0,
        "matched_to_dup_grad_ratio_w10": round(pos_grad_w10 / max(dup_grad_w10, 1e-12), 2) if dup_grad_w10 > 0 else 0.0,
    }


def analyze_scale_vs_fundamental(model: nn.Module, test_sets: dict) -> dict:
    """Run Diagnostic 4: break down recall and duplicate hits by object size."""
    counts = {label: {"total": 0, "detected": 0, "duplicated": 0} for _, label in SIZE_BINS}
    for _, (images, objects) in test_sets.items():
        detections = detect(model, images, layer=-1, min_score=0.0)
        summary = summarize_detections(detections, objects, min_score=MIN_SCORE, iou_threshold=IOU_THRESHOLD)
        for ground_truth, object_hits in zip(objects, summary["per_image_hits"]):
            true_boxes = ground_truth[0].detach().cpu().float()
            sizes_px = 0.5 * ((true_boxes[:, 2] - true_boxes[:, 0]) + (true_boxes[:, 3] - true_boxes[:, 1]))
            for obj_idx, size_px in enumerate(sizes_px.tolist()):
                hits = len(object_hits.get(obj_idx, []))
                bin_counts = counts[_assign_size_bin(size_px)]
                bin_counts["total"] += 1
                bin_counts["detected"] += int(hits >= 1)
                bin_counts["duplicated"] += int(hits >= 2)

    return {
        "size_bins": [
            {
                "bin": label,
                "n_objects": bin_counts["total"],
                "recall": round(bin_counts["detected"] / max(bin_counts["total"], 1), 4),
                "dup_hit_rate": round(bin_counts["duplicated"] / max(bin_counts["detected"], 1), 4),
            }
            for label, bin_counts in counts.items()
        ]
    }


def _print_part1_report(report: dict) -> None:
    """Print structured Part 1 diagnostic findings to stdout."""
    print("\n" + "=" * 72)
    print(f"TASK 7 PART 1 — FAILURE MODE DIAGNOSTICS (baseline seed={report['seed']})")
    print("=" * 72)

    scattered_spec = report["query_specialization"]["scattered"]
    flock_spec = report["query_specialization"]["flock"]
    print(
        f"[1] Query overlap: scattered multi-query={scattered_spec['multi_query_object_fraction']*100:.1f}%, "
        f"dup@0.3={scattered_spec['duplicate_rate']:.3f}, "
        f"cofire_dist={scattered_spec['cofiring_pair_mean_center_dist_px']:.1f}px "
        f"(all={scattered_spec['all_pair_mean_center_dist_px']:.1f}px) | "
        f"scores prim={scattered_spec['primary_mean_score']:.3f} vs dup={scattered_spec['duplicate_mean_score']:.3f}"
    )
    print(
        f"    flock multi-query={flock_spec['multi_query_object_fraction']*100:.1f}%, "
        f"dup@0.3={flock_spec['duplicate_rate']:.3f}, "
        f"scores prim={flock_spec['primary_mean_score']:.3f} "
        f"vs dup={flock_spec['duplicate_mean_score']:.3f}"
    )

    print("[2] Layer-by-layer suppression (scattered / flock):")
    for scattered_layer, flock_layer in zip(
        report["layer_suppression"]["scattered"]["layers"],
        report["layer_suppression"]["flock"]["layers"],
    ):
        print(
            f"    L{scattered_layer['layer']}: sc mAP={scattered_layer['mAP_no_nms']:.1f} "
            f"(NMS {scattered_layer['mAP_nms_07']:.1f}, dups/obj={scattered_layer['duplicates_per_object']:.3f}) | "
            f"fl mAP={flock_layer['mAP_no_nms']:.1f} (dups/obj={flock_layer['duplicates_per_object']:.3f})"
        )

    starvation = report["gradient_starvation"]
    buckets = starvation["buckets"]
    print(
        f"[3] Starvation (no_object_weight=0.1 on {starvation['probe_images']} probe imgs): "
        f"pos grad={buckets['matched_positive']['mean_grad_norm_w01']*1e4:.2f}e-4 ({buckets['matched_positive']['count']}), "
        f"dup grad={buckets['unmatched_duplicate']['mean_grad_norm_w01']*1e4:.2f}e-4 ({buckets['unmatched_duplicate']['count']}), "
        f"ratio={starvation['matched_to_dup_grad_ratio_w01']:.2f}x (vs {starvation['matched_to_dup_grad_ratio_w10']:.2f}x at w=1.0)"
    )

    scale_str = " | ".join(
        f"{size_bin['bin']}: recall={size_bin['recall']*100:.1f}%, dup_hit={size_bin['dup_hit_rate']*100:.1f}%"
        for size_bin in report["scale_vs_fundamental"]["size_bins"]
    )
    print(f"[4] Scale vs fundamental: {scale_str}")
    print("=" * 72 + "\n")


def run_diagnostics(output_dir: Path, seed: int) -> None:
    """Load the cached baseline checkpoint, run all 4 Part 1 diagnostics, and save JSON."""
    model = load_eval_model(output_dir, "baseline", seed, TinyDETR)
    if model is None:
        raise FileNotFoundError(f"Missing baseline checkpoint for seed={seed}; run baseline.py first.")

    train_images, _, train_targets, test_sets = load_datasets()
    report = {
        "seed": seed,
        "query_specialization": analyze_query_specialization(model, test_sets),
        "layer_suppression": analyze_layer_suppression(model, test_sets),
        "gradient_starvation": analyze_gradient_starvation(
            model, train_images[:PROBE_SIZE], train_targets[:PROBE_SIZE]
        ),
        "scale_vs_fundamental": analyze_scale_vs_fundamental(model, test_sets),
    }
    report_path = output_dir / "part1_diagnostics.json"
    save_json(report_path, report)
    _print_part1_report(report)
    print("Saved Part 1 report:", report_path)


def main(argv: list | None = None) -> None:
    """Parse CLI arguments, prepare output paths, and launch Part 1 diagnostics."""
    parser = argparse.ArgumentParser(description="Task 7 Part 1: Duplicate detection diagnostics.")
    add_output_arguments(parser, default_seeds=(0,))
    args = parser.parse_args(argv)

    output_dir = prepare_output_dir(args.output_dir, mount_drive=not args.no_drive_mount)
    run_diagnostics(output_dir, int(args.seeds[0]))


if __name__ == "__main__":
    main()
