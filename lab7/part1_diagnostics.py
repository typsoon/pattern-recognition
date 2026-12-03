"""Part 1 — Shared Diagnostic Protocol (Duplicate Failure Mode Investigation).

Diagnoses why baseline TinyDETR (without NMS) emits duplicate predictions:
1. Query specialization & spatial co-firing overlap (`scattered` and `flock`).
2. Decoder layer-by-layer non-suppression (`mAP_no_nms` vs `NMS@0.7`).
3. `no_object_weight=0.1` gradient starvation on unmatched duplicate queries.
4. Object size, stride-8 neighbor spacing, and scene density breakdown.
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

from common import C, SIZE, corners, load_datasets
from evaluation import (
    apply_nms_to_detections,
    batched_forward,
    detect,
    evaluate_full_suite,
    mAP_from_detections,
    summarize_detections,
)
from experiment_utils import (
    _mean_std,
    add_output_arguments,
    atomic_json_save,
    load_eval_model,
    load_json,
    prepare_output_dir,
    tee_logs,
    train_or_load,
)
from loss import detr_loss, match
from network import TinyDETR
from training import train_detr

DEFAULT_MIN_SCORE = 0.3
DEFAULT_IOU_THRESHOLD = 0.5
DEFAULT_PROBE_SIZE = 64
STRIDE_PX = 8.0

SIZE_BINS = (
    (12.0, "6-11 px (Flock)"),
    (22.0, "14-22 px (Medium)"),
    (float("inf"), "22-36 px (Large)"),
)
SPACING_BINS = (
    (1.0, "<1 cell (<8 px)"),
    (2.0, "1-2 cells (8-16 px)"),
    (4.0, "2-4 cells (16-32 px)"),
    (float("inf"), ">4 cells (>32 px)"),
)
DENSITY_BINS = (
    (3, "2-3 obj"),
    (6, "4-6 obj"),
    (14, "6-14 obj"),
    (float("inf"), "15+ obj"),
)


def _assign_bin(value: float, bins: tuple) -> str:
    """Return the label of the first ``(upper_bound, label)`` threshold matching ``value``."""
    for upper, label in bins:
        if value <= upper:
            return label
    return bins[-1][1]


def analyze_query_specialization(
    model: nn.Module,
    test_sets: dict,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict:
    """Run Diagnostic 1: query receptive-field overlap and co-firing frequency per split."""
    results = {}
    for split, (images, objects) in test_sets.items():
        # min_score=0.0 retains all Q queries per image in fixed index order 0..Q-1.
        dets = detect(model, images, layer=-1, min_score=0.0)
        scores = torch.stack([d["scores"] for d in dets])
        boxes_xyxy = torch.stack([d["boxes"] for d in dets])
        n_queries = scores.shape[1]

        # Compute each query's mean (cx, cy); fall back to all firings if it never exceeds min_score.
        active = scores >= min_score
        weights = torch.where(active.any(dim=0, keepdim=True), active.float(), torch.ones_like(scores))
        weights = weights / weights.sum(dim=0, keepdim=True)
        cx_px = (0.5 * (boxes_xyxy[..., 0] + boxes_xyxy[..., 2]) * weights).sum(dim=0)
        cy_px = (0.5 * (boxes_xyxy[..., 1] + boxes_xyxy[..., 3]) * weights).sum(dim=0)
        rates = active.float().mean(dim=0)
        per_query = [
            {
                "query_idx": q,
                "active_rate": round(float(rates[q]), 4),
                "mean_cx_px": round(float(cx_px[q]), 2),
                "mean_cy_px": round(float(cy_px[q]), 2),
            }
            for q in range(n_queries)
        ]

        summary = summarize_detections(dets, objects, min_score=min_score, iou_threshold=iou_threshold)
        cofire = np.zeros((n_queries, n_queries), dtype=np.int64)
        n_hit = n_multi = total_hits = 0
        for object_hits in summary["per_image_hits"]:
            for hit_qs in object_hits.values():
                n_hit += 1
                total_hits += len(hit_qs)
                if len(hit_qs) >= 2:
                    n_multi += 1
                    for qa, qb in combinations(hit_qs, 2):
                        cofire[qa, qb] += 1
                        cofire[qb, qa] += 1

        centers = np.stack([cx_px.numpy(), cy_px.numpy()], axis=-1)
        dist_mat = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
        iu_a, iu_b = np.triu_indices(n_queries, k=1)
        weights_ab = cofire[iu_a, iu_b]
        all_dist = float(dist_mat[iu_a, iu_b].mean())
        cofire_dist = (
            float((dist_mat[iu_a, iu_b] * weights_ab).sum() / weights_ab.sum())
            if weights_ab.sum() > 0
            else 0.0
        )
        top_pairs = [
            {
                "q_a": int(iu_a[idx]),
                "q_b": int(iu_b[idx]),
                "cofire_count": int(weights_ab[idx]),
                "center_dist_px": round(float(dist_mat[iu_a[idx], iu_b[idx]]), 2),
            }
            for idx in np.argsort(-weights_ab)[:12]
            if weights_ab[idx] > 0
        ]

        results[split] = {
            "n_objects": summary["n_objects"],
            "n_hit_objects": n_hit,
            "n_multi_query_objects": n_multi,
            "multi_query_object_fraction": round(n_multi / max(n_hit, 1), 4),
            "mean_queries_per_hit_object": round(total_hits / max(n_hit, 1), 3),
            "duplicate_rate": summary["duplicate_rate"],
            "primary_mean_score": round(_mean_std(summary["primary_scores"])[0], 4),
            "duplicate_mean_score": round(_mean_std(summary["dup_scores"])[0], 4),
            "fp_mean_score": round(_mean_std(summary["fp_scores"])[0], 4),
            "primary_mean_iou": round(_mean_std(summary["primary_ious"])[0], 4),
            "duplicate_mean_iou": round(_mean_std(summary["dup_ious"])[0], 4),
            "all_pair_mean_center_dist_px": round(all_dist, 2),
            "cofiring_pair_mean_center_dist_px": round(cofire_dist, 2),
            "per_query": per_query,
            "top_cofiring_pairs": top_pairs,
        }
    return results


def analyze_layer_suppression(
    model: nn.Module,
    test_sets: dict,
    *,
    n_layers: int = 3,
    min_score: float = DEFAULT_MIN_SCORE,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict:
    """Run Diagnostic 2: measure mAP and duplicates at each decoder layer in one forward pass."""
    results = {}
    for split, (images, objects) in test_sets.items():
        per_layer_dets: list[list[dict]] = [[] for _ in range(n_layers)]
        for outputs in batched_forward(model, images):
            for layer_idx, (logits, boxes) in enumerate(outputs[:n_layers]):
                scores, labels = logits.float().softmax(-1)[..., :C].max(-1)
                boxes_xyxy = corners(boxes.float()) * SIZE
                for b, s, lb in zip(boxes_xyxy, scores, labels):
                    keep = s >= 0.01  # Match baseline detect(..., min_score=0.01) filtering.
                    per_layer_dets[layer_idx].append(
                        {"boxes": b[keep].cpu(), "scores": s[keep].cpu(), "labels": lb[keep].cpu()}
                    )

        layer_rows = []
        for layer_idx, dets in enumerate(per_layer_dets):
            map_no_nms = mAP_from_detections(dets, objects)
            map_nms = mAP_from_detections(apply_nms_to_detections(dets, nms_iou=0.7), objects)
            dstats = summarize_detections(dets, objects, min_score=min_score, iou_threshold=iou_threshold)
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
                    "primary_mean_score": round(_mean_std(dstats["primary_scores"])[0], 4),
                    "duplicate_mean_score": round(_mean_std(dstats["dup_scores"])[0], 4),
                }
            )
        results[split] = {"layers": layer_rows}
    return results


@torch.no_grad()
def analyze_gradient_starvation(
    model: nn.Module,
    probe_images: torch.Tensor,
    probe_targets: list,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict:
    """Run Diagnostic 3: quantify ``no_object_weight=0.1`` gradient starvation on duplicates."""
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
        best_same_iou = ious.masked_fill(fg_labels[idx][:, None] != gt_labels[None, :], 0.0).max(dim=1).values
        is_dup[idx] = (~is_matched[idx]) & (best_same_iou >= iou_threshold) & (fg_scores[idx] >= min_score)

    probs_flat, target_flat = probs_all.flatten(0, 1), target_class.flatten()
    one_hot = F.one_hot(target_flat, num_classes=C + 1).float()
    masks = {
        "matched_positive": is_matched.flatten(),
        "unmatched_duplicate": is_dup.flatten(),
        "unmatched_background": ((~is_matched) & (~is_dup)).flatten(),
    }

    # Exact gradient ||dL/dz||_2 of PyTorch weighted cross_entropy(reduction="mean") per weight setting.
    grad_norms = {}
    for weight_key, no_obj_w in (("w01", 0.1), ("w10", 1.0)):
        class_weight = torch.ones(C + 1, device=probs_flat.device)
        class_weight[C] = no_obj_w
        w_slot = class_weight[target_flat]
        grad_norms[weight_key] = (w_slot / w_slot.sum().clamp_min(1e-8)) * (probs_flat - one_hot).norm(dim=-1)

    buckets = {
        name: {
            "count": int(mask.sum()),
            "mean_grad_norm_w01": float(grad_norms["w01"][mask].mean()) if mask.any() else 0.0,
            "mean_grad_norm_w10": float(grad_norms["w10"][mask].mean()) if mask.any() else 0.0,
        }
        for name, mask in masks.items()
    }
    pos01 = buckets["matched_positive"]["mean_grad_norm_w01"]
    dup01 = buckets["unmatched_duplicate"]["mean_grad_norm_w01"]
    pos10 = buckets["matched_positive"]["mean_grad_norm_w10"]
    dup10 = buckets["unmatched_duplicate"]["mean_grad_norm_w10"]
    return {
        "probe_images": len(probe_images),
        "total_slots": int(logits.shape[0] * logits.shape[1]),
        "buckets": buckets,
        "matched_to_dup_grad_ratio_w01": round(pos01 / max(dup01, 1e-12), 2) if dup01 > 0 else 0.0,
        "matched_to_dup_grad_ratio_w10": round(pos10 / max(dup10, 1e-12), 2) if dup10 > 0 else 0.0,
    }


def _aggregate_object_bins(records: list, bins: tuple, key_field: str) -> list:
    """Aggregate recall and duplicate-hit rate over labeled object diagnostic bins."""
    bin_order = [label for _, label in bins]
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


def analyze_scale_vs_fundamental(
    model: nn.Module,
    test_sets: dict,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict:
    """Run Diagnostic 4: break down recall and duplicate hits by object size, spacing, and scene density."""
    records = []
    for _, (images, objects) in test_sets.items():
        dets = detect(model, images, layer=-1, min_score=0.0)
        summary = summarize_detections(dets, objects, min_score=min_score, iou_threshold=iou_threshold)
        for obj, object_hits in zip(objects, summary["per_image_hits"]):
            true_boxes = obj[0].detach().cpu().float()
            n_obj = len(true_boxes)
            if n_obj == 0:
                continue
            centers = torch.stack(
                [0.5 * (true_boxes[:, 0] + true_boxes[:, 2]), 0.5 * (true_boxes[:, 1] + true_boxes[:, 3])],
                dim=-1,
            )
            if n_obj > 1:
                nn_cells = (
                    torch.cdist(centers, centers, p=2).fill_diagonal_(float("inf")).min(dim=1).values / STRIDE_PX
                ).tolist()
            else:
                nn_cells = [float("inf")]
            sizes_px = (0.5 * ((true_boxes[:, 2] - true_boxes[:, 0]) + (true_boxes[:, 3] - true_boxes[:, 1]))).tolist()
            density_bin = _assign_bin(n_obj, DENSITY_BINS)
            for j in range(n_obj):
                records.append(
                    {
                        "size_bin": _assign_bin(sizes_px[j], SIZE_BINS),
                        "spacing_bin": _assign_bin(nn_cells[j], SPACING_BINS),
                        "density_bin": density_bin,
                        "hits": len(object_hits.get(j, [])),
                    }
                )

    return {
        "size_bins": _aggregate_object_bins(records, SIZE_BINS, "size_bin"),
        "spacing_bins": _aggregate_object_bins(records, SPACING_BINS, "spacing_bin"),
        "density_bins": _aggregate_object_bins(records, DENSITY_BINS, "density_bin"),
    }


def _print_part1_report(report: dict) -> None:
    """Print structured Part 1 diagnostic findings to stdout and Drive logs."""
    print("\n" + "=" * 72)
    print(f"TASK 7 PART 1 — FAILURE MODE DIAGNOSTICS (baseline seed={report['seed']})")
    print("=" * 72)

    q_sc = report["query_specialization"]["scattered"]
    q_fl = report["query_specialization"]["flock"]
    print(
        f"[1] Query overlap: scattered multi-query={q_sc['multi_query_object_fraction']*100:.1f}%, "
        f"dup@0.3={q_sc['duplicate_rate']:.3f}, cofire_dist={q_sc['cofiring_pair_mean_center_dist_px']:.1f}px "
        f"(all={q_sc['all_pair_mean_center_dist_px']:.1f}px) | "
        f"scores prim={q_sc['primary_mean_score']:.3f} vs dup={q_sc['duplicate_mean_score']:.3f}"
    )
    print(
        f"    flock multi-query={q_fl['multi_query_object_fraction']*100:.1f}%, "
        f"dup@0.3={q_fl['duplicate_rate']:.3f}, scores prim={q_fl['primary_mean_score']:.3f} "
        f"vs dup={q_fl['duplicate_mean_score']:.3f}"
    )

    print("[2] Layer-by-layer suppression (scattered / flock):")
    for sc_r, fl_r in zip(
        report["layer_suppression"]["scattered"]["layers"],
        report["layer_suppression"]["flock"]["layers"],
    ):
        print(
            f"    L{sc_r['layer']}: sc mAP={sc_r['mAP_no_nms']:.1f} "
            f"(NMS {sc_r['mAP_nms_07']:.1f}, dups/obj={sc_r['duplicates_per_object']:.3f}) | "
            f"fl mAP={fl_r['mAP_no_nms']:.1f} (dups/obj={fl_r['duplicates_per_object']:.3f})"
        )

    st = report["gradient_starvation"]
    bk = st["buckets"]
    print(
        f"[3] Starvation (no_object_weight=0.1 on {st['probe_images']} probe imgs): "
        f"pos grad={bk['matched_positive']['mean_grad_norm_w01']*1e4:.2f}e-4 ({bk['matched_positive']['count']}), "
        f"dup grad={bk['unmatched_duplicate']['mean_grad_norm_w01']*1e4:.2f}e-4 ({bk['unmatched_duplicate']['count']}), "
        f"ratio={st['matched_to_dup_grad_ratio_w01']:.2f}x (vs {st['matched_to_dup_grad_ratio_w10']:.2f}x at w=1.0)"
    )

    scale_str = " | ".join(
        f"{r['bin']}: recall={r['recall']*100:.1f}%, dup_hit={r['dup_hit_rate']*100:.1f}%"
        for r in report["scale_vs_fundamental"]["size_bins"]
    )
    print(f"[4] Scale vs fundamental: {scale_str}")
    print("=" * 72 + "\n")


def run_diagnostics(output_dir: Path, args: argparse.Namespace) -> None:
    """Run all Part 1 diagnostics on the baseline model and persist the JSON report."""
    seed = int(args.seeds[0]) if args.seeds else 0
    min_score = float(args.min_score)
    probe_size = int(args.probe_size)
    train_images, _, train_targets, test_sets = load_datasets()

    model = None if args.force_retrain else load_eval_model(output_dir, "baseline", seed, TinyDETR)
    if model is not None:
        base_summary = load_json(output_dir / f"baseline_seed{seed}.json")
    else:
        capped_epochs = min(int(args.epochs), 30)
        model, _, base_summary = train_or_load(
            output_dir,
            variant="baseline",
            seed=seed,
            model_fn=TinyDETR,
            train_fn=lambda: train_detr(
                train_images=train_images,
                train_targets=train_targets,
                model_fn=TinyDETR,
                loss_fn=detr_loss,
                epochs=capped_epochs,
                seed=seed,
                label="baseline",
            ),
            eval_fn=lambda m: evaluate_full_suite(m, detect=detect, test_sets=test_sets),
            config={"d": 128, "n_queries": 40, "n_encoder": 3, "n_decoder": 3},
            force_retrain=bool(args.force_retrain),
        )

    report = {
        "seed": seed,
        "min_score": min_score,
        "probe_size": probe_size,
        "baseline_summary": base_summary,
        "query_specialization": analyze_query_specialization(model, test_sets, min_score=min_score),
        "layer_suppression": analyze_layer_suppression(model, test_sets, min_score=min_score),
        "gradient_starvation": analyze_gradient_starvation(
            model, train_images[:probe_size], train_targets[:probe_size], min_score=min_score
        ),
        "scale_vs_fundamental": analyze_scale_vs_fundamental(model, test_sets, min_score=min_score),
    }
    report_path = output_dir / "part1_diagnostics.json"
    atomic_json_save(report_path, report)
    _print_part1_report(report)
    print("Saved Part 1 report:", report_path)


def main(argv: list | None = None) -> None:
    """Parse CLI arguments, prepare output paths, and launch Part 1 diagnostics."""
    parser = argparse.ArgumentParser(description="Task 7 Part 1: Duplicate detection diagnostics.")
    add_output_arguments(parser, default_seeds=(0,))
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE, help="Score cutoff for duplicate probes.")
    parser.add_argument("--probe-size", type=int, default=DEFAULT_PROBE_SIZE, help="Batch size for gradient probes.")
    args = parser.parse_args(argv)

    output_dir = prepare_output_dir(args.output_dir, mount_drive=not args.no_drive_mount)
    with tee_logs(output_dir / "logs" / "part1_diagnostics.log"):
        run_diagnostics(output_dir, args)


if __name__ == "__main__":
    main()
