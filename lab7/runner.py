"""Standardized multi-seed experiment execution and reporting for Task 7.

Centralizes CLI parsing, Drive setup, cached training/evaluation, multi-seed
summary printing, and detection comparison plotting across every variant script.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from common import load_datasets
from evaluation import detect, evaluate, evaluate_full_suite
from experiment_utils import (
    add_output_arguments,
    load_all_summaries,
    load_eval_model,
    prepare_output_dir,
    summarize_seeds,
    train_or_load,
)
from network import TinyDETR
from plots import plot_detections
from training import train_detr


def _print_variant_summary(variant: str, variant_stats: dict, baseline_summaries: list) -> None:
    """Print aggregated multi-seed metrics and optional deltas relative to baseline."""
    delta_txt = ""
    if baseline_summaries:
        baseline_stats = summarize_seeds(baseline_summaries)
        delta_txt = (
            f" | Δ vs baseline=(sc {variant_stats['scattered_mAP'][0] - baseline_stats['scattered_mAP'][0]:+.1f}, "
            f"fl {variant_stats['flock_mAP'][0] - baseline_stats['flock_mAP'][0]:+.1f})"
        )
    print(
        f"\n[{variant} summary over seeds {variant_stats['seeds']}] "
        f"scattered={variant_stats['scattered_mAP'][0]:.1f} ± {variant_stats['scattered_mAP'][1]:.1f} "
        f"(NMS@0.7 {variant_stats['scattered_mAP_nms07'][0]:.1f}), "
        f"flock={variant_stats['flock_mAP'][0]:.1f} ± {variant_stats['flock_mAP'][1]:.1f} "
        f"(NMS@0.7 {variant_stats['flock_mAP_nms07'][0]:.1f}), "
        f"dup@0.3=(sc {variant_stats['scattered_dup_rate'][0]:.3f}, fl {variant_stats['flock_dup_rate'][0]:.3f}){delta_txt}"
    )


def run_variant_experiment(
    *,
    variant: str,
    variant_label: str,
    model_fn: Callable,
    loss_fn: Callable,
    detect_fn: Callable = detect,
    forward_fn: Callable | None = None,
    on_epoch_end: Callable | None = None,
    config: dict | None = None,
    argv: list | None = None,
    is_baseline: bool = False,
) -> dict:
    """Run the standard Task 7 multi-seed train/cache/eval/plot pipeline for one variant."""
    parser = argparse.ArgumentParser(description=variant_label)
    add_output_arguments(parser)
    args = parser.parse_args(argv)

    output_dir = prepare_output_dir(args.output_dir, mount_drive=not args.no_drive_mount)
    train_images, _, train_targets, test_sets = load_datasets()
    summaries = []
    representative_detections = None

    for seed in args.seeds:
        model, summary = train_or_load(
            output_dir,
            variant=variant,
            seed=seed,
            model_fn=model_fn,
            train_fn=lambda seed_val=seed: train_detr(
                train_images=train_images,
                train_targets=train_targets,
                model_fn=model_fn,
                loss_fn=loss_fn,
                forward_fn=forward_fn,
                on_epoch_end=on_epoch_end,
                epochs=args.epochs,
                seed=seed_val,
                label=variant,
            ),
            eval_fn=lambda eval_model: evaluate_full_suite(eval_model, detect=detect_fn, test_sets=test_sets),
            config=config,
            force_retrain=args.force_retrain,
        )
        # Print evaluate() output verbatim alongside diagnostics so card reporting stays exact.
        exact_eval = evaluate(model, detect=detect_fn, test_sets=test_sets)
        print(
            f"[{variant} seed={seed}] evaluate(): {exact_eval} | "
            f"NMS@0.7: {summary['mAP_nms_07']} | "
            f"dup@0.3: {summary['duplicate_rate_at_03']} | "
            f"layers: {summary['layer_mAP_no_nms']}"
        )
        summaries.append(summary)
        if representative_detections is None or seed == 0:
            representative_detections = {
                split: detect_fn(model, images[:4]) for split, (images, _) in test_sets.items()
            }

    variant_stats = summarize_seeds(summaries)
    baseline_summaries = [] if is_baseline else load_all_summaries(output_dir).get("baseline", [])
    _print_variant_summary(variant, variant_stats, baseline_summaries)

    baseline_detections = None
    if not is_baseline:
        baseline_model = load_eval_model(output_dir, "baseline", 0, TinyDETR)
        if baseline_model is not None:
            # Always decode baseline with starter detect() (C+1 softmax) regardless of variant detect_fn.
            baseline_detections = {
                split: detect(baseline_model, images[:4]) for split, (images, _) in test_sets.items()
            }

    saved_figs = []
    for split in ("scattered", "flock"):
        images, objects = test_sets[split]
        has_baseline = bool(baseline_detections and split in baseline_detections)
        rows = (
            [("Baseline", baseline_detections[split]), (variant_label, representative_detections[split])]
            if has_baseline
            else [("", representative_detections[split])]
        )
        fig_path = (
            output_dir / "figures" / f"{variant}_detections_{split}_{'vs_baseline' if has_baseline else 'clear'}.png"
        )
        title = (
            f"{variant_label} vs Baseline — {split.title()} Test Scenes (no NMS, score >= 0.3)"
            if has_baseline
            else f"{variant_label} — {split.title()} Test Scenes (no NMS, score >= 0.3)"
        )
        plot_detections(images, objects, rows, title=title, save_path=fig_path)
        saved_figs.append(fig_path)

    print(f"Saved {variant} figures:", [str(fig_path) for fig_path in saved_figs])
    return {"summaries": summaries, "agg": variant_stats}
