"""Standardized multi-seed experiment execution and reporting for Task 7.

Centralizes CLI parsing, Drive setup, stdout+file logging, cached training/evaluation,
multi-seed summary printing, and comparison plotting across every variant script.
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
    load_json,
    prepare_output_dir,
    summarize_seeds,
    tee_logs,
    train_or_load,
)
from network import TinyDETR
from plots import plot_method_report
from training import train_detr


def load_baseline_detections(
    output_dir: Path | str,
    test_sets: dict,
    *,
    seed: int = 0,
    n: int = 4,
    baseline_variant: str = "baseline",
    detect_fn: Callable = detect,
) -> dict | None:
    """Load cached baseline weights and run inference on ``n`` scenes per split."""
    model = load_eval_model(output_dir, baseline_variant, seed, TinyDETR)
    if model is None:
        return None
    return {split: detect_fn(model, images[:n]) for split, (images, _) in test_sets.items()}


def _print_variant_summary(variant: str, agg: dict, baseline_summaries: list) -> None:
    """Print aggregated multi-seed metrics and optional deltas relative to baseline."""
    delta_txt = ""
    if baseline_summaries:
        b_agg = summarize_seeds(baseline_summaries)
        delta_txt = (
            f" | Δ vs baseline=(sc {agg['scattered_mAP'][0] - b_agg['scattered_mAP'][0]:+.1f}, "
            f"fl {agg['flock_mAP'][0] - b_agg['flock_mAP'][0]:+.1f})"
        )
    print(
        f"\n[{variant} summary over seeds {agg['seeds']}] "
        f"scattered={agg['scattered_mAP'][0]:.1f} ± {agg['scattered_mAP'][1]:.1f} "
        f"(NMS@0.7 {agg['scattered_mAP_nms07'][0]:.1f}), "
        f"flock={agg['flock_mAP'][0]:.1f} ± {agg['flock_mAP'][1]:.1f} "
        f"(NMS@0.7 {agg['flock_mAP_nms07'][0]:.1f}), "
        f"dup@0.3=(sc {agg['scattered_dup_rate'][0]:.3f}, fl {agg['flock_dup_rate'][0]:.3f}){delta_txt}"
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
    post_run_fn: Callable | None = None,
    config: dict | None = None,
    train_kwargs: dict | None = None,
    argv: list | None = None,
    is_baseline: bool = False,
) -> dict:
    """Run the standard Task 7 multi-seed train/cache/eval/plot pipeline for one variant."""
    parser = argparse.ArgumentParser(description=variant_label)
    add_output_arguments(parser)
    args = parser.parse_args(argv)

    output_dir = prepare_output_dir(args.output_dir, mount_drive=not args.no_drive_mount)
    with tee_logs(output_dir / "logs" / f"{variant}.log"):
        train_images, _, train_targets, test_sets = load_datasets()
        histories = {}
        summaries = []
        detections_seed0 = None
        extra_train = dict(train_kwargs or {})

        for seed in args.seeds:
            model, history, summary = train_or_load(
                output_dir,
                variant=variant,
                seed=seed,
                model_fn=model_fn,
                train_fn=lambda s=seed: train_detr(
                    train_images=train_images,
                    train_targets=train_targets,
                    model_fn=model_fn,
                    loss_fn=loss_fn,
                    forward_fn=forward_fn,
                    on_epoch_end=on_epoch_end,
                    epochs=args.epochs,
                    seed=s,
                    label=variant,
                    **extra_train,
                ),
                eval_fn=lambda m: evaluate_full_suite(m, detect=detect_fn, test_sets=test_sets),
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
            histories[seed] = history
            summaries.append(summary)
            if detections_seed0 is None or seed == 0:
                detections_seed0 = {
                    split: detect_fn(model, images[:4]) for split, (images, _) in test_sets.items()
                }

        agg = summarize_seeds(summaries)
        baseline_summaries = [] if is_baseline else load_all_summaries(output_dir).get("baseline", [])
        _print_variant_summary(variant, agg, baseline_summaries)

        baseline_histories = None
        if not is_baseline:
            baseline_histories = {
                s: hist
                for s in (0, 1, 2)
                if (hist := load_json(output_dir / "checkpoints" / f"baseline_seed{s}_history.json"))
            } or None

        saved_figs = plot_method_report(
            output_dir,
            variant=variant,
            variant_label=variant_label,
            variant_histories=histories,
            test_sets=test_sets,
            variant_detections=detections_seed0,
            baseline_histories=baseline_histories,
            baseline_detections=None
            if is_baseline
            else load_baseline_detections(output_dir, test_sets, seed=0, n=4),
        )
        print(f"Saved {variant} figures:", [str(p) for p in saved_figs])
        if post_run_fn is not None:
            post_run_fn(output_dir, args, test_sets)
        return {"histories": histories, "summaries": summaries, "agg": agg}
