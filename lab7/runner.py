"""Standardized multi-seed experiment execution and reporting for Task 7.

Centralizes CLI parsing, Drive setup, stdout+file logging, cached training/evaluation,
multi-seed summary printing, and clear + baseline-comparison plotting so every
persona script behaves identically and produces matching artifacts.
"""

import argparse

from checkpointing import checkpoint_paths, load_baseline_histories, load_checkpoint, train_or_load
from common import load_datasets
from evaluation import detect, evaluate, evaluate_full_suite
from experiment_utils import (
    add_output_arguments,
    load_baseline_summaries,
    prepare_output_dir,
    summarize_seeds,
    tee_logs,
)
from network import TinyDETR
from plots import plot_method_report
from training import train_detr


def load_baseline_detections(
    output_dir,
    test_sets,
    *,
    seed=0,
    n=4,
    baseline_variant="baseline",
    detect_fn=detect,
):
    """Load the cached baseline checkpoint and score the first `n` scenes per split for visual comparison."""
    ckpt_path = checkpoint_paths(output_dir, baseline_variant, seed)["ckpt"]
    if not ckpt_path.is_file():
        return None
    model, _ = load_checkpoint(ckpt_path, TinyDETR)
    model.eval()
    return {split: detect_fn(model, images[:n]) for split, (images, _) in test_sets.items()}


def run_variant_experiment(
    *,
    variant,
    variant_label,
    model_fn,
    loss_fn,
    detect_fn=detect,
    forward_fn=None,
    on_epoch_end=None,
    config=None,
    train_kwargs=None,
    argv=None,
    is_baseline=False,
):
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
                note=f"epochs={args.epochs}",
            )
            histories[seed] = history
            summaries.append(summary)

            # Print evaluate() output verbatim alongside diagnostics so card reporting stays exact.
            exact_eval = evaluate(model, detect=detect_fn, test_sets=test_sets)
            print(
                f"[{variant} seed={seed}] evaluate(): {exact_eval} | "
                f"NMS@0.7: {summary['mAP_nms_07']} | "
                f"dup@0.3: {summary['duplicate_rate_at_03']} | "
                f"layers: {summary['layer_mAP_no_nms']}"
            )
            if detections_seed0 is None or seed == 0:
                detections_seed0 = {
                    split: detect_fn(model, images[:4])
                    for split, (images, _) in test_sets.items()
                }

        agg = summarize_seeds(summaries)
        baseline_summaries = [] if is_baseline else load_baseline_summaries(output_dir)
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

        saved_figs = plot_method_report(
            output_dir,
            variant=variant,
            variant_label=variant_label,
            variant_histories=histories,
            variant_summaries=summaries,
            test_sets=test_sets,
            variant_detections=detections_seed0,
            baseline_histories=None if is_baseline else load_baseline_histories(output_dir),
            baseline_summaries=baseline_summaries or None,
            baseline_detections=None if is_baseline else load_baseline_detections(output_dir, test_sets, seed=0, n=4),
        )
        print(f"Saved {variant} figures:", [str(p) for p in saved_figs])
        return {"histories": histories, "summaries": summaries, "agg": agg}

