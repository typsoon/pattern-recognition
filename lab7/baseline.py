"""Shared baseline runner and comparison loader for Task 7 (`TinyDETR` + `detr_loss`).

Run directly via `%run baseline.py` in Colab to train/load seeds 0, 1, 2, record
the reference JSON summaries and `results.csv` rows, and generate baseline figures.
Other persona scripts can import `load_baseline_detections()` to compare visuals
against the saved baseline without retraining.
"""

import argparse

from checkpointing import checkpoint_paths, load_checkpoint, train_or_load
from common import load_datasets
from evaluation import detect, evaluate, evaluate_full_suite
from experiment_utils import (
    add_output_arguments,
    prepare_output_dir,
    summarize_seeds,
    tee_logs,
)
from loss import detr_loss
from network import TinyDETR
from plots import plot_method_report
from training import train_detr

VARIANT = "baseline"
VARIANT_LABEL = "Baseline TinyDETR"


def load_baseline_detections(
    output_dir,
    test_sets,
    *,
    seed=0,
    n=4,
    baseline_variant=VARIANT,
    detect_fn=detect,
):
    """Load a cached baseline checkpoint and run inference on the first `n` scenes per split."""
    ckpt_path = checkpoint_paths(output_dir, baseline_variant, seed)["ckpt"]
    if not ckpt_path.is_file():
        return None
    model, _ = load_checkpoint(ckpt_path, TinyDETR)
    model.eval()
    return {
        split: detect_fn(model, images[:n])
        for split, (images, _) in test_sets.items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Task 7 shared TinyDETR baseline (seeds 0, 1, 2).")
    add_output_arguments(parser)
    args = parser.parse_args(argv)

    output_dir = prepare_output_dir(args.output_dir, mount_drive=not args.no_drive_mount)
    with tee_logs(output_dir / "logs" / f"{VARIANT}.log"):
        train_images, _, train_targets, test_sets = load_datasets()

        histories = {}
        summaries = []
        detections_seed0 = None

        for seed in args.seeds:
            model, history, summary = train_or_load(
                output_dir,
                variant=VARIANT,
                seed=seed,
                model_fn=TinyDETR,
                train_fn=lambda s=seed: train_detr(
                    train_images=train_images,
                    train_targets=train_targets,
                    model_fn=TinyDETR,
                    loss_fn=detr_loss,
                    epochs=args.epochs,
                    seed=s,
                    label=VARIANT,
                ),
                eval_fn=lambda m: evaluate_full_suite(m, detect=detect, test_sets=test_sets),
                config={"d": 128, "n_queries": 40, "n_encoder": 3, "n_decoder": 3},
                force_retrain=args.force_retrain,
                note=f"epochs={args.epochs}",
            )
            histories[seed] = history
            summaries.append(summary)

            exact_eval = evaluate(model, detect=detect, test_sets=test_sets)
            print(
                f"[{VARIANT} seed={seed}] evaluate(): {exact_eval} | "
                f"NMS@0.7: {summary['mAP_nms_07']} | "
                f"dup@0.3: {summary['duplicate_rate_at_03']} | "
                f"layers: {summary['layer_mAP_no_nms']}"
            )
            if seed == args.seeds[0] or seed == 0:
                detections_seed0 = {
                    split: detect(model, images[:4])
                    for split, (images, _) in test_sets.items()
                }

        agg = summarize_seeds(summaries)
        print(
            f"\n[{VARIANT} summary over seeds {agg['seeds']}] "
            f"scattered={agg['scattered_mAP'][0]:.1f} ± {agg['scattered_mAP'][1]:.1f} "
            f"(NMS@0.7 {agg['scattered_mAP_nms07'][0]:.1f}), "
            f"flock={agg['flock_mAP'][0]:.1f} ± {agg['flock_mAP'][1]:.1f} "
            f"(NMS@0.7 {agg['flock_mAP_nms07'][0]:.1f}), "
            f"dup@0.3=(sc {agg['scattered_dup_rate'][0]:.3f}, fl {agg['flock_dup_rate'][0]:.3f})"
        )

        saved_figs = plot_method_report(
            output_dir,
            variant=VARIANT,
            variant_label=VARIANT_LABEL,
            variant_histories=histories,
            variant_summaries=summaries,
            test_sets=test_sets,
            variant_detections=detections_seed0,
        )
        print("Saved baseline figures:", [str(p) for p in saved_figs])


if __name__ == "__main__":
    main()

