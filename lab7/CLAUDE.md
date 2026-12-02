# Lab 7 — Agent & Contributor Instructions (`lab7/`)

Read this file **before** writing any code in `lab7/`.

This directory already provides the shared, modular Task 7 infrastructure (datasets, immutable starter architecture/loss/evaluation, training loop, seeding, Google Drive checkpointing, dual logging, and clear + baseline-comparison plotting). **Do NOT rewrite or copy-paste infrastructure code into your persona script.**

---

## 1. Mandatory Reuse & Immutability Rules

1. **Always import shared helpers** from:
   - `common.py` (`SIZE`, `CLASSES`, `C`, `device`, `make_scene`, `make_set`, `to_targets`, `corners`, `load_datasets`)
   - `network.py` (`sine_encoding`, `conv`, `TinyDETR`)
   - `loss.py` (`match`, `detr_loss`)
   - `evaluation.py` (`detect`, `average_precision`, `evaluate`, `classify_detections`, `duplicate_stats`, `evaluate_with_nms`, `layer_mAP`, `evaluate_full_suite`)
   - `experiment_utils.py` (`add_output_arguments`, `prepare_output_dir`, `set_all_seeds`, `tee_logs`, `load_all_summaries`, `load_baseline_summaries`, `summarize_seeds`)
   - `training.py` (`train_detr`)
   - `checkpointing.py` (`train_or_load`, `load_checkpoint`, `save_checkpoint`, `load_baseline_histories`, `checkpoint_paths`)
   - `plots.py` (`plot_method_report`, `plot_detections_clear`, `plot_detections_vs_baseline`, `plot_training_curves`, `plot_training_curves_pair`, `plot_variant_vs_baseline_metrics`, `save_and_show`)
   - `baseline.py` (`load_baseline_detections`)

2. **Never reimplement** any of the following in a persona file:
   - Dataset generation (`make_scene`, `make_set`) — always call `load_datasets()`.
   - Training loops (`AdamW`, `OneCycleLR`, `GradScaler`, gradient clipping) — always call `train_detr(...)` with `model_fn`, `forward_fn`, `loss_fn`, `on_epoch_end`.
   - Google Drive mounting, `results.csv` locking, or atomic `.pt`/`.json` saving — always use `prepare_output_dir` and `train_or_load`.
   - AP computation, NMS comparison, or duplicate counting — always use `evaluate`, `evaluate_full_suite`, `duplicate_stats`, `classify_detections`.
   - Ad-hoc `matplotlib` boilerplate for curves or detection grids — always use `plots.py` (`plot_method_report` + `save_and_show` for any custom diagnostic figure).

3. **Immutable files (DO NOT EDIT):**
   - `07_detr_starter.py`, `07_detr_starter.ipynb`, `07_detr_card.pdf`
   - `common.py`, `network.py`, `loss.py`
   - `detect`, `average_precision`, `evaluate` inside `evaluation.py`

---

## 2. Hard Task 7 Card Constraints

- **Training data:** Train **only** on the starter training set (`train_images, train_objects, train_targets, test_sets = load_datasets()`). `make_scene()` may be used for Part 1 diagnostic probes only, never for training.
- **Training budget:** In Part 2, train **at most 30 epochs** per run (`epochs <= 30`, enforced by `train_detr`) and **always from scratch** (no pretrained weights). Only Part 1 convergence checks may pass `allow_long_part1=True`.
- **Detection rule:** Each query produces **at most one detection**, and **no post-processing after the network may remove, merge, or change detections by looking at other detections** (no NMS or cross-query filtering at inference). `evaluate_with_nms` / `mAP_nms_07` is strictly for diagnostic comparison.
- **Reporting:** Always print exact `evaluate(model, ...)` outputs verbatim across `seeds = [0, 1, 2]`. No external detection libraries/repositories.

---

## 3. File Ownership & Entrypoints (`lab7_colab_runner.ipynb`)

Each persona must implement their work in **their single dedicated script** with `if __name__ == "__main__": main()` so it runs cleanly with `%run <file>.py` from `lab7_colab_runner.ipynb`:

| Owner | Script filename | `variant` key | Shared hooks to use |
| :--- | :--- | :--- | :--- |
| Shared baseline (already implemented) | `baseline.py` | `"baseline"` | `TinyDETR`, `detr_loss`, `detect` |
| Part 1 Diagnostics | `part1_diagnostics.py` | `"part1_diagnostics"` | `load_checkpoint` on `baseline_seed0`, `detect(..., layer=k)`, `match(...)`, optional `train_detr(..., epochs=90, allow_long_part1=True)` |
| Person A (DN-DETR) | `patch_a_dn.py` | `"patch_a_dn"` | Custom `nn.Module`, `forward_fn=(model, x, targets) -> out`, custom `loss_fn` |
| Person B (IoU-Aware Loss) | `patch_b_iou_loss.py` | `"patch_b_iou_loss"` | `model_fn` (e.g. `TinyDETR` or `C` logits), custom QFL `loss_fn` + aligned `match`, custom `detect` (`sigmoid`) |
| Person C (2D Spatial Anchors) | `patch_c_spatial_refine.py` | `"patch_c_spatial_refine"` | Custom `nn.Module` (4D anchors + iterative logit-space refinement), standard `detr_loss` |
| Cross-variant summary (already implemented) | `summary.py` | — | Reads all `*_seed*.json`, prints table, saves `all_variants_comparison.png` |

---

## 4. Logging, Plotting & Anti-Clutter Conventions

1. **Dual output (`Colab cell` + `Drive file`):** Wrap `main()` in `with tee_logs(output_dir / "logs" / f"{VARIANT}.log"):` so every print appears in Colab AND is saved to `output_dir/logs/`.
2. **Both "clear" and baseline-comparison figures:** Calling `plot_method_report(...)` automatically saves to `output_dir/figures/` and shows inline:
   - `{variant}_curves_clear.png` and `{variant}_curves_vs_baseline.png`
   - `{variant}_vs_baseline_metrics.png` (mAP no-NMS + NMS@0.7, duplicate rate, decoder layer progression)
   - `{variant}_detections_{split}_clear.png` and `{variant}_detections_{split}_vs_baseline.png` for `scattered` and `flock`
3. **Custom diagnostic plots:** For any extra figure (e.g., Hungarian flip rate, score-vs-IoU scatter, anchor dispersion), save and display using `save_and_show(fig, output_dir / "figures" / "...")` and place legends **outside** the axes (`loc="upper center", bbox_to_anchor=(0.5, 1.02)` or `fig.legend(..., bbox_to_anchor=...)` with `tight_layout(rect=...)`) so nothing overlaps data or titles.

---

## 5. Standard Persona Script Skeleton

```python
import argparse

from baseline import load_baseline_detections
from checkpointing import load_baseline_histories, train_or_load
from common import load_datasets
from evaluation import detect, evaluate, evaluate_full_suite
from experiment_utils import (
    add_output_arguments,
    load_baseline_summaries,
    prepare_output_dir,
    summarize_seeds,
    tee_logs,
)
from plots import plot_method_report
from training import train_detr

VARIANT = "patch_a_dn"
VARIANT_LABEL = "Patch A (DN-DETR)"


def build_model():
    ...  # return nn.Module whose eval() forward returns list[(logits, boxes)]


def custom_forward(model, images, targets):
    ...  # only needed if training needs targets (e.g., DN-DETR); otherwise omit forward_fn


def custom_loss(model_out, targets):
    ...  # return scalar loss OR (scalar_loss, {"aux_metric": float_val})


def custom_detect(model, images, layer=-1, nms_iou=None, min_score=0.01):
    return detect(model, images, layer=layer, nms_iou=nms_iou, min_score=min_score)


def main(argv=None):
    parser = argparse.ArgumentParser(description=VARIANT_LABEL)
    add_output_arguments(parser)
    args = parser.parse_args(argv)

    output_dir = prepare_output_dir(args.output_dir, mount_drive=not args.no_drive_mount)
    with tee_logs(output_dir / "logs" / f"{VARIANT}.log"):
        train_images, _, train_targets, test_sets = load_datasets()
        histories, summaries, detections_seed0 = {}, [], None

        for seed in args.seeds:
            model, history, summary = train_or_load(
                output_dir,
                variant=VARIANT,
                seed=seed,
                model_fn=build_model,
                train_fn=lambda s=seed: train_detr(
                    train_images=train_images,
                    train_targets=train_targets,
                    model_fn=build_model,
                    forward_fn=custom_forward,
                    loss_fn=custom_loss,
                    epochs=args.epochs,
                    seed=s,
                    label=VARIANT,
                ),
                eval_fn=lambda m: evaluate_full_suite(m, detect=custom_detect, test_sets=test_sets),
                force_retrain=args.force_retrain,
                note=f"epochs={args.epochs}",
            )
            histories[seed] = history
            summaries.append(summary)
            print(f"[{VARIANT} seed={seed}] evaluate():", evaluate(model, detect=custom_detect, test_sets=test_sets))
            if seed == args.seeds[0] or seed == 0:
                detections_seed0 = {k: custom_detect(model, imgs[:4]) for k, (imgs, _) in test_sets.items()}

        agg = summarize_seeds(summaries)
        print(f"[{VARIANT} mean ± sd]", agg["scattered_mAP"], agg["flock_mAP"])

        plot_method_report(
            output_dir,
            variant=VARIANT,
            variant_label=VARIANT_LABEL,
            variant_histories=histories,
            variant_summaries=summaries,
            test_sets=test_sets,
            variant_detections=detections_seed0,
            baseline_histories=load_baseline_histories(output_dir),
            baseline_summaries=load_baseline_summaries(output_dir),
            baseline_detections=load_baseline_detections(output_dir, test_sets, seed=0, n=4),
        )


if __name__ == "__main__":
    main()
```

