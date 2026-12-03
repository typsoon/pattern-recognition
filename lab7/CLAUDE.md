# Lab 7 — Agent & Contributor Instructions (`lab7/`)

Read this file **before** writing any code in `lab7/`.

This directory already provides the shared, modular Task 7 infrastructure (datasets, immutable starter architecture/loss/evaluation, training loop, standardized multi-seed runner, seeding, Google Drive checkpointing, dual logging, and clear + baseline-comparison plotting). **Fill in only your assigned skeleton file and reuse the shared pipeline.**

---

## 1. Mandatory Reuse & Immutability Rules

1. **Persona skeletons already exist — keep their `main()` wiring (`runner.run_variant_experiment`) intact:**
   - Do **NOT** delete `run_variant_experiment(...)` or write custom CLI parsers, Drive mounts, checkpoint loaders, `results.csv` writers, JSON writers, or matplotlib curve/detection loops inside your persona file.
   - Implement your method inside the existing functions (`build_model`, `dn_forward`, `dn_loss`, `iou_aware_loss`, `custom_detect`, `run_diagnostics`) so every run guarantees identical logging, JSON schema validation, CSV rows, and comparison plots.

2. **Shared modules to import from:**
   - `common.py`: `SIZE`, `CLASSES`, `C`, `device`, `make_scene`, `make_set`, `to_targets`, `corners`, `load_datasets`
   - `network.py`: `sine_encoding`, `conv`, `TinyDETR`
   - `loss.py`: `match`, `detr_loss`
   - `evaluation.py`: `detect`, `average_precision`, `evaluate`, `classify_detections`, `duplicate_stats`, `apply_nms_to_detections`, `evaluate_with_nms`, `layer_mAP`, `evaluate_full_suite`
   - `experiment_utils.py`: `add_output_arguments`, `prepare_output_dir`, `set_all_seeds`, `tee_logs`, `save_summary`, `validate_summary`, `load_all_summaries`, `load_baseline_summaries`, `summarize_seeds`
   - `training.py`: `train_detr`
   - `checkpointing.py`: `train_or_load`, `load_checkpoint`, `save_checkpoint`, `load_history`, `load_baseline_histories`, `checkpoint_paths`
   - `runner.py`: `run_variant_experiment`, `load_baseline_detections`
   - `plots.py`: `plot_method_report`, `plot_detections_clear`, `plot_detections_vs_baseline`, `plot_training_curves`, `plot_training_curves_pair`, `plot_variant_vs_baseline_metrics`, `save_and_show`

3. **Immutable files (DO NOT EDIT):**
   - `07_detr_starter.py`, `07_detr_starter.ipynb`, `07_detr_card.pdf`, `task_7_detr_duplicate_analysis_and_patch_plan.md`
   - `common.py`, `network.py`, `loss.py`, `runner.py`, `baseline.py`, `summary.py`
   - `detect`, `average_precision`, `evaluate` inside `evaluation.py`

---

## 2. Hard Task 7 Card Constraints

- **Training data:** Train **only** on the starter training set (`load_datasets()`). `make_scene()` may be used for Part 1 diagnostic probes only, never for training.
- **Training budget:** In Part 2, train **at most 30 epochs** per run (`epochs <= 30`, enforced by `train_detr`) and **always from scratch** (no pretrained weights). Only Part 1 convergence checks may pass `allow_long_part1=True`.
- **Detection rule:** Each query produces **at most one detection**, and **no post-processing after the network may remove, merge, or change detections by looking at other detections** (no NMS or cross-query filtering at inference). `evaluate_with_nms` / `mAP_nms_07` is strictly for diagnostic comparison.
- **Reporting:** Report exact `evaluate(model, ...)` outputs verbatim across `seeds = [0, 1, 2]`. No external detection libraries/repositories.

---

## 3. File Ownership & Entrypoints (`lab7_colab_runner.ipynb`)

| Owner | Skeleton file (fill this in) | `variant` key | Extension hooks used |
| :--- | :--- | :--- | :--- |
| Shared baseline (complete) | `baseline.py` | `"baseline"` | `TinyDETR`, `detr_loss`, `detect` |
| Part 1 Diagnostics | `part1_diagnostics.py` | — | `load_checkpoint` on `baseline_seed0`, `detect(..., layer=k)`, `match(...)`, optional `train_detr(..., epochs=90, allow_long_part1=True)` |
| Person A (DN-DETR) | `patch_a_dn.py` | `"patch_a_dn"` | `build_model()`, `dn_forward(model, images, targets)`, `dn_loss(model_out, targets)` |
| Person B (IoU-Aware Loss) | `patch_b_iou_loss.py` | `"patch_b_iou_loss"` | `build_model()`, `iou_aware_loss(model_out, targets)`, `custom_detect(...)` |
| Person C (2D Spatial Anchors) | `patch_c_spatial_refine.py` | `"patch_c_spatial_refine"` | `build_model()` (standard `detr_loss` and `detect`) |
| Cross-variant summary (complete) | `summary.py` | — | Reads all `{variant}_seed{seed}.json`, prints table, saves `all_variants_comparison.png` |

---

## 4. Standardized Outputs & Coding Guidelines (For Oral Defense)

1. **Standardized JSON summary (`{output_dir}/{variant}_seed{seed}.json`):**
   Validated automatically by `experiment_utils.validate_summary()` inside `save_summary()`:
   - Required keys: `variant`, `seed`, `epochs`, `train_time_sec`, `mAP_no_nms` (`{"scattered", "flock"}`), `mAP_nms_07` (`{"scattered", "flock"}`), `duplicate_rate_at_03` (`{"scattered", "flock"}`), `layer_mAP_no_nms` (`{"scattered": [...], "flock": [...]}`).
2. **Standardized plots (`{output_dir}/figures/`):**
   `run_variant_experiment()` automatically generates and displays inline:
   - `{variant}_curves_clear.png` and `{variant}_curves_vs_baseline.png`
   - `{variant}_vs_baseline_metrics.png` (mAP no-NMS + NMS@0.7, dup@0.3, layer progression)
   - `{variant}_detections_{split}_clear.png` and `{variant}_detections_{split}_vs_baseline.png` (`scattered`, `flock`)
   For any extra Part 1 / Part 2 diagnostic plot, use `save_and_show(fig, output_dir / "figures" / "...")` and place legends **outside** the axes so labels never overlap data.
3. **Code defense readability & style:**
   - Every defender must be able to explain every file and function immediately.
   - Give **every** public and private function a clear docstring (one-line summary + concise `Args`/`Returns` where non-obvious).
   - Use **simple, readable type annotations** (`from __future__ import annotations`, built-in containers like `dict`/`list`/`tuple`, `Path | None`, `torch.Tensor`, `nn.Module`); avoid nested generic types (no `dict[str, tuple[list[...], ...]]`).
   - Follow the **Single Responsibility Principle (SRP)** with shallow nesting: break multi-stage logic into small, focused helper functions and use early returns instead of deep `if` nesting or duplicated helper logic.
   - Add concise comments explaining **non-obvious design decisions** (e.g., why logit space preserves bounds, why attention masks block leakage, why `fp32` is cast before GIoU), without narrating obvious lines.
