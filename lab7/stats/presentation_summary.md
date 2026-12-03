# Task 7 — Extracted Colab Results & Diagnostic Summary

## 1. Multi-Seed Scoreboard (30 epochs, T4 GPU)

| Variant | n | Scattered mAP | +NMS@0.7 | Gap | Δ Sc | Flock mAP | +NMS@0.7 | Gap | Δ Fl | Dup@0.3 (Sc / Fl) | Time/seed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 3 | 89.9 ± 1.4 | 98.4 | +8.5 | — | 43.7 ± 2.6 | 46.2 | +2.5 | — | 0.535 / 0.497 | 448s |
| `patch_a_dn` | 3 | 79.5 ± 4.3 | 92.7 | +13.3 | -10.5 | 19.4 ± 1.5 | 19.6 | +0.2 | -24.3 | 0.690 / 0.360 | 536s |
| `patch_b_iou_loss` | 3 | 92.4 ± 1.5 | 98.0 | +5.6 | +2.4 | 48.9 ± 1.9 | 53.4 | +4.5 | +5.2 | 0.497 / 0.529 | 440s |
| `patch_c_spatial_refine` | 3 | 98.1 ± 0.4 | 98.7 | +0.6 | +8.2 | 21.4 ± 1.1 | 21.5 | +0.1 | -22.3 | 0.252 / 0.254 | 466s |

## 2. Decoder Layer Progression (Mean mAP across seeds, no NMS)

| Variant | Scattered (L1 → L2 → L3) | Flock (L1 → L2 → L3) |
| :--- | :---: | :---: |
| `baseline` | `[90.4, 90.4, 89.9]` | `[43.4, 44.4, 43.7]` |
| `patch_a_dn` | `[76.9, 78.4, 79.5]` | `[16.0, 19.2, 19.4]` |
| `patch_b_iou_loss` | `[89.6, 92.1, 92.4]` | `[42.8, 47.8, 48.9]` |
| `patch_c_spatial_refine` | `[93.3, 96.3, 98.1]` | `[18.8, 20.5, 21.4]` |

## 3. Part 1 — Failure Mode Diagnostics (Baseline seed=0)

- **Query spatial overlap (scattered):** `83.5%` of objects hit by >=2 queries; co-firing pair mean center dist = `17.1 px` vs all pairs = `48.0 px`; mean score primary `0.935` vs duplicate `0.704`.
- **Query overlap (flock):** `60.9%` multi-query objects, mean score primary `0.903` vs duplicate `0.798`.
- **Gradient starvation (`no_object_weight=0.1`):** positive grad = `1.72e-04` (631 slots) vs unmatched duplicate grad = `1.38e-04` (552 slots), pos/dup ratio = `1.24x` (vs `0.12x` at `w=1.0`).
- **Hungarian flip rate:** ep 2 `94.0%` → ep 16 `64.2%` → ep 30 `2.1%`.

| Layer | Sc mAP (NMS) | Sc dups/obj | Fl mAP | Fl dups/obj | Self-Attn Entropy | Cross-Attn Cos (dup vs other) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| L1 | 91.7 (98.3) | 1.081 | 42.2 | 0.659 | 0.958 | 0.729 vs 0.065 |
| L2 | 91.6 (98.8) | 1.154 | 45.4 | 0.844 | 0.990 | 0.904 vs 0.091 |
| L3 | 91.6 (99.0) | 1.176 | 44.9 | 0.835 | 0.987 | 0.979 vs 0.264 |

## 4. Part 2 Patch Diagnostics

- **Patch A (DN-DETR) flip trajectory (3-seed mean):** ep 5: flip=0.656 (dn=6.28), ep 10: flip=0.534 (dn=4.11), ep 15: flip=0.507 (dn=3.18), ep 20: flip=0.378 (dn=2.66), ep 25: flip=0.207 (dn=2.36), ep 30: flip=0.033 (dn=2.26)
- **Patch B calibration (scattered):** `r=0.752` (baseline `0.550`), primary `0.711` (n=1564) vs dup `0.490` (n=1782), gap `0.221` (baseline `0.217`).
- **Patch B calibration (flock):** `r=0.417` (baseline `0.161`), primary `0.515` (n=5026) vs dup `0.460` (n=5375), gap `0.056` (baseline `0.104`).
- **Patch C anchors:** init `nn_dist=0.125` (`19.2x19.2 px`) → learned `nn_dist=0.12` (`19.0±0.3 x 19.0±0.3 px`).
- **Patch C refinement |Δpx|:** scattered `[9.602, 2.283, 0.25]`, flock `[17.608, 0.298, 0.081]`.

## 5. Extracted Plots (28 PNG files)

| Filename | Source Cell | Dimensions | Size (KB) |
| :--- | :--- | :---: | :---: |
| `baseline_curves_clear.png` | `baseline` | `<Figure size 520x420 with 1 Axes>` | 23.0 |
| `baseline_metrics_clear.png` | `baseline` | `<Figure size 1600x480 with 3 Axes>` | 59.6 |
| `baseline_detections_scattered_clear.png` | `baseline` | `<Figure size 1560x440 with 4 Axes>` | 628.8 |
| `baseline_detections_flock_clear.png` | `baseline` | `<Figure size 1560x440 with 4 Axes>` | 725.9 |
| `part1_query_specialization.png` | `part1_diagnostics` | `<Figure size 1620x490 with 4 Axes>` | 119.2 |
| `part1_layer_suppression.png` | `part1_diagnostics` | `<Figure size 1620x540 with 3 Axes>` | 93.1 |
| `part1_matching_and_starvation.png` | `part1_diagnostics` | `<Figure size 1620x520 with 3 Axes>` | 116.1 |
| `part1_scale_vs_fundamental.png` | `part1_diagnostics` | `<Figure size 1620x520 with 3 Axes>` | 57.8 |
| `patch_a_dn_curves_clear.png` | `patch_a_dn` | `<Figure size 2600x420 with 5 Axes>` | 78.5 |
| `patch_a_dn_metrics_clear.png` | `patch_a_dn` | `<Figure size 1600x480 with 3 Axes>` | 60.9 |
| `patch_a_dn_detections_scattered_clear.png` | `patch_a_dn` | `<Figure size 1560x440 with 4 Axes>` | 628.2 |
| `patch_a_dn_detections_flock_clear.png` | `patch_a_dn` | `<Figure size 1560x440 with 4 Axes>` | 747.2 |
| `patch_b_iou_loss_curves_clear.png` | `patch_b_iou_loss` | `<Figure size 1560x420 with 3 Axes>` | 56.7 |
| `patch_b_iou_loss_curves_vs_baseline.png` | `patch_b_iou_loss` | `<Figure size 1560x420 with 3 Axes>` | 62.5 |
| `patch_b_iou_loss_vs_baseline_metrics.png` | `patch_b_iou_loss` | `<Figure size 1600x480 with 3 Axes>` | 77.3 |
| `patch_b_iou_loss_detections_scattered_clear.png` | `patch_b_iou_loss` | `<Figure size 1560x440 with 4 Axes>` | 628.4 |
| `patch_b_iou_loss_detections_scattered_vs_baseline.png` | `patch_b_iou_loss` | `<Figure size 1560x800 with 8 Axes>` | 1287.4 |
| `patch_b_iou_loss_detections_flock_clear.png` | `patch_b_iou_loss` | `<Figure size 1560x440 with 4 Axes>` | 726.3 |
| `patch_b_iou_loss_detections_flock_vs_baseline.png` | `patch_b_iou_loss` | `<Figure size 1560x800 with 8 Axes>` | 1486.9 |
| `patch_b_iou_loss_calibration_diagnostics.png` | `patch_b_iou_loss` | `<Figure size 1320x880 with 4 Axes>` | 322.3 |
| `patch_c_spatial_refine_curves_clear.png` | `patch_c_spatial_refine` | `<Figure size 520x420 with 1 Axes>` | 28.1 |
| `patch_c_spatial_refine_curves_vs_baseline.png` | `patch_c_spatial_refine` | `<Figure size 520x420 with 1 Axes>` | 34.3 |
| `patch_c_spatial_refine_vs_baseline_metrics.png` | `patch_c_spatial_refine` | `<Figure size 1600x480 with 3 Axes>` | 77.0 |
| `patch_c_spatial_refine_detections_scattered_clear.png` | `patch_c_spatial_refine` | `<Figure size 1560x440 with 4 Axes>` | 638.3 |
| `patch_c_spatial_refine_detections_scattered_vs_baseline.png` | `patch_c_spatial_refine` | `<Figure size 1560x800 with 8 Axes>` | 1295.9 |
| `patch_c_spatial_refine_detections_flock_clear.png` | `patch_c_spatial_refine` | `<Figure size 1560x440 with 4 Axes>` | 749.3 |
| `patch_c_spatial_refine_detections_flock_vs_baseline.png` | `patch_c_spatial_refine` | `<Figure size 1560x800 with 8 Axes>` | 1510.0 |
| `patch_c_spatial_refine_anchor_dispersion.png` | `patch_c_spatial_refine` | `<Figure size 1500x480 with 3 Axes>` | 67.8 |
