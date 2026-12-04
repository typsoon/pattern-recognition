# DN Weight Sweep Results (`/tmp/dn-comparison/dn_weight_sweep`)

Aggregated from all 21 run files (`dn_weight*_seed*.json`) and `sweep.log` in `/tmp/dn-comparison/dn_weight_sweep/`.

## Setup

- **Dataset / Split**: `dataset_size = 6000`, `val_size = 600` (300 `scattered`, 300 `flock`), `split_seed = 2026`
- **Training**: 30 epochs per run, `d = 128`, `n_queries = 40`, `dn_groups = 3`, `center_noise = 0.1`, `scale_noise = 0.2`, `label_noise = 0.2` (for `dn_weight > 0`; `dn_weight = 0` uses plain `TinyDETR`)
- **Metric**: No-NMS validation mAP (`evaluate()` defaults); sample standard deviation (`ddof=1`) is shown when `n > 1`.

## Aggregated Summary (Sorted by DN Weight)

| DN Weight | Seeds | n | Val Scattered mAP | Val Flock mAP | Val Mean mAP | Ep 30 Loss | Ep 30 Matching Loss | Ep 30 DN Loss | Mean Time (s) |
| ---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **0** | 0, 1, 2 | 3 | **87.73** ± 1.50 | **41.40** ± 0.95 | **64.57** ± 1.12 | 3.703 | 3.703 | 0.000 | 196.25 |
| 0.025 | 0, 1, 2 | 3 | 87.50 ± 1.97 | 40.27 ± 2.78 | 63.88 ± 2.36 | 3.826 | 3.724 | 4.057 | 276.40 |
| 0.03 | 0 | 1 | 85.00 | 41.20 | 63.10 | 3.833 | 3.711 | 4.050 | 279.40 |
| 0.05 | 0, 1, 2 | 3 | 87.17 ± 2.76 | 40.20 ± 1.60 | 63.68 ± 2.08 | 3.923 | 3.741 | 3.651 | 273.74 |
| 0.075 | 0, 1, 2 | 3 | 86.67 ± 2.86 | 39.53 ± 1.46 | 63.10 ± 1.26 | 4.023 | 3.765 | 3.436 | 276.02 |
| 0.1 | 0, 1, 2 | 3 | 87.27 ± 1.36 | 39.40 ± 2.01 | 63.33 ± 1.38 | 4.083 | 3.752 | 3.310 | 271.91 |
| 0.15 | 0, 1, 2 | 3 | 85.53 ± 1.25 | 36.43 ± 1.84 | 60.98 ± 0.93 | 4.299 | 3.830 | 3.129 | 272.94 |
| 0.3 | 0 | 1 | 86.40 | 35.30 | 60.85 | 4.811 | 3.957 | 2.847 | 278.03 |
| 1.0 | 0 | 1 | 72.20 | 19.90 | 46.05 | 7.015 | 4.698 | 2.318 | 272.60 |

## Per-Seed Runs

| DN Weight | Seed | Val Scattered mAP | Val Flock mAP | Val Mean mAP | Ep 30 Loss | Ep 30 Matching Loss | Ep 30 DN Loss | Ep 30 Weighted DN Loss | Train Time (s) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| 0 | 0 | 86.3 | 41.3 | 63.80 | 3.73392 | 3.73392 | 0.00000 | 0.00000 | 197.48 |
| 0 | 1 | 87.6 | 40.5 | 64.05 | 3.74320 | 3.74320 | 0.00000 | 0.00000 | 196.15 |
| 0 | 2 | 89.3 | 42.4 | 65.85 | 3.63170 | 3.63170 | 0.00000 | 0.00000 | 195.11 |
| 0.025 | 0 | 89.6 | 43.4 | 66.50 | 3.76793 | 3.66363 | 4.17200 | 0.10430 | 277.65 |
| 0.025 | 1 | 87.2 | 39.3 | 63.25 | 3.85389 | 3.75370 | 4.00769 | 0.10019 | 275.81 |
| 0.025 | 2 | 85.7 | 38.1 | 61.90 | 3.85524 | 3.75549 | 3.98986 | 0.09975 | 275.74 |
| 0.03 | 0 | 85.0 | 41.2 | 63.10 | 3.83281 | 3.71130 | 4.05028 | 0.12151 | 279.40 |
| 0.05 | 0 | 88.4 | 41.8 | 65.10 | 3.90087 | 3.71699 | 3.67750 | 0.18387 | 274.61 |
| 0.05 | 1 | 84.0 | 38.6 | 61.30 | 4.00655 | 3.82336 | 3.66371 | 0.18319 | 273.45 |
| 0.05 | 2 | 89.1 | 40.2 | 64.65 | 3.86241 | 3.68182 | 3.61170 | 0.18058 | 273.16 |
| 0.075 | 0 | 83.7 | 40.9 | 62.30 | 4.03112 | 3.77019 | 3.47915 | 0.26094 | 275.97 |
| 0.075 | 1 | 86.9 | 38.0 | 62.45 | 4.04360 | 3.78562 | 3.43975 | 0.25798 | 275.97 |
| 0.075 | 2 | 89.4 | 39.7 | 64.55 | 3.99466 | 3.74058 | 3.38781 | 0.25409 | 276.11 |
| 0.1 | 0 | 87.1 | 41.5 | 64.30 | 4.07417 | 3.74252 | 3.31653 | 0.33165 | 272.48 |
| 0.1 | 1 | 86.0 | 37.5 | 61.75 | 4.14415 | 3.81269 | 3.31458 | 0.33146 | 271.49 |
| 0.1 | 2 | 88.7 | 39.2 | 63.95 | 4.03203 | 3.70205 | 3.29984 | 0.32998 | 271.76 |
| 0.15 | 0 | 84.1 | 36.9 | 60.50 | 4.30995 | 3.83740 | 3.15035 | 0.47255 | 273.11 |
| 0.15 | 1 | 86.4 | 34.4 | 60.40 | 4.39505 | 3.92384 | 3.14137 | 0.47121 | 272.66 |
| 0.15 | 2 | 86.1 | 38.0 | 62.05 | 4.19244 | 3.72805 | 3.09593 | 0.46439 | 273.06 |
| 0.3 | 0 | 86.4 | 35.3 | 60.85 | 4.81133 | 3.95720 | 2.84707 | 0.85412 | 278.03 |
| 1.0 | 0 | 72.2 | 19.9 | 46.05 | 7.01529 | 4.69767 | 2.31762 | 2.31762 | 272.60 |

## Observations

- **Best overall (`n = 3`)**: `dn_weight = 0` (baseline TinyDETR without DN) leads on `scattered` (**87.73**), `flock` (**41.40**), overall mean (**64.57**), and epoch-30 `matching_loss` (**3.703**), while running ~28% faster (~196 s vs ~272–279 s).
- **Best nonzero weight (`n = 3`)**: `dn_weight = 0.025` (**63.88** mean: 87.50 scattered, 40.27 flock), followed closely by `0.05` (**63.68**) and `0.1` (**63.33**).
- **Monotonic degradation on `flock` and `matching_loss`**: Increasing `dn_weight` pushes `dn_loss` down (4.057 at `0.025` down to 2.318 at `1.0`), but interferes with the matching objective (`matching_loss` rises from 3.703 at `0` to 4.698 at `1.0`) and steadily lowers validation `flock` mAP.
- **Note on `selected.json`**: `/tmp/dn-comparison/dn_weight_sweep/selected.json` currently lists `0.025` because `sweep_dn_weight.py` overwrites `selected.json` using only the `--weights` passed to the most recent invocation (`0.025 0.075`). Across all swept weights, `dn_weight = 0` has the highest mean validation mAP (`64.57`).
