# Lab 7 Presentation Deck & Speech Notes — Generation Specification

> **For the LLM generating the deck later:** Treat this file as the single authoritative blueprint for producing the Lab 7 oral-defense presentation (`lab7/presentation.html`) and companion presenter script (`lab7/speech_notes.md`). Follow every structural, quantitative, visual, timing, and UX rule below without inventing unverified metrics, filenames, or slides.

---

## 1. Purpose, Future Deliverables & Source of Truth

### 1.1 Future Deliverables Governed by This Spec
When instructed to build the deck, generate exactly two files inside `lab7/`:
1. **`lab7/presentation.html`** — A single, self-contained HTML5 + CSS3 + vanilla JS slide deck (no Reveal.js, Marp, Quarto, Beamer, CDNs, or external JS/CSS network requests), evolved from the `lab4/presentation.html` design language with zero visible notes clutter on the audience canvas and a synchronized hidden presenter console.
2. **`lab7/speech_notes.md`** — A standalone, printable/readable timed speech script and presenter cue sheet containing speaker names/roles, per-slide & cumulative timestamps, target word counts, full spoken prose, on-screen visual pointer cues, handoff lines, and an oral-defense Q&A cheat sheet.

### 1.2 Authoritative Inputs to Read Before Generating
Read only these verified artifacts before emitting HTML/Markdown:
- **Quantitative stats & tables:**
  - `lab7/stats/presentation_summary.md` (multi-seed tables + Part 1 & Part 2 summaries)
  - `lab7/stats/variant_summary.csv` (exact means, SDs, NMS gaps, deltas, layer means)
  - `lab7/stats/per_seed_metrics.csv` (seed 0/1/2 breakdowns)
  - `lab7/stats/training_curves.csv` (epoch trajectories across all variants, including Patch A flip rates)
  - `lab7/stats/all_stats.json` (structured payload including Part 1 attention/starvation/flip/scale probes, Patch B calibration, Patch C anchor dispersion & refinement deltas, and plot inventory)
- **Visual plots:** `lab7/plots/*.png` (28 extracted PNGs; mapped in Section 4)
- **Code mechanics (for slide diagrams & Q&A notes only):**
  - `lab7/part1_diagnostics.py`, `lab7/patch_a_dn.py`, `lab7/patch_b_iou_loss.py`, `lab7/patch_c_spatial_refine.py`, `lab7/evaluation.py`, `lab7/loss.py`, `lab7/network.py`
- **Reference template style:** `lab4/presentation.html` (CSS card proportions, typography hierarchy, toolbar/controls ergonomics, `@media print` workflow)

### 1.3 Data Integrity & Card Constraint Rules
- **3-seed vs. seed-0 distinction (MUST be explicit so Q&A never catches a seeming discrepancy):**
  - **Headline scoreboard (Slides 2, 6, 8, 10, 11):** Always 3-seed `mean ± SD` (`seeds = [0, 1, 2]`, `evaluate(model)` without NMS). Example: Baseline `scattered = 89.9 ± 1.4%`, `flock = 43.7 ± 2.6%`.
  - **Diagnostic deep-dives (Slides 3–4):** Single-seed `baseline seed=0` probes (`evaluate()` on `seed=0` is `90.9%` sc / `46.1%` fl; layer probe in `part1_diagnostics.py` reports `91.6%` sc / `44.9%` fl at L3 because `part1_diagnostics.py` runs layer-by-layer `detect` on the 400-image test splits and recomputes `mAP_from_detections`). Explicitly label single-seed probes `(seed=0)` on screen.
- **Formatting precision:**
  - mAP, SD, NMS@0.7, NMS gap, and `Δ vs. Baseline`: `1` decimal place in `%` (e.g., `98.1 ± 0.4%`, `+8.2`, `+0.6`).
  - Duplicate rate (`dup@0.3`) and Pearson correlation `r`: `3` decimal places (or `%` with `1` decimal where quoting proportions like `83.5%` multi-query objects).
- **Hard Task 7 Card Constraints (surface visibly on Slide 2):**
  1. Training strictly on starter `6,000` scenes (`make_set(["scattered", "flock"], 6000, seed=0)`).
  2. `≤ 30` epochs from scratch (no pretrained weights; `90`-epoch run is diagnostic-only in Part 1).
  3. At inference, each of the `40` queries outputs `≤ 1` detection with **zero cross-query post-processing** (`NMS@0.7` is diagnostic only to measure the duplicate ceiling).

---

## 2. Timing Budget & Presenter Split (Exact `10:00` / `600 s`)

### 2.1 Global Pacing Parameters
- **Total deck duration:** **`10:00` (`600 seconds`)** across **12 slides** (`45–60 s` per slide; no rushed 15-second dumps).
- **Speaking rate target:** `130–140 words/minute` (natural academic defense cadence with pauses after showing plots) → **`1,300–1,400` total spoken words** across all 12 slides.
- **Oral Q&A reserve:** Slides 1–12 fit in `10:00`, leaving buffer for follow-up questions in the defense slot; Q&A cheat sheet lives in `lab7/speech_notes.md` only (not projected slides).

### 2.2 Speaker Roster Mapping (Edit Names Once Before Generating)
Support **both** team configurations cleanly via `data-speaker` attributes. Default to **3-Person Balanced Mode** (or switch to **4-Person Mode** by editing this table):

| Role Token | Default Presenter (3-Person Mode) | Optional 4-Person Split | Assigned Slides | Total Talk Time |
| :--- | :--- | :--- | :--- | :---: |
| `Intro / Part 1` | `[Speaker 1 — e.g. Person A / B / C]` | `[Part 1 Lead]` | Slides 1–4 | `03:05` (`185 s`) |
| `Person A` | `[Speaker 1 / Person A]` | `[Person A]` | Slides 5–6 | `01:40` (`100 s`) |
| `Person B` | `[Speaker 2 / Person B]` | `[Person B]` | Slides 7–8 | `01:40` (`100 s`) |
| `Person C` | `[Speaker 3 / Person C]` | `[Person C]` | Slides 9–10 | `01:40` (`100 s`) |
| `Closing / Synthesis` | `[Rotate to least-loaded of 1/2/3]` | `[Part 1 Lead or Person B]` | Slides 11–12 | `01:55` (`115 s`) |

> **Recommended 3-person workload (minimizes handoff ping-pong):**
> - **Person A** (`03:05 + 01:40 = 04:45` if taking Intro+Part1+PatchA, OR **split Part 1**: Slide 1–2 `Person C`, Slide 3–4 `Person B`, Slide 5–6 `Person A`, Slide 7–8 `Person B`, Slide 9–10 `Person C`, Slide 11–12 `Person A` → **`3:15` (`195 s`), `3:30` (`210 s`), `3:15` (`195 s`)**, virtually identical `~3.3 min` each with minimal mic handoffs).
> - When generating `lab7/speech_notes.md` and `lab7/presentation.html`, pick the balanced assignment unless the user supplies specific names at generation time, and display clean speaker pills (`Person A`, `Person B`, `Person C`) only in Presenter View & `speech_notes.md` (plus subtle title-slide team credits).

### 2.3 Exact 12-Slide Schedule (Sum = `600 s = 10:00`)

| # | Section | Assertion Slide Headline (Summary) | Default Role | Duration | Window | Target Words |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: |
| 01 | Intro | *Why Does TinyDETR Duplicate Without NMS?* | `Intro Lead` | `0:30` | `00:00–00:30` | `65–70` |
| 02 | Baseline | *Rules & Baseline: +8.5 mAP Left Behind NMS on Scattered* | `Part 1 Lead` | `0:45` | `00:30–01:15` | `95–105` |
| 03 | Part 1A | *Queries Co-Fire 17 px Apart While Decoder Layers Fail to Suppress* | `Part 1 Lead` | `0:55` | `01:15–02:10` | `120–130` |
| 04 | Part 1B | *Low No-Object Weight, Late Flipping, and 6–11 px Flock Limits* | `Part 1 Lead` | `0:55` | `02:10–03:05` | `120–130` |
| 05 | Patch A | *Patch A (DN-DETR): Halving Early Assignment Flips via Masked Denoising* | `Person A` | `0:45` | `03:05–03:50` | `95–105` |
| 06 | Patch A vs Base | *Patch A vs. Baseline: Why Fast Stabilization Hurt Convergence at 30 Epochs* | `Person A` | `0:55` | `03:50–04:45` | `120–130` |
| 07 | Patch B | *Patch B (IoU-Aware VFL): Decoupling Sigmoid Targets & Quality Ranking* | `Person B` | `0:45` | `04:45–05:30` | `95–105` |
| 08 | Patch B vs Base | *Patch B vs. Baseline: Consistent Dual-Split Gains & Score-IoU Calibration* | `Person B` | `0:55` | `05:30–06:25` | `120–130` |
| 09 | Patch C | *Patch C (2D Anchors + Refine): Logit-Space Grid Priors & Stride-4 Fusion* | `Person C` | `0:45` | `06:25–07:10` | `95–105` |
| 10 | Patch C vs Base | *Patch C vs. Baseline: 98.1% Scattered Ceiling vs. 21.4% Flock Collapse* | `Person C` | `0:55` | `07:10–08:05` | `120–130` |
| 11 | Scoreboard | *4-Way Multi-Seed Scoreboard & Layer Progression Across Variants* | `Closing Lead` | `0:55` | `08:05–09:00` | `120–130` |
| 12 | Synthesis | *Verdict: Two Complementary Fixes & Why Patch B + C Is the Next Step* | `Closing Lead` | `1:00` | `09:00–10:00` | `130–145` |
| **Total** | **5 Chapters** | **12 Slides** | **3 Speakers** | **`10:00`** | **`00:00–10:00`** | **`~1,300–1,400`** |

**Arithmetic verification:** `30 + 45 + 55 + 55 + 45 + 55 + 45 + 55 + 45 + 55 + 55 + 60 = 600 s = 10:00`.

---

## 3. Slide-by-Slide Content & Visual Blueprint

> **Slide Density Rule:** Every content slide must carry **1 primary visual centerpiece** + **at most 3–4 short cards/bullets (≤ 55 words of prose on screen)** so the audience reads the plot while listening to the speaker. Never put raw Python code blocks on slides.

### Slide 01 — Title & Core Question (`0:30` · `00:00–00:30`)
- **Headline (H1):** *Why Does TinyDETR Emit Duplicate Boxes Without NMS?*
- **Subtitle / Lead:** Diagnosing set-prediction failure modes in a lightweight 3+3 DETR and testing three orthogonal fixes under strict 30-epoch, NMS-free rules.
- **Layout:** Hero title slide (`.title-slide` radial gradient accent like Lab 4) + 4 concise metadata pills + 3 compact preview chips at bottom (`Part 1: 4 Root-Cause Probes` · `Part 2: Patches A / B / C` · `3 Seeds Each on T4 GPU`).
- **Pills:** `128×128 Synthetic Shapes (3 Classes)` · `40 Object Queries` · `30 Epochs From Scratch` · `No NMS at Inference`
- **Speaker focus:** Hook the audience with the central paradox: DETR is billed as end-to-end NMS-free, yet removing NMS drops TinyDETR by `-8.5` mAP on scattered scenes — why, and which architectural/loss fixes actually solve it?

### Slide 02 — Task Setup, Constraints & Baseline Reality (`0:45` · `00:30–01:15`)
- **Headline:** *Constraints Hold Fixed; Baseline Leaves +8.5 mAP Behind NMS*
- **Layout:** Top constraint ribbon (4 pills) + 50/50 split:
  - **Left column (Setup + Baseline KPI cards):**
    - Dataset: `6,000` train scenes (`scattered + flock`); `400` scattered + `400` flock test scenes; `16×16` stride-8 encoder tokens (`TinyDETR`, `d=128`, `Q=40`, `3+3` layers).
    - KPI Row (Baseline 3-seed mean ± SD):
      - Scattered mAP: **`89.9 ± 1.4%`** (`98.4%` with diagnostic `NMS@0.7` → **`+8.5` gap**)
      - Flock mAP: **`43.7 ± 2.6%`** (`46.2%` with `NMS@0.7` → **`+2.5` gap**)
      - Duplicate rate (`dup@0.3`): **`0.535`** (sc) / **`0.497`** (fl)
  - **Right column (Baseline Visual):** `baseline_metrics_clear.png` (showing mAP no-NMS vs. NMS@0.7, dup@0.3, and flat layer mAP `[90.4, 90.4, 89.9]`).
- **Speaker focus:** Establish the evaluation rules (especially why `NMS@0.7` is only a diagnostic ceiling) and frame the two distinct problems: *duplicate clutter* on scattered (`+8.5` gap) vs. *tightly packed small-object difficulty* on flock (`43.7%` absolute).

### Slide 03 — Part 1A: Query Overlap & Decoder Layer Suppression (`0:55` · `01:15–02:10`)
- **Headline:** *Multiple Queries Fire 17 px Apart; Decoder Layers Do Not Suppress Them*
- **Layout:** Two side-by-side diagnostic figures (50/50 top) + 3 concise callout cards below:
  - **Left plot:** `part1_query_specialization.png` (spatial overlap & score comparison, seed=0)
  - **Right plot:** `part1_layer_suppression.png` (L1→L3 mAP, duplicates/object, self/cross-attn metrics)
  - **3 Callout cards below:**
    1. **Query co-firing:** `83.5%` of scattered objects (`60.9%` flock) are hit by `≥ 2` queries; co-firing pairs sit **`17.1 px`** apart vs. `48.0 px` for all pairs.
    2. **Zero layer suppression:** Scattered mAP stays flat **`91.7 → 91.6 → 91.6%`**, while `dups/obj` actually *rises* **`1.081 → 1.154 → 1.176`** (`L1 → L3`).
    3. **Attention collapse:** Self-attention entropy stays near-uniform (**`0.958 → 0.990 → 0.987`**) while cross-attention cosine similarity of duplicate pairs locks onto the same object features (**`0.729 → 0.904 → 0.979`** vs. `0.264` other).
- **Speaker focus:** Walk directly through the causal chain: unstructured queries attend to the exact same CNN token (`CA_cos = 0.979`), and decoder self-attention fails to differentiate (`SA_ent = 0.987`), so duplicate detections score `0.704` (sc) / `0.798` (fl) right behind primary boxes (`0.935` / `0.903`).

### Slide 04 — Part 1B: Gradient Starvation, Hungarian Flips & Scale vs. Fundamental (`0:55` · `02:10–03:05`)
- **Headline:** *Weak Background Penalty & Late Matching Lock In Both Duplicate and Scale Limits*
- **Layout:** Paired 50/50 plots + 3 concise causal takeaways:
  - **Left plot:** `part1_matching_and_starvation.png` (Hungarian flip curve + `no_object_weight=0.1` gradient norm probe)
  - **Right plot:** `part1_scale_vs_fundamental.png` (size-bin recall/dup hit + 30 vs. 90 epoch context)
  - **3 Bottom Cards (matching the 3 failure drivers that motivate Patches A, B, C):**
    1. **Hungarian Instability (`→ motivates Patch A`):** Assignment flip rate starts at **`94.0%` (ep 2)**, stays **`64.2%` (ep 16)**, settling only near **`2.1%` (ep 30)**.
    2. **Gradient Starvation (`→ motivates Patch B`):** At `no_object_weight=0.1`, positive slots (`n=631`, grad `1.72e-4`) slightly outweigh `552` duplicate slots (`1.38e-4`, ratio **`1.24×`** vs. `0.12×` at `w=1.0`), leaving `softmax` over `C+1` unable to push duplicates down cleanly.
    3. **Scale vs. Fundamental (`→ motivates Patch C`):** Large `22–36 px` objects reach **`100.0%` recall** yet still suffer **`80.1%` duplicate hits** (fundamental!); meanwhile **`6–11 px` flock** caps at **`83.9%` recall** (`60.9%` dup hit) due to stride-8 (`8 px`) grids.
- **Speaker focus:** Explicitly bridge Part 1 to Part 2: these 3 quantitative diagnostics motivate Person A (stabilize matching), Person B (IoU-aware suppression), and Person C (spatial anchors + higher-res cues).

### Slide 05 — Patch A (DN-DETR): Mechanism & Assignment Stability (`0:45` · `03:05–03:50`)
- **Headline:** *Patch A (DN-DETR): Auxiliary Denoising Cuts Early Matching Flips by 28 Points*
- **Layout:** Top mechanism flow strip + 50/50 split below:
  - **Mechanism Flow:** `Noisy GT Boxes (3 groups: Δc=±0.1, Δs=±0.2, p_flip=0.2)` → `Concat w/ 40 Queries` → `Strict Block-Diagonal Attn Mask` → `Direct DN Loss (w_dn=1.0) + Zero Inference Cost`
  - **Left visual:** **Inline SVG: Assignment Flip Rate & Loss Decomposition vs. Baseline** (constructed directly from `stats/all_stats.json` & `stats/training_curves.csv`, comparing Patch A 3-seed mean flip rate `ep5: 65.6% → ep15: 50.7% → ep30: 3.3%` against Part 1 Baseline milestones `ep2: 94.0% → ep16: 64.2% → ep30: 2.1%`, plus `matching_loss` vs `dn_loss`).
  - **Right visual + card:** `patch_a_dn_curves_clear.png` (showing training curves & flip trajectory across seeds) + why the attention mask is mandatory (without masking matching → DN, the decoder leaks GT coordinates during training and fails at test time).
- **Speaker focus:** Explain the crisp hypothesis, why the `attn_mask` forbids cross-group and matching-to-DN attention, and confirm that early matching indeed stabilizes (`0.656` at ep 5 vs. `0.940` at ep 2).

### Slide 06 — Patch A vs. Baseline: Honest Performance & Failure Diagnosis (`0:55` · `03:50–04:45`)
- **Headline:** *Patch A vs. Baseline: Faster Flip Decay, Worse Final Detection (-10.5 sc / -24.3 fl)*
- **Layout:** Left **Inline SVG Head-to-Head Metrics & Layer Chart (Patch A vs. Baseline)** + Right **Paired Detection Viewer (Baseline top vs. Patch A bottom, tabbed `Scattered | Flock`)**:
  - **Left panel:** Exact 3-seed comparison built cleanly from `variant_summary.csv` (since no `patch_a_dn_vs_baseline_metrics.png` exists — *see Section 4!*):
    - Scattered: **`79.5 ± 4.3%`** vs. Baseline `89.9 ± 1.4%` (**`-10.5`**, `NMS@0.7 = 92.7%`, gap `+13.3`)
    - Flock: **`19.4 ± 1.5%`** vs. Baseline `43.7 ± 2.6%` (**`-24.3`**, `dup@0.3 = 0.360`, low recall)
    - Training time & loss: `536 s` vs. `448 s` (`+20%`); `matching_loss` ends at `4.557` vs. Baseline total `3.557` (`dn_weight=1.0` shares optimizer budget).
  - **Right panel (Paired Images):** Stacked directly on identical scenes:
    - Tab 1 (default): `baseline_detections_scattered_clear.png` (top) paired with `patch_a_dn_detections_scattered_clear.png` (bottom)
    - Tab 2: `baseline_detections_flock_clear.png` (top) paired with `patch_a_dn_detections_flock_clear.png` (bottom)
- **Speaker focus:** Deliver an honest, scientific diagnosis of *why* Patch A regressed: (1) `dn_weight = 1.0` with `3` DN groups steals gradient capacity from matching queries inside a 30-epoch budget (`matching_loss` ends ~1.0 higher); (2) relative center noise (`0.1 * w,h`) on tiny `6–11 px` flock boxes shifts boxes by `< 1 px`, turning denoising into near-identity reconstruction that starves dense crowd discrimination.

### Slide 07 — Patch B (IoU-Aware VFL): Decoupling Foreground Suppression (`0:45` · `04:45–05:30`)
- **Headline:** *Patch B (IoU-Aware VFL): Replacing C+1 Softmax Coupling with Continuous Sigmoid Targets*
- **Layout:** Top Problem-vs-Fix contrast strip + Equation card + Bottom paired training visual:
  - **Contrast Strip:**
    - *Baseline (`C+1` Softmax):* Treats `IoU = 0.55` identically to `0.95`; pushing class `c` down requires raising background logit `C`, while `no_object_weight = 0.1` weakens negative push; `detect()` ignores class `C` completely.
    - *Patch B (`C`-class Sigmoid VFL + Aligned Match):* Drops class `C`, initializes sparse prior bias `p=0.01` (`-4.595`), aligns matching cost with `sigmoid` focal probs.
  - **Equation Strip:** `Matched positive (class c): target y_c = IoU(b_pred, b_gt) · focal weight |y_c - p|^γ` | `Unmatched / wrong class: target y = 0 · weight α p^γ` (`α=0.75, γ=2.0`, zero extra parameters, `440 s/seed`).
  - **Visual (Paired!):** `patch_b_iou_loss_curves_vs_baseline.png` (training loss & VFL components paired directly against Baseline loss across 3 seeds).
- **Speaker focus:** Highlight the zero-parameter, zero-inference-overhead elegance of changing *what score means*: high score now requires high localization IoU, directly targeting duplicate ranking without breaking the no-NMS rule.

### Slide 08 — Patch B vs. Baseline: Dual-Split Gains & Calibration Proof (`0:55` · `05:30–06:25`)
- **Headline:** *Patch B vs. Baseline: Only Method Improving Both Splits (+2.4 sc, +5.2 fl) via Score-IoU Calibration*
- **Layout:** 2×2 or Left-Metrics / Right-Visual layout using all-paired Colab visuals + interactive detection tab:
  - **Top-Left:** `patch_b_iou_loss_vs_baseline_metrics.png` (direct Baseline vs. Patch B mAP, NMS@0.7, dup@0.3, L1→L3).
  - **Top-Right:** `patch_b_iou_loss_calibration_diagnostics.png` (built-in Baseline vs. Patch B scatter + primary/duplicate score distributions!). Highlighted KPI badges:
    - Scattered mAP: **`92.4 ± 1.5%`** (`+2.4`), NMS gap shrank **`+8.5 → +5.6`**, Score–IoU **`r: 0.550 → 0.752`**.
    - Flock mAP: **`48.9 ± 1.9%`** (**`+5.2`**, best overall!), Score–IoU **`r: 0.161 → 0.417`**.
  - **Bottom Full-Width (Tabbed Paired Detections):** Tab 1 (default): `patch_b_iou_loss_detections_scattered_vs_baseline.png` | Tab 2: `patch_b_iou_loss_detections_flock_vs_baseline.png` (already Baseline top vs. Patch B bottom on identical scenes!).
- **Speaker focus:** Point to the calibration plot (`r` jumping `+0.20` on scattered and `+0.26` on flock): duplicates still exist (`dup@0.3 = 0.497 / 0.529`), *why did mAP still rise on both splits?* Because `average_precision` ranks predictions by confidence, and calibrated duplicates (`0.490` sc vs. `0.711` primary) fall below true positives!

### Slide 09 — Patch C (2D Anchors + Refine): Spatial Priors & Stride-4 Fusion (`0:45` · `06:25–07:10`)
- **Headline:** *Patch C (2D Anchors + Refine): Grid-Initialized Boxes in Logit Space + Iterative Deltas*
- **Layout:** Architecture flow strip + 50/50 split (mechanism cards left, paired loss + anchor diagnostics right):
  - **Mechanism Flow / 3 Bullets:**
    1. **Uniform 2D Anchor Grid (`40` queries):** Learnable logit-space `(cx, cy, w, h)` anchors (`init_box_size = 0.15`, `nn_dist = 0.125`) + zero-init content embeddings; dynamic 4D sinusoidal PE injected into decoder Q/K.
    2. **Logit-Space Iterative Refinement:** `b_l = σ(σ⁻¹(b_{l-1}.detach()) + Δ_l)` across L1→L3 (`|Δpx|`: **`9.60 → 2.28 → 0.25 px`** scattered; **`17.61 → 0.30 → 0.08 px`** flock).
    3. **Lossless Stride-4 Skip (`PixelUnshuffle(2)`):** Fuses `32×32` backbone features into `256` `16×16` tokens (`466 s/seed`), keeping standard `detr_loss` & `detect()`.
  - **Top-Right Visual:** `patch_c_spatial_refine_curves_vs_baseline.png` (training convergence paired with Baseline).
  - **Bottom-Right Visual:** `patch_c_spatial_refine_anchor_dispersion.png` (initial vs. learned 2D anchors + per-layer refinement magnitude; note anchors stay well-separated at **`nn_dist = 0.12`**, `19.0±0.3 px`).
- **Speaker focus:** Explain *why* unstructured queries collapsed in Part 1 (`17.1 px` co-firing) and how 2D spatial anchor priors + `inverse_sigmoid` iterative refinement decouple queries spatially without changing the loss.

### Slide 10 — Patch C vs. Baseline: Scattered Near-Ceiling vs. Flock Collapse (`0:55` · `07:10–08:05`)
- **Headline:** *Patch C vs. Baseline: 98.1% Scattered (Zero Duplicates Needed) vs. 21.4% Flock Grid Mismatch*
- **Layout:** Left Paired Metrics + Verdict Card / Right Tabbed Baseline-vs-Patch-C Detections:
  - **Left Visual:** `patch_c_spatial_refine_vs_baseline_metrics.png` (3-panel Baseline vs. Patch C mAP, dup@0.3, L1→L3).
  - **Left KPI Strip:**
    - Scattered: **`98.1 ± 0.4%`** (**`+8.2`** vs. Baseline!), NMS gap crushed from **`+8.5 → +0.6`**, `dup@0.3` halved (**`0.535 → 0.252`**), monotonic layer gain **`93.3 → 96.3 → 98.1%`**.
    - Flock: **`21.4 ± 1.1%`** (**`-22.3`** vs. Baseline), despite `dup@0.3` dropping to `0.254` (`NMS@0.7 = 21.5%`, only `+0.1` gap!).
  - **Right Visual (Tabbed Paired Detections):** Tab 1 (default): `patch_c_spatial_refine_detections_scattered_vs_baseline.png` | Tab 2: `patch_c_spatial_refine_detections_flock_vs_baseline.png` (Baseline top vs. Patch C bottom).
- **Speaker focus:** Contrast the two stories in the detection scenes: on scattered scenes, Patch C nearly wipes out red duplicate boxes and practically closes the NMS gap (`+0.6`); on dense `6–11 px` flocks, `40` globally spread anchors (`nn_dist = 0.12 ≈ 15.4 px`, anchor box `19×19 px`) + fixed `init_box_size = 0.15` mismatch dense `6–11 px` clusters packed inside one neighborhood, hurting recall rather than causing duplicates (`NMS@0.7` is only `21.5%`).

### Slide 11 — Cross-Variant Scoreboard & Layer Progression (`0:55` · `08:05–09:00`)
- **Headline:** *Four-Way Multi-Seed Comparison: No Single Patch Wins Both Metrics Alone*
- **Layout:** Top full-width crisp summary table + Bottom 2-column Inline SVG charts (built from `stats/variant_summary.csv` & `stats/all_stats.json`, matching `VARIANT_COLORS`):
  - **Table (all 4 variants, exact values from `variant_summary.csv`):**

    | Variant | Scattered mAP (no NMS) | +NMS@0.7 (Gap) | Δ Sc | Flock mAP (no NMS) | +NMS@0.7 (Gap) | Δ Fl | Dup@0.3 (Sc / Fl) | Time |
    | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
    | Baseline | `89.9 ± 1.4` | `98.4 (+8.5)` | `—` | `43.7 ± 2.6` | `46.2 (+2.5)` | `—` | `0.535 / 0.497` | `448 s` |
    | Patch A (DN) | `79.5 ± 4.3` | `92.7 (+13.3)` | `-10.5` | `19.4 ± 1.5` | `19.6 (+0.2)` | `-24.3` | `0.690 / 0.360` | `536 s` |
    | Patch B (VFL) | `92.4 ± 1.5` | `98.0 (+5.6)` | **`+2.4`** | **`48.9 ± 1.9`** | **`53.4 (+4.5)`** | **`+5.2`** | `0.497 / 0.529` | **`440 s`** |
    | Patch C (2D+Ref) | **`98.1 ± 0.4`** | **`98.7 (+0.6)`** | **`+8.2`** | `21.4 ± 1.1` | `21.5 (+0.1)` | `-22.3` | **`0.252 / 0.254`** | `466 s` |

  - **Bottom-Left SVG:** Grouped bar chart of `Scattered` vs. `Flock` mAP (`± SD` whiskers + dashed `NMS@0.7` ceiling ticks) across all 4 variants.
  - **Bottom-Right SVG:** Layer Progression line chart (`L1 → L2 → L3`) showing how Baseline stays flat (`90.4→90.4→89.9`) while Patch B (`89.6→92.1→92.4` sc; `42.8→47.8→48.9` fl) and Patch C (`93.3→96.3→98.1` sc) actually use depth!
- **Speaker focus:** Synthesize across rows: Patch C dominates scattered precision (`98.1%`, `-53%` dup rate, `+0.6` gap) by fixing **where** queries look; Patch B is the *only* patch improving **both** splits (`+2.4` sc, `+5.2` fl) by fixing **how** overlapping queries are scored.

### Slide 12 — Synthesis, Root Causes & Complementary Next Step (`1:00` · `09:00–10:00`)
- **Headline:** *Two Orthogonal Lessons — And Why Combining Patch B + C Is Principled*
- **Layout:** 3-card Mechanistic Verdict row + Bottom Complementary Architecture / Roadmap Strip:
  1. **Card 1 (Diagnosis Confirmed):** TinyDETR duplicates are *fundamental + optimization-coupled*: `83.5%` multi-query overlap + flat `L1→L3` self-attention (`SA_ent = 0.99`) + weak `0.1` negative gradients + `C+1` softmax coupling.
  2. **Card 2 (Why Patch A Failed & What Patches B & C Proved):** Fixed-budget `30`-epoch DN-DETR (`w=1.0`) slows matching convergence despite cutting flips; **Patch C** solves scattered spatial separation (`98.1%`, `+0.6` NMS gap) while **Patch B** solves dense score calibration (`48.9%` flock, `r=0.417`).
  3. **Card 3 (Next Engineering Step — `Patch B + C`):** Combine Patch C's iterative spatial anchors with Patch B's IoU-aware VFL (eliminating `C+1` coupling), and replace fixed global grid + `0.15` prior scale with **encoder-selected Top-K / multi-scale `P3` (`32×32`) proposals** so dense `6–11 px` flock objects aren't starved of local anchors.
- **Speaker focus:** Deliver a crisp closing takeaway in 60 seconds: we proved *why* duplicates happen, tested three orthogonal mechanisms cleanly under identical 3-seed rules, showed honestly where each succeeds or breaks, and gave a concrete, evidence-backed design for closing the final flock gap.

---

## 4. Baseline-Paired Plot Strategy & Complete Asset Mapping

### 4.1 Constraint #3 Implementation Rules
- **Rule:** *Wherever possible, every fix visual must appear paired with Baseline on identical scales and identical sample images.*
- **Already Baseline-Paired in `lab7/plots/` (use directly for Patches B & C):**
  - `patch_b_iou_loss_curves_vs_baseline.png`, `patch_b_iou_loss_vs_baseline_metrics.png`, `patch_b_iou_loss_calibration_diagnostics.png` (already includes baseline curves/distributions!), `patch_b_iou_loss_detections_scattered_vs_baseline.png`, `patch_b_iou_loss_detections_flock_vs_baseline.png`
  - `patch_c_spatial_refine_curves_vs_baseline.png`, `patch_c_spatial_refine_vs_baseline_metrics.png`, `patch_c_spatial_refine_detections_scattered_vs_baseline.png`, `patch_c_spatial_refine_detections_flock_vs_baseline.png`
- **Gaps Requiring Explicit Pairing in `lab7/presentation.html`:**
  1. **Patch A has NO `*_vs_baseline*.png` files** (`extract_colab_outputs.py` output shows only `*_clear.png` for `patch_a_dn` because `patch_a_dn.py` ran without the `vs_baseline` plotting helper or before baseline comparison wiring). **Fix:**
     - On **Slide 5**, generate an **inline SVG** comparing Patch A 3-seed flip rate (`0.656 → 0.507 → 0.033`) & loss split against Part 1 Baseline flip milestones (`94.0% → 64.2% → 2.1%`).
     - On **Slide 6 (Left)**, generate a 3-panel **inline SVG** (`patch_a_dn vs baseline`: mAP no-NMS / NMS@0.7, `dup@0.3`, Layer `L1→L3`) matching `VARIANT_COLORS` (`#4b5563` Baseline vs. `#2563eb` Patch A).
     - On **Slide 6 (Right)**, vertically stack `baseline_detections_scattered_clear.png` directly over `patch_a_dn_detections_scattered_clear.png` inside one unified card frame with matched captions (and identically stack `baseline_detections_flock_clear.png` over `patch_a_dn_detections_flock_clear.png` in the `Flock` tab). Because `runner.py` feeds `images[:4]` deterministically from `test_sets`, both PNGs show the **exact same 4 test scenes**!
  2. **`all_variants_comparison.png` is missing** (`%run summary.py` was left unexecuted in `lab7_colab_runner.ipynb`). **Fix:** On **Slide 11**, render **two crisp inline SVG charts** directly from the verified `stats/variant_summary.csv` numbers (Matched Variant Colors + `± SD` error bars + `NMS@0.7` ceiling markers + `L1→L3` layer trajectories).

### 4.2 Complete Inventory Mapping of All 28 PNGs in `lab7/plots/`

| Plot Filename (`lab7/plots/`) | Dims | Role in Deck | Target Slide / Tab | Notes |
| :--- | :---: | :--- | :--- | :--- |
| `baseline_metrics_clear.png` | `1600×480` | **Primary** | Slide 02 | Baseline mAP, NMS gap, dup@0.3, layers |
| `baseline_detections_scattered_clear.png` | `1560×440` | **Primary (Paired Top)** | Slide 06 (`Scattered` tab) | Stacked above Patch A scattered detections |
| `baseline_detections_flock_clear.png` | `1560×440` | **Secondary Tab (Paired Top)** | Slide 06 (`Flock` tab) | Stacked above Patch A flock detections |
| `baseline_curves_clear.png` | `520×420` | *Omitted* | — | Subsumed in Baseline-paired curves & Slide 11 SVGs |
| `part1_query_specialization.png` | `1620×490` | **Primary** | Slide 03 (Left) | Co-firing distance & primary/dup score gap |
| `part1_layer_suppression.png` | `1620×540` | **Primary** | Slide 03 (Right) | L1→L3 mAP, dups/obj, SA entropy & CA cosine |
| `part1_matching_and_starvation.png` | `1620×520` | **Primary** | Slide 04 (Left) | Hungarian flips + `w=0.1` gradient norm probe |
| `part1_scale_vs_fundamental.png` | `1620×520` | **Primary** | Slide 04 (Right) | Size-bin recall/dups (`6–11` vs `14–36 px`) |
| `patch_a_dn_curves_clear.png` | `2600×420` | **Primary** | Slide 05 (Right) | Training + DN/matching loss + flip-rate curve |
| `patch_a_dn_detections_scattered_clear.png` | `1560×440` | **Primary (Paired Bottom)** | Slide 06 (`Scattered` tab) | Stacked under Baseline scattered detections |
| `patch_a_dn_detections_flock_clear.png` | `1560×440` | **Secondary Tab (Paired Bottom)** | Slide 06 (`Flock` tab) | Stacked under Baseline flock detections |
| `patch_a_dn_metrics_clear.png` | `1600×480` | *Superseded by SVG* | — | Replaced by Baseline-paired SVG on Slide 06 |
| `patch_b_iou_loss_curves_vs_baseline.png` | `1560×420` | **Primary** | Slide 07 (Bottom) | Paired training curve vs. Baseline |
| `patch_b_iou_loss_vs_baseline_metrics.png` | `1600×480` | **Primary** | Slide 08 (Top-Left) | Paired mAP / dup / layer metrics vs. Baseline |
| `patch_b_iou_loss_calibration_diagnostics.png` | `1320×880` | **Primary** | Slide 08 (Top-Right) | Score-IoU `r` & primary/dup histogram vs. Baseline |
| `patch_b_iou_loss_detections_scattered_vs_baseline.png` | `1560×800` | **Primary (Tab 1)** | Slide 08 (`Scattered` tab) | Direct 8-panel Baseline vs. Patch B visual |
| `patch_b_iou_loss_detections_flock_vs_baseline.png` | `1560×800` | **Secondary Tab (Tab 2)** | Slide 08 (`Flock` tab) | Direct 8-panel Baseline vs. Patch B flock visual |
| `patch_b_iou_loss_curves_clear.png` | `1560×420` | *Superseded* | — | Unpaired duplicate of `*_curves_vs_baseline.png` |
| `patch_b_iou_loss_detections_scattered_clear.png` | `1560×440` | *Superseded* | — | Unpaired duplicate of `*_vs_baseline.png` |
| `patch_b_iou_loss_detections_flock_clear.png` | `1560×440` | *Superseded* | — | Unpaired duplicate of `*_vs_baseline.png` |
| `patch_c_spatial_refine_curves_vs_baseline.png` | `520×420` | **Primary** | Slide 09 (Top-Right) | Paired training loss vs. Baseline |
| `patch_c_spatial_refine_anchor_dispersion.png` | `1500×480` | **Primary** | Slide 09 (Bottom-Right) | Anchor dispersion & per-layer `|Δpx|` |
| `patch_c_spatial_refine_vs_baseline_metrics.png` | `1600×480` | **Primary** | Slide 10 (Left) | Paired mAP / dup / layer metrics vs. Baseline |
| `patch_c_spatial_refine_detections_scattered_vs_baseline.png` | `1560×800` | **Primary (Tab 1)** | Slide 10 (`Scattered` tab) | Direct 8-panel Baseline vs. Patch C scattered visual |
| `patch_c_spatial_refine_detections_flock_vs_baseline.png` | `1560×800` | **Secondary Tab (Tab 2)** | Slide 10 (`Flock` tab) | Direct 8-panel Baseline vs. Patch C flock visual |
| `patch_c_spatial_refine_curves_clear.png` | `520×420` | *Superseded* | — | Unpaired duplicate of `*_curves_vs_baseline.png` |
| `patch_c_spatial_refine_detections_scattered_clear.png` | `1560×440` | *Superseded* | — | Unpaired duplicate of `*_vs_baseline.png` |
| `patch_c_spatial_refine_detections_flock_clear.png` | `1560×440` | *Superseded* | — | Unpaired duplicate of `*_vs_baseline.png` |

- **Portability & File Size Rule:** During deck authoring or when building a portable self-contained file, base64-encode **only the 18 Primary/Secondary-Tab PNGs actually referenced** (`~8.5 MB` binary → `~11 MB` HTML, or resize/optimize gracefully if desired, OR offer clean relative `./plots/...` paths if opened alongside `lab7/plots/` — **default to self-contained base64 embedding of those 18 used PNGs** just like `lab4/presentation.html` so opening `presentation.html` anywhere never breaks images!). Omit the 10 superseded/unpaired PNGs from embedding.

---

## 5. Dual Speech Notes & Hidden Presenter View (Constraint #2)

### 5.1 Strict Audience Cleanliness Rule (Fix over `lab4/presentation.html`)
In `lab4/presentation.html`, `<details class="notes">` rendered a visible `"Speaker notes · 0:30"` strip at the bottom of every slide card even when collapsed. **For Lab 7, audience slides MUST contain ZERO speaker-note UI chrome by default.**

### 5.2 Format 1: Standalone `lab7/speech_notes.md`
Must include:
1. **Header Roster & Time Totals** (table assigning Speaker Names/Roles and verifying `10:00` total).
2. **Slide-by-Slide Script Blocks (01–12)**, each formatted uniformly:
   - Heading: `## Slide XX — <Short Title> | <Speaker Role> | <Duration> (<Cumulative Start–End>) | ~<Word Count> words`
   - **Visual Cue:** Exact callout of what to point at on screen (e.g., *"Point to the red boxes on the bottom Patch A row vs. top Baseline"*).
   - **Spoken Script:** Natural, conversational first-person prose written to be *spoken aloud* (short sentences, transitions, concrete interpretations rather than reading raw table numbers aloud).
   - **Handoff Cue:** Explicit spoken bridge if changing speakers (e.g., *"Now Person B will show how changing the classification target itself improves both splits without touching the architecture."*).
3. **Oral-Defense Q&A Cheat Sheet (7 High-Yield Questions):**
   - *Q1: Why did `detect()` emit duplicates even when class 3 ("no object") had high probability?* → `logits.softmax(-1)[..., :C].max(-1)` slices `[:C]`, ignoring background logit `C`; precision-recall ranks all detections above `0.01`, so any overlapping query with foreground logit `> 0.01` competes unless outranked.
   - *Q2: Why did `no_object_weight=0.1` cause duplicate survival?* → Positive-to-duplicate gradient norm ratio is `1.24×` (`1.72e-4` vs. `1.38e-4`, Part 1 probe) vs. `0.12×` at `w=1.0`; needed to avoid all-background collapse with 2–28 objects per 40 queries, but weakens suppression of co-firing duplicates.
   - *Q3: Why did Patch A (DN-DETR) cut flip rate early yet hurt final mAP (`-10.5` / `-24.3`)?* → (a) Blocking matching-to-DN attention prevents leakage, (b) `dn_weight=1.0` with `3` groups doubles decoder tokens (`~85`) and competes for optimizer steps in just `30` epochs (`matching_loss` stays at `4.557`), and (c) `center_noise=0.1` on `6–11 px` flock boxes shifts `< 1 px`, giving an overly easy reconstruction task.
   - *Q4: Why didn't Patch B reduce `dup@0.3` much (`0.497 / 0.529`), yet mAP improved on both splits (`+2.4 / +5.2`)?* → Removing `C+1` softmax coupling and setting target `y_c = IoU` suppresses confidence of poorly aligned duplicates (`r: 0.550 → 0.752` sc; `0.161 → 0.417` fl); `average_precision` integrates precision over score rank, so down-scoring duplicates lifts AP even before boxes fall under `0.3`.
   - *Q5: Why did Patch C crush scattered (`98.1%`, `+0.6` NMS gap) but drop on flock (`21.4%`)?* → Uniform 40-anchor grid (`nn_dist = 0.125 ≈ 16 px`, `init_box_size = 0.15 ≈ 19 px`) matches dispersed `14–36 px` scattered shapes cleanly, but dense `6–11 px` flocks pack many tiny targets into one small neighborhood where sparse global anchors cannot cover every object (`NMS@0.7 = 21.5%` confirms recall/assignment limit, not duplicate clutter).
   - *Q6: Why is `inverse_sigmoid(prev_box) + delta` + `.sigmoid()` required in Patch C refinement, and why `.detach()`?* → Unbounded logit space keeps refined boxes strictly in `(0, 1)` without gradient-killing `clamp`, and `.detach()` stabilizes layer-to-layer supervision like DAB/Deformable-DETR.
   - *Q7: Why cast logits/boxes to `fp32` inside `match()` and `detr_loss()`?* → Under T4 `fp16` autocast, small widths cause `generalized_box_iou` / `cdist` underflow and `NaN` Hungarian costs.

### 5.3 Format 2: Hidden Presenter View inside `lab7/presentation.html`
Store each slide's metadata and notes cleanly in DOM without altering slide layout:
- On `<section class="slide">`: `data-slide="01"`, `data-chapter="Part 1"`, `data-speaker="Person A"`, `data-time="0:45"`, `data-seconds="45"`, `data-title="..."`.
- Inside each slide: `<aside class="speaker-notes" hidden>` containing structured `<div class="cue">`, `<div class="script">`, and `<div class="handoff">`. Styled with `[hidden] { display: none !important; }` and explicitly hidden in `@media print`.
- **Two synchronized presenter interfaces:**
  1. **In-Window Notes Drawer (`N` key or toolbar `Notes` button):** Slides up/in *below or beside* the slide stage (never shrinking or dirtying the slide card typography unless toggled on during rehearsal) showing `Speaker badge`, `Slide time / Cumulative window`, `Pointer cue`, `Full speech prose`, and `Handoff cue`.
  2. **Pop-Out Presenter Console (`P` key or toolbar `Presenter` button):**
     - Opens a separate `window.open("", "lab7-presenter", "width=980,height=720")` populated dynamically via `doc.write(...)` (works completely offline under `file://` URLs with zero server required!).
     - **Synchronization:** Uses `BroadcastChannel("lab7-deck")` **plus** a `localStorage` event/polling fallback (because some browsers restrict `BroadcastChannel` across `file://` windows!) so clicking Prev/Next or pressing arrow keys in *either* the projector window or presenter laptop window keeps both windows locked in sync.
     - **Presenter Console Layout:**
       - Top status bar: **10:00 Total Countdown Clock** + **Current Slide Countdown** + `Start / Pause (T)` / `Reset` buttons + Pacing color indicator (`green` `< 85%` slide budget, `amber` `85–100%`, `red` overtime).
       - Left 65%: Active slide **Speaker Badge** (highlighted color pill), Slide Title, Pointer Cue box, large high-contrast Speech Script (`18px`), Handoff Bridge box.
       - Right 35%: Compact live **Next Slide Preview** (next title + next speaker + duration) + clickable 12-slide jump list.

---

## 6. Visual Design, Aesthetics & UX Polish (Constraint #4)

### 6.1 Theme & Locked Color Tokens
Carry forward the clean light-academic canvas from `lab4/presentation.html` (`1240×698` fixed `16:9` centered card, soft canvas background `#edf1f7`, crisp hairline `#d6dfec` borders) while upgrading variant color semantics to match `lab7/plots.py:VARIANT_COLORS` identically:
- **Neutral UI:** `--ink: #0f172a`, `--muted: #475569`, `--paper: #ffffff`, `--canvas: #edf1f7`, `--line: #d6dfec`, `--chrome: #0f172a`
- **Locked Variant Colors:**
  - Baseline: `#4b5563` (soft bg `#f3f4f6`, border `#d1d5db`)
  - Patch A (`DN-DETR`): `#2563eb` (soft bg `#eff6ff`, border `#bfdbfe`)
  - Patch B (`IoU-Aware VFL`): `#d97706` (soft bg `#fffbeb`, border `#fde68a`)
  - Patch C (`2D Anchors + Refine`): `#059669` (soft bg `#ecfdf5`, border `#a7f3d0`)
- **Semantic Badges:** Positive delta `+Δ` `#15803d` (`#dcfce7`); Regression `-Δ` `#b91c1c` (`#fee2e2`).

### 6.2 Layout & Typography Rules
- **Font stack:** System sans (`system-ui, -apple-system, "Segoe UI", sans-serif`) + monospace (`ui-monospace, Consolas, monospace`) for exact metrics and compact math.
- **Scale & Alignment:**
  - Slide header (`h2`): `clamp(1.15rem, 1.9vw, 1.48rem)`, `font-weight: 700`, left-aligned, accompanied on the right by **only** a small subtle chapter pill (no distracting timers or speaker badges on the audience projection!).
  - Body text minimum `15px`; table cells `13.5px` with `font-variant-numeric: tabular-nums`; KPI big numbers `clamp(1.45rem, 2.2vw, 1.9rem)` bold with variant-colored accent border.
  - **Zero Scrollbars on `1280×720` / `1440×900` Projectors:** Design every slide's grid + image `max-height` cleanly so `.slide-body` never overflows `698px` card height (`overflow: hidden` in normal projection, graceful responsive wrap below `900px`).

### 6.3 Interactive Features for Smooth Defense & Q&A
1. **Paired Detection Split Switcher (`Scattered | Flock`):** On Slides 06, 08, and 10, render a clean segmented pill toggle (`Scattered (default) | Flock`) above the detection comparison figure so the presenter can inspect large, legible 4-image rows during the 55-second talk and flip to Flock with 1 click during Q&A without cramping 8 sub-images into tiny unreadable thumbnails.
2. **Click-to-Zoom Lightbox:** Clicking any `<img>` or inline `<svg>` chart opens a full-viewport high-contrast modal (`Esc` or click outside to close) with figure caption — invaluable when a professor asks to inspect small bounding boxes or calibration scatter plots.
3. **Chapter Progress Strip:** Along the bottom controls bar, display a 5-segment progress track (`Part 1 · Patch A · Patch B · Patch C · Verdict`) showing exact position (`01 / 12`) plus clickable chapter jump dots.
4. **Minimal Audience Chrome:** Auto-hide or keep the top toolbar ultra-slim (`.toolbar`: deck title left, compact `Notes (N)` · `Presenter (P)` · `All slides (G)` · `Shortcuts (?)` buttons right), and hide both `.toolbar` and `.controls` completely in Fullscreen (`F`) or `@media print`.
5. **PDF / Print Export (`G` key / `All slides`):** Toggles `body.print-mode` for clean 1-slide-per-landscape-page browser PDF export with all speaker notes omitted; for paired detection slides, print view can cleanly show the active split (or optionally expand both if space permits cleanly).

### 6.4 Common-Sense Speech & Storytelling Polish
- **Assertion-Evidence Rule:** Every slide headline answers *"So what?"* before the speaker even finishes the first sentence.
- **No Table Reading:** Speakers never read rows of decimals sequentially; instead call out **direction, contrast, and mechanism** (*"Look at the `+8.5` gap..."*, *"Notice how every decoder layer stays flat..."*), letting the table hold exact precision.
- **Reframe Negative Results Scientifically:** Present Patch A (`-10.5`) and Patch C flock (`21.4%`) not as "broken code" but as **controlled falsification evidence** separating matching stabilization from capacity bottlenecks and spatial scale mismatch.
- **Clean Verbal Bridges:** Every speaker transition ends with a 1-sentence conceptual handoff (*"...which raises our next question: what happens if we..."*) so the 3-person presentation sounds like one cohesive research narrative.

---

## 7. Verification Checklist (For the Generation Turn)

When generating `lab7/presentation.html` and `lab7/speech_notes.md`, verify all of the following before finishing:
- [ ] **Timing sum:** All 12 slide budgets sum strictly to `10:00` (`600 s`), and spoken script word counts fit `130–140 wpm` (`~1,300–1,400` words total).
- [ ] **Metric accuracy:** Every number on every slide & SVG matches `lab7/stats/variant_summary.csv`, `lab7/stats/per_seed_metrics.csv`, and `lab7/stats/all_stats.json` verbatim, with `seed=0` probes explicitly tagged.
- [ ] **Baseline pairing:** Slides 05, 06, 07, 08, 09, 10, and 11 all visually pair every patch against Baseline (using `*_vs_baseline*.png` for B & C, stacked Baseline+Patch A detections + Baseline-vs-Patch-A inline SVG for A, and 4-variant inline SVGs for Slide 11).
- [ ] **Audience cleanliness:** Default projection of `lab7/presentation.html` shows zero speaker-note text, zero speaker names in slide corners, and zero vertical clipping/scrollbars at `1280×720`.
- [ ] **Presenter tooling:** `N` (notes drawer), `P` (offline `file://`-compatible pop-out presenter window with 10:00 countdown + next-slide preview), `T` (timer toggle), `Scattered | Flock` tabs, click-to-zoom lightbox, `G` (`@media print` PDF export), and `?` help modal all work cleanly in vanilla JS without console errors.
- [ ] **Parity:** `lab7/speech_notes.md` matches the embedded `<aside class="speaker-notes">` content slide-for-slide and includes the 7-question oral-defense Q&A sheet.
