# Task 7: DETR Duplicate Detection Analysis and Engineering Plan

## 1. Shared Baseline and Interface Contract

To ensure parallel execution on Google Colab free-tier T4 GPUs without blocking, all group members will work from a single modular codebase structure (`detr_experiment.py` or a standardized Colab template) adhering to the following contract.

### Fixed Constraints and Seeds
* **Dataset Generation:** Strictly use `make_set(["scattered", "flock"], 6000, seed=0)` for training, `make_set(["scattered"], 400, seed=1)` for scattered evaluation, and `make_set(["flock"], 400, seed=2)` for flock evaluation.
* **Training Budget:** Maximum 30 epochs per run for Part 2; batch size 64; AdamW with `weight_decay=1e-4` and gradient clipping at `0.1`.
* **Evaluation Seeds:** Run final ablation comparisons across `seeds = [0, 1, 2]` to account for the $\approx 3.0$ mAP run-to-run variance.
* **Detection Rule:** `detect(model, images)` must output at most one detection per query without cross-query post-processing (`nms_iou=None`). Report `evaluate(model)` outputs verbatim.

### Module Boundaries and Interface
Every patch must be encapsulated behind a clean configuration flag `variant: str` (`"baseline"`, `"patch_a_dn"`, `"patch_b_iou_loss"`, `"patch_c_spatial_refine"`) using the following signatures:

```python
def build_model(variant: str, d: int = 128, n_queries: int = 40) -> nn.Module:
    # Returns a model whose forward(images) returns:
    # - During eval(): list of (logits, boxes) per decoder layer, where logits is (B, Q, C+1) and boxes is (B, Q, 4) in cxcywh [0,1].
    # - During train(): either the same list or a dict containing {"outputs": list_of_tuples, "aux": dict_for_variant_loss}.
    ...

def compute_loss(model_out, targets: list[tuple[torch.Tensor, torch.Tensor]], variant: str) -> torch.Tensor:
    # Consumes raw output from build_model(...).forward() and targets from to_targets().
    # Returns scalar loss tensor on CUDA.
    ...

@torch.no_grad()
def custom_detect(model: nn.Module, images: torch.Tensor, layer: int = -1, min_score: float = 0.01) -> list[dict]:
    # Must match starter detect() output schema: list of dicts with keys "boxes" (k,4 xyxy pixels), "scores" (k,), "labels" (k,).
    ...
```

### Standard Logging Format
Every run saves a JSON summary to Google Drive (`/content/drive/MyDrive/pr_task7/{variant}_seed{seed}.json`):
```json
{
  "variant": "patch_a_dn",
  "seed": 0,
  "epochs": 30,
  "train_time_sec": 340.2,
  "mAP_no_nms": {"scattered": 96.2, "flock": 49.5},
  "mAP_nms_07": {"scattered": 98.4, "flock": 50.1},
  "duplicate_rate_at_03": {"scattered": 0.04, "flock": 0.28},
  "layer_mAP_no_nms": [61.0, 88.4, 96.2]
}
```

---

## 2. Part 1: Shared Diagnostic Protocol (Failure Mode Investigation)

Before running Part 2 patches, run a single diagnostic suite on the baseline `seed=0` checkpoint (and optionally a 90-epoch run to test convergence effects) to gather empirical evidence for the slides:

1. **Query Specialization and Spatial Overlap:** Map each of the 40 queries to its average predicted `(cx, cy)` across the 400 scattered test images. Measure how often two queries with overlapping spatial receptive fields fire on the same object (`IoU >= 0.5`, `score >= 0.3`).
2. **Decoder Layer-by-Layer Duplicate Suppression:** Call `detect(model, images, layer=k)` for `k in [0, 1, 2]` and compute both mAP and duplicate count per object. In the original DETR, later decoder layers suppress duplicates via self-attention; verify whether 3 decoder layers with `d=128` lack capacity or training iterations to sharpen self-attention weights.
3. **Matching Instability and Gradient Starvation:** Log the Hungarian assignment matrix across epochs 1 to 30 on a fixed validation batch. Measure the flip rate (fraction of ground-truth objects switching assigned query indices between consecutive epochs) and verify that in any single step, an unassigned query receiving a "no object" target gets its loss downweighted by `no_object_weight=0.1` while cross-attention still pulls multiple symmetric queries toward the same high-contrast visual feature.
4. **Extrapolation to Full DETR:** Distinguish scale-induced artifacts (30 epochs vs. 500 epochs; 16x16 stride-8 feature map struggling on 6-11 px flock objects; 3 decoder layers vs. 6) from fundamental set-prediction dynamics (one-to-one matching creates sparse positive supervision, leaving near-duplicate queries insufficiently penalized in early/mid training).

---

## 3. Part 2: Parallel Patch Plans (Persons A, B, and C)

### Person A: DeNoising Query Training (DN-DETR Adaptation)
* **Hypothesis:** Duplicate boxes persist because Hungarian matching is discrete and noisy in early epochs, starving queries of explicit negative examples positioned right next to true objects. Injecting perturbed ground-truth boxes as auxiliary denoising queries with an attention mask teaches the decoder self-attention to explicitly suppress duplicate predictions near an active object.
* **Implementation Steps:**
  1. During `model.train()`, take the batch ground-truth boxes and labels, duplicate them into $K=3$ denoising groups, and apply random box noise: center shift $\Delta cx, \Delta cy \sim \mathcal{U}(-0.1, 0.1) \cdot w, h$ and scale noise $\Delta w, \Delta h \sim \mathcal{U}(0.8, 1.2)$, plus random label flipping (probability $0.2$).
  2. Embed noisy boxes via an MLP (`Linear(4, d) -> ReLU -> Linear(d, d)`) plus class embeddings, and concatenate them with the 40 standard learnable queries.
  3. Construct a binary `attn_mask` for `nn.TransformerDecoderLayer` so that: (a) standard matching queries cannot attend to denoising queries (preventing information leakage); (b) distinct denoising groups cannot attend to each other; (c) queries within the same denoising group can attend to each other.
  4. In `compute_loss()`, supervise denoising queries directly against their source ground-truth objects (without Hungarian matching) using standard L1, GIoU, and cross-entropy loss, summed with the standard matching loss on the 40 matching queries.
  5. During `model.eval()`, bypass denoising query generation completely so inference uses only the 40 standard queries with zero inference overhead.
* **Colab Budget Considerations:** Adding $3 \times \max\_objects$ ($\approx 45$) tokens increases decoder self-attention from $40^2$ to $85^2$ operations, adding less than 35 seconds to a 30-epoch T4 run (total $\approx 6.5$ minutes) and $< 150$ MB VRAM.
* **Target Diagnostic Metrics:** Compare Hungarian assignment flip rate across epochs against baseline; measure duplicate box count per object at threshold `0.3` on scattered and flock sets.

### Person B: IoU-Aware Classification Loss and Matching Cost (VFL / Stable-DINO Style)
* **Hypothesis:** In standard DETR, classification cross-entropy treats a matched query with `IoU = 0.55` identically to one with `IoU = 0.95`, while unmatched queries are penalized weakly (`no_object_weight=0.1`). Consequently, secondary queries partially overlapping an object retain high classification logits. Aligning classification targets with localization quality (IoU) forces duplicate queries with inferior box alignment to output lower confidence scores, eliminating false positives in precision-recall ranking without NMS.
* **Implementation Steps:**
  1. Modify `detr_loss` without altering the network architecture. After `match(logits, boxes, targets)` pairs `(image, query, obj)`, compute detached pairwise IoU $u_i = \text{IoU}(\hat{b}_{\text{matched}}, b_{\text{true}}) \in [0, 1]$ for matched pairs.
  2. Replace standard cross-entropy with a Quality Focal Loss (QFL) / IoU-weighted Binary Cross-Entropy over the $C$ foreground classes (dropping the explicit $C+1$ "no object" logit or treating all $C$ logits via sigmoid):
     * For matched query-object pairs with class $c$: target score is $y_c = u_i$ (continuous in $[0, 1]$), with focal modulation $|y_c - \sigma(z_c)|^\gamma$ ($\gamma = 2.0$).
     * For all other classes and all unmatched queries: target score is $y = 0$, weighted by $\alpha \cdot \sigma(z)^\gamma$ ($\alpha = 0.25$).
  3. Update `match()` cost matrix to use binary focal probabilities (`sigmoid`) instead of `softmax` over $C+1$ classes so matching cost aligns with inference scoring.
  4. In `custom_detect()`, compute `scores, labels = logits.sigmoid().max(-1)` instead of `softmax(-1)[..., :C]`.
* **Colab Budget Considerations:** Pure loss and post-head activation change; zero extra parameters and identical runtime ($\approx 5.5$ minutes per 30-epoch run).
* **Target Diagnostic Metrics:** Plot score distributions of primary (highest-IoU) vs. duplicate boxes on test images; verify calibration correlation ($r$) between predicted `score` and true box `IoU`.

### Person C: 2D Spatial Anchor Queries with Iterative Box Refinement (DAB-DETR / Deformable-Style)
* **Hypothesis:** `TinyDETR` initializes queries as unstructured `nn.Parameter(torch.randn(40, 128))` and predicts absolute `(cx, cy, w, h)` independently at each decoder layer. Without explicit 2D spatial priors, multiple queries collapse onto the same salient object, and `16x16` feature maps blur small `6-11 px` flock objects. Parameterizing queries as explicit 4D anchor boxes `(cx, cy, w, h)` with iterative offset refinement forces spatial specialization and stabilizes one-to-one separation.
* **Implementation Steps:**
  1. Replace `self.queries = nn.Parameter(torch.randn(n_queries, d))` with learnable 4D reference anchors `self.ref_points = nn.Parameter(torch.rand(n_queries, 4))` (initialized uniformly across the 2D grid) and a content query embedding `self.query_embed = nn.Parameter(torch.zeros(n_queries, d))`.
  2. Convert current layer anchor coordinates `(cx, cy, w, h)` into sinusoidal positional embeddings (`gen_sineembed_for_position`, dimension `d`) via an MLP, and add them to the query positional input in every decoder layer.
  3. Implement iterative refinement across the 3 decoder layers: layer $l$ predicts delta offsets $(\Delta cx, \Delta cy, \Delta w, \Delta h)$ and updates the reference box via `new_box = (inverse_sigmoid(prev_box) + delta).sigmoid()`, detaching gradients on `prev_box` between layers for stability.
  4. Optionally add a stride-4 (`32x32`) skip connection from layer 3 of `self.backbone` upsampled/fused into the `16x16` token map (or stride-4 token projection) if VRAM allows, targeting small flock objects.
* **Colab Budget Considerations:** Keep token sequence length at 256 (`16x16`) to preserve fast $256^2$ encoder self-attention ($\approx 6$ minutes per 30-epoch run). Avoid `32x32` (1024 tokens) unless strictly tested, as $1024^2$ attention increases runtime by $\approx 4\times$.
* **Target Diagnostic Metrics:** Visualize learned 2D anchor dispersion before and after training; compare `flock` mAP specifically against baseline (`43.0` target $> 52.0$).

---

## 4. Full-Codebase Defense Notes (Cross-Member Reference)

During the 25-minute oral defense, any member may be asked to explain any file or function. Memorize these core mechanics:

### Starter Architecture and Hidden Pitfalls
* **Coordinate Conventions:** `make_scene` and `evaluate` use pixel `[x0, y0, x1, y1]` (`xyxy` in $[0, 128]$). `TinyDETR` and `detr_loss` use normalized `[cx, cy, w, h]` (`cxcywh` in $[0, 1]$). `corners()` converts `cxcywh` to `xyxy`; `detect()` multiplies by `SIZE = 128`.
* **Why `detect()` Never Outputs "No Object":** In `detect()`, `logits.softmax(-1)[..., :C].max(-1)` takes the maximum over the 3 shape classes *only*, ignoring index `3` ("no object"). Even if index `3` has probability `0.98`, if `disc` has `0.015`, it passes `min_score = 0.01`. Precision-recall (`average_precision`) ranks all detections by `score`, so duplicates only hurt mAP if their foreground class probability ranks competitively against true detections.
* **Why `no_object_weight = 0.1` Matters:** Each image has 2 to 28 objects out of 40 queries, creating class imbalance toward "no object". Downweighting class `C` by `0.1` prevents the model from collapsing to predicting "no object" everywhere, but it simultaneously weakens the gradient penalty pushing duplicate queries down.
* **Mixed Precision (`autocast`) Edge Cases:** In `match()` and `detr_loss()`, `logits` and `boxes` are explicitly cast to `.float()` (`fp32`) before `softmax`, `cdist`, and `generalized_box_iou`. Computing GIoU or Hungarian cost in `fp16` causes precision underflow and NaN costs when box widths approach zero.

### Patch-Specific Defense Talking Points
* **Person A (DN-DETR):** Explain why the attention mask is mandatory; without blocking standard queries from attending to denoising queries, the decoder would simply copy ground-truth boxes during training and fail at test time when denoising queries are absent.
* **Person B (IoU-Aware Loss):** Explain the shift from `C+1`-way `softmax` to `C`-way `sigmoid` focal loss; in `softmax`, pushing down class `0` requires pushing up class `3`, whereas `sigmoid` allows independent suppression of all foreground logits when IoU is low, directly penalizing overlapping duplicates.
* **Person C (Spatial Anchor Refinement):** Explain why `inverse_sigmoid(prev_box) + delta` followed by `.sigmoid()` is used instead of linear addition `prev_box + delta`; working in logit space guarantees boxes remain strictly bounded in $(0, 1)$ without hard clipping (which kills gradients).