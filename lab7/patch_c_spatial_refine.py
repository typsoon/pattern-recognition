"""Part 2, Person C — 2D Spatial Anchor Queries & Iterative Box Refinement (`patch_c_spatial_refine`).

Replaces unstructured object queries and independent per-layer box predictions with:
1. Learnable 4D `(cx, cy, w, h)` spatial anchor boxes initialized on a uniform 2D grid
   and parameterized in unconstrained logit space (`ref_point_logits`) plus zero-initialized
   content query embeddings (`query_embed`).
2. Dynamic 4D sinusoidal positional embeddings (`gen_sineembed_for_position`) projected via
   a 2-layer MLP and injected into Q/K of every decoder attention layer (DETR §3.2, §4.2).
3. Iterative logit-space box refinement across decoder layers:
   `new_box = (inverse_sigmoid(prev_box) + delta).sigmoid()` with detached inter-layer
   reference boxes and zero-initialized delta heads.
4. Optional lossless stride-4 (`32x32` -> `16x16` via `PixelUnshuffle(2)`) skip fusion
   preserving sub-cell spatial cues for small `6-11 px` flock objects at 256 encoder tokens.
5. An explicit empirical sweep utility (`SWEEP_GRID`, `run_hyperparameter_sweep`) for
   hyperparameters not fixed by the DETR paper or starter notebook, plus post-run 2D
   anchor dispersion and iterative-refinement diagnostics.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torchvision.ops import box_iou

from checkpointing import checkpoint_paths, load_checkpoint
from common import C, SIZE, corners, load_datasets
from evaluation import detect, evaluate_full_suite
from experiment_utils import atomic_json_save
from loss import detr_loss
from network import conv, sine_encoding
from plots import VARIANT_COLORS, save_and_show
from runner import run_variant_experiment
from training import train_detr

VARIANT = "patch_c_spatial_refine"
VARIANT_LABEL = "Patch C (2D Anchors + Refine)"

# Hyperparameters justified by baseline (`network.py`, `training.py`), DETR paper (§3.2, §4),
# and dataset geometry (`common.py`). Unspecified design choices are swept via `SWEEP_GRID`.
DEFAULT_CONFIG = {
    "d": 128,                   # Baseline hidden width (`network.py:TinyDETR`)
    "n_queries": 40,            # Baseline query count (`network.py:TinyDETR`)
    "n_encoder": 3,             # Baseline encoder depth (`network.py:TinyDETR`)
    "n_decoder": 3,             # Baseline decoder depth (`network.py:TinyDETR`)
    "heads": 8,                 # Baseline attention heads (`network.py:TinyDETR`, DETR §4.1)
    "dropout": 0.1,             # Default transformer dropout (DETR §4, `network.py`)
    "init_box_size": 0.15,      # Midpoint of flock (0.05-0.09) & scattered (0.11-0.28); swept
    "temperature": 10000.0,     # Sine frequency base matching `network.py:sine_encoding`; swept
    "share_box_head": False,    # Per-layer coarse-to-fine delta heads vs. shared (DETR §3.2); swept
    "use_stride4_fusion": True, # Stride-4 skip fusion into 16x16 tokens (Plan §3 C.4); swept
}

# Candidate grids for hyperparameters not specified by the DETR paper or starter notebook.
SWEEP_GRID = {
    "init_box_size": [0.08, 0.15, 0.25],
    "temperature": [20.0, 100.0, 10000.0],
    "share_box_head": [False, True],
    "use_stride4_fusion": [False, True],
    "lr": [3e-4, 5e-4, 1e-3],
}


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Map bounded values in ``(0, 1)`` to unconstrained logits in fp32.

    Args:
        x: Input tensor with coordinates in ``[0, 1]``.
        eps: Clamp margin preventing ``log(0)`` at boundary values.

    Returns:
        Float32 tensor of logit values ``log(x / (1 - x))`` with the same shape as ``x``.
    """
    # Compute in fp32 so `1.0 - eps` never rounds to `1.0` under fp16 autocast.
    x_fp32 = x.float().clamp(eps, 1.0 - eps)
    return torch.log(x_fp32 / (1.0 - x_fp32))


def make_grid_anchors(n_queries: int, init_box_size: float = 0.15) -> torch.Tensor:
    """Create a uniform 2D grid of initial 4D anchor boxes ``(cx, cy, w, h)`` in ``(0, 1)``.

    Args:
        n_queries: Number of spatial anchor queries (e.g., ``40`` -> ``5 x 8`` grid).
        init_box_size: Initial normalized box width and height in ``(0, 1)``.

    Returns:
        Float32 tensor of shape ``(n_queries, 4)`` with evenly spaced centers.
    """
    rows = 1
    for candidate in range(int(math.isqrt(n_queries)), 0, -1):
        if n_queries % candidate == 0:
            rows = candidate
            break
    cols = n_queries // rows
    if rows == 1 and n_queries > 4:
        # Fall back to a near-square grid when `n_queries` is prime and slice to `n_queries`.
        cols = math.ceil(math.sqrt(n_queries))
        rows = math.ceil(n_queries / cols)

    ys = (torch.arange(rows, dtype=torch.float32) + 0.5) / rows
    xs = (torch.arange(cols, dtype=torch.float32) + 0.5) / cols
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    centers = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)[:n_queries]

    box_size = float(min(max(init_box_size, 0.02), 0.98))
    sizes = torch.full((n_queries, 2), box_size, dtype=torch.float32)
    return torch.cat([centers, sizes], dim=-1)


def gen_sineembed_for_position(
    boxes: torch.Tensor,
    d: int,
    *,
    temperature: float = 10000.0,
) -> torch.Tensor:
    """Encode 4D normalized boxes ``(cx, cy, w, h)`` into ``d``-dim sinusoidal embeddings.

    Extends DETR §3.2 / Appendix A.4 (`network.py:sine_encoding`) from 2D positions to
    4D anchor boxes by allocating ``d // 4`` channels (``d // 8`` sin + ``d // 8`` cos)
    to each box coordinate.

    Args:
        boxes: Tensor of shape ``(B, Q, 4)`` with coordinates in ``[0, 1]``.
        d: Output embedding dimension (must be divisible by 8).
        temperature: Geometric frequency base (default ``10000.0`` per DETR §3.2).

    Returns:
        Sinusoidal positional embedding tensor of shape ``(B, Q, d)``.
    """
    if d % 8 != 0:
        raise ValueError(f"Embedding dimension d must be divisible by 8 (got {d}).")

    half_dim = d // 8
    scale = 2.0 * math.pi
    # Compute frequencies in fp32 so high powers of `temperature` stay accurate under AMP.
    freq = temperature ** (torch.arange(half_dim, device=boxes.device, dtype=torch.float32) / half_dim)
    pos = boxes.float().unsqueeze(-1) * scale / freq  # (B, Q, 4, d // 8)
    emb = torch.cat([pos.sin(), pos.cos()], dim=-1)   # (B, Q, 4, d // 4)
    return emb.flatten(2).to(boxes.dtype)


def _make_box_head(d: int) -> nn.Sequential:
    """Build a 3-layer box delta FFN (DETR §3.2) with zero-initialized final projection.

    Args:
        d: Hidden and input feature dimension.

    Returns:
        Three-layer MLP mapping ``d -> 4`` logit-space box deltas.
    """
    head = nn.Sequential(
        nn.Linear(d, d),
        nn.ReLU(),
        nn.Linear(d, d),
        nn.ReLU(),
        nn.Linear(d, 4),
    )
    # Zero-initialize the final layer so epoch-0 deltas start at 0, preserving the initial 2D grid.
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class SpatialDecoderLayer(nn.Module):
    """DETR decoder layer injecting query/memory positional embeddings into Q and K.

    Follows DETR §3.2 and §4.2 ("Importance of positional encodings"): adding spatial
    positional embeddings directly to Q/K (not V or the residual stream) prevents
    positional accumulation while letting self-attention suppress spatially overlapping
    duplicate queries.
    """

    def __init__(self, d: int, heads: int = 8, dropout: float = 0.1) -> None:
        """Initialize self-attention, cross-attention, FFN, and post-norm layers.

        Args:
            d: Transformer hidden dimension.
            heads: Number of attention heads.
            dropout: Dropout probability applied to attention and FFN outputs.
        """
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d, d),
        )
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.norm3 = nn.LayerNorm(d)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        memory: torch.Tensor,
        *,
        query_pos: torch.Tensor,
        memory_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Apply spatially conditioned self-attention, cross-attention, and FFN.

        Args:
            h: Content query embeddings of shape ``(B, Q, d)``.
            memory: Encoded image tokens of shape ``(B, HW, d)``.
            query_pos: Dynamic 4D anchor positional embeddings of shape ``(B, Q, d)``.
            memory_pos: Fixed 2D spatial positional encodings of shape ``(1, HW, d)``.

        Returns:
            Updated content query embeddings of shape ``(B, Q, d)``.
        """
        q_self = h + query_pos
        sa_out, _ = self.self_attn(q_self, q_self, h, need_weights=False)
        h = self.norm1(h + self.drop1(sa_out))

        ca_out, _ = self.cross_attn(h + query_pos, memory + memory_pos, memory, need_weights=False)
        h = self.norm2(h + self.drop2(ca_out))

        return self.norm3(h + self.drop3(self.ffn(h)))


class SpatialRefineDETR(nn.Module):
    """TinyDETR upgraded with 4D spatial anchor queries and iterative logit-space refinement."""

    def __init__(
        self,
        d: int = DEFAULT_CONFIG["d"],
        n_queries: int = DEFAULT_CONFIG["n_queries"],
        n_encoder: int = DEFAULT_CONFIG["n_encoder"],
        n_decoder: int = DEFAULT_CONFIG["n_decoder"],
        heads: int = DEFAULT_CONFIG["heads"],
        dropout: float = DEFAULT_CONFIG["dropout"],
        init_box_size: float = DEFAULT_CONFIG["init_box_size"],
        temperature: float = DEFAULT_CONFIG["temperature"],
        share_box_head: bool = DEFAULT_CONFIG["share_box_head"],
        use_stride4_fusion: bool = DEFAULT_CONFIG["use_stride4_fusion"],
    ) -> None:
        """Construct the backbone, encoder, spatial anchor queries, and refinement decoder.

        Args:
            d: Transformer hidden dimension.
            n_queries: Number of 4D spatial anchor queries.
            n_encoder: Number of transformer encoder layers.
            n_decoder: Number of spatial decoder layers.
            heads: Number of multi-head attention heads.
            dropout: Dropout rate used in encoder and decoder layers.
            init_box_size: Initial normalized width/height of the uniform 2D anchor grid.
            temperature: Sinusoidal frequency base for 4D anchor positional encoding.
            share_box_head: Share one box delta FFN across decoder layers when ``True``.
            use_stride4_fusion: Fuse stride-4 (``32x32``) features into ``16x16`` tokens.
        """
        super().__init__()
        self.d = int(d)
        self.n_queries = int(n_queries)
        self.n_decoder = int(n_decoder)
        self.temperature = float(temperature)
        self.share_box_head = bool(share_box_head)
        self.use_stride4_fusion = bool(use_stride4_fusion)

        # Split TinyDETR's backbone at stride-4 (32x32) and stride-8 (16x16) for optional skip fusion.
        self.stem_s4 = nn.Sequential(
            *conv(3, 32, 1),
            *conv(32, 64, 2),
            *conv(64, 64, 1),
            *conv(64, 128, 2),
            *conv(128, 128, 1),
        )
        self.stage_s8 = nn.Sequential(*conv(128, 256, 2), *conv(256, 256, 1))
        self.proj_s8 = nn.Conv2d(256, d, 1)

        if self.use_stride4_fusion:
            # Space-to-depth folds 2x2 stride-4 neighborhoods into 16x16 without losing small-object cues.
            self.s4_fuse = nn.Sequential(
                nn.PixelUnshuffle(2),
                nn.Conv2d(128 * 4, d, 1, bias=False),
                nn.BatchNorm2d(d),
                nn.ReLU(),
            )
        else:
            self.s4_fuse = None

        self.register_buffer("position", sine_encoding(SIZE // 8, d))
        encoder_layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, n_encoder)

        init_anchors = make_grid_anchors(n_queries, init_box_size=init_box_size)
        self.register_buffer("init_anchors", init_anchors)
        # Parameterize learnable anchors in logit space so AdamW updates stay strictly inside (0, 1).
        self.ref_point_logits = nn.Parameter(inverse_sigmoid(init_anchors))
        # Zero-init content queries so early decoder cross-attention follows the 2D spatial grid.
        self.query_embed = nn.Parameter(torch.zeros(n_queries, d))
        self.ref_point_mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))

        self.decoder = nn.ModuleList([SpatialDecoderLayer(d, heads, dropout) for _ in range(n_decoder)])
        self.norm = nn.LayerNorm(d)
        self.class_head = nn.Linear(d, C + 1)

        if self.share_box_head:
            self.box_head = _make_box_head(d)
        else:
            self.box_head = nn.ModuleList([_make_box_head(d) for _ in range(n_decoder)])

    def _encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Extract 16x16 image tokens (with optional stride-4 fusion) and run the encoder."""
        x = images.float() / 255.0 - 0.5
        feat_s4 = self.stem_s4(x)
        feat = self.proj_s8(self.stage_s8(feat_s4))
        if self.s4_fuse is not None:
            feat = feat + self.s4_fuse(feat_s4)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, 256, d)
        return self.encoder(tokens + self.position)

    def _predict_box_delta(self, z: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Predict logit-space ``(dcx, dcy, dw, dh)`` offsets for decoder layer ``layer_idx``."""
        head = self.box_head if self.share_box_head else self.box_head[layer_idx]
        return head(z)

    def forward(self, images: torch.Tensor) -> list:
        """Run end-to-end detection with iterative logit-space box refinement.

        Args:
            images: Batch of RGB images ``(B, 3, 128, 128)`` uint8.

        Returns:
            List of ``n_decoder`` tuples ``(logits, boxes)`` where ``logits`` has shape
            ``(B, Q, C + 1)`` and ``boxes`` has shape ``(B, Q, 4)`` in ``(cx, cy, w, h)``.
        """
        memory = self._encode_image(images)
        batch_size = len(images)
        ref_boxes = self.ref_point_logits.sigmoid().unsqueeze(0).expand(batch_size, -1, -1)
        h = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)
        memory_pos = self.position.unsqueeze(0)

        outputs = []
        for layer_idx, layer in enumerate(self.decoder):
            query_sine = gen_sineembed_for_position(ref_boxes, self.d, temperature=self.temperature)
            query_pos = self.ref_point_mlp(query_sine)
            h = layer(h, memory, query_pos=query_pos, memory_pos=memory_pos)
            z = self.norm(h)

            logits = self.class_head(z)
            delta = self._predict_box_delta(z, layer_idx)
            # Refine in logit space so predicted boxes stay strictly in (0, 1) without hard clipping.
            new_boxes = (inverse_sigmoid(ref_boxes) + delta.float()).sigmoid().to(delta.dtype)
            outputs.append((logits, new_boxes))
            # Detach reference boxes between layers to prevent unstable higher-order box gradients.
            ref_boxes = new_boxes.detach()
        return outputs


def build_model(
    d: int = DEFAULT_CONFIG["d"],
    n_queries: int = DEFAULT_CONFIG["n_queries"],
    n_encoder: int = DEFAULT_CONFIG["n_encoder"],
    n_decoder: int = DEFAULT_CONFIG["n_decoder"],
    heads: int = DEFAULT_CONFIG["heads"],
    dropout: float = DEFAULT_CONFIG["dropout"],
    init_box_size: float = DEFAULT_CONFIG["init_box_size"],
    temperature: float = DEFAULT_CONFIG["temperature"],
    share_box_head: bool = DEFAULT_CONFIG["share_box_head"],
    use_stride4_fusion: bool = DEFAULT_CONFIG["use_stride4_fusion"],
) -> nn.Module:
    """Construct a DAB-style DETR model with 2D spatial anchors and iterative refinement.

    Args:
        d: Transformer hidden dimension.
        n_queries: Number of spatial anchor queries.
        n_encoder: Number of transformer encoder layers.
        n_decoder: Number of spatial decoder layers.
        heads: Number of multi-head attention heads.
        dropout: Transformer dropout probability.
        init_box_size: Initial normalized width/height of the uniform 2D anchor grid.
        temperature: Sinusoidal frequency base for 4D anchor encoding.
        share_box_head: Share a single box delta head across layers when ``True``.
        use_stride4_fusion: Fuse stride-4 (``32x32``) features into ``16x16`` tokens.

    Returns:
        ``SpatialRefineDETR`` whose ``forward()`` outputs ``list[(logits, boxes)]`` per layer.
    """
    return SpatialRefineDETR(
        d=d,
        n_queries=n_queries,
        n_encoder=n_encoder,
        n_decoder=n_decoder,
        heads=heads,
        dropout=dropout,
        init_box_size=init_box_size,
        temperature=temperature,
        share_box_head=share_box_head,
        use_stride4_fusion=use_stride4_fusion,
    )


def _anchor_dispersion_stats(anchors: torch.Tensor) -> dict:
    """Compute spatial spread and pairwise overlap metrics for a ``(Q, 4)`` anchor set.

    Args:
        anchors: Anchor boxes ``(cx, cy, w, h)`` in ``[0, 1]`` on CPU.

    Returns:
        Dictionary of nearest-neighbor center distance, pairwise IoU, and pixel size stats.
    """
    anchors_fp32 = anchors.detach().cpu().float()
    centers = anchors_fp32[:, :2]
    dists = torch.cdist(centers, centers, p=2)
    dists.fill_diagonal_(float("inf"))
    nn_dist = dists.min(dim=1).values

    ious = box_iou(corners(anchors_fp32), corners(anchors_fp32))
    ious.fill_diagonal_(0.0)
    max_iou_per_anchor = ious.max(dim=1).values

    widths_px = anchors_fp32[:, 2] * SIZE
    heights_px = anchors_fp32[:, 3] * SIZE
    return {
        "mean_nn_center_dist": round(float(nn_dist.mean().item()), 4),
        "min_nn_center_dist": round(float(nn_dist.min().item()), 4),
        "mean_max_pairwise_iou": round(float(max_iou_per_anchor.mean().item()), 4),
        "mean_width_px": round(float(widths_px.mean().item()), 2),
        "std_width_px": round(float(widths_px.std(unbiased=False).item()), 2),
        "mean_height_px": round(float(heights_px.mean().item()), 2),
        "std_height_px": round(float(heights_px.std(unbiased=False).item()), 2),
    }


@torch.no_grad()
def _measure_layer_refinement(model: SpatialRefineDETR, images: torch.Tensor) -> list:
    """Measure mean absolute box refinement ``|box_l - box_{l-1}|`` (in pixels) per decoder layer.

    Args:
        model: Trained ``SpatialRefineDETR`` in eval mode.
        images: Split image tensor ``(N, 3, 128, 128)``.

    Returns:
        List of mean per-coordinate pixel shifts for transitions ``init -> L0``, ``L0 -> L1``, etc.
    """
    model.eval()
    init_ref = model.ref_point_logits.sigmoid().detach().float()
    step_sums = None
    total_images = 0

    for start in range(0, len(images), 256):
        batch = images[start : start + 256]
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = model(batch)
        prev = init_ref.unsqueeze(0).expand(len(batch), -1, -1)
        if step_sums is None:
            step_sums = [0.0 for _ in outputs]
        for idx, (_, boxes) in enumerate(outputs):
            curr = boxes.float()
            delta_px = (curr - prev).abs().mean(dim=(1, 2)).sum().item() * SIZE
            step_sums[idx] += float(delta_px)
            prev = curr
        total_images += len(batch)

    return [round(s / max(total_images, 1), 3) for s in (step_sums or [])]


def _plot_anchor_canvas(
    ax: plt.Axes,
    anchors: torch.Tensor,
    *,
    color: str,
    title: str,
) -> None:
    """Render 4D anchor centers and translucent bounding boxes on a ``128 x 128`` canvas."""
    boxes_px = (corners(anchors.detach().cpu().float()) * SIZE).numpy()
    centers_px = (anchors.detach().cpu().float()[:, :2] * SIZE).numpy()

    for x0, y0, x1, y1 in boxes_px:
        rect = mpatches.Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=True,
            facecolor=color,
            alpha=0.10,
            edgecolor=color,
            linewidth=0.9,
        )
        ax.add_patch(rect)

    ax.scatter(centers_px[:, 0], centers_px[:, 1], s=26, color=color, edgecolors="white", linewidths=0.6, zorder=3)
    ax.set_xlim(0, SIZE)
    ax.set_ylim(SIZE, 0)  # Match image y-down coordinate convention.
    ax.set_aspect("equal")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.25)


def _plot_refinement_steps(ax: plt.Axes, refinement_by_split: dict) -> None:
    """Plot mean layer-by-layer pixel refinement step magnitude for scattered vs. flock."""
    n_steps = len(next(iter(refinement_by_split.values())))
    x = np.arange(n_steps)
    labels = [f"Init→L0"] + [f"L{i - 1}→L{i}" for i in range(1, n_steps)]
    width = 0.34

    sc_vals = refinement_by_split["scattered"]
    fl_vals = refinement_by_split["flock"]
    ax.bar(x - width / 2, sc_vals, width, color=VARIANT_COLORS[VARIANT], alpha=0.9, label="Scattered")
    ax.bar(x + width / 2, fl_vals, width, color="#0891b2", alpha=0.85, label="Flock")

    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean |Δbox| per coordinate (px)")
    ax.set_title("Iterative Refinement Magnitude", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)


def run_spatial_anchor_diagnostics(
    output_dir: Path | str,
    *,
    seed: int = 0,
    test_sets: dict | None = None,
    show: bool = True,
) -> dict:
    """Visualize learned 2D anchor dispersion before/after training and iterative box shifts.

    Saves JSON diagnostics to ``{output_dir}/{VARIANT}_anchor_diagnostics_seed{seed}.json``
    and saves/displays ``{output_dir}/figures/{VARIANT}_anchor_dispersion.png``.

    Args:
        output_dir: Prepared artifact root directory.
        seed: Checkpoint seed to inspect (default ``0``).
        test_sets: Optional preloaded ``{split: (images, objects)}`` dictionary.
        show: Whether to display the figure inline via ``plt.show()``.

    Returns:
        JSON-serializable dictionary of anchor dispersion and refinement statistics.
    """
    output_dir = Path(output_dir)
    if test_sets is None:
        _, _, _, test_sets = load_datasets()

    ckpt_path = checkpoint_paths(output_dir, VARIANT, seed)["ckpt"]
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing Patch C checkpoint for anchor diagnostics: {ckpt_path}")

    model, _ = load_checkpoint(ckpt_path, build_model)
    model.eval()

    init_anchors = model.init_anchors.detach().cpu()
    learned_anchors = model.ref_point_logits.sigmoid().detach().cpu()
    init_stats = _anchor_dispersion_stats(init_anchors)
    learned_stats = _anchor_dispersion_stats(learned_anchors)
    refinement_px = {
        split: _measure_layer_refinement(model, images)
        for split, (images, _) in test_sets.items()
    }

    print(f"\n[{VARIANT} spatial anchor diagnostics (seed={seed})]")
    print(
        f"  Initial anchors : nn_dist={init_stats['mean_nn_center_dist']:.3f}, "
        f"max_iou={init_stats['mean_max_pairwise_iou']:.3f}, "
        f"size={init_stats['mean_width_px']:.1f}x{init_stats['mean_height_px']:.1f} px"
    )
    print(
        f"  Learned anchors : nn_dist={learned_stats['mean_nn_center_dist']:.3f}, "
        f"max_iou={learned_stats['mean_max_pairwise_iou']:.3f}, "
        f"size={learned_stats['mean_width_px']:.1f}±{learned_stats['std_width_px']:.1f} x "
        f"{learned_stats['mean_height_px']:.1f}±{learned_stats['std_height_px']:.1f} px"
    )
    print(f"  Refinement |Δpx|: scattered={refinement_px['scattered']}, flock={refinement_px['flock']}")

    payload = {
        "variant": VARIANT,
        "seed": int(seed),
        "initial_anchors": init_stats,
        "learned_anchors": learned_stats,
        "layer_refinement_px": refinement_px,
    }
    atomic_json_save(output_dir / f"{VARIANT}_anchor_diagnostics_seed{int(seed)}.json", payload)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    _plot_anchor_canvas(
        axes[0],
        init_anchors,
        color=VARIANT_COLORS["baseline"],
        title=f"Initial 2D Grid (nn={init_stats['mean_nn_center_dist']:.2f})",
    )
    _plot_anchor_canvas(
        axes[1],
        learned_anchors,
        color=VARIANT_COLORS[VARIANT],
        title=f"Learned Anchors (nn={learned_stats['mean_nn_center_dist']:.2f})",
    )
    _plot_refinement_steps(axes[2], refinement_px)

    legend_handles = [
        mpatches.Patch(color=VARIANT_COLORS["baseline"], label="Initial 2D Grid"),
        mpatches.Patch(color=VARIANT_COLORS[VARIANT], label="Learned Anchors / Scattered"),
        mpatches.Patch(color="#0891b2", label="Flock Refinement"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=9.5,
    )
    fig.suptitle(f"{VARIANT_LABEL} — Anchor Dispersion & Iterative Refinement (seed={seed})", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig_path = output_dir / "figures" / f"{VARIANT}_anchor_dispersion.png"
    save_and_show(fig, fig_path, show=show)
    print(f"Saved {VARIANT} anchor diagnostic figure: {fig_path}")
    return payload


def _build_sweep_candidates(grid: dict) -> list:
    """Expand ``grid`` into one-factor-at-a-time trial configurations around ``DEFAULT_CONFIG``."""
    base_trial = {**DEFAULT_CONFIG, "lr": 5e-4}
    trials = [{"name": "default", "config": dict(base_trial)}]
    for key, values in grid.items():
        for val in values:
            if base_trial.get(key) == val:
                continue
            cfg = dict(base_trial)
            cfg[key] = val
            trials.append({"name": f"{key}={val}", "config": cfg})
    return trials


def run_hyperparameter_sweep(
    output_dir: Path | str,
    *,
    grid: dict | None = None,
    seed: int = 0,
    epochs: int = 30,
) -> list:
    """Empirically sweep unspecified Patch C hyperparameters and log comparative results.

    Runs one-factor-at-a-time ablations over ``SWEEP_GRID`` within the 30-epoch Part 2
    budget, prints a sorted comparison table, and saves JSON results to ``output_dir``.

    Args:
        output_dir: Prepared artifact directory where the sweep report JSON is stored.
        grid: Optional override mapping hyperparameter names to candidate value lists.
        seed: Reproducibility seed shared across all sweep runs.
        epochs: Training epochs per sweep trial (must be ``<= 30``).

    Returns:
        List of trial result dictionaries sorted by mean ``(scattered + flock)`` mAP.
    """
    output_dir = Path(output_dir)
    train_images, _, train_targets, test_sets = load_datasets()
    trials = _build_sweep_candidates(SWEEP_GRID if grid is None else grid)
    results = []

    for trial in trials:
        cfg = trial["config"]
        lr = float(cfg["lr"])
        model_cfg = {k: v for k, v in cfg.items() if k != "lr"}
        run = train_detr(
            train_images=train_images,
            train_targets=train_targets,
            model_fn=lambda c=model_cfg: build_model(**c),
            loss_fn=detr_loss,
            epochs=epochs,
            seed=seed,
            lr=lr,
            label=f"{VARIANT}[{trial['name']}]",
        )
        metrics = evaluate_full_suite(run["model"], detect=detect, test_sets=test_sets)
        mean_map = round(0.5 * (metrics["mAP_no_nms"]["scattered"] + metrics["mAP_no_nms"]["flock"]), 2)
        results.append(
            {
                "name": trial["name"],
                "config": cfg,
                "mean_mAP_no_nms": mean_map,
                "train_time_sec": run["train_time_sec"],
                **metrics,
            }
        )

    results.sort(key=lambda r: r["mean_mAP_no_nms"], reverse=True)
    print(f"\n[{VARIANT} hyperparameter sweep (seed={seed}, epochs={epochs})]")
    for row in results:
        print(
            f"  {row['name']:<26} | mean={row['mean_mAP_no_nms']:5.2f} | "
            f"sc={row['mAP_no_nms']['scattered']:5.1f} | fl={row['mAP_no_nms']['flock']:5.1f} | "
            f"dup@0.3=(sc {row['duplicate_rate_at_03']['scattered']:.3f}, "
            f"fl {row['duplicate_rate_at_03']['flock']:.3f}) | {row['train_time_sec']:.0f}s"
        )

    atomic_json_save(output_dir / f"{VARIANT}_sweep_seed{int(seed)}.json", results)
    return results


def main(argv: list | None = None) -> None:
    """Run standardized multi-seed training, evaluation, and anchor diagnostics for Patch C.

    Args:
        argv: Optional CLI argument list overriding ``sys.argv``.
    """
    run_variant_experiment(
        variant=VARIANT,
        variant_label=VARIANT_LABEL,
        model_fn=build_model,
        loss_fn=detr_loss,
        detect_fn=detect,
        post_run_fn=lambda out_dir, args, test_sets: run_spatial_anchor_diagnostics(
            out_dir,
            seed=args.seeds[0] if args.seeds else 0,
            test_sets=test_sets,
        ),
        config=DEFAULT_CONFIG,
        argv=argv,
    )


if __name__ == "__main__":
    main()
