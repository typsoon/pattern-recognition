"""Part 2, Person C — 2D Spatial Anchor Queries & Iterative Box Refinement (`patch_c_spatial_refine`).

Upgrades TinyDETR with learnable 4D `(cx, cy, w, h)` grid anchor boxes in logit space,
4D sinusoidal positional embeddings injected into Q/K, per-layer iterative box refinement,
and lossless stride-4 (`PixelUnshuffle(2)`) skip fusion.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from common import C, SIZE
from evaluation import detect
from loss import detr_loss
from network import conv, sine_encoding
from runner import run_variant_experiment

VARIANT = "patch_c_spatial_refine"
VARIANT_LABEL = "Patch C (2D Anchors + Refine)"
EMBED_DIM = 128
N_QUERIES = 40
N_ENCODER = 3
N_DECODER = 3
HEADS = 8
DROPOUT = 0.1
INIT_BOX_SIZE = 0.15
TEMPERATURE = 10000.0


def inverse_sigmoid(probs: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Map bounded values in ``(0, 1)`` to unconstrained logits in fp32."""
    # Compute in fp32 so `1.0 - eps` never rounds to `1.0` under fp16 autocast.
    clamped_probs = probs.float().clamp(eps, 1.0 - eps)
    return torch.log(clamped_probs / (1.0 - clamped_probs))


def make_grid_anchors(n_queries: int, init_box_size: float) -> torch.Tensor:
    """Create a uniform 2D grid of initial 4D anchor boxes ``(cx, cy, w, h)`` in ``(0, 1)``."""
    # Choose the closest factor pair to a square (e.g., 5x8 for n_queries=40) to tile the image.
    rows = max(r for r in range(1, math.isqrt(n_queries) + 1) if n_queries % r == 0)
    cols = n_queries // rows
    ys = (torch.arange(rows, dtype=torch.float32) + 0.5) / rows
    xs = (torch.arange(cols, dtype=torch.float32) + 0.5) / cols
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    centers = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)
    sizes = torch.full((n_queries, 2), init_box_size, dtype=torch.float32)
    return torch.cat([centers, sizes], dim=-1)


def gen_sineembed_for_position(boxes: torch.Tensor, embed_dim: int) -> torch.Tensor:
    """Encode 4D normalized boxes ``(cx, cy, w, h)`` of shape ``(B, Q, 4)`` into ``(B, Q, embed_dim)``."""
    # Encode each of the 4 box coordinates with embed_dim // 8 log-spaced frequencies (sin + cos = embed_dim).
    half_dim = embed_dim // 8
    # Compute frequencies in fp32 so high powers of TEMPERATURE stay accurate under AMP.
    freq = TEMPERATURE ** (torch.arange(half_dim, device=boxes.device, dtype=torch.float32) / half_dim)
    scaled_angles = boxes.float().unsqueeze(-1) * (2.0 * math.pi) / freq
    return torch.cat([scaled_angles.sin(), scaled_angles.cos()], dim=-1).flatten(2).to(boxes.dtype)


def _make_box_head(embed_dim: int) -> nn.Sequential:
    """Build a 3-layer box delta FFN (DETR §3.2) with zero-initialized final projection."""
    head = nn.Sequential(
        nn.Linear(embed_dim, embed_dim),
        nn.ReLU(),
        nn.Linear(embed_dim, embed_dim),
        nn.ReLU(),
        nn.Linear(embed_dim, 4),
    )
    # Zero-initialize the final layer so epoch-0 deltas start at 0, preserving the initial 2D grid.
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class SpatialDecoderLayer(nn.Module):
    """DETR decoder layer injecting query/memory positional embeddings into Q and K."""

    def __init__(self, embed_dim: int, heads: int, dropout: float) -> None:
        """Initialize self-attention, cross-attention, and FFN blocks for one decoder layer."""
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(embed_dim, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * embed_dim, embed_dim),
        )
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(embed_dim), nn.LayerNorm(embed_dim), nn.LayerNorm(embed_dim)
        self.drop1, self.drop2, self.drop3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(
        self,
        query_features: torch.Tensor,
        memory: torch.Tensor,
        *,
        query_pos: torch.Tensor,
        memory_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Apply spatially conditioned self-attention, cross-attention, and FFN."""
        # Inject positional embeddings only into Q and K (never V), following DAB-DETR.
        self_attn_qk = query_features + query_pos
        self_attn_out, _ = self.self_attn(self_attn_qk, self_attn_qk, query_features, need_weights=False)
        query_features = self.norm1(query_features + self.drop1(self_attn_out))
        cross_attn_out, _ = self.cross_attn(
            query_features + query_pos,
            memory + memory_pos,
            memory,
            need_weights=False,
        )
        query_features = self.norm2(query_features + self.drop2(cross_attn_out))
        return self.norm3(query_features + self.drop3(self.ffn(query_features)))


class SpatialRefineDETR(nn.Module):
    """TinyDETR upgraded with 4D spatial anchor queries and iterative logit-space refinement."""

    def __init__(self) -> None:
        """Initialize multi-scale stride-4/stride-8 backbone, spatial anchors, and decoder."""
        super().__init__()
        # Split TinyDETR's backbone at stride-4 (32x32) and stride-8 (16x16) for lossless skip fusion.
        self.stem_s4 = nn.Sequential(
            *conv(3, 32, 1), *conv(32, 64, 2), *conv(64, 64, 1), *conv(64, 128, 2), *conv(128, 128, 1)
        )
        self.stage_s8 = nn.Sequential(*conv(128, 256, 2), *conv(256, 256, 1))
        self.proj_s8 = nn.Conv2d(256, EMBED_DIM, 1)
        # Space-to-depth folds 2x2 stride-4 neighborhoods into 16x16 without losing small-object cues.
        self.s4_fuse = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(128 * 4, EMBED_DIM, 1, bias=False),
            nn.BatchNorm2d(EMBED_DIM),
            nn.ReLU(),
        )

        self.register_buffer("position", sine_encoding(SIZE // 8, EMBED_DIM))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(EMBED_DIM, HEADS, 4 * EMBED_DIM, DROPOUT, batch_first=True), N_ENCODER
        )

        # Parameterize learnable anchors in logit space so AdamW updates stay strictly inside (0, 1).
        self.ref_point_logits = nn.Parameter(inverse_sigmoid(make_grid_anchors(N_QUERIES, INIT_BOX_SIZE)))
        # Zero-init content queries so early decoder cross-attention follows the 2D spatial grid.
        self.query_embed = nn.Parameter(torch.zeros(N_QUERIES, EMBED_DIM))
        self.ref_point_mlp = nn.Sequential(nn.Linear(EMBED_DIM, EMBED_DIM), nn.ReLU(), nn.Linear(EMBED_DIM, EMBED_DIM))

        self.decoder = nn.ModuleList([SpatialDecoderLayer(EMBED_DIM, HEADS, DROPOUT) for _ in range(N_DECODER)])
        self.norm = nn.LayerNorm(EMBED_DIM)
        self.class_head = nn.Linear(EMBED_DIM, C + 1)
        self.box_head = nn.ModuleList([_make_box_head(EMBED_DIM) for _ in range(N_DECODER)])

    def forward(self, images: torch.Tensor) -> list:
        """Run end-to-end detection and return per-layer ``(logits, cxcywh_boxes)`` predictions."""
        stride4_features = self.stem_s4(images.float() / 255.0 - 0.5)
        fused_features = self.proj_s8(self.stage_s8(stride4_features)) + self.s4_fuse(stride4_features)
        memory = self.encoder(fused_features.flatten(2).transpose(1, 2) + self.position)

        batch_size = len(images)
        ref_boxes = self.ref_point_logits.sigmoid().unsqueeze(0).expand(batch_size, -1, -1)
        query_features = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)
        memory_pos = self.position.unsqueeze(0)

        outputs = []
        for layer_idx, layer in enumerate(self.decoder):
            query_pos = self.ref_point_mlp(gen_sineembed_for_position(ref_boxes, EMBED_DIM))
            query_features = layer(query_features, memory, query_pos=query_pos, memory_pos=memory_pos)
            normed_queries = self.norm(query_features)
            box_deltas = self.box_head[layer_idx](normed_queries)
            # Refine in logit space so predicted boxes stay strictly in (0, 1) without hard clipping.
            refined_boxes = (inverse_sigmoid(ref_boxes) + box_deltas.float()).sigmoid().to(box_deltas.dtype)
            outputs.append((self.class_head(normed_queries), refined_boxes))
            # Detach reference boxes between layers to prevent unstable higher-order box gradients.
            ref_boxes = refined_boxes.detach()
        return outputs


def main(argv: list | None = None) -> None:
    """Run standardized multi-seed training and evaluation for Patch C."""
    run_variant_experiment(
        variant=VARIANT,
        variant_label=VARIANT_LABEL,
        model_fn=SpatialRefineDETR,
        loss_fn=detr_loss,
        detect_fn=detect,
        config={
            "d": EMBED_DIM,
            "n_queries": N_QUERIES,
            "n_encoder": N_ENCODER,
            "n_decoder": N_DECODER,
            "heads": HEADS,
            "dropout": DROPOUT,
            "init_box_size": INIT_BOX_SIZE,
        },
        argv=argv,
    )


if __name__ == "__main__":
    main()
