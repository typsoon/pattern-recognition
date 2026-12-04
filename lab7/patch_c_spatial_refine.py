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
DEFAULT_CONFIG = {
    "d": 128,
    "n_queries": 40,
    "n_encoder": 3,
    "n_decoder": 3,
    "heads": 8,
    "dropout": 0.1,
    "init_box_size": 0.15,
    "temperature": 10000.0,
}


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Map bounded values in ``(0, 1)`` to unconstrained logits in fp32."""
    # Compute in fp32 so `1.0 - eps` never rounds to `1.0` under fp16 autocast.
    x_fp32 = x.float().clamp(eps, 1.0 - eps)
    return torch.log(x_fp32 / (1.0 - x_fp32))


def make_grid_anchors(n_queries: int, init_box_size: float = 0.15) -> torch.Tensor:
    """Create a uniform 2D grid of initial 4D anchor boxes ``(cx, cy, w, h)`` in ``(0, 1)``."""
    rows = max(r for r in range(1, math.isqrt(n_queries) + 1) if n_queries % r == 0)
    cols = n_queries // rows
    ys = (torch.arange(rows, dtype=torch.float32) + 0.5) / rows
    xs = (torch.arange(cols, dtype=torch.float32) + 0.5) / cols
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    centers = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)
    sizes = torch.full((n_queries, 2), float(min(max(init_box_size, 0.02), 0.98)), dtype=torch.float32)
    return torch.cat([centers, sizes], dim=-1)


def gen_sineembed_for_position(boxes: torch.Tensor, d: int, *, temperature: float = 10000.0) -> torch.Tensor:
    """Encode 4D normalized boxes ``(cx, cy, w, h)`` into ``d``-dim sinusoidal embeddings."""
    if d % 8 != 0:
        raise ValueError(f"Embedding dimension d must be divisible by 8 (got {d}).")
    half_dim = d // 8
    # Compute frequencies in fp32 so high powers of `temperature` stay accurate under AMP.
    freq = temperature ** (torch.arange(half_dim, device=boxes.device, dtype=torch.float32) / half_dim)
    pos = boxes.float().unsqueeze(-1) * (2.0 * math.pi) / freq  # (B, Q, 4, d // 8)
    return torch.cat([pos.sin(), pos.cos()], dim=-1).flatten(2).to(boxes.dtype)


def _make_box_head(d: int) -> nn.Sequential:
    """Build a 3-layer box delta FFN (DETR §3.2) with zero-initialized final projection."""
    head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 4))
    # Zero-initialize the final layer so epoch-0 deltas start at 0, preserving the initial 2D grid.
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class SpatialDecoderLayer(nn.Module):
    """DETR decoder layer injecting query/memory positional embeddings into Q and K."""

    def __init__(self, d: int, heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop1, self.drop2, self.drop3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        memory: torch.Tensor,
        *,
        query_pos: torch.Tensor,
        memory_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Apply spatially conditioned self-attention, cross-attention, and FFN."""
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
    ) -> None:
        super().__init__()
        self.d, self.n_queries, self.n_decoder, self.temperature = int(d), int(n_queries), int(n_decoder), float(temperature)

        # Split TinyDETR's backbone at stride-4 (32x32) and stride-8 (16x16) for lossless skip fusion.
        self.stem_s4 = nn.Sequential(*conv(3, 32, 1), *conv(32, 64, 2), *conv(64, 64, 1), *conv(64, 128, 2), *conv(128, 128, 1))
        self.stage_s8 = nn.Sequential(*conv(128, 256, 2), *conv(256, 256, 1))
        self.proj_s8 = nn.Conv2d(256, d, 1)
        # Space-to-depth folds 2x2 stride-4 neighborhoods into 16x16 without losing small-object cues.
        self.s4_fuse = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(128 * 4, d, 1, bias=False), nn.BatchNorm2d(d), nn.ReLU())

        self.register_buffer("position", sine_encoding(SIZE // 8, d))
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True), n_encoder)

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
        self.box_head = nn.ModuleList([_make_box_head(d) for _ in range(n_decoder)])

    def _encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Extract 16x16 image tokens with stride-4 skip fusion and run the encoder."""
        feat_s4 = self.stem_s4(images.float() / 255.0 - 0.5)
        feat = self.proj_s8(self.stage_s8(feat_s4)) + self.s4_fuse(feat_s4)
        return self.encoder(feat.flatten(2).transpose(1, 2) + self.position)

    def forward(self, images: torch.Tensor) -> list:
        """Run end-to-end detection with iterative logit-space box refinement."""
        memory = self._encode_image(images)
        batch_size = len(images)
        ref_boxes = self.ref_point_logits.sigmoid().unsqueeze(0).expand(batch_size, -1, -1)
        h = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)
        memory_pos = self.position.unsqueeze(0)

        outputs = []
        for layer_idx, layer in enumerate(self.decoder):
            query_pos = self.ref_point_mlp(gen_sineembed_for_position(ref_boxes, self.d, temperature=self.temperature))
            h = layer(h, memory, query_pos=query_pos, memory_pos=memory_pos)
            z = self.norm(h)
            delta = self.box_head[layer_idx](z)
            # Refine in logit space so predicted boxes stay strictly in (0, 1) without hard clipping.
            new_boxes = (inverse_sigmoid(ref_boxes) + delta.float()).sigmoid().to(delta.dtype)
            outputs.append((self.class_head(z), new_boxes))
            # Detach reference boxes between layers to prevent unstable higher-order box gradients.
            ref_boxes = new_boxes.detach()
        return outputs


def build_model(**kwargs) -> nn.Module:
    """Construct a DAB-style DETR model with 2D spatial anchors and iterative refinement."""
    return SpatialRefineDETR(**kwargs)


def main(argv: list | None = None) -> None:
    """Run standardized multi-seed training and evaluation for Patch C."""
    run_variant_experiment(
        variant=VARIANT,
        variant_label=VARIANT_LABEL,
        model_fn=build_model,
        loss_fn=detr_loss,
        detect_fn=detect,
        config=DEFAULT_CONFIG,
        argv=argv,
    )


if __name__ == "__main__":
    main()
