"""Starter DETR architecture with shared, optionally masked decoding for Task 7.

Keep baseline architecture and defaults unchanged. Persona architecture changes
belong in their dedicated files; reuse TinyDETR.decode, sine_encoding, and conv
where applicable.
"""

import math

import torch
from torch import nn

from common import SIZE, C


def sine_encoding(size, d):
    # fixed 2D sine positional encoding (paper §3.2 and A.4): d/2 channels encode the row, d/2 the column
    # returns: (size * size, d), one row per feature-map position
    position = torch.arange(size)[:, None] / size * 2 * math.pi
    frequency = 10000 ** (torch.arange(d // 4) / (d // 4))
    enc = torch.cat([(position / frequency).sin(), (position / frequency).cos()], -1)       # (size, d / 2)
    return torch.cat([enc[:, None].expand(-1, size, -1), enc[None].expand(size, -1, -1)], -1).reshape(size * size, d)


def conv(c_in, c_out, stride):
    return [nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]


class TinyDETR(nn.Module):
    def __init__(self, d=128, n_queries=40, n_encoder=3, n_decoder=3, heads=8, dropout=.1):
        super().__init__()
        # B = batch size, Q = n_queries; spatial sizes below assume SIZE = 128.
        # Backbone: (B, 3, 128, 128) -> (B, 32, 128, 128) -> (B, 64, 64, 64)
        # -> (B, 128, 32, 32) -> (B, 256, 16, 16) -> (B, d, 16, 16).
        # Stride-1 convolutions preserve spatial size; each stride-2 convolution halves it.
        self.backbone = nn.Sequential(
            *conv(3, 32, 1), *conv(32, 64, 2), *conv(64, 64, 1), *conv(64, 128, 2), *conv(128, 128, 1),
            *conv(128, 256, 2), *conv(256, 256, 1), nn.Conv2d(256, d, 1),
        )
        # Position: ((SIZE // 8)**2, d), broadcast over the batch when added to tokens.
        self.register_buffer("position", sine_encoding(SIZE // 8, d))
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True), n_encoder)
        self.decoder = nn.ModuleList([nn.TransformerDecoderLayer(d, heads, 4 * d, dropout, batch_first=True) for _ in range(n_decoder)])
        self.queries = nn.Parameter(torch.randn(n_queries, d))   # the object queries: learned, the same for every image
        self.norm = nn.LayerNorm(d)                              # shared by the outputs of all decoder layers (paper §3.2)
        self.class_head = nn.Linear(d, C + 1)
        self.box_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 4))

    def forward(self, images):
        # images - (batch, 3, 128, 128) uint8
        # returns: a list with one (logits (batch, queries, C + 1), boxes (batch, queries, 4)) pair per decoder layer, the last
        #          layer last; boxes are (cx, cy, w, h) as fractions of the image
        queries = self.queries.expand(len(images), -1, -1)  # (Q, d) -> (B, Q, d)
        return self.decode(images, queries)

    def decode(
        self,
        images: torch.Tensor,
        queries: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Encode images and decode supplied (B, N, d) queries at every layer.

        N includes all matching and optional denoising queries. Boolean masks use
        True to block attention: attention_mask is (N, N), padding_mask is (B, N).
        Return per-layer logits (B, N, C + 1) and normalized boxes (B, N, 4).
        """
        # (B, 3, 128, 128) -> (B, d, 16, 16) -> (B, d, 256) -> (B, 256, d).
        tokens = self.backbone(images.float() / 255 - .5).flatten(2).transpose(1, 2)
        memory = self.encoder(tokens + self.position)  # (B, 256, d)
        h = queries  # (B, N, d)
        outputs = []
        for layer in self.decoder:
            h = layer(h, memory, tgt_mask=attention_mask, tgt_key_padding_mask=padding_mask)
            z = self.norm(h)  # (B, N, d)
            # Class head -> (B, N, C + 1); box MLP -> (B, N, 4).
            outputs.append((self.class_head(z), self.box_head(z).sigmoid()))
        return outputs
