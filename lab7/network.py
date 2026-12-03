"""Immutable starter DETR architecture for Task 7.

DO NOT MODIFY this file. Personas changing the architecture (e.g., DN-DETR or
2D spatial anchor refinement) must subclass or define their own `nn.Module` in
their dedicated persona file while reusing `sine_encoding` and `conv` from here.
"""

import math

import torch
import torch.nn as nn

from common import C, SIZE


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
        self.backbone = nn.Sequential(
            *conv(3, 32, 1), *conv(32, 64, 2), *conv(64, 64, 1), *conv(64, 128, 2), *conv(128, 128, 1),
            *conv(128, 256, 2), *conv(256, 256, 1), nn.Conv2d(256, d, 1),
        )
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
        tokens = self.backbone(images.float() / 255 - .5).flatten(2).transpose(1, 2)   # (batch, 256, d)
        memory = self.encoder(tokens + self.position)
        h = self.queries.expand(len(images), -1, -1)
        outputs = []
        for layer in self.decoder:
            h = layer(h, memory)
            z = self.norm(h)
            outputs.append((self.class_head(z), self.box_head(z).sigmoid()))
        return outputs

