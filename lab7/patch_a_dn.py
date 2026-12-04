"""Person A: training-only DN queries; inference retains the unchanged TinyDETR path."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import generalized_box_iou_loss

from common import C, corners
from evaluation import detect, make_flip_rate_hook
from loss import detr_loss
from network import TinyDETR
from runner import run_variant_experiment

VARIANT = "patch_a_dn"
VARIANT_LABEL = "Patch A (DN-DETR)"
DN_GROUPS = 3
CENTER_NOISE = 0.1
SCALE_NOISE = 0.2
LABEL_NOISE = 0.2
DN_WEIGHT = 1.0


def denoising_attention_mask(n_queries: int, max_objects: int, groups: int, device=None) -> torch.Tensor:
    """Boolean ``(Q + G*M, Q + G*M)`` mask where ``True`` blocks attention."""
    count = groups * max_objects
    mask = torch.zeros(n_queries + count, n_queries + count, dtype=torch.bool, device=device)
    mask[:n_queries, n_queries:] = True  # Matching queries cannot read ground-truth DN queries.
    group_ids = torch.arange(count, device=device) // max_objects
    mask[n_queries:, n_queries:] = group_ids[:, None] != group_ids[None, :]
    return mask


class DenoisingDETR(TinyDETR):
    """TinyDETR augmented with noisy ground-truth queries during training."""

    def __init__(self, d: int = 128, n_queries: int = 40) -> None:
        super().__init__(d=d, n_queries=n_queries)
        self.dn_box_embed = nn.Sequential(nn.Linear(4, d), nn.ReLU(), nn.Linear(d, d))
        self.dn_label_embed = nn.Embedding(C, d)

    def _denoising_queries(self, targets: list, device: torch.device) -> tuple:
        """Build noisy ``G * M`` denoising queries and their clean alignment targets."""
        batch = len(targets)
        maximum = max(len(t[0]) for t in targets)
        count = DN_GROUPS * maximum
        clean_boxes = torch.zeros(batch, count, 4, device=device)
        clean_labels = torch.zeros(batch, count, dtype=torch.long, device=device)
        valid = torch.zeros(batch, count, dtype=torch.bool, device=device)

        for image, (labels, boxes) in enumerate(targets):
            n = len(labels)
            for group in range(DN_GROUPS):
                slots = slice(group * maximum, group * maximum + n)
                clean_boxes[image, slots] = boxes.to(device)
                clean_labels[image, slots] = labels.to(device)
                valid[image, slots] = True

        noisy_boxes = clean_boxes.clone()
        noisy_boxes[..., :2] += (torch.rand_like(clean_boxes[..., :2]) * 2 - 1) * CENTER_NOISE * clean_boxes[..., 2:]
        noisy_boxes[..., 2:] *= 1 + (torch.rand_like(clean_boxes[..., 2:]) * 2 - 1) * SCALE_NOISE
        noisy_boxes.clamp_(0, 1)

        noisy_labels = clean_labels.clone()
        flip = (torch.rand(batch, count, device=device) < LABEL_NOISE) & valid
        # Shift by 1..C-1 modulo C so corrupted labels stay foreground object classes.
        offsets = torch.randint(1, C, (batch, count), device=device)
        noisy_labels[flip] = (noisy_labels[flip] + offsets[flip]) % C

        queries = self.dn_box_embed(noisy_boxes) + self.dn_label_embed(noisy_labels)
        return queries, {"valid": valid, "labels": clean_labels, "boxes": clean_boxes, "max_objects": maximum}

    def denoising_forward(self, images: torch.Tensor, targets: list) -> dict:
        """Decode standard matching queries alongside isolated ground-truth denoising groups."""
        dn_queries, meta = self._denoising_queries(targets, images.device)
        q = len(self.queries)
        h = torch.cat((self.queries.expand(len(images), -1, -1), dn_queries), dim=1)
        mask = denoising_attention_mask(q, meta["max_objects"], DN_GROUPS, images.device)
        padding = torch.cat(
            (torch.zeros(len(images), q, dtype=torch.bool, device=images.device), ~meta["valid"]),
            dim=1,
        )

        matching, denoising = [], []
        for logits, boxes in self.decode(images, h, attention_mask=mask, padding_mask=padding):
            matching.append((logits[:, :q], boxes[:, :q]))
            denoising.append((logits[:, q:], boxes[:, q:]))
        return {"matching": matching, "denoising": denoising, "dn_meta": meta}


def dn_loss(model_out: dict, targets: list) -> tuple:
    """Sum standard Hungarian matching loss with direct supervision on valid DN slots."""
    matching_loss = detr_loss(model_out["matching"], targets)
    meta = model_out["dn_meta"]
    valid = meta["valid"]
    labels, true = meta["labels"][valid], meta["boxes"][valid].float()

    dn_total = matching_loss.new_zeros(())
    for logits, boxes in model_out["denoising"]:
        pred = boxes[valid].float()
        dn_total = dn_total + F.cross_entropy(logits[valid].float(), labels)
        dn_total = dn_total + 5 * F.l1_loss(pred, true, reduction="sum") / len(true)
        dn_total = dn_total + 2 * generalized_box_iou_loss(corners(pred), corners(true), reduction="mean")

    return matching_loss + DN_WEIGHT * dn_total, {
        "matching_loss": matching_loss.detach().item(),
        "dn_loss": dn_total.detach().item(),
        "weighted_dn_loss": (DN_WEIGHT * dn_total).detach().item(),
    }


def main(argv: list | None = None) -> None:
    """Run standardized multi-seed training and evaluation for Patch A."""
    run_variant_experiment(
        variant=VARIANT,
        variant_label=VARIANT_LABEL,
        model_fn=DenoisingDETR,
        loss_fn=dn_loss,
        detect_fn=detect,
        forward_fn=lambda m, imgs, tgts: m.denoising_forward(imgs, tgts),
        on_epoch_end=make_flip_rate_hook(),
        config={
            "d": 128,
            "n_queries": 40,
            "dn_groups": DN_GROUPS,
            "center_noise": CENTER_NOISE,
            "scale_noise": SCALE_NOISE,
            "label_noise": LABEL_NOISE,
            "dn_weight": DN_WEIGHT,
        },
        argv=argv,
    )


if __name__ == "__main__":
    main()
