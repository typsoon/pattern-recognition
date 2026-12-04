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


def denoising_attention_mask(
    n_queries: int,
    max_objects: int,
    groups: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build a boolean ``(Q + G*M, Q + G*M)`` attention mask where ``True`` blocks attention.

    Enforces two isolation rules: matching queries cannot read ground-truth DN queries,
    and DN groups cannot attend across group boundaries (intra-group DN attention is allowed).
    """
    num_dn_queries = groups * max_objects
    mask = torch.zeros(n_queries + num_dn_queries, n_queries + num_dn_queries, dtype=torch.bool, device=device)
    # Matching queries cannot read ground-truth DN tokens, preventing training-time leakage.
    mask[:n_queries, n_queries:] = True
    # Partition DN tokens into G isolated blocks so separate noise realizations never mix.
    group_ids = torch.arange(num_dn_queries, device=device) // max_objects
    mask[n_queries:, n_queries:] = group_ids[:, None] != group_ids[None, :]
    return mask


class DenoisingDETR(TinyDETR):
    """TinyDETR augmented with noisy ground-truth queries during training."""

    def __init__(self, d: int = 128, n_queries: int = 40) -> None:
        """Initialize TinyDETR plus training-only DN box and label embeddings."""
        super().__init__(d=d, n_queries=n_queries)
        self.dn_box_embed = nn.Sequential(nn.Linear(4, d), nn.ReLU(), nn.Linear(d, d))
        self.dn_label_embed = nn.Embedding(C, d)

    def _denoising_queries(self, targets: list, device: torch.device) -> tuple:
        """Construct ``G * M`` jittered ground-truth DN queries and clean alignment targets.

        Returns:
            Tuple ``(dn_queries, dn_meta)`` with ``dn_queries`` of shape ``(B, G*M, d)`` and
            ``dn_meta`` containing ``valid``, ``labels``, ``boxes``, and ``max_objects``.
        """
        batch_size = len(targets)
        max_objects = max(len(target[0]) for target in targets)
        num_dn_queries = DN_GROUPS * max_objects
        clean_boxes = torch.zeros(batch_size, num_dn_queries, 4, device=device)
        clean_labels = torch.zeros(batch_size, num_dn_queries, dtype=torch.long, device=device)
        valid = torch.zeros(batch_size, num_dn_queries, dtype=torch.bool, device=device)

        for image_idx, (labels, boxes) in enumerate(targets):
            num_objects = len(labels)
            for group_idx in range(DN_GROUPS):
                slots = slice(group_idx * max_objects, group_idx * max_objects + num_objects)
                clean_boxes[image_idx, slots] = boxes.to(device)
                clean_labels[image_idx, slots] = labels.to(device)
                valid[image_idx, slots] = True

        # Perturb (cx, cy) proportionally to object size and apply multiplicative (w, h) jitter in [0, 1].
        noisy_boxes = clean_boxes.clone()
        noisy_boxes[..., :2] += (torch.rand_like(clean_boxes[..., :2]) * 2 - 1) * CENTER_NOISE * clean_boxes[..., 2:]
        noisy_boxes[..., 2:] *= 1 + (torch.rand_like(clean_boxes[..., 2:]) * 2 - 1) * SCALE_NOISE
        noisy_boxes.clamp_(0, 1)

        noisy_labels = clean_labels.clone()
        flip_mask = (torch.rand(batch_size, num_dn_queries, device=device) < LABEL_NOISE) & valid
        # Shift by 1..C-1 modulo C so corrupted labels stay valid foreground object classes.
        class_offsets = torch.randint(1, C, (batch_size, num_dn_queries), device=device)
        noisy_labels[flip_mask] = (noisy_labels[flip_mask] + class_offsets[flip_mask]) % C

        dn_queries = self.dn_box_embed(noisy_boxes) + self.dn_label_embed(noisy_labels)
        return dn_queries, {"valid": valid, "labels": clean_labels, "boxes": clean_boxes, "max_objects": max_objects}

    def denoising_forward(self, images: torch.Tensor, targets: list) -> dict:
        """Decode standard matching queries alongside isolated ground-truth denoising groups.

        Concatenates ``(B, Q + G*M, d)`` queries and slices decoded layers back into
        matching ``[:, :Q]`` and denoising ``[:, Q:]`` streams.
        """
        dn_queries, meta = self._denoising_queries(targets, images.device)
        num_queries = len(self.queries)
        combined_queries = torch.cat((self.queries.expand(len(images), -1, -1), dn_queries), dim=1)
        attn_mask = denoising_attention_mask(num_queries, meta["max_objects"], DN_GROUPS, images.device)
        # PyTorch MultiheadAttention key_padding_mask treats True as an ignored padded key slot.
        key_padding_mask = torch.cat(
            (torch.zeros(len(images), num_queries, dtype=torch.bool, device=images.device), ~meta["valid"]),
            dim=1,
        )

        matching_outputs, denoising_outputs = [], []
        for logits, boxes in self.decode(images, combined_queries, attention_mask=attn_mask, padding_mask=key_padding_mask):
            matching_outputs.append((logits[:, :num_queries], boxes[:, :num_queries]))
            denoising_outputs.append((logits[:, num_queries:], boxes[:, num_queries:]))
        return {"matching": matching_outputs, "denoising": denoising_outputs, "dn_meta": meta}


def dn_loss(model_out: dict, targets: list) -> tuple:
    """Compute matching loss plus direct DN supervision across all decoded layers.

    Returns:
        Tuple ``(total_loss, metrics_dict)`` with detached scalar logs.
    """
    matching_loss = detr_loss(model_out["matching"], targets)
    meta = model_out["dn_meta"]
    valid = meta["valid"]
    target_labels = meta["labels"][valid]
    target_boxes = meta["boxes"][valid].float()

    total_dn_loss = matching_loss.new_zeros(())
    for logits, boxes in model_out["denoising"]:
        pred_boxes = boxes[valid].float()
        # Divide L1 sum by len(target_boxes) (matching starter detr_loss) so DN_GROUPS=3 keeps per-box scale fixed.
        total_dn_loss = total_dn_loss + F.cross_entropy(logits[valid].float(), target_labels)
        total_dn_loss = total_dn_loss + 5 * F.l1_loss(pred_boxes, target_boxes, reduction="sum") / len(target_boxes)
        total_dn_loss = total_dn_loss + 2 * generalized_box_iou_loss(corners(pred_boxes), corners(target_boxes), reduction="mean")

    return matching_loss + DN_WEIGHT * total_dn_loss, {
        "matching_loss": matching_loss.detach().item(),
        "dn_loss": total_dn_loss.detach().item(),
        "weighted_dn_loss": (DN_WEIGHT * total_dn_loss).detach().item(),
    }


def main(argv: list | None = None) -> None:
    """Run standardized multi-seed training and evaluation for Patch A."""
    run_variant_experiment(
        variant=VARIANT,
        variant_label=VARIANT_LABEL,
        model_fn=DenoisingDETR,
        loss_fn=dn_loss,
        detect_fn=detect,
        forward_fn=lambda model, images, targets: model.denoising_forward(images, targets),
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
