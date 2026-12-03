"""Person A: training-only DN queries; inference retains the unchanged TinyDETR path.

Run: %run patch_a_dn.py --dn-weight 0.1
Use sweep_dn_weight.py to choose between disabled DN and weights 0.1 / 1.0 on held-out training images.
The shared runner reports duplicates at score 0.3 on scattered/flock scenes.
Use make_assignment_flip_hook() for either this model or a baseline training run
on the same fixed training probe; epoch-one flip rate has no previous reference.
"""
from __future__ import annotations

import argparse
import math
import weakref
from functools import partial

import torch
import torch.nn.functional as F
from loss import detr_loss, match
from torch import nn
from torchvision.ops import generalized_box_iou_loss

from common import C, corners
from network import TinyDETR

VARIANT = "patch_a_dn"
VARIANT_LABEL = "Patch A (DN-DETR)"
DEFAULT_CONFIG = {"d": 128, "n_queries": 40, "dn_groups": 3,
                  "center_noise": 0.1, "scale_noise": 0.2, "label_noise": 0.2, "dn_weight": 1.0}


def _targets(targets):
    """Accept starter (labels, normalized cxcywh boxes) pairs or target dicts."""
    return [(t["labels"], t["boxes"]) if isinstance(t, dict) else t for t in targets]


def denoising_attention_mask(n_queries, max_objects, groups, device=None):
    """Boolean (Q + G*M, Q + G*M) mask; True means attention is forbidden."""
    count = groups * max_objects
    mask = torch.zeros(n_queries + count, n_queries + count, dtype=torch.bool, device=device)
    mask[:n_queries, n_queries:] = True  # Matching queries never see ground-truth inputs.
    if count:
        group_ids = torch.arange(count, device=device) // max_objects
        mask[n_queries:, n_queries:] = group_ids[:, None] != group_ids[None, :]
    return mask


class DenoisingDETR(TinyDETR):
    def __init__(self, d=128, n_queries=40, dn_groups=3, center_noise=0.1,
                 scale_noise=0.2, label_noise=0.2, **kwargs):
        if dn_groups < 1 or not isinstance(dn_groups, int):
            raise ValueError("dn_groups must be a positive integer")
        if center_noise < 0 or not 0 <= scale_noise < 1 or not 0 <= label_noise <= 1:
            raise ValueError("Invalid denoising noise parameters")
        super().__init__(d=d, n_queries=n_queries, **kwargs)
        self.dn_groups = dn_groups
        self.center_noise, self.scale_noise, self.label_noise = center_noise, scale_noise, label_noise
        self.dn_box_embed = nn.Sequential(nn.Linear(4, d), nn.ReLU(), nn.Linear(d, d))
        self.dn_label_embed = nn.Embedding(C, d)

    def _denoising_queries(self, targets, device):
        batch, maximum = len(targets), max((len(t[0]) for t in targets), default=0)
        count = self.dn_groups * maximum
        # Each group reserves maximum slots per image; padding never enters attention or loss.
        clean_boxes = torch.zeros(batch, count, 4, device=device)
        clean_labels = torch.zeros(batch, count, dtype=torch.long, device=device)
        valid = torch.zeros(batch, count, dtype=torch.bool, device=device)
        for image, (labels, boxes) in enumerate(targets):
            n = len(labels)
            if boxes.shape != (n, 4):
                raise ValueError("Targets must contain labels (N,) and normalized cxcywh boxes (N, 4)")
            for group in range(self.dn_groups):
                slots = slice(group * maximum, group * maximum + n)
                clean_boxes[image, slots] = boxes.to(device)
                clean_labels[image, slots] = labels.to(device)
                valid[image, slots] = True
        noisy_boxes = clean_boxes.clone()
        noisy_boxes[..., :2] += (torch.rand_like(clean_boxes[..., :2]) * 2 - 1) * self.center_noise * clean_boxes[..., 2:]
        noisy_boxes[..., 2:] *= 1 + (torch.rand_like(clean_boxes[..., 2:]) * 2 - 1) * self.scale_noise
        noisy_boxes.clamp_(0, 1)
        noisy_labels = clean_labels.clone()
        flip = (torch.rand(batch, count, device=device) < self.label_noise) & valid
        # Choose a different object class on each flip (never the no-object class).
        if C > 1:
            offsets = torch.randint(1, C, (batch, count), device=device)
            noisy_labels[flip] = (noisy_labels[flip] + offsets[flip]) % C
        queries = self.dn_box_embed(noisy_boxes) + self.dn_label_embed(noisy_labels)
        return queries, {"valid": valid, "labels": clean_labels, "boxes": clean_boxes,
                         "max_objects": maximum}

    def denoising_forward(self, images, targets):
        # Eval and target-free calls follow exactly the original Q-query implementation.
        if not self.training or targets is None:
            return super().forward(images)
        targets = _targets(targets)
        if len(targets) != len(images):
            raise ValueError("One target entry is required per image")
        dn_queries, meta = self._denoising_queries(targets, images.device)
        q = len(self.queries)
        h = torch.cat((self.queries.expand(len(images), -1, -1), dn_queries), dim=1)
        # h: (B, Q + G*M, d); padding mask excludes absent objects as attention keys.
        mask = denoising_attention_mask(q, meta["max_objects"], self.dn_groups, images.device)
        padding = torch.cat((torch.zeros(len(images), q, dtype=torch.bool, device=images.device),
                             ~meta["valid"]), dim=1)
        matching, denoising = [], []
        for logits, boxes in self.decode(images, h, attention_mask=mask, padding_mask=padding):
            matching.append((logits[:, :q], boxes[:, :q]))
            denoising.append((logits[:, q:], boxes[:, q:]))
        return {"matching": matching, "denoising": denoising, "dn_meta": meta}


def build_model(d=128, n_queries=40, **kwargs):
    return DenoisingDETR(d=d, n_queries=n_queries, **kwargs)


def dn_forward(model, images, targets):
    return model.denoising_forward(images, targets)


def dn_loss(model_out, targets, *, dn_weight: float = 1.0):
    """Starter matching loss + dn_weight * direct DN loss at every layer.

    Normalize DN box losses by the number of valid repeated targets, so three
    groups provide three examples per object without tripling the loss weight.
    Padded slots are excluded from both classification and box supervision.
    """
    if not math.isfinite(dn_weight) or dn_weight < 0:
        raise ValueError("dn_weight must be finite and nonnegative")
    targets = _targets(targets)
    outputs = model_out["matching"] if isinstance(model_out, dict) else model_out
    if sum(len(t[0]) for t in targets):
        matching_loss = detr_loss(outputs, targets)
    else:
        # The starter divides by zero for an entirely empty batch; supervise background only.
        matching_loss = torch.stack([F.cross_entropy(logits.float().flatten(0, 1),
                            torch.full((logits.shape[0] * logits.shape[1],), C,
                                       dtype=torch.long, device=logits.device))
                            for logits, _ in outputs]).sum()
    # detr_loss initializes its accumulator with 0; narrow its inferred int | Tensor result.
    assert isinstance(matching_loss, torch.Tensor)
    dn_total = matching_loss.new_zeros(())
    if dn_weight > 0 and isinstance(model_out, dict):
        meta = model_out["dn_meta"]
        valid = meta["valid"]
        if valid.any():
            labels, true = meta["labels"][valid], meta["boxes"][valid].float()
            for logits, boxes in model_out["denoising"]:
                pred = boxes[valid].float()
                dn_total = dn_total + F.cross_entropy(logits[valid].float(), labels)
                dn_total = dn_total + 5 * F.l1_loss(pred, true, reduction="sum") / len(true)
                dn_total = dn_total + 2 * generalized_box_iou_loss(corners(pred), corners(true), reduction="mean")
    return matching_loss + dn_weight * dn_total, {"matching_loss": matching_loss.detach().item(),
                                      "dn_loss": dn_total.detach().item(),
                                      "weighted_dn_loss": (dn_weight * dn_total).detach().item()}


def make_assignment_flip_hook(probe_size=32):
    """Track which matching query owns each GT on a fixed, unaugmented train probe.

    Pass the same hook factory to baseline train_detr(on_epoch_end=...) for a
    comparable baseline curve. State resets for each newly constructed model/seed.
    """
    previous_model, previous = None, None
    probe = None

    @torch.no_grad()
    def on_epoch_end(epoch, model, entry):
        nonlocal previous_model, previous, probe
        if probe is None:
            from common import load_datasets
            images, _, targets, _ = load_datasets()
            probe = images[:probe_size], _targets(targets[:probe_size])
        if previous_model is None or previous_model() is not model:
            previous_model, previous = weakref.ref(model), None
        images, targets = probe
        was_training = model.training
        try:
            model.eval()
            logits, boxes = model(images)[-1]
            _image, query, obj = match(logits, boxes, targets)
            current = torch.full((sum(len(t[0]) for t in targets),), -1, device=logits.device)
            current[obj] = query
            metrics: dict[str, int | float] = {"assignment_probe_objects": current.numel()}
            if previous is not None:
                eligible = (previous >= 0) & (current >= 0)
                metrics["assignment_flip_rate"] = (float((current[eligible] != previous[eligible]).float().mean().item())
                                                    if eligible.any() else 0.0)
            previous = current
            return metrics
        finally:
            model.train(was_training)

    return on_epoch_end


def main(argv=None):
    from runner import run_variant_experiment

    from evaluation import detect
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dn-weight", type=float, default=1.0)
    args, remaining = parser.parse_known_args(argv)
    if not math.isfinite(args.dn_weight) or args.dn_weight < 0:
        parser.error("--dn-weight must be finite and nonnegative")
    # Weight zero is a true baseline: no extra parameters, DN tokens, or noise RNG draws.
    enabled = args.dn_weight > 0
    variant = VARIANT if args.dn_weight == 1 else f"{VARIANT}_weight{args.dn_weight}"
    run_variant_experiment(
        variant=variant, variant_label=f"{VARIANT_LABEL}, DN weight {args.dn_weight:g}",
        model_fn=build_model if enabled else TinyDETR,
        loss_fn=partial(dn_loss, dn_weight=args.dn_weight), detect_fn=detect,
        forward_fn=dn_forward if enabled else None,
        on_epoch_end=make_assignment_flip_hook(),
        config={**DEFAULT_CONFIG, "dn_weight": args.dn_weight}, argv=remaining,
    )


if __name__ == "__main__":
    main()

# %%
# %%
