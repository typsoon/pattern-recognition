"""Person A: training-only DN queries; inference retains the unchanged TinyDETR path.

Run: %run patch_a_dn.py --dn-weight 0.1
The shared runner reports duplicates at score 0.3 on scattered/flock scenes.
Use make_assignment_flip_hook() for either this model or a baseline training run
on the same fixed validation probe; epoch-one flip rate has no previous reference.
"""
from __future__ import annotations

import argparse
import math
from functools import partial

import torch
import torch.nn.functional as F
from loss import detr_loss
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
    """Use the same independent validation probe and tracker as Part 1."""
    from dn_diagnostics import AssignmentTracker, make_validation_probe
    images, objects, targets = make_validation_probe(probe_size)
    return AssignmentTracker(images, targets, objects=objects)


def run_dn_diagnostics(output_dir, *, variant=VARIANT, seed=0, model_fn=build_model,
                       test_sets=None, show=True):
    """Post-run DN/baseline comparisons, using the same artifact layout as B/C."""
    from pathlib import Path

    import matplotlib.pyplot as plt
    from dn_diagnostics import layer_diagnostics, load_assignment_trace

    from checkpointing import checkpoint_paths, load_checkpoint
    from common import load_datasets
    from experiment_utils import atomic_json_save
    from plots import VARIANT_COLORS, save_and_show

    output_dir = Path(output_dir)
    if test_sets is None:
        _, _, _, test_sets = load_datasets()
    payload: dict = {"variant": variant, "seed": seed, "methods": {}}
    for name, factory in ((variant, model_fn), ("baseline", TinyDETR)):
        checkpoint = checkpoint_paths(output_dir, name, seed)["ckpt"]
        if not checkpoint.is_file():
            if name == variant:
                raise FileNotFoundError(f"Missing Task A checkpoint for diagnostics: {checkpoint}")
            print(f"Baseline comparison unavailable: no checkpoint at {checkpoint}")
            continue
        model, _ = load_checkpoint(checkpoint, factory)
        trace = load_assignment_trace(output_dir, name, seed)
        payload["methods"][name] = {
            "layers": layer_diagnostics(model, test_sets),
            "assignment_curve": [{"epoch": r["epoch"], "flip_rate": r.get("flip_rate")} for r in trace],
        }
        del model
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    methods = payload["methods"]
    width = .35 if len(methods) > 1 else .6
    for index, (name, measurements) in enumerate(methods.items()):
        label = "Baseline" if name == "baseline" else variant
        color = VARIANT_COLORS["baseline" if name == "baseline" else VARIANT]
        curve = [r for r in measurements["assignment_curve"] if r["flip_rate"] is not None]
        if curve:
            axes[0].plot([r["epoch"] for r in curve], [r["flip_rate"] for r in curve], label=label, color=color)
        positions = [split + (index - (len(methods) - 1) / 2) * width for split in range(2)]
        for axis, key in zip(axes[1:], ("mAP", "duplicates_per_object")):
            axis.bar(positions, [measurements["layers"][split][-1][key] for split in ("scattered", "flock")],
                     width=width, label=label, color=color)
            axis.set_xticks([0, 1], ["Scattered", "Flock"])
        print(f"[{variant} DN diagnostics seed={seed}] {name}: "
              f"duplicates/object = {[measurements['layers'][s][-1]['duplicates_per_object'] for s in ('scattered', 'flock')]}")
    axes[0].set(xlabel="Epoch", ylabel="Assignment flip rate", ylim=(0, 1), title="Fixed validation probe")
    axes[1].set(ylabel="mAP@0.5 (%)", title="Fixed evaluate(), no NMS")
    axes[2].set(ylabel="Duplicates per GT object", title="Score >= 0.3, IoU >= 0.5")
    if not axes[0].lines:
        axes[0].text(.05, .5, "Epoch traces unavailable\nUse --force-retrain to record them", transform=axes[0].transAxes)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, 1.02), ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .9))
    path = output_dir / "figures" / f"{variant}_dn_diagnostics_seed{seed}.png"
    save_and_show(fig, path, show=show)
    atomic_json_save(output_dir / f"{variant}_dn_diagnostics_seed{seed}.json", payload)
    print(f"Saved {variant} DN diagnostic figure: {path}")
    return payload


def main(argv=None):
    from dn_diagnostics import make_assignment_tracker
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
        on_epoch_end_factory=partial(make_assignment_tracker, variant=variant),
        post_run_fn=lambda out_dir, run_args, test_sets: run_dn_diagnostics(
            out_dir, variant=variant, seed=run_args.seeds[0],
            model_fn=build_model if enabled else TinyDETR, test_sets=test_sets),
        config={**DEFAULT_CONFIG, "dn_weight": args.dn_weight}, argv=remaining,
    )


if __name__ == "__main__":
    main()
