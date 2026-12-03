"""Task 7 Part 1: measurements of query duplication, matching, attention and gradients.

Default: train/load the standard baseline through run_variant_experiment (seed 0),
then run checkpoint diagnostics through post_run_fn, like patches B and C. A fixed, newly generated probe
is used only for analysis, never for optimization. Existing baseline checkpoints
can be inspected without retraining with --analysis-only --baseline-dir DIR;
assignment histories cannot be reconstructed from a final checkpoint.

Optional controlled experiments: --long-epochs 90, --decoder-depths 3 6,
--background-weights 0.1 1.0, --compare-dn-weight 0.05. These do not change the
Part 2 training budget, baseline defaults, dataset generation or fixed evaluate().
"""
from __future__ import annotations

import argparse
import json
import math
import weakref
from functools import partial
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import box_convert, box_iou

from experiment_utils import (
    add_output_arguments,
    atomic_json_save,
    prepare_output_dir,
    tee_logs,
)
from plots import classify_detections, save_and_show


def make_validation_probe(size=32, seed=7307):
    """Generate independent analysis scenes; never feed these scenes to the optimizer."""
    from common import make_set, to_targets
    images, objects = make_set(["scattered", "flock"], size, seed=seed)
    return images, objects, to_targets(objects)


class AssignmentTracker:
    """Epoch callback recording a sparse Hungarian assignment matrix on a fixed probe."""

    def __init__(self, images, targets, *, path=None, probe_seed=7307, objects=None, gradient_images=8, no_object_weight=.1):
        self.images, self.targets = images, targets
        self.path = Path(path) if path is not None else None
        self.probe_seed = probe_seed
        self.objects, self.gradient_images = objects, gradient_images
        self.no_object_weight = no_object_weight
        self.records: list[dict] = []
        self.previous: torch.Tensor | None = None
        self.model_ref: weakref.ReferenceType[nn.Module] | None = None

    @torch.no_grad()
    def __call__(self, epoch, model, entry):
        from loss import match
        if self.model_ref is None or self.model_ref() is not model:
            self.model_ref, self.previous, self.records = weakref.ref(model), None, []
        was_training = model.training
        try:
            model.eval()
            logits, boxes = model(self.images)[-1]
            image, query, obj = match(logits, boxes, self.targets)
            count = sum(len(t[0]) for t in self.targets)
            current = torch.full((count,), -1, dtype=torch.long)
            current[obj.cpu()] = query.cpu()
            metrics: dict[str, int | float] = {"assignment_probe_objects": count,
                                               "assignment_matched_objects": len(obj)}
            record = {"epoch": epoch, "query_for_object": current.tolist(),
                      # Sparse matrix coordinates: row = (image, query), column = flattened GT object.
                      "sparse_assignment": torch.stack((image, query, obj), dim=1).cpu().tolist()}
            if self.previous is not None:
                eligible = (self.previous >= 0) & (current >= 0)
                flips = int((current[eligible] != self.previous[eligible]).sum())
                metrics["assignment_flip_rate"] = flips / max(int(eligible.sum()), 1)
                record.update(eligible_objects=int(eligible.sum()), flips=flips,
                              flip_rate=metrics["assignment_flip_rate"])
            if self.objects is not None and (epoch == 1 or epoch % 5 == 0):
                n = min(self.gradient_images, len(self.images))
                record["gradients"] = gradient_diagnostics(model, self.images[:n], self.targets[:n], self.objects[:n],
                                                             no_object_weight=self.no_object_weight)
            self.previous = current
            self.records.append(record)
            if self.path is not None:
                atomic_json_save(self.path, {"probe_seed": self.probe_seed, "probe_size": len(self.images),
                    "objects_per_image": [len(t[0]) for t in self.targets],
                    "n_queries": logits.shape[1], "records": self.records})
            return metrics
        finally:
            model.train(was_training)


@torch.no_grad()
def raw_predictions(model, images, batch_size=256):
    """Keep query IDs and all layer outputs; match detect()'s CUDA autocast policy."""
    was_training = model.training
    chunks: list[list] = []
    try:
        model.eval()
        for batch in images.split(batch_size):
            with torch.autocast(batch.device.type, dtype=torch.float16, enabled=batch.is_cuda):
                outputs = model(batch)
            if not chunks:
                chunks = [[] for _ in outputs]
            for layer, (logits, boxes) in enumerate(outputs):
                chunks[layer].append((logits.float().cpu(), boxes.float().cpu()))
        return [(torch.cat([x[0] for x in layer]), torch.cat([x[1] for x in layer])) for layer in chunks]
    finally:
        model.train(was_training)


def query_roles(logits, boxes, objects, min_score=0.3, iou_threshold=0.5, image_size=128):
    """Return per-query roles/GT identities using the same greedy rule as fixed AP."""
    scores, labels = logits.float().softmax(-1)[..., :-1].max(-1)
    det = {"boxes": box_convert(boxes.float(), "cxcywh", "xyxy") * image_size,
           "scores": scores, "labels": labels}
    info = classify_detections(det, objects, min_score=min_score, iou_threshold=iou_threshold)
    active = (scores >= min_score).nonzero().flatten()
    ordered = active[torch.argsort(scores[active], descending=True)]
    roles, object_ids = ["below_threshold"] * len(scores), [-1] * len(scores)
    true_boxes, true_labels = objects[0].cpu(), objects[1].cpu()
    for query, role in zip(ordered.tolist(), info["status"]):
        roles[query] = role
        if role in {"primary", "duplicate"}:
            same = (true_labels == labels[query]).nonzero().flatten()
            overlap = box_iou(det["boxes"][query:query + 1], true_boxes[same])[0]
            object_ids[query] = int(same[overlap.argmax()])
    return roles, object_ids


def query_diagnostics(logits, boxes, objects, *, min_score=0.3, iou_threshold=0.5, bins=16):
    """Empirical query positions, detection roles and pairs hitting the same GT object."""
    logits, boxes = logits.detach().float().cpu(), boxes.detach().float().cpu()
    n_images, n_queries = boxes.shape[:2]
    counts = {role: torch.zeros(n_queries, dtype=torch.long)
              for role in ("primary", "duplicate", "false_positive", "below_threshold")}
    cofire = torch.zeros(n_queries, n_queries, dtype=torch.long)
    occupancy = torch.zeros(n_queries, bins * bins)
    active_masks, associations = [], []
    for image in range(n_images):
        roles, ids = query_roles(logits[image], boxes[image], objects[image], min_score, iou_threshold)
        active = torch.tensor([role != "below_threshold" for role in roles])
        active_masks.append(active)
        associations.append(ids)
        for query, role in enumerate(roles):
            counts[role][query] += 1
            if active[query]:
                xy = (boxes[image, query, :2] * bins).long().clamp(0, bins - 1)
                occupancy[query, int(xy[1] * bins + xy[0])] += 1
        for obj in set(ids) - {-1}:
            queries = [q for q, object_id in enumerate(ids) if object_id == obj]
            for left, right in combinations(queries, 2):
                cofire[left, right] += 1
                cofire[right, left] += 1
    active_tensor = torch.stack(active_masks).float()
    coactive = active_tensor.T @ active_tensor
    occupancy /= occupancy.sum(-1, keepdim=True).clamp_min(1)
    # Overlap coefficient of empirical prediction-position distributions; not a receptive-field measurement.
    spatial_overlap = torch.minimum(occupancy[:, None], occupancy[None, :]).sum(-1)
    rows = [{"query": q, "mean_center": boxes[:, q, :2].mean(0).tolist(),
             "std_center": boxes[:, q, :2].std(0, correction=0).tolist(),
             **{role: int(values[q]) for role, values in counts.items()}} for q in range(n_queries)]
    pairs = [{"left": left, "right": right, "same_object_images": int(cofire[left, right]),
              "both_active_images": int(coactive[left, right]),
              "same_object_fraction_of_images": float(cofire[left, right]) / max(n_images, 1),
              "same_object_fraction_when_both_active": (float(cofire[left, right]) / float(coactive[left, right])
                                                       if coactive[left, right] > 0 else None),
              "position_distribution_overlap": float(spatial_overlap[left, right])}
             for left in range(n_queries) for right in range(left + 1, n_queries)]
    return {"n_images": n_images, "min_score": min_score, "iou_threshold": iou_threshold,
            "queries": rows, "pairs": sorted(pairs, key=lambda p: -p["same_object_images"]),
            "cofire_matrix": cofire.tolist(), "position_overlap_matrix": spatial_overlap.tolist(),
            "position_occupancy": occupancy.reshape(n_queries, bins, bins).tolist(),
            "object_for_query": associations}


def layer_diagnostics(model, test_sets, *, min_score=0.3):
    """Use unchanged detect/evaluate for each layer, plus per-object duplicate counts."""
    from evaluation import detect, duplicate_stats, evaluate
    results = {}
    for kind, (images, objects) in test_sets.items():
        layers = []
        for layer in range(len(model.decoder)):
            detections = detect(model, images, layer=layer)
            # Reuse detections, but calculate mAP through the fixed evaluate() unchanged.
            score = evaluate(model, detect=lambda _model, _images, cached=detections: cached,
                             test_sets={kind: (images, objects)})[kind]
            layers.append({"layer": layer + 1, "mAP": score,
                           **duplicate_stats(detections, objects, min_score=min_score)})
        results[kind] = layers
    return results


@torch.no_grad()
def attention_diagnostics(model, images, objects, *, min_score=0.3):
    """Measure attention entropy and shared image attention of duplicate query pairs.

    Capture actual MHA inputs, then recompute head-averaged weights with
    need_weights=True. Pairs are defined by the final-layer predictions;
    inference itself stays unchanged. Statistics describe attention, not causal
    proof of suppression or the direction of an optimizer update.
    """
    was_training = model.training
    captured, handles = {}, []
    for layer_index, layer in enumerate(model.decoder):
        for kind, module in (("self", layer.self_attn), ("cross", layer.multihead_attn)):
            def capture(_module, args, kwargs, key=(layer_index, kind)):
                captured[key] = (tuple(x.detach() for x in args[:3]), dict(kwargs))
            handles.append(module.register_forward_pre_hook(capture, with_kwargs=True))
    try:
        model.eval()
        logits, boxes = model(images)[-1]
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    roles = [query_roles(l.cpu(), b.cpu(), obj, min_score) for l, b, obj in zip(logits, boxes, objects)]
    pair_indices = [(image, left, right) for image, (_, ids) in enumerate(roles)
                    for left in range(len(ids)) for right in range(left + 1, len(ids))
                    if ids[left] >= 0 and ids[left] == ids[right]]
    results = []
    saved = {}
    # Dropout must remain disabled when recomputing attention weights.
    model.eval()
    try:
        for layer_index, layer in enumerate(model.decoder):
            weights = {}
            for kind, module in (("self", layer.self_attn), ("cross", layer.multihead_attn)):
                inputs, kwargs = captured[layer_index, kind]
                kwargs.update(need_weights=True, average_attn_weights=True)
                _, weight = module(*inputs, **kwargs)
                assert weight is not None
                weights[kind] = weight.float().cpu()
                saved[f"layer{layer_index + 1}_{kind}"] = weights[kind]
            entropy = {}
            for kind, weight in weights.items():
                entropy[kind] = float((-(weight * weight.clamp_min(1e-12).log()).sum(-1)).mean())
            pair_self, pair_cross = [], []
            for image, left, right in pair_indices:
                pair_self.append(float((weights["self"][image, left, right] + weights["self"][image, right, left]) / 2))
                pair_cross.append(float(F.cosine_similarity(weights["cross"][image, left],
                                                           weights["cross"][image, right], dim=0)))
            normalized = F.normalize(weights["cross"], dim=-1)
            similarities = normalized @ normalized.transpose(-1, -2)
            other_pairs = torch.triu(torch.ones_like(similarities, dtype=torch.bool), diagonal=1)
            for image, left, right in pair_indices:
                other_pairs[image, left, right] = False
            other_cosine = float(similarities[other_pairs].mean()) if other_pairs.any() else None
            results.append({"layer": layer_index + 1, "self_attention_entropy": entropy["self"],
                "cross_attention_entropy": entropy["cross"], "duplicate_pairs": len(pair_indices),
                "duplicate_pair_self_attention": sum(pair_self) / len(pair_self) if pair_self else None,
                "duplicate_pair_cross_attention_cosine": sum(pair_cross) / len(pair_cross) if pair_cross else None,
                "other_pair_cross_attention_cosine": other_cosine})
    finally:
        model.train(was_training)
    return results, saved


def gradient_diagnostics(model, images, targets, objects, *, no_object_weight=0.1, min_score=0.3):
    """Measure final-layer output gradients without touching parameter .grad or weights.

    Both weighted-sum and weighted-mean CE are measured: PyTorch's weighted mean
    changes the denominator, so its background gradient ratio is not simply 0.1.
    """
    from loss import detr_loss, match

    from common import C
    was_training = model.training
    try:
        model.eval()
        with torch.enable_grad():
            outputs = model(images)
            logits, boxes = outputs[-1]
            image, query, obj = match(logits, boxes, targets)
            labels = torch.cat([t[0] for t in targets])
            classes = torch.full(logits.shape[:2], C, dtype=torch.long, device=logits.device)
            classes[image, query] = labels[obj]
            matched = classes != C
            weights = torch.ones(C + 1, device=logits.device)
            weights[C] = no_object_weight
            ce = F.cross_entropy(logits.flatten(0, 1), classes.flatten(), reduction="none").reshape_as(classes)
            weighted_sum = (ce * weights[classes]).sum()
            grad_sum = torch.autograd.grad(weighted_sum, logits, retain_graph=True)[0]
            grad_plain_sum = torch.autograd.grad(ce.sum(), logits, retain_graph=True)[0]
            grad_mean = torch.autograd.grad(weighted_sum / weights[classes].sum(), logits, retain_graph=True)[0]
            grad_plain_mean = grad_plain_sum / classes.numel()
            total = detr_loss(outputs, targets, no_object_weight=no_object_weight)
            assert isinstance(total, torch.Tensor)
            class_grad, box_grad = torch.autograd.grad(total, (logits, boxes))
        duplicates = torch.zeros_like(matched)
        for i, (l, b, obj_boxes) in enumerate(zip(logits.detach().cpu(), boxes.detach().cpu(), objects)):
            roles, _ = query_roles(l, b, obj_boxes, min_score)
            duplicates[i] = torch.tensor([role == "duplicate" for role in roles], device=duplicates.device)
        groups = {}
        for name, mask in (("matched", matched), ("unmatched", ~matched),
                           ("unmatched_duplicates", duplicates & ~matched)):
            groups[name] = {"count": int(mask.sum()),
                "mean_class_logit_gradient_norm": float(class_grad[mask].norm(dim=-1).mean()) if mask.any() else None,
                "mean_box_gradient_norm": float(box_grad[mask].norm(dim=-1).mean()) if mask.any() else None,
                "mean_background_probability": float(logits.detach().softmax(-1)[..., C][mask].mean()) if mask.any() else None}
        norm_plain = grad_plain_sum[~matched].norm()
        return {"no_object_weight": no_object_weight, "groups": groups,
                "background_gradient_ratio_sum_reduction": float(grad_sum[~matched].norm() / norm_plain) if norm_plain > 0 else None,
                "background_gradient_ratio_mean_reduction": float(grad_mean[~matched].norm() / grad_plain_mean[~matched].norm()) if norm_plain > 0 else None,
                "measurement_mode": "eval-mode forward, gradients enabled; final-layer outputs; starter matching loss over all decoder layers; excludes DN reconstruction"}
    finally:
        model.train(was_training)


def scene_geometry(objects, stride=8):
    widths = torch.cat([boxes[:, 2:] - boxes[:, :2] for boxes, _ in objects]).float().flatten()
    return {"feature_stride_pixels": stride, "min_extent_pixels": float(widths.min()),
            "median_extent_pixels": float(widths.median()), "max_extent_pixels": float(widths.max()),
            "median_extent_feature_cells": float(widths.median()) / stride}


def plot_diagnostics(result, trace, directory, *, prefix="", show=False):
    """Save query maps, pair heatmaps, layer metrics, gradients, attention and flips."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    saved = []
    def finish(fig, name):
        path = directory / f"{prefix}{name}.png"
        save_and_show(fig, path, show=show)
        saved.append(str(path))

    query_data = result["query_analysis"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for q in query_data["queries"]:
        x, y = q["mean_center"]
        axes[0].errorbar(x, y, xerr=q["std_center"][0], yerr=q["std_center"][1], alpha=.3, color="gray")
        axes[0].text(x, y, str(q["query"]), fontsize=8, color="tab:blue")
    axes[0].set(xlim=(0, 1), ylim=(1, 0), xlabel="Normalized x", ylabel="Normalized y",
                title="Query mean centers ± standard deviation")
    for ax, key, title in zip(axes[1:], ("cofire_matrix", "position_overlap_matrix"),
                             ("Pairs hitting the same GT object", "Prediction-position distribution overlap")):
        im = ax.imshow(query_data[key], cmap="viridis")
        ax.set(title=title, xlabel="Query ID", ylabel="Query ID")
        fig.colorbar(im, ax=ax, shrink=.7)
    finish(fig, "queries_and_overlap")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for kind, layers in result["layers"].items():
        for ax, metric in zip(axes, ("mAP", "duplicates_per_object")):
            ax.plot([row["layer"] for row in layers], [row[metric] for row in layers], marker="o", label=kind)
            ax.set(xlabel="Decoder layer", ylabel=metric)
            ax.legend(); ax.grid(alpha=.2)
    finish(fig, "layers")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if trace:
        axes[0].plot([r["epoch"] for r in trace if "flip_rate" in r],
                     [r["flip_rate"] for r in trace if "flip_rate" in r], marker=".")
        assignments = torch.tensor([r["query_for_object"] for r in trace]).T
        axes[1].imshow(assignments, aspect="auto", interpolation="nearest", cmap="tab20")
        axes[1].set(xlabel="Recorded epoch index", ylabel="GT object", title="Assigned query IDs")
    else:
        axes[0].text(.1, .5, "No epoch trace: checkpoint-only analysis")
    axes[0].set(xlabel="Epoch", ylabel="Consecutive-epoch assignment flip rate", ylim=(0, 1))
    finish(fig, "assignments")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    attention = result["attention"]
    for key in ("self_attention_entropy", "cross_attention_entropy"):
        axes[0].plot([r["layer"] for r in attention], [r[key] for r in attention], marker="o", label=key)
    axes[0].legend(); axes[0].set(xlabel="Layer", ylabel="Attention entropy (nats)")
    groups = result["gradients"]["groups"]
    for name in groups:
        value = groups[name]["mean_class_logit_gradient_norm"]
        axes[1].bar(name, value or 0)
    axes[1].tick_params(axis="x", labelrotation=15)
    axes[1].set(ylabel="Mean classification logit gradient norm")
    finish(fig, "attention_and_gradients")
    return saved


def write_report(result, trace, path):
    """Write observations without asserting an unmeasured cause or extrapolation."""
    layers, gradients = result["layers"], result["gradients"]
    queries = sorted(result["query_analysis"]["queries"], key=lambda q: -q["duplicate"])
    lines = ["# Task 7 Part 1 measurements", "", f"Configuration: `{result['config']}`.", "",
             f"Fixed evaluate() returns: `{result['evaluate']}`.", "",
             "## Which queries duplicate objects?", "",
             "Highest duplicate counts at score >= 0.3 and class-aware IoU >= 0.5:", "",
             "| Query | Primary | Duplicate | False positive |", "|---|---:|---:|---:|"]
    lines += [f"| {q['query']} | {q['primary']} | {q['duplicate']} | {q['false_positive']} |" for q in queries[:10]]
    lines += ["", "Most frequent pairs firing on the same ground-truth object:", "",
              "| Queries | Same-object images | Fraction when both active | Position overlap |",
              "|---|---:|---:|---:|"]
    for pair in result["query_analysis"]["pairs"][:10]:
        rate = pair["same_object_fraction_when_both_active"]
        rate_text = f"{rate:.4f}" if rate is not None else "n/a"
        lines.append(f"| {pair['left']}, {pair['right']} | {pair['same_object_images']} | "
                     f"{rate_text} | {pair['position_distribution_overlap']:.4f} |")
    lines += ["", "Query center distributions and pair co-firing counts are in the saved diagnostic JSON and query/overlap figure.",
              "Position overlap measures empirical prediction locations, not receptive fields or causal attention effects.",
              "", "## Does a later decoder layer suppress duplicates?", "",
              "| Split | Layer | mAP | Duplicates/object | Recall at score 0.3 |", "|---|---:|---:|---:|---:|"]
    for kind, rows in layers.items():
        lines += [f"| {kind} | {r['layer']} | {r['mAP']} | {r['duplicates_per_object']:.4f} | "
                  f"{r['n_primary'] / max(r['n_objects'], 1):.4f} |" for r in rows]
    for kind, rows in layers.items():
        delta_dup = rows[-1]["duplicates_per_object"] - rows[0]["duplicates_per_object"]
        delta_map = rows[-1]["mAP"] - rows[0]["mAP"]
        lines += [f"{kind}: final minus first layer = {delta_map:+.2f} mAP and {delta_dup:+.4f} duplicates/object."]
    lines += ["", "A smaller duplicate count accompanied by lower recall is not automatically improved suppression.",
              "Layer progression is observational; the optional depth control tests a separate capacity hypothesis.",
              "", "## Matching stability and gradients", ""]
    if trace:
        rates = [r["flip_rate"] for r in trace if "flip_rate" in r]
        if rates:
            lines += [f"Consecutive-epoch flip rate: first measured {rates[0]:.4f}, final {rates[-1]:.4f}."]
        lines += ["The trace uses independent, fixed analysis scenes and records sparse assignment matrices for every epoch.",
                  "A falling flip rate can reflect learning-rate decay; it does not prove that assignments are correct."]
    else:
        lines += ["Epoch trace unavailable: final checkpoints cannot recover historical assignments. Run instrumented training."]
    lines += [f"Background CE gradient ratio before mean normalization: `{gradients['background_gradient_ratio_sum_reduction']}`.",
              f"After weighted-mean normalization: `{gradients['background_gradient_ratio_mean_reduction']}`.",
              f"Per-query gradient groups: `{gradients['groups']}`.",
              "The class weight weakens an individual background term; weighted-mean normalization also changes the denominator.",
              "Unmatched standard queries receive no direct box loss at the final output. Shared parameters and earlier self-attention can still receive gradients.",
              f"Attention measurements on the fixed probe: `{result['attention']}`.",
              "High cross-attention cosine for competing queries supports shared image attention, not a causal claim that attention creates duplicates.",
              "", "## Tiny model versus full DETR", "",
              f"Measured object extents and feature-map scale: `{result['geometry']}`.",
              "The tested model uses width 128, stride-8 image features and the recorded decoder depth and training duration.",
              "One-to-one matching and sparse direct box supervision are properties of the objective and can apply to larger DETR models.",
              "Measured duplicate frequencies, query locations, convergence speed and small-object performance are specific to this model and dataset.",
              "Longer training, deeper decoders and stronger background weighting are controlled by --long-epochs, --decoder-depths and --background-weights.",
              "They must be run before attributing the failure to training duration, capacity or background weighting.",
              "Even those controls do not reproduce full DETR: backbone, data, feature resolution and optimization differ."]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _experiment_specs(args):
    specs = []
    durations = [args.epochs] + ([args.long_epochs] if args.long_epochs is not None else [])
    for epochs in sorted(set(durations)):
        for depth in sorted(set(args.decoder_depths)):
            for weight in sorted(set(args.background_weights)):
                specs.append({"epochs": epochs, "decoder_depth": depth, "no_object_weight": weight, "dn_weight": None})
    if args.compare_dn_weight is not None:
        specs.append({"epochs": args.epochs, "decoder_depth": 3, "no_object_weight": .1, "dn_weight": args.compare_dn_weight})
    return specs


def assignment_path(output_dir, variant, seed):
    """Keep epoch traces beside the shared variant summaries."""
    return Path(output_dir) / f"{variant}_assignments_seed{seed}.json"


def make_assignment_tracker(output_dir, seed, *, variant="baseline", probe_size=32, probe_seed=7307,
                            gradient_images=8, no_object_weight=.1):
    """Factory used by the shared runner for independent per-seed epoch hooks."""
    images, objects, targets = make_validation_probe(probe_size, probe_seed)
    return AssignmentTracker(images, targets, objects=objects,
        path=assignment_path(output_dir, variant, seed), probe_seed=probe_seed,
        gradient_images=gradient_images, no_object_weight=no_object_weight)


def load_assignment_trace(output_dir, variant, seed, *, probe_seed=7307, probe_size=32):
    path = assignment_path(output_dir, variant, seed)
    if not path.is_file():
        print(f"No epoch trace for {variant}, seed {seed}: the cached checkpoint predates instrumentation. "
              "Use --force-retrain to record it; final weights cannot recover past assignments.")
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["probe_seed"] != probe_seed or payload.get("probe_size") != probe_size:
        print(f"Ignoring {path}: its validation probe differs from this analysis.")
        return []
    return payload["records"]


def run_diagnostics(output_dir: Path, args: argparse.Namespace, *, test_sets=None,
                    variant="baseline", model_fn=None, no_object_weight=.1, show=True) -> list:
    """Post-run analysis of standard checkpoints, following B/C's diagnostics contract.

    This function never trains a model or creates a separate checkpoint cache.
    Raw JSON/report files live at the output root; plots live in figures/.
    """
    from checkpointing import checkpoint_paths, load_checkpoint
    from common import load_datasets
    from evaluation import evaluate
    from experiment_utils import atomic_torch_save
    from network import TinyDETR

    output_dir = Path(output_dir)
    if test_sets is None:
        _, _, _, test_sets = load_datasets()
    model_fn = TinyDETR if model_fn is None else model_fn
    source = Path(args.baseline_dir or output_dir) if args.analysis_only else output_dir
    probe_images, probe_objects, probe_targets = make_validation_probe(args.probe_size, args.probe_seed)
    reports = []
    for seed in args.seeds:
        checkpoint = checkpoint_paths(source, variant, seed)["ckpt"]
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing {variant} checkpoint for Part 1 diagnostics: {checkpoint}")
        model, metadata = load_checkpoint(checkpoint, model_fn)
        config = {**metadata.get("config", {}), "variant": variant, "seed": seed,
                  "epochs": int(metadata.get("epochs", args.epochs)), "decoder_depth": len(model.decoder),
                  "no_object_weight": no_object_weight, "probe_seed": args.probe_seed,
                  "probe_size": args.probe_size, "source_checkpoint": str(checkpoint)}
        prefix = f"part1_{variant}_seed{seed}"
        trace = load_assignment_trace(source, variant, seed, probe_seed=args.probe_seed, probe_size=args.probe_size)
        if trace and len(trace) != config["epochs"]:
            print(f"Ignoring incomplete epoch trace for {variant}, seed {seed}.")
            trace = []
        raw = raw_predictions(model, test_sets["scattered"][0])[-1]
        attention, weights = attention_diagnostics(model, probe_images, probe_objects)
        atomic_torch_save(output_dir / f"{prefix}_attention.pt", weights)
        count = min(args.gradient_images, len(probe_images))
        result = {"config": config, "evaluate": evaluate(model, test_sets=test_sets),
                  "query_analysis": query_diagnostics(*raw, test_sets["scattered"][1]),
                  "layers": layer_diagnostics(model, test_sets), "attention": attention,
                  "gradients": gradient_diagnostics(model, probe_images[:count], probe_targets[:count],
                                                    probe_objects[:count], no_object_weight=no_object_weight),
                  "geometry": {kind: scene_geometry(objects) for kind, (_, objects) in test_sets.items()},
                  "assignment_trace_file": str(assignment_path(source, variant, seed)) if trace else None}
        result["figures"] = plot_diagnostics(result, trace, output_dir / "figures", prefix=f"{prefix}_", show=show)
        atomic_json_save(output_dir / f"{prefix}_diagnostics.json", result)
        write_report(result, trace, output_dir / f"{prefix}_report.md")
        reports.append(result)
        print(f"[{variant} Part 1 diagnostics seed={seed}] evaluate() = {result['evaluate']}; "
              f"report: {output_dir / f'{prefix}_report.md'}", flush=True)
        del model
    return reports


def save_comparison(output_dir, reports, *, show=True):
    """Compare measurements from shared-runner controls without another result schema."""
    rows = [{"config": r["config"], "evaluate": r["evaluate"], "layers": r["layers"],
             "assignment_trace_file": r["assignment_trace_file"]} for r in reports]
    atomic_json_save(Path(output_dir) / "part1_comparison.json", rows)
    fig, axis = plt.subplots(figsize=(9, 4))
    curves = 0
    lines = ["# Part 1 control comparisons", "", "All mAP values are returned by fixed evaluate(), without NMS.", "",
             "| Variant | Seed | Epochs | Layers | Scattered | Flock |", "|---|---|---|---|---|---|"]
    for row in rows:
        c, scores = row["config"], row["evaluate"]
        lines.append(f"| {c['variant']} | {c['seed']} | {c['epochs']} | {c['decoder_depth']} | {scores['scattered']} | {scores['flock']} |")
        if row["assignment_trace_file"] is not None:
            trace = json.loads(Path(row["assignment_trace_file"]).read_text(encoding="utf-8"))["records"]
            trace = [r for r in trace if "flip_rate" in r]
            if trace:
                axis.plot([r["epoch"] for r in trace], [r["flip_rate"] for r in trace], label=f"{c['variant']}, seed {c['seed']}")
                curves += 1
    if curves:
        axis.set(xlabel="Epoch", ylabel="Assignment flip rate", ylim=(0, 1), title="Same fixed validation probe across controls")
        axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
        save_and_show(fig, Path(output_dir) / "figures" / "part1_assignment_comparison.png", show=show)
    else:
        plt.close(fig)
    lines += ["", "Compare configurations that differ in one setting at a time and use the same seed. These controls do not establish full-DETR behavior."]
    (Path(output_dir) / "part1_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validate_args(args):
    if not 1 <= args.epochs <= 30 or (args.long_epochs is not None and args.long_epochs <= args.epochs):
        raise ValueError("--epochs must be 1..30; --long-epochs must exceed --epochs (Part 1 only)")
    if (args.probe_size < 1 or args.gradient_images < 1 or not args.decoder_depths
            or not args.background_weights or not args.seeds or any(d < 1 for d in args.decoder_depths)
            or any(not math.isfinite(w) or w <= 0 for w in args.background_weights)):
        raise ValueError("Probe sizes, decoder depths and background weights must be positive and finite")
    if args.compare_dn_weight is not None and (not math.isfinite(args.compare_dn_weight) or args.compare_dn_weight <= 0):
        raise ValueError("--compare-dn-weight must be positive and finite")
    if args.analysis_only and (args.long_epochs is not None or args.decoder_depths != [3]
                              or args.background_weights != [.1] or args.compare_dn_weight is not None):
        raise ValueError("--analysis-only reads standard baseline checkpoints; controls require instrumented training")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_output_arguments(parser, default_seeds=(0,))
    parser.add_argument("--analysis-only", action="store_true", help="Inspect existing baseline checkpoints without training; no recovered epoch history")
    parser.add_argument("--baseline-dir", type=Path, help="Baseline artifact root for --analysis-only; defaults to --output-dir")
    parser.add_argument("--probe-size", type=int, default=32)
    parser.add_argument("--probe-seed", type=int, default=7307)
    parser.add_argument("--gradient-images", type=int, default=8)
    parser.add_argument("--decoder-depths", type=int, nargs="+", default=[3])
    parser.add_argument("--background-weights", type=float, nargs="+", default=[.1])
    parser.add_argument("--long-epochs", type=int, help="Optional longer baseline control, e.g. 90 epochs; Part 1 only")
    parser.add_argument("--compare-dn-weight", type=float, help="Also train a DN comparison on the same fixed probe")
    args = parser.parse_args(argv)
    _validate_args(args)
    if args.analysis_only:
        output_dir = prepare_output_dir(args.output_dir, mount_drive=not args.no_drive_mount)
        with tee_logs(output_dir / "logs" / "part1_diagnostics.log"):
            reports = run_diagnostics(output_dir, args)
            save_comparison(output_dir, reports)
        return

    from loss import detr_loss
    from runner import run_variant_experiment

    from network import TinyDETR

    reports = []
    for spec in _experiment_specs(args):
        epochs, depth, background = spec["epochs"], spec["decoder_depth"], spec["no_object_weight"]
        variant = ("baseline" if epochs == 30 and depth == 3 and background == .1 else
                   f"part1_baseline_e{epochs}_depth{depth}_bg{background}")
        model_fn = partial(TinyDETR, n_decoder=depth)
        loss_fn, forward_fn = partial(detr_loss, no_object_weight=background), None
        if spec["dn_weight"] is not None:
            from patch_a_dn import build_model, dn_forward, dn_loss
            variant = "patch_a_dn" if spec["dn_weight"] == 1 else f"patch_a_dn_weight{spec['dn_weight']}"
            model_fn = build_model
            loss_fn, forward_fn = partial(dn_loss, dn_weight=spec["dn_weight"]), dn_forward
        standard_args = ["--output-dir", str(args.output_dir), "--epochs", str(epochs),
                         "--seeds", *map(str, args.seeds)]
        if args.no_drive_mount:
            standard_args.append("--no-drive-mount")
        if args.force_retrain:
            standard_args.append("--force-retrain")
        def post_run(output_dir, _shared_args, test_sets, method=variant, factory=model_fn, bg=background):
            reports.extend(run_diagnostics(output_dir, args, test_sets=test_sets,
                                           variant=method, model_fn=factory, no_object_weight=bg))
        run_variant_experiment(
            variant=variant, variant_label=f"Part 1: {variant}", model_fn=model_fn,
            loss_fn=loss_fn, forward_fn=forward_fn,
            on_epoch_end_factory=partial(make_assignment_tracker, variant=variant,
                probe_size=args.probe_size, probe_seed=args.probe_seed,
                gradient_images=args.gradient_images, no_object_weight=background),
            post_run_fn=post_run, config={**spec, "d": 128, "n_queries": 40, "n_decoder": depth},
            train_kwargs={"allow_long_part1": epochs > 30}, argv=standard_args,
            is_baseline=variant == "baseline",
        )
    save_comparison(Path(args.output_dir).expanduser(), reports)


if __name__ == "__main__":
    main()
