"""Select DN weight using only a held-out subset of the starter training set.

Example (three 30-epoch runs on seed 0):
    python3 sweep_dn_weight.py --no-drive-mount --output-dir /tmp/outs

Weight zero uses ordinary TinyDETR with no DN queries. Nonzero weights use the
same DN implementation, varying only its loss multiplier. Selection maximizes
mean no-NMS validation mAP across scattered/flock and the requested seeds.
Final test-set evaluation is a separate, from-scratch full-training-set run.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from functools import partial

import torch

from experiment_utils import (
    add_output_arguments,
    atomic_json_save,
    prepare_output_dir,
    tee_logs,
)


def split_training_indices(size: int, val_size: int, split_seed: int) -> tuple[list[int], dict[str, list[int]]]:
    """Split alternating scattered/flock training scenes, with half the holdout from each."""
    if size % 2 or val_size % 2 or not 2 <= val_size <= size - 2:
        raise ValueError("Training size and val_size must be even; val_size must be between 2 and size - 2")
    generator = torch.Generator().manual_seed(split_seed)
    train, validation = [], {}
    for parity, kind in enumerate(("scattered", "flock")):
        indices = torch.arange(parity, size, 2)
        indices = indices[torch.randperm(len(indices), generator=generator)].tolist()
        validation[kind] = indices[:val_size // 2]
        train.extend(indices[val_size // 2:])
    order = torch.randperm(len(train), generator=generator).tolist()
    return [train[i] for i in order], validation


def select_weight(rows: list[dict], weights: list[float]) -> tuple[float, list[dict]]:
    """Aggregate over seeds, then select highest validation mean; ties favor smaller weights."""
    table = []
    for weight in weights:
        candidate = [r for r in rows if r["config"]["dn_weight"] == weight]
        per_split = {kind: statistics.mean(r["validation_mAP"][kind] for r in candidate)
                     for kind in ("scattered", "flock")}
        table.append({"dn_weight": weight, "validation_mAP": per_split,
                      "validation_mean_mAP": statistics.mean(per_split.values())})
    best = max(table, key=lambda row: (row["validation_mean_mAP"], -row["dn_weight"]))
    return best["dn_weight"], table


def run_sweep(args: argparse.Namespace) -> dict:
    from patch_a_dn import DEFAULT_CONFIG, build_model, dn_forward, dn_loss

    from checkpointing import save_checkpoint
    from common import load_datasets
    from evaluation import evaluate
    from network import TinyDETR
    from training import train_detr

    if not 1 <= args.epochs <= 30:
        raise ValueError("--epochs must be between 1 and 30")
    if any(not math.isfinite(w) or w < 0 for w in args.weights):
        raise ValueError("--weights must be finite and nonnegative")
    weights = sorted(set(args.weights))
    seeds = sorted(set(args.seeds))
    if not weights or not seeds:
        raise ValueError("At least one weight and seed is required")

    output_dir = prepare_output_dir(args.output_dir, mount_drive=not args.no_drive_mount) / "dn_weight_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)
    with tee_logs(output_dir / "sweep.log"):
        # The loader also returns test sets; selection deliberately never passes them to evaluate().
        images, objects, targets, _ = load_datasets()
        train_ids, val_ids = split_training_indices(len(images), args.val_size, args.split_seed)
        validation = {kind: (images[ids], [objects[i] for i in ids]) for kind, ids in val_ids.items()}
        train_images, train_targets = images[train_ids], [targets[i] for i in train_ids]
        split_config = {"dataset_size": len(images), "val_size": args.val_size, "split_seed": args.split_seed}
        split_path = output_dir / "split.json"
        split_manifest = {**split_config, "train_indices": train_ids, "validation_indices": val_ids}
        if (split_path.is_file() and not args.force_retrain
                and json.loads(split_path.read_text(encoding="utf-8")) != split_manifest):
            raise ValueError("Cached split differs; use a new output directory or --force-retrain")
        atomic_json_save(split_path, split_manifest)
        rows = []
        for weight in weights:
            for seed in seeds:
                stem = f"dn_weight{weight}_seed{seed}"
                result_path, checkpoint_path = output_dir / f"{stem}.json", output_dir / f"{stem}.pt"
                config = {**DEFAULT_CONFIG, **split_config, "dn_weight": weight,
                          "seed": seed, "epochs": args.epochs, "sweep_version": 1}
                if result_path.is_file() and checkpoint_path.is_file() and not args.force_retrain:
                    row = json.loads(result_path.read_text(encoding="utf-8"))
                    if row["config"] != config:
                        raise ValueError(f"Cached settings differ for {stem}; use a new output directory or --force-retrain")
                    print(f"Loaded {stem}: validation {row['validation_mAP']}", flush=True)
                else:
                    enabled = weight > 0
                    run = train_detr(
                        train_images=train_images, train_targets=train_targets,
                        model_fn=build_model if enabled else TinyDETR,
                        forward_fn=dn_forward if enabled else None,
                        loss_fn=partial(dn_loss, dn_weight=weight),
                        epochs=args.epochs, seed=seed, label=f"DN weight {weight:g}",
                    )
                    # No NMS: evaluate() uses its unchanged default detect().
                    scores = evaluate(run["model"], test_sets=validation)
                    row = {"config": config, "validation_mAP": scores,
                           "validation_mean_mAP": statistics.mean(scores.values()),
                           "train_time_sec": run["train_time_sec"], "history": run["history"]}
                    save_checkpoint(checkpoint_path, run["model"], variant="patch_a_dn_weight_sweep",
                                    seed=seed, config=config,
                                    extra={"epochs": args.epochs, "train_time_sec": run["train_time_sec"]})
                    atomic_json_save(result_path, row)
                    print(f"{stem}: validation {scores}, mean {row['validation_mean_mAP']:.2f}", flush=True)
                    del run  # Release this model before constructing the next candidate.
                rows.append(row)
        best, table = select_weight(rows, weights)
        selected = {"dn_weight": best, "selection_metric": "mean no-NMS validation mAP across scene types and seeds",
                    "seeds": seeds, "epochs": args.epochs, "split": split_config, "candidates": table}
        atomic_json_save(output_dir / "selected.json", selected)
        print("\nDN weight | validation scattered | validation flock | mean")
        for row in table:
            print(f"{row['dn_weight']:9g} | {row['validation_mAP']['scattered']:20.2f} | "
                  f"{row['validation_mAP']['flock']:16.2f} | {row['validation_mean_mAP']:.2f}")
        print(f"Selected DN weight: {best:g}; saved to {output_dir / 'selected.json'}")
        print(f"Next, train from scratch on all starter training images using patch_a_dn.py --dn-weight {best:g}.")
        return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_arguments(parser, default_seeds=(0,))
    parser.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.1, 1.0])
    parser.add_argument("--val-size", type=int, default=600, help="Even number of held-out training images (default: 600)")
    parser.add_argument("--split-seed", type=int, default=2026)
    run_sweep(parser.parse_args(argv))


if __name__ == "__main__":
    main()
