"""Drive checkpointing, history persistence, and cached run orchestration for Task 7."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import torch

from common import device
from experiment_utils import (
    append_result,
    atomic_json_save,
    atomic_torch_save,
    cpu_state_dict,
    load_summary,
    save_summary,
    summary_path,
)


def checkpoint_paths(output_dir, variant, seed):
    """Return canonical checkpoint, history, and summary paths for `(variant, seed)`."""
    output_dir = Path(output_dir)
    stem = f"{variant}_seed{int(seed)}"
    return {
        "ckpt": output_dir / "checkpoints" / f"{stem}.pt",
        "history": output_dir / "checkpoints" / f"{stem}_history.json",
        "summary": summary_path(output_dir, variant, seed),
    }


def save_checkpoint(path, model, *, variant, seed, config=None, extra=None):
    """Save portable CPU weights and run metadata atomically."""
    payload = {
        "variant": variant,
        "seed": int(seed),
        "config": config or {},
        "state_dict": cpu_state_dict(model),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        payload.update(extra)
    atomic_torch_save(path, payload)
    return Path(path)


def load_checkpoint(path, model_fn, *, map_location=device):
    """Instantiate `model_fn()`, load saved weights onto `map_location`, and return `(model, meta)`."""
    # weights_only=False because checkpoints bundle plain metadata (variant, seed, config) with state_dict.
    saved = torch.load(Path(path), map_location=map_location, weights_only=False)
    model = model_fn().to(map_location)
    model.load_state_dict(saved["state_dict"])
    meta = {k: v for k, v in saved.items() if k != "state_dict"}
    return model, meta


def load_history(output_dir, variant, seed):
    """Load saved per-epoch history JSON if present, else return None."""
    path = checkpoint_paths(output_dir, variant, seed)["history"]
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_baseline_histories(output_dir, seeds=(0, 1, 2), baseline_variant="baseline"):
    """Load available saved baseline training histories keyed by seed."""
    histories = {}
    for seed in seeds:
        hist = load_history(output_dir, baseline_variant, seed)
        if hist:
            histories[int(seed)] = hist
    return histories


def train_or_load(
    output_dir,
    *,
    variant,
    seed,
    model_fn,
    train_fn,
    eval_fn=None,
    config=None,
    force_retrain=False,
    note="",
):
    """Return `(model, history, summary)` from Drive cache or by running `train_fn()`.

    Ensures weights, per-epoch history, standard JSON summary, and `results.csv`
    are saved atomically after training so Colab disconnects never lose finished work.
    """
    paths = checkpoint_paths(output_dir, variant, seed)

    if not force_retrain and paths["ckpt"].is_file() and paths["history"].is_file():
        logging.info("Loading cached %s (seed=%s) from %s", variant, seed, paths["ckpt"])
        model, meta = load_checkpoint(paths["ckpt"], model_fn)
        history = json.loads(paths["history"].read_text(encoding="utf-8"))
        summary = load_summary(output_dir, variant, seed)
        # Only re-run test evaluation on cached weights when the JSON summary was missing or interrupted.
        if summary is None:
            summary = {
                "variant": variant,
                "seed": int(seed),
                "epochs": int(meta.get("epochs", len(history))),
                "train_time_sec": float(meta.get("train_time_sec", history[-1].get("elapsed_sec", 0.0) if history else 0.0)),
                "config": config or meta.get("config", {}),
                "timestamp": meta.get("timestamp", datetime.now(timezone.utc).isoformat()),
            }
            if eval_fn is not None:
                model.eval()
                summary.update(eval_fn(model))
            save_summary(output_dir, summary)
        append_result(output_dir, summary, note=note or "cached")
        return model, history, summary

    run = train_fn()
    model = run["model"]
    history = run["history"]
    save_checkpoint(
        paths["ckpt"],
        model,
        variant=variant,
        seed=seed,
        config=config,
        extra={
            "epochs": int(run["epochs"]),
            "train_time_sec": float(run["train_time_sec"]),
        },
    )
    atomic_json_save(paths["history"], history)

    summary = {
        "variant": variant,
        "seed": int(seed),
        "epochs": int(run["epochs"]),
        "train_time_sec": float(run["train_time_sec"]),
        "config": config or {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if eval_fn is not None:
        model.eval()
        summary.update(eval_fn(model))
    save_summary(output_dir, summary)
    append_result(output_dir, summary, note=note or "trained")
    logging.info("Saved checkpoint and summary for %s (seed=%s)", variant, seed)
    return model, history, summary

