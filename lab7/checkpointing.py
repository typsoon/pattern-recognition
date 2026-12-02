"""Drive checkpointing, history persistence, and cached run orchestration for Task 7."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
import logging
from pathlib import Path

import torch
import torch.nn as nn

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


def checkpoint_paths(output_dir: Path | str, variant: str, seed: int) -> dict:
    """Return canonical checkpoint, history, and summary paths for ``(variant, seed)``.

    Args:
        output_dir: Shared artifact directory.
        variant: Experiment variant identifier.
        seed: Random seed integer.

    Returns:
        Dictionary with ``ckpt``, ``history``, and ``summary`` ``Path`` values.
    """
    output_dir = Path(output_dir)
    stem = f"{variant}_seed{int(seed)}"
    return {
        "ckpt": output_dir / "checkpoints" / f"{stem}.pt",
        "history": output_dir / "checkpoints" / f"{stem}_history.json",
        "summary": summary_path(output_dir, variant, seed),
    }


def save_checkpoint(
    path: Path | str,
    model: nn.Module,
    *,
    variant: str,
    seed: int,
    config: dict | None = None,
    extra: dict | None = None,
) -> Path:
    """Save portable CPU weights and run metadata atomically.

    Args:
        path: Destination ``.pt`` checkpoint path.
        model: Trained PyTorch module.
        variant: Variant name stored inside checkpoint metadata.
        seed: Random seed stored inside checkpoint metadata.
        config: Optional hyperparameter dictionary.
        extra: Optional extra metadata keys merged into the saved dictionary.

    Returns:
        Resolved ``Path`` to the written checkpoint file.
    """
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


def load_checkpoint(
    path: Path | str,
    model_fn: Callable,
    *,
    map_location: torch.device | str = device,
) -> tuple:
    """Instantiate ``model_fn()``, load saved weights onto ``map_location``, and return metadata.

    Args:
        path: Path to an existing ``.pt`` checkpoint file.
        model_fn: Zero-argument callable constructing a matching model architecture.
        map_location: Target device where tensors are loaded.

    Returns:
        Tuple ``(model, metadata_dict)``.
    """
    # weights_only=False because checkpoints bundle plain metadata (variant, seed, config) with state_dict.
    saved = torch.load(Path(path), map_location=map_location, weights_only=False)
    model = model_fn().to(map_location)
    model.load_state_dict(saved["state_dict"])
    meta = {k: v for k, v in saved.items() if k != "state_dict"}
    return model, meta


def load_history(output_dir: Path | str, variant: str, seed: int) -> list | None:
    """Load saved per-epoch history JSON if present.

    Args:
        output_dir: Shared artifact directory.
        variant: Variant identifier.
        seed: Random seed integer.

    Returns:
        List of epoch metric dictionaries, or ``None`` if not saved yet.
    """
    path = checkpoint_paths(output_dir, variant, seed)["history"]
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_baseline_histories(
    output_dir: Path | str,
    seeds: tuple | list = (0, 1, 2),
    baseline_variant: str = "baseline",
) -> dict:
    """Load available saved baseline training histories keyed by seed.

    Args:
        output_dir: Shared artifact directory.
        seeds: Seed integers to check on disk.
        baseline_variant: Variant key used for the baseline run.

    Returns:
        Mapping ``{seed: history_list}`` for every seed whose history file exists.
    """
    histories = {}
    for seed in seeds:
        hist = load_history(output_dir, baseline_variant, seed)
        if hist:
            histories[int(seed)] = hist
    return histories


def _build_summary(
    *,
    variant: str,
    seed: int,
    epochs: int,
    train_time_sec: float,
    config: dict,
    timestamp: str,
    model: nn.Module,
    eval_fn: Callable | None,
) -> dict:
    """Construct and optionally evaluate a run's standard summary payload.

    Args:
        variant: Variant identifier.
        seed: Random seed integer.
        epochs: Completed epoch count.
        train_time_sec: Wall-clock training time in seconds.
        config: Variant hyperparameter dictionary.
        timestamp: ISO-8601 UTC timestamp string.
        model: Trained model evaluated if ``eval_fn`` is given.
        eval_fn: Optional callable returning standard evaluation metrics for ``model``.

    Returns:
        Standard summary dictionary ready for ``save_summary``.
    """
    summary = {
        "variant": variant,
        "seed": int(seed),
        "epochs": int(epochs),
        "train_time_sec": float(train_time_sec),
        "config": config,
        "timestamp": timestamp,
    }
    if eval_fn is not None:
        model.eval()
        summary.update(eval_fn(model))
    return summary


def _load_cached_run(
    output_dir: Path | str,
    paths: dict,
    *,
    variant: str,
    seed: int,
    model_fn: Callable,
    eval_fn: Callable | None,
    config: dict | None,
    note: str,
) -> tuple:
    """Restore a completed run from cached checkpoint/history files and backfill summary if needed.

    Args:
        output_dir: Shared artifact directory.
        paths: Path mapping returned by ``checkpoint_paths``.
        variant: Variant identifier.
        seed: Random seed integer.
        model_fn: Zero-argument callable constructing the model architecture.
        eval_fn: Optional evaluation suite callable used if the summary JSON is missing.
        config: Hyperparameter config recorded if regenerating a missing summary.
        note: CSV annotation note.

    Returns:
        Tuple ``(model, history, summary)``.
    """
    logging.info("Loading cached %s (seed=%s) from %s", variant, seed, paths["ckpt"])
    model, meta = load_checkpoint(paths["ckpt"], model_fn)
    history = json.loads(paths["history"].read_text(encoding="utf-8"))
    summary = load_summary(output_dir, variant, seed)

    # Only re-run evaluation on cached weights when the JSON summary was missing or interrupted.
    if summary is None:
        default_time = history[-1].get("elapsed_sec", 0.0) if history else 0.0
        summary = _build_summary(
            variant=variant,
            seed=seed,
            epochs=int(meta.get("epochs", len(history))),
            train_time_sec=float(meta.get("train_time_sec", default_time)),
            config=config or meta.get("config", {}),
            timestamp=meta.get("timestamp", datetime.now(timezone.utc).isoformat()),
            model=model,
            eval_fn=eval_fn,
        )
        save_summary(output_dir, summary)

    append_result(output_dir, summary, note=note or "cached")
    return model, history, summary


def train_or_load(
    output_dir: Path | str,
    *,
    variant: str,
    seed: int,
    model_fn: Callable,
    train_fn: Callable,
    eval_fn: Callable | None = None,
    config: dict | None = None,
    force_retrain: bool = False,
    note: str = "",
) -> tuple:
    """Return ``(model, history, summary)`` from Drive cache or by running ``train_fn()``.

    Ensures weights, per-epoch history, standard JSON summary, and ``results.csv``
    are saved atomically after training so Colab disconnects never lose finished work.

    Args:
        output_dir: Shared artifact directory.
        variant: Variant identifier.
        seed: Random seed integer.
        model_fn: Zero-argument callable returning an initialized model.
        train_fn: Zero-argument callable returning ``train_detr``'s result dictionary.
        eval_fn: Evaluation callable returning the standard summary metrics dictionary.
        config: Hyperparameter metadata saved in checkpoint and summary files.
        force_retrain: Ignore existing checkpoint/history files and train from scratch.
        note: Optional annotation passed to ``append_result``.

    Returns:
        Tuple ``(model, history, summary)``.
    """
    paths = checkpoint_paths(output_dir, variant, seed)
    has_cache = paths["ckpt"].is_file() and paths["history"].is_file()
    if not force_retrain and has_cache:
        return _load_cached_run(
            output_dir,
            paths,
            variant=variant,
            seed=seed,
            model_fn=model_fn,
            eval_fn=eval_fn,
            config=config,
            note=note,
        )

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

    summary = _build_summary(
        variant=variant,
        seed=seed,
        epochs=int(run["epochs"]),
        train_time_sec=float(run["train_time_sec"]),
        config=config or {},
        timestamp=datetime.now(timezone.utc).isoformat(),
        model=model,
        eval_fn=eval_fn,
    )
    save_summary(output_dir, summary)
    append_result(output_dir, summary, note=note or "trained")
    logging.info("Saved checkpoint and summary for %s (seed=%s)", variant, seed)
    return model, history, summary

