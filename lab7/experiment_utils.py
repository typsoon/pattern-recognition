"""CPU-safe reproducibility, Drive output paths, checkpointing, and summary I/O."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import logging
import os
from pathlib import Path
import random
import statistics

import numpy as np
import torch
import torch.nn as nn

DEFAULT_OUTPUT_DIR = Path("/content/drive/MyDrive/pr_task7")


def add_output_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_seeds: tuple = (0, 1, 2),
    default_epochs: int = 30,
) -> argparse.ArgumentParser:
    """Register standard CLI arguments shared across Task 7 scripts."""
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Artifact directory (defaults to shared Drive folder).",
    )
    parser.add_argument(
        "--no-drive-mount",
        action="store_true",
        help="Skip Colab Drive mounting; supply --output-dir for a local path.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(default_seeds),
        help="Random seeds to train/evaluate (default: 0 1 2).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=default_epochs,
        help=f"Training epochs per run (default: {default_epochs}; Part 2 max is 30).",
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Ignore existing checkpoints and retrain from scratch.",
    )
    return parser


def prepare_output_dir(output_dir: Path | str, *, mount_drive: bool = True) -> Path:
    """Mount Google Drive on Colab (unless disabled) and create artifact subfolders."""
    output_dir = Path(output_dir).expanduser()
    if mount_drive:
        try:
            from google.colab import drive
        except ImportError as error:
            raise RuntimeError(
                "Google Drive mounting requires Colab. Use --no-drive-mount "
                "and supply --output-dir locally."
            ) from error
        drive.mount("/content/drive", force_remount=False)
    elif output_dir == DEFAULT_OUTPUT_DIR:
        raise ValueError("Specify --output-dir when using --no-drive-mount.")

    for sub in ("checkpoints", "figures"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)
    return output_dir


def set_all_seeds(seed: int = 0) -> None:
    """Set Python, NumPy, and PyTorch/CUDA RNG seeds for reproducible runs."""
    seed = int(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Force deterministic cuDNN kernels so run differences come only from seed changes.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_json(path: Path | str, value: object) -> None:
    """Serialize ``value`` to pretty UTF-8 JSON, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_json(path: Path | str) -> dict | list | None:
    """Read a UTF-8 JSON file if it exists, or return ``None``."""
    resolved = Path(path)
    return json.loads(resolved.read_text(encoding="utf-8")) if resolved.is_file() else None


def load_all_summaries(output_dir: Path | str) -> dict:
    """Load all top-level ``*_seed*.json`` summaries grouped by variant and sorted by seed."""
    grouped = {}
    for path in sorted(Path(output_dir).glob("*_seed*.json")):
        data = load_json(path)
        if isinstance(data, dict) and data.get("variant"):
            grouped.setdefault(data["variant"], []).append(data)
    for rows in grouped.values():
        rows.sort(key=lambda item: int(item.get("seed", 0)))
    return grouped


def order_variants(variants: list | set | dict, baseline_key: str = "baseline") -> list:
    """Return variant names with ``baseline_key`` first (when present), then sorted."""
    keys = list(variants)
    ordered = [baseline_key] if baseline_key in keys else []
    ordered.extend(k for k in sorted(keys) if k != baseline_key)
    return ordered


def _mean_std(values: list) -> tuple:
    """Compute sample mean and standard deviation, returning ``0.0`` spread for <2 values."""
    vals = [float(v) for v in values]
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.stdev(vals)


def summarize_seeds(summaries: list) -> dict:
    """Compute multi-seed mean and sample standard deviation across summary dicts."""
    if not summaries:
        raise ValueError("Need at least one summary dict to aggregate.")
    return {
        "variant": summaries[0]["variant"],
        "seeds": [int(s["seed"]) for s in summaries],
        "n_seeds": len(summaries),
        "scattered_mAP": _mean_std([s["mAP_no_nms"]["scattered"] for s in summaries]),
        "flock_mAP": _mean_std([s["mAP_no_nms"]["flock"] for s in summaries]),
        "scattered_mAP_nms07": _mean_std([s["mAP_nms_07"]["scattered"] for s in summaries]),
        "flock_mAP_nms07": _mean_std([s["mAP_nms_07"]["flock"] for s in summaries]),
        "scattered_dup_rate": _mean_std([s["duplicate_rate_at_03"]["scattered"] for s in summaries]),
        "flock_dup_rate": _mean_std([s["duplicate_rate_at_03"]["flock"] for s in summaries]),
    }


def load_eval_model(
    output_dir: Path | str,
    variant: str,
    seed: int,
    model_fn: Callable,
    *,
    map_location: torch.device | str | None = None,
) -> nn.Module | None:
    """Load cached checkpoint weights in eval mode, or return ``None`` if missing."""
    ckpt_path = Path(output_dir) / "checkpoints" / f"{variant}_seed{int(seed)}.pt"
    if not ckpt_path.is_file():
        return None

    target_dev = map_location or ("cuda" if torch.cuda.is_available() else "cpu")
    # weights_only=False because checkpoints store plain metadata alongside state_dict.
    saved = torch.load(ckpt_path, map_location=target_dev, weights_only=False)
    model = model_fn().to(target_dev)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model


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
) -> tuple:
    """Return ``(model, history, summary)`` from checkpoint cache or a fresh ``train_fn()`` run."""
    out_dir = Path(output_dir)
    stem = f"{variant}_seed{int(seed)}"
    ckpt_path = out_dir / "checkpoints" / f"{stem}.pt"
    history_path = out_dir / "checkpoints" / f"{stem}_history.json"
    summary_path = out_dir / f"{stem}.json"

    if not force_retrain and ckpt_path.is_file() and history_path.is_file():
        logging.info("Loading cached %s (seed=%s) from %s", variant, seed, ckpt_path)
        model = load_eval_model(out_dir, variant, seed, model_fn)
        history = load_json(history_path)
        summary = load_json(summary_path)
        if summary is not None:
            return model, history, summary
        epochs = len(history)
        elapsed = float(history[-1].get("elapsed_sec", 0.0)) if history else 0.0
    else:
        run = train_fn()
        model, history = run["model"], run["history"]
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(
            {"variant": variant, "seed": int(seed), "config": config or {}, "state_dict": cpu_state},
            ckpt_path,
        )
        save_json(history_path, history)
        epochs, elapsed = int(run["epochs"]), float(run["train_time_sec"])

    summary = {
        "variant": variant,
        "seed": int(seed),
        "epochs": epochs,
        "train_time_sec": elapsed,
        "config": config or {},
    }
    if eval_fn is not None:
        model.eval()
        summary.update(eval_fn(model))
    save_json(summary_path, summary)
    logging.info("Saved summary for %s (seed=%s)", variant, seed)
    return model, history, summary
