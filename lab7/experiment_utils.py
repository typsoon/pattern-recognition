"""CPU-safe reproducibility, Drive output paths, logging, checkpointing, and summary I/O."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import random
import statistics
import sys

import numpy as np
import torch
import torch.nn as nn

DEFAULT_OUTPUT_DIR = Path("/content/drive/MyDrive/pr_task7")
REQUIRED_SUMMARY_KEYS = (
    "variant",
    "seed",
    "epochs",
    "train_time_sec",
    "mAP_no_nms",
    "mAP_nms_07",
    "duplicate_rate_at_03",
    "layer_mAP_no_nms",
)


def add_output_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_seeds: tuple = (0, 1, 2),
    default_epochs: int = 30,
) -> argparse.ArgumentParser:
    """Register standard CLI arguments shared by all Task 7 experiment scripts."""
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
    """Mount Google Drive on Colab (unless disabled) and ensure artifact subdirectories exist."""
    output_dir = Path(output_dir).expanduser()
    if mount_drive:
        try:
            from google.colab import drive
        except ImportError as error:
            raise RuntimeError(
                "Google Drive mounting requires Colab. Use --no-drive-mount "
                "and supply --output-dir when running locally."
            ) from error
        drive.mount("/content/drive", force_remount=False)
    elif output_dir == DEFAULT_OUTPUT_DIR:
        raise ValueError("Specify --output-dir when using --no-drive-mount.")

    for sub in ("checkpoints", "figures", "logs"):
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
        # Lock cuDNN to deterministic kernels so variance reflects only intentional seed changes.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class _TeeStream:
    """Duplicate writes to the original stdout stream and an open log file."""

    def __init__(self, primary: object, log_stream: object) -> None:
        self._primary = primary
        self._log_stream = log_stream

    def write(self, data: str) -> int:
        self._primary.write(data)
        self._log_stream.write(data)
        return len(data)

    def flush(self) -> None:
        self._primary.flush()
        self._log_stream.flush()

    def __getattr__(self, name: str) -> object:
        return getattr(self._primary, name)


@contextmanager
def tee_logs(log_path: Path | str) -> Iterator:
    """Mirror stdout to both the notebook/terminal output and ``log_path``."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    with log_path.open("a", encoding="utf-8") as log_stream:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        log_stream.write(f"\n===== Run started: {stamp} =====\n")
        log_stream.flush()
        # Temporarily tee sys.stdout so Colab outputs persist to Drive across disconnects.
        sys.stdout = _TeeStream(original_stdout, log_stream)
        try:
            yield log_path
        finally:
            sys.stdout.flush()
            sys.stdout = original_stdout


def _atomic_write(path: Path | str, writer: Callable) -> None:
    """Write via a sibling temp file and atomically replace ``path`` on success."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    try:
        writer(tmp)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_torch_save(path: Path | str, value: object) -> None:
    """Write a PyTorch payload atomically via a temporary file in the same directory."""
    _atomic_write(path, lambda p: torch.save(value, p))


def atomic_json_save(path: Path | str, value: object) -> None:
    """Write JSON atomically so partial writes never corrupt Drive state."""
    def _dump(tmp: Path) -> None:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    _atomic_write(path, _dump)


def load_json(path: Path | str) -> dict | list | None:
    """Load a UTF-8 JSON file if it exists, otherwise return ``None``."""
    resolved = Path(path)
    return json.loads(resolved.read_text(encoding="utf-8")) if resolved.is_file() else None


def save_summary(output_dir: Path | str, summary: dict) -> Path:
    """Validate required schema keys and save ``{variant}_seed{seed}.json`` atomically."""
    missing = [key for key in REQUIRED_SUMMARY_KEYS if key not in summary]
    if missing:
        raise ValueError(f"Summary missing required keys {missing}; got {sorted(summary)}")
    for split_key in ("mAP_no_nms", "mAP_nms_07", "duplicate_rate_at_03"):
        val = summary[split_key]
        if not isinstance(val, dict) or not {"scattered", "flock"}.issubset(val):
            raise ValueError(f"Summary['{split_key}'] must contain 'scattered' and 'flock' keys.")

    path = Path(output_dir) / f"{summary['variant']}_seed{int(summary['seed'])}.json"
    atomic_json_save(path, summary)
    return path


def load_all_summaries(output_dir: Path | str) -> dict:
    """Load all top-level ``*_seed*.json`` summaries grouped by variant and sorted by seed."""
    grouped = {}
    for path in sorted(Path(output_dir).glob("*_seed*.json")):
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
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

    layer_stats = {}
    for split in ("scattered", "flock"):
        per_seed = [
            layers[split]
            for s in summaries
            if isinstance((layers := s.get("layer_mAP_no_nms")), dict) and split in layers
        ]
        if per_seed:
            n_layers = min(len(row) for row in per_seed)
            layer_stats[split] = [_mean_std([row[i] for row in per_seed]) for i in range(n_layers)]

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
        "train_time_sec": _mean_std([s.get("train_time_sec", 0.0) for s in summaries]),
        "layer_mAP_no_nms": layer_stats,
    }


def _resolve_device(map_location: torch.device | str | None) -> torch.device | str:
    """Default to CUDA when available so CPU-only summary/plot utilities stay import-safe."""
    if map_location is not None:
        return map_location
    return "cuda" if torch.cuda.is_available() else "cpu"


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

    target_dev = _resolve_device(map_location)
    # weights_only=False because checkpoints bundle plain metadata (variant, seed, config) with state_dict.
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
    """Return ``(model, history, summary)`` from Drive cache or by running ``train_fn()``."""
    out_dir = Path(output_dir)
    stem = f"{variant}_seed{int(seed)}"
    ckpt_path = out_dir / "checkpoints" / f"{stem}.pt"
    history_path = out_dir / "checkpoints" / f"{stem}_history.json"
    summary_file = out_dir / f"{stem}.json"

    if not force_retrain and ckpt_path.is_file() and history_path.is_file():
        logging.info("Loading cached %s (seed=%s) from %s", variant, seed, ckpt_path)
        target_dev = _resolve_device(None)
        # weights_only=False because checkpoints store plain metadata alongside state_dict.
        saved = torch.load(ckpt_path, map_location=target_dev, weights_only=False)
        model = model_fn().to(target_dev)
        model.load_state_dict(saved["state_dict"])
        history = json.loads(history_path.read_text(encoding="utf-8"))
        summary = load_json(summary_file)
        if summary is None:
            default_time = history[-1].get("elapsed_sec", 0.0) if history else 0.0
            summary = {
                "variant": variant,
                "seed": int(seed),
                "epochs": int(saved.get("epochs", len(history))),
                "train_time_sec": float(saved.get("train_time_sec", default_time)),
                "config": config or saved.get("config", {}),
                "timestamp": saved.get("timestamp", datetime.now(timezone.utc).isoformat()),
            }
            if eval_fn is not None:
                model.eval()
                summary.update(eval_fn(model))
            save_summary(out_dir, summary)
        return model, history, summary

    run = train_fn()
    model, history = run["model"], run["history"]
    timestamp = datetime.now(timezone.utc).isoformat()
    payload = {
        "variant": variant,
        "seed": int(seed),
        "config": config or {},
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "timestamp": timestamp,
        "epochs": int(run["epochs"]),
        "train_time_sec": float(run["train_time_sec"]),
    }
    atomic_torch_save(ckpt_path, payload)
    atomic_json_save(history_path, history)

    summary = {
        "variant": variant,
        "seed": int(seed),
        "epochs": int(run["epochs"]),
        "train_time_sec": float(run["train_time_sec"]),
        "config": config or {},
        "timestamp": timestamp,
    }
    if eval_fn is not None:
        model.eval()
        summary.update(eval_fn(model))
    save_summary(out_dir, summary)
    logging.info("Saved checkpoint and summary for %s (seed=%s)", variant, seed)
    return model, history, summary
