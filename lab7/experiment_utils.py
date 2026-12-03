"""CPU-safe reproducibility, Drive output paths, logging, and summary I/O for Task 7."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

DEFAULT_OUTPUT_DIR = Path("/content/drive/MyDrive/pr_task7")
LAB_DIR = Path(__file__).resolve().parent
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
RESULT_FIELDS = (
    "variant",
    "seed",
    "epochs",
    "train_time_sec",
    "scattered_mAP",
    "flock_mAP",
    "scattered_mAP_nms07",
    "flock_mAP_nms07",
    "scattered_dup_rate",
    "flock_dup_rate",
    "timestamp",
    "note",
)


def add_output_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_seeds: tuple = (0, 1, 2),
    default_epochs: int = 30,
) -> argparse.ArgumentParser:
    """Register standard CLI arguments shared by all Task 7 experiment scripts.

    Args:
        parser: Argument parser instance to populate in place.
        default_seeds: Default random seed sequence.
        default_epochs: Default number of training epochs.

    Returns:
        The same parser with standard output, seed, epoch, and retrain flags registered.
    """
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Artifact directory (defaults to the shared Google Drive folder).",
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
    """Mount Google Drive on Colab (unless disabled) and ensure artifact subdirectories exist.

    Args:
        output_dir: Root directory where checkpoints, summaries, logs, and figures are written.
        mount_drive: When ``True``, mount Google Drive under ``/content/drive``.

    Returns:
        Expanded ``Path`` to the prepared output directory.
    """
    output_dir = Path(output_dir).expanduser()
    if mount_drive:
        try:
            from google.colab import drive
        except ImportError as error:
            raise RuntimeError(
                "Google Drive mounting requires Colab. Use --no-drive-mount "
                "and provide --output-dir when running elsewhere."
            ) from error
        drive.mount("/content/drive", force_remount=False)
    elif output_dir == DEFAULT_OUTPUT_DIR:
        raise ValueError("Specify --output-dir when using --no-drive-mount.")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)
    return output_dir


def set_all_seeds(seed: int = 0) -> None:
    """Set Python, NumPy, and PyTorch/CUDA RNG seeds for reproducible runs.

    Args:
        seed: Integer seed applied across all random number generators.
    """
    seed = int(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Disable cuDNN non-deterministic kernels so same-seed variance comes only from intentional seed changes.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class _TeeStream:
    """Duplicate writes to the original stdout stream and an open log file."""

    def __init__(self, primary: object, log_stream: object) -> None:
        """Store references to the primary console stream and append-mode log file.

        Args:
            primary: Original ``sys.stdout`` stream.
            log_stream: Open text stream targeting the persistent log file.
        """
        self._primary = primary
        self._log_stream = log_stream

    def write(self, data: str) -> int:
        """Write ``data`` to both stdout and the log file, returning character count."""
        self._primary.write(data)
        self._log_stream.write(data)
        return len(data)

    def flush(self) -> None:
        """Flush both the console stream and the persistent log stream."""
        self._primary.flush()
        self._log_stream.flush()

    def isatty(self) -> bool:
        """Delegate TTY detection to the wrapped console stream."""
        return bool(getattr(self._primary, "isatty", lambda: False)())

    def __getattr__(self, name: str) -> object:
        """Forward any uncustomized stream attributes (e.g., ``encoding``) to stdout."""
        return getattr(self._primary, name)


@contextmanager
def tee_logs(log_path: Path | str) -> Iterator:
    """Mirror stdout to both the notebook/terminal output and ``log_path``.

    Args:
        log_path: Persistent text file path appended with timestamped output.

    Yields:
        Resolved ``Path`` to ``log_path``.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    with log_path.open("a", encoding="utf-8") as log_stream:
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        log_stream.write(f"\n===== Run started: {stamp} =====\n")
        log_stream.flush()
        # Temporarily tee sys.stdout so Colab outputs also persist in Drive if the runtime disconnects.
        sys.stdout = _TeeStream(original_stdout, log_stream)
        try:
            yield log_path
        finally:
            sys.stdout.flush()
            sys.stdout = original_stdout


def cpu_state_dict(model: torch.nn.Module) -> dict:
    """Detach and move all tensors in ``model.state_dict()`` to CPU.

    Args:
        model: PyTorch module whose weights should be serialized cleanly.

    Returns:
        Dictionary mapping parameter/buffer names to detached CPU tensors.
    """
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


@contextmanager
def _atomic_temp_file(
    path: Path | str,
    *,
    mode: str = "w",
    encoding: str | None = "utf-8",
    newline: str | None = None,
) -> Iterator:
    """Yield an open sibling temp file that atomically replaces ``path`` after closing.

    Args:
        path: Final destination path replaced on clean context exit.
        mode: File open mode (e.g., ``"w"`` or ``"wb"``).
        encoding: Text encoding passed for non-binary modes.
        newline: Newline handling passed for non-binary modes (e.g., ``""`` for CSV).

    Yields:
        Open writable temporary file stream.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {
        "mode": mode,
        "dir": target.parent,
        "prefix": f".{target.name}.",
        "suffix": ".tmp",
        "delete": False,
    }
    if "b" not in mode:
        kwargs["encoding"] = encoding
        kwargs["newline"] = newline

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(**kwargs) as stream:
            tmp_path = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        tmp_path.replace(target)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def atomic_torch_save(path: Path | str, value: object) -> None:
    """Write a PyTorch payload atomically via a temporary file in the same directory.

    Args:
        path: Destination checkpoint or tensor file path.
        value: Serializable Python/PyTorch object passed to ``torch.save``.
    """
    with _atomic_temp_file(path, mode="wb") as stream:
        torch.save(value, stream)


def atomic_json_save(path: Path | str, value: object) -> None:
    """Write JSON atomically with ``fsync`` so partial writes never corrupt Drive state.

    Args:
        path: Destination ``.json`` path.
        value: JSON-serializable object written without allowing ``NaN``/``Infinity``.
    """
    with _atomic_temp_file(path, mode="w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def summary_path(output_dir: Path | str, variant: str, seed: int) -> Path:
    """Return canonical summary JSON path ``{output_dir}/{variant}_seed{seed}.json``.

    Args:
        output_dir: Shared artifact directory.
        variant: Experiment variant identifier.
        seed: Integer random seed.

    Returns:
        Canonical ``Path`` to the JSON summary file.
    """
    return Path(output_dir) / f"{variant}_seed{int(seed)}.json"


def validate_summary(summary: dict) -> None:
    """Verify standard summary keys so every variant produces an identical JSON schema.

    Args:
        summary: Summary payload dictionary to validate.
    """
    missing = [key for key in REQUIRED_SUMMARY_KEYS if key not in summary]
    if missing:
        raise ValueError(f"Summary missing required keys {missing}; got {sorted(summary)}")
    for split_key in ("mAP_no_nms", "mAP_nms_07", "duplicate_rate_at_03"):
        val = summary[split_key]
        if not isinstance(val, dict) or not {"scattered", "flock"}.issubset(val):
            raise ValueError(f"Summary['{split_key}'] must contain 'scattered' and 'flock' keys.")


def save_summary(output_dir: Path | str, summary: dict) -> Path:
    """Validate and save a run's standard JSON summary atomically.

    Args:
        output_dir: Shared artifact directory.
        summary: Summary payload matching ``REQUIRED_SUMMARY_KEYS``.

    Returns:
        Path to the written JSON summary file.
    """
    validate_summary(summary)
    path = summary_path(output_dir, summary["variant"], summary["seed"])
    atomic_json_save(path, summary)
    return path


def load_summary(output_dir: Path | str, variant: str, seed: int) -> dict | None:
    """Load ``{variant}_seed{seed}.json`` if present.

    Args:
        output_dir: Shared artifact directory.
        variant: Experiment variant identifier.
        seed: Random seed.

    Returns:
        Parsed summary dictionary, or ``None`` if the file does not exist.
    """
    path = summary_path(output_dir, variant, seed)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_summaries(output_dir: Path | str) -> dict:
    """Load all top-level ``*_seed*.json`` summaries grouped by ``variant`` and sorted by ``seed``.

    Args:
        output_dir: Shared artifact directory.

    Returns:
        Mapping from variant name to seed-sorted list of summary dictionaries.
    """
    output_dir = Path(output_dir)
    grouped = {}
    for path in sorted(output_dir.glob("*_seed*.json")):
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        variant = data.get("variant")
        # B/C/A diagnostic JSONs also contain variant/seed; aggregate only canonical run summaries.
        if not variant or path.stem != f"{variant}_seed{data.get('seed')}":
            continue
        grouped.setdefault(variant, []).append(data)
    for summaries in grouped.values():
        summaries.sort(key=lambda item: int(item.get("seed", 0)))
    return grouped


def load_baseline_summaries(output_dir: Path | str, baseline_variant: str = "baseline") -> list:
    """Load saved baseline summary dictionaries sorted by seed.

    Args:
        output_dir: Shared artifact directory.
        baseline_variant: Variant key used when the baseline ran.

    Returns:
        List of baseline summary dictionaries sorted by seed.
    """
    return load_all_summaries(output_dir).get(baseline_variant, [])


def _build_result_row(summary: dict, *, note: str = "") -> dict:
    """Format one summary dictionary as a CSV-ready row dictionary.

    Args:
        summary: Run summary dictionary produced by ``train_or_load``.
        note: Optional free-form note appended to the row.

    Returns:
        Dictionary matching ``RESULT_FIELDS``.
    """
    mAP_no_nms = summary.get("mAP_no_nms", {})
    mAP_nms_07 = summary.get("mAP_nms_07", {})
    dup_rate = summary.get("duplicate_rate_at_03", {})
    return {
        "variant": summary["variant"],
        "seed": str(int(summary["seed"])),
        "epochs": str(int(summary["epochs"])),
        "train_time_sec": f"{float(summary.get('train_time_sec', 0.0)):.2f}",
        "scattered_mAP": f"{float(mAP_no_nms.get('scattered', 0.0)):.1f}",
        "flock_mAP": f"{float(mAP_no_nms.get('flock', 0.0)):.1f}",
        "scattered_mAP_nms07": f"{float(mAP_nms_07.get('scattered', 0.0)):.1f}",
        "flock_mAP_nms07": f"{float(mAP_nms_07.get('flock', 0.0)):.1f}",
        "scattered_dup_rate": f"{float(dup_rate.get('scattered', 0.0)):.4f}",
        "flock_dup_rate": f"{float(dup_rate.get('flock', 0.0)):.4f}",
        "timestamp": summary.get("timestamp", datetime.now(UTC).isoformat()),
        "note": note,
    }


def _read_csv_rows(results_path: Path) -> list:
    """Read existing CSV rows from ``results_path`` if it exists and is non-empty."""
    if not results_path.is_file() or results_path.stat().st_size == 0:
        return []
    with results_path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _atomic_csv_save(results_path: Path, rows: list) -> None:
    """Write ``rows`` atomically to ``results_path`` with ``RESULT_FIELDS`` header."""
    # Rewrite via temp file + replace so an interrupted Drive write never truncates shared results.
    with _atomic_temp_file(results_path, mode="w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for item in rows:
            writer.writerow({field: item.get(field, "") for field in RESULT_FIELDS})


def order_variants(variants: list | set | dict, baseline_key: str = "baseline") -> list:
    """Return variant names with ``baseline_key`` first (when present), then sorted alphabetically.

    Args:
        variants: Collection or mapping of variant identifier keys.
        baseline_key: Variant slug pinned to index 0 if present.

    Returns:
        Ordered list of variant names.
    """
    keys = list(variants)
    ordered = [baseline_key] if baseline_key in keys else []
    ordered.extend(k for k in sorted(keys) if k != baseline_key)
    return ordered


def append_result(
    output_dir: Path | str,
    summary: dict,
    *,
    note: str = "",
    deduplicate: bool = True,
) -> Path:
    """Append one summary row to shared ``results.csv`` via atomic temp-file replacement.

    Args:
        output_dir: Shared artifact directory.
        summary: Run summary dictionary to append.
        note: Optional annotation saved in the ``note`` column.
        deduplicate: Skip writing if an identical run row is already present.

    Returns:
        Path to ``results.csv``.
    """
    results_path = Path(output_dir) / "results.csv"
    row = _build_result_row(summary, note=note)
    existing_rows = _read_csv_rows(results_path)

    if deduplicate:
        key_cols = ("variant", "seed", "epochs", "scattered_mAP", "flock_mAP", "note")
        if any(all(existing.get(col, "") == row[col] for col in key_cols) for existing in existing_rows):
            return results_path

    _atomic_csv_save(results_path, [*existing_rows, row])
    return results_path


def _mean_std(values: list) -> tuple:
    """Compute sample mean and standard deviation, returning ``0.0`` spread for <2 values."""
    vals = [float(v) for v in values]
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.stdev(vals)


def _extract_layer_series(summaries: list, split: str) -> list:
    """Aggregate per-layer mAP mean/std tuples across seeds for a single split."""
    per_seed_layers = []
    for summary in summaries:
        layers = summary.get("layer_mAP_no_nms")
        if isinstance(layers, dict) and split in layers:
            per_seed_layers.append(layers[split])
        elif isinstance(layers, list) and split == "scattered":
            # Accept flat layer lists (matching older summary layouts) under 'scattered'.
            per_seed_layers.append(layers)

    if not per_seed_layers:
        return []
    n_layers = min(len(row) for row in per_seed_layers)
    return [_mean_std([row[idx] for row in per_seed_layers]) for idx in range(n_layers)]


def summarize_seeds(summaries: list) -> dict:
    """Compute multi-seed mean and sample standard deviation across summary dicts.

    Args:
        summaries: Non-empty list of per-seed summary dictionaries for one variant.

    Returns:
        Aggregated dictionary containing ``(mean, std)`` pairs for every headline metric.
    """
    if not summaries:
        raise ValueError("Need at least one summary dict to aggregate.")

    layer_stats = {}
    for split in ("scattered", "flock"):
        series = _extract_layer_series(summaries, split)
        if series:
            layer_stats[split] = series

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

