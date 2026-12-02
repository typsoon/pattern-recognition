"""CPU-safe reproducibility, Drive output paths, logging, and summary I/O for Task 7."""

import argparse
import csv
import json
import os
import random
import statistics
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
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


def add_output_arguments(parser, *, default_seeds=(0, 1, 2), default_epochs=30):
    """Register standard CLI arguments shared by all Task 7 experiment scripts."""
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


def prepare_output_dir(output_dir, *, mount_drive=True):
    """Mount Google Drive on Colab (unless disabled) and ensure artifact subdirectories exist."""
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


def set_all_seeds(seed=0):
    """Set Python, NumPy, and PyTorch/CUDA RNG seeds for reproducible runs."""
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

    def __init__(self, primary, log_stream):
        self._primary = primary
        self._log_stream = log_stream

    def write(self, data):
        self._primary.write(data)
        self._log_stream.write(data)
        return len(data)

    def flush(self):
        self._primary.flush()
        self._log_stream.flush()

    def isatty(self):
        return bool(getattr(self._primary, "isatty", lambda: False)())

    def __getattr__(self, name):
        return getattr(self._primary, name)


@contextmanager
def tee_logs(log_path):
    """Mirror stdout to both the notebook/terminal output and `log_path`."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    with log_path.open("a", encoding="utf-8") as log_stream:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        log_stream.write(f"\n===== Run started: {stamp} =====\n")
        log_stream.flush()
        # Temporarily tee sys.stdout so Colab outputs also persist in Drive if the runtime disconnects.
        sys.stdout = _TeeStream(original_stdout, log_stream)
        try:
            yield log_path
        finally:
            sys.stdout.flush()
            sys.stdout = original_stdout


def cpu_state_dict(model):
    """Detach and move all tensors in `model.state_dict()` to CPU."""
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


def atomic_torch_save(path, value):
    """Write a PyTorch payload atomically via a temporary file in the same directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as stream:
        temporary_path = Path(stream.name)
    try:
        torch.save(value, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def atomic_json_save(path, value):
    """Write JSON atomically with fsync so partial files never corrupt Drive state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def summary_path(output_dir, variant, seed):
    """Return canonical summary JSON path `{output_dir}/{variant}_seed{seed}.json`."""
    return Path(output_dir) / f"{variant}_seed{int(seed)}.json"


def validate_summary(summary):
    """Verify standard summary keys so every variant produces an identical JSON schema."""
    missing = [key for key in REQUIRED_SUMMARY_KEYS if key not in summary]
    if missing:
        raise ValueError(f"Summary missing required keys {missing}; got {sorted(summary)}")
    for split_key in ("mAP_no_nms", "mAP_nms_07", "duplicate_rate_at_03"):
        val = summary[split_key]
        if not isinstance(val, dict) or not {"scattered", "flock"}.issubset(val):
            raise ValueError(f"Summary['{split_key}'] must contain 'scattered' and 'flock' keys.")


def save_summary(output_dir, summary):
    """Validate and save a run's standard JSON summary atomically."""
    validate_summary(summary)
    path = summary_path(output_dir, summary["variant"], summary["seed"])
    atomic_json_save(path, summary)
    return path


def load_summary(output_dir, variant, seed):
    """Load `{variant}_seed{seed}.json` if present, otherwise return None."""
    path = summary_path(output_dir, variant, seed)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_summaries(output_dir):
    """Load all top-level `*_seed*.json` summaries grouped by `variant` and sorted by `seed`."""
    output_dir = Path(output_dir)
    grouped = {}
    for path in sorted(output_dir.glob("*_seed*.json")):
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        variant = data.get("variant")
        if not variant:
            continue
        grouped.setdefault(variant, []).append(data)
    for variant in grouped:
        grouped[variant].sort(key=lambda item: int(item.get("seed", 0)))
    return grouped


def load_baseline_summaries(output_dir, baseline_variant="baseline"):
    """Load saved baseline summary dicts sorted by seed."""
    return load_all_summaries(output_dir).get(baseline_variant, [])


def append_result(output_dir, summary, *, note="", deduplicate=True):
    """Append one summary row to shared `results.csv` via atomic temp-file replacement."""
    results_path = Path(output_dir) / "results.csv"
    mAP_no_nms = summary.get("mAP_no_nms", {})
    mAP_nms_07 = summary.get("mAP_nms_07", {})
    dup_rate = summary.get("duplicate_rate_at_03", {})
    row = {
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
        "timestamp": summary.get("timestamp", datetime.now(timezone.utc).isoformat()),
        "note": note,
    }

    existing_rows = []
    if results_path.is_file() and results_path.stat().st_size > 0:
        with results_path.open("r", newline="", encoding="utf-8") as stream:
            existing_rows = list(csv.DictReader(stream))
    if deduplicate:
        key_cols = ("variant", "seed", "epochs", "scattered_mAP", "flock_mAP", "note")
        if any(all(existing.get(col, "") == row[col] for col in key_cols) for existing in existing_rows):
            return results_path

    # Rewrite via temp file + replace so an interrupted Drive write never truncates shared results.
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=results_path.parent,
            prefix=f".{results_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
            writer.writeheader()
            for old in existing_rows:
                writer.writerow({field: old.get(field, "") for field in RESULT_FIELDS})
            writer.writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
        tmp_path.replace(results_path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return results_path


def _mean_std(values):
    vals = [float(v) for v in values]
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.stdev(vals)


def summarize_seeds(summaries):
    """Compute multi-seed mean and sample SD across a list of summary dicts."""
    if not summaries:
        raise ValueError("Need at least one summary dict to aggregate.")

    scattered_mean, scattered_std = _mean_std([s["mAP_no_nms"]["scattered"] for s in summaries])
    flock_mean, flock_std = _mean_std([s["mAP_no_nms"]["flock"] for s in summaries])
    s_nms_mean, s_nms_std = _mean_std([s["mAP_nms_07"]["scattered"] for s in summaries])
    f_nms_mean, f_nms_std = _mean_std([s["mAP_nms_07"]["flock"] for s in summaries])
    s_dup_mean, s_dup_std = _mean_std([s["duplicate_rate_at_03"]["scattered"] for s in summaries])
    f_dup_mean, f_dup_std = _mean_std([s["duplicate_rate_at_03"]["flock"] for s in summaries])
    time_mean, time_std = _mean_std([s.get("train_time_sec", 0.0) for s in summaries])

    layer_stats = {}
    for split in ("scattered", "flock"):
        per_seed_layers = []
        for s in summaries:
            layers = s.get("layer_mAP_no_nms")
            if isinstance(layers, dict) and split in layers:
                per_seed_layers.append(layers[split])
            elif isinstance(layers, list) and split == "scattered":
                # Accept flat layer lists (matching the plan JSON snippet) under 'scattered'.
                per_seed_layers.append(layers)
        if per_seed_layers:
            n_layers = min(len(x) for x in per_seed_layers)
            layer_stats[split] = [
                _mean_std([row[idx] for row in per_seed_layers]) for idx in range(n_layers)
            ]

    return {
        "variant": summaries[0]["variant"],
        "seeds": [int(s["seed"]) for s in summaries],
        "n_seeds": len(summaries),
        "scattered_mAP": (scattered_mean, scattered_std),
        "flock_mAP": (flock_mean, flock_std),
        "scattered_mAP_nms07": (s_nms_mean, s_nms_std),
        "flock_mAP_nms07": (f_nms_mean, f_nms_std),
        "scattered_dup_rate": (s_dup_mean, s_dup_std),
        "flock_dup_rate": (f_dup_mean, f_dup_std),
        "train_time_sec": (time_mean, time_std),
        "layer_mAP_no_nms": layer_stats,
    }

