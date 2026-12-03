"""Part 1 — Shared Diagnostic Protocol (Failure Mode Investigation).

TODO (Part 1 owner): implement `run_diagnostics(output_dir, args)` to investigate:
1. Query specialization and spatial overlap on scattered test scenes.
2. Decoder layer-by-layer mAP and duplicate counts (`detect(..., layer=k)`).
3. Hungarian assignment flip rate across epochs and `no_object_weight=0.1` starvation.
4. Scale-induced limits vs. full-DETR conclusions (optional 90-epoch run with `allow_long_part1=True`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from experiment_utils import add_output_arguments, prepare_output_dir, tee_logs


def run_diagnostics(output_dir: Path, args: argparse.Namespace) -> None:
    """Run Part 1 failure-mode measurements and save diagnostic plots.

    Args:
        output_dir: Prepared artifact root directory containing ``checkpoints/`` and ``figures/``.
        args: Parsed CLI namespace containing seeds, epochs, and retrain flags.
    """
    raise NotImplementedError("TODO (Part 1): implement failure-mode diagnostics using shared helpers.")


def main(argv: list | None = None) -> None:
    """Parse CLI arguments, prepare Drive/log output paths, and launch Part 1 diagnostics.

    Args:
        argv: Optional CLI argument list overriding ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Task 7 Part 1: Duplicate detection diagnostics.")
    add_output_arguments(parser, default_seeds=(0,))
    args = parser.parse_args(argv)

    output_dir = prepare_output_dir(args.output_dir, mount_drive=not args.no_drive_mount)
    with tee_logs(output_dir / "logs" / "part1_diagnostics.log"):
        run_diagnostics(output_dir, args)


if __name__ == "__main__":
    main()

