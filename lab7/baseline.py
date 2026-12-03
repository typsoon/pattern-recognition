"""Shared baseline runner for Task 7 (`TinyDETR` + `detr_loss`).

Run directly via `%run baseline.py` in Colab to train/load seeds 0, 1, 2, record
the reference JSON summaries and `results.csv` rows, and generate baseline figures.
"""

from __future__ import annotations

from functools import partial

from dn_diagnostics import make_assignment_tracker
from loss import detr_loss
from runner import load_baseline_detections, run_variant_experiment

from evaluation import detect
from network import TinyDETR

VARIANT = "baseline"
VARIANT_LABEL = "Baseline TinyDETR"
__all__ = ["VARIANT", "VARIANT_LABEL", "load_baseline_detections", "main"]


def main(argv: list | None = None) -> None:
    """Train or load the shared TinyDETR baseline across configured seeds and generate plots.

    Args:
        argv: Optional CLI argument list overriding ``sys.argv``.
    """
    run_variant_experiment(
        variant=VARIANT,
        variant_label=VARIANT_LABEL,
        model_fn=TinyDETR,
        loss_fn=detr_loss,
        detect_fn=detect,
        on_epoch_end_factory=partial(make_assignment_tracker, variant=VARIANT),
        config={"d": 128, "n_queries": 40, "n_encoder": 3, "n_decoder": 3},
        argv=argv,
        is_baseline=True,
    )


if __name__ == "__main__":
    main()
