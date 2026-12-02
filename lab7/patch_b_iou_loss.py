"""Part 2, Person B — IoU-Aware Classification Loss and Matching Cost (`patch_b_iou_loss`).

TODO (Person B): implement Quality Focal Loss / IoU-weighted sigmoid targets,
aligned sigmoid Hungarian matching cost, and matching `custom_detect`.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from runner import run_variant_experiment

VARIANT = "patch_b_iou_loss"
VARIANT_LABEL = "Patch B (IoU-Aware QFL)"


def build_model(d: int = 128, n_queries: int = 40) -> nn.Module:
    """Construct an initialized detector compatible with sigmoid IoU-aware classification.

    Args:
        d: Transformer hidden dimension.
        n_queries: Number of decoder object queries.

    Returns:
        Model whose forward returns per-layer ``(logits, boxes)`` tuples.
    """
    raise NotImplementedError("TODO (Person B): build or adapt TinyDETR for IoU-aware classification.")


def iou_aware_loss(model_out: dict | list, targets: list) -> torch.Tensor | tuple:
    """Compute IoU-weighted focal classification loss and L1/GIoU box loss.

    Args:
        model_out: Per-layer model predictions.
        targets: Batch list of ground-truth target dictionaries.

    Returns:
        Total scalar loss tensor, or ``(total_loss, extra_metrics_dict)``.
    """
    raise NotImplementedError("TODO (Person B): implement IoU-aware matcher and QFL loss.")


def custom_detect(
    model: nn.Module,
    images: torch.Tensor,
    layer: int = -1,
    nms_iou: float | None = None,
    min_score: float = 0.01,
) -> list:
    """Convert ``model`` outputs into per-query detections via ``logits.sigmoid()`` (no NMS).

    Args:
        model: Trained Patch B model.
        images: Image batch tensor ``(B, 3, H, W)``.
        layer: Decoder layer index to decode (``-1`` for final layer).
        nms_iou: Must remain ``None`` for standard benchmark evaluation (kept for starter signature parity).
        min_score: Minimum confidence threshold for kept predictions.

    Returns:
        List of per-image CPU dicts with ``boxes``, ``scores``, and ``labels``.
    """
    raise NotImplementedError("TODO (Person B): implement sigmoid inference matching starter schema.")


def main(argv: list | None = None) -> None:
    """Run standardized multi-seed training, evaluation, and plotting for Patch B.

    Args:
        argv: Optional CLI argument list overriding ``sys.argv``.
    """
    run_variant_experiment(
        variant=VARIANT,
        variant_label=VARIANT_LABEL,
        model_fn=build_model,
        loss_fn=iou_aware_loss,
        detect_fn=custom_detect,
        config={"d": 128, "n_queries": 40},
        argv=argv,
    )


if __name__ == "__main__":
    main()

