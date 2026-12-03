"""Part 2, Person A — DeNoising Query Training (`patch_a_dn`).

TODO (Person A): implement DN-DETR auxiliary denoising queries with an attention
mask during training (`dn_forward` / `dn_loss`), bypassed completely at `eval()`.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from evaluation import detect
from runner import run_variant_experiment

VARIANT = "patch_a_dn"
VARIANT_LABEL = "Patch A (DN-DETR)"


def build_model(d: int = 128, n_queries: int = 40) -> nn.Module:
    """Construct an initialized DN-DETR model.

    Args:
        d: Transformer hidden dimension.
        n_queries: Number of matching object queries kept active at inference.

    Returns:
        Model whose ``eval()`` forward returns ``list[(logits, boxes)]``.
    """
    raise NotImplementedError("TODO (Person A): implement DN-DETR model.")


def dn_forward(model: nn.Module, images: torch.Tensor, targets: list) -> dict | list:
    """Training forward hook supplying perturbed GT boxes/labels with block-diagonal attention mask.

    Args:
        model: DN-DETR model instance in training mode.
        images: Mini-batch image tensor ``(B, 3, H, W)``.
        targets: Batch list of ground-truth target dictionaries.

    Returns:
        Model outputs consumed by ``dn_loss``.
    """
    raise NotImplementedError("TODO (Person A): implement training-time denoising forward pass.")


def dn_loss(model_out: dict | list, targets: list) -> torch.Tensor | tuple:
    """Compute matching loss on standard queries plus direct reconstruction loss on DN queries.

    Args:
        model_out: Outputs produced by ``dn_forward`` (or ``model(images)``).
        targets: Batch list of ground-truth target dictionaries.

    Returns:
        Total scalar loss tensor, or ``(total_loss, extra_metrics_dict)``.
    """
    raise NotImplementedError("TODO (Person A): implement DN-DETR loss.")


def main(argv: list | None = None) -> None:
    """Run standardized multi-seed training, evaluation, and plotting for Patch A.

    Args:
        argv: Optional CLI argument list overriding ``sys.argv``.
    """
    run_variant_experiment(
        variant=VARIANT,
        variant_label=VARIANT_LABEL,
        model_fn=build_model,
        loss_fn=dn_loss,
        detect_fn=detect,
        forward_fn=dn_forward,
        config={"d": 128, "n_queries": 40},
        argv=argv,
    )


if __name__ == "__main__":
    main()

