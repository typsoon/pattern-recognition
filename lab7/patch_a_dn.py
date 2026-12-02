"""Part 2, Person A — DeNoising Query Training (`patch_a_dn`).

TODO (Person A): implement DN-DETR auxiliary denoising queries with an attention
mask during training (`dn_forward` / `dn_loss`), bypassed completely at `eval()`.
"""

from evaluation import detect
from runner import run_variant_experiment

VARIANT = "patch_a_dn"
VARIANT_LABEL = "Patch A (DN-DETR)"


def build_model(d=128, n_queries=40):
    """Return initialized DN-DETR model whose `eval()` forward returns `list[(logits, boxes)]`."""
    raise NotImplementedError("TODO (Person A): implement DN-DETR model.")


def dn_forward(model, images, targets):
    """Training forward hook supplying perturbed GT boxes/labels with block-diagonal attention mask."""
    raise NotImplementedError("TODO (Person A): implement training-time denoising forward pass.")


def dn_loss(model_out, targets):
    """Sum Hungarian matching loss on standard queries and direct reconstruction loss on DN queries."""
    raise NotImplementedError("TODO (Person A): implement DN-DETR loss.")


def main(argv=None):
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

