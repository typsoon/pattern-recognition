"""Part 2, Person C — 2D Spatial Anchor Queries & Iterative Box Refinement (`patch_c_spatial_refine`).

TODO (Person C): replace unstructured object queries with learnable 4D `(cx, cy, w, h)`
anchor boxes, sinusoidal positional embeddings, and iterative logit-space delta refinement.
"""

from evaluation import detect
from loss import detr_loss
from runner import run_variant_experiment

VARIANT = "patch_c_spatial_refine"
VARIANT_LABEL = "Patch C (2D Anchors + Refine)"


def build_model(d=128, n_queries=40):
    """Return DAB-style DETR model whose `forward()` outputs `list[(logits, boxes)]` per layer."""
    raise NotImplementedError("TODO (Person C): implement 2D spatial anchor queries and refinement.")


def main(argv=None):
    run_variant_experiment(
        variant=VARIANT,
        variant_label=VARIANT_LABEL,
        model_fn=build_model,
        loss_fn=detr_loss,
        detect_fn=detect,
        config={"d": 128, "n_queries": 40},
        argv=argv,
    )


if __name__ == "__main__":
    main()

