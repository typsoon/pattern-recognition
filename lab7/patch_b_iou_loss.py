"""Part 2, Person B — IoU-Aware Classification Loss and Matching Cost (`patch_b_iou_loss`).

TODO (Person B): implement Quality Focal Loss / IoU-weighted sigmoid targets,
aligned sigmoid Hungarian matching cost, and matching `custom_detect`.
"""

from runner import run_variant_experiment

VARIANT = "patch_b_iou_loss"
VARIANT_LABEL = "Patch B (IoU-Aware QFL)"


def build_model(d=128, n_queries=40):
    """Return initialized detector compatible with sigmoid IoU-aware classification."""
    raise NotImplementedError("TODO (Person B): build or adapt TinyDETR for IoU-aware classification.")


def iou_aware_loss(model_out, targets):
    """Compute IoU-weighted focal classification loss + L1/GIoU box loss using sigmoid matching."""
    raise NotImplementedError("TODO (Person B): implement IoU-aware matcher and QFL loss.")


def custom_detect(model, images, layer=-1, nms_iou=None, min_score=0.01):
    """Convert `model` outputs into per-query detections via `logits.sigmoid()` (no NMS)."""
    raise NotImplementedError("TODO (Person B): implement sigmoid inference matching starter schema.")


def main(argv=None):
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

