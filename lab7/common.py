"""Immutable starter data generation, geometry helpers, and dataset loader for Task 7.

DO NOT MODIFY starter scene generation or target-conversion logic. Everything here
comes directly from `07_detr_starter.py`, plus `load_datasets()` to generate/cache
the fixed splits (`seed=0` train, `seed=1` scattered test, `seed=2` flock test).
"""

from __future__ import annotations

import logging
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_convert

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
    force=True,  # Replace notebook logging handlers so progress messages stay visible.
)

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "Switch to a GPU runtime: Runtime -> Change runtime type -> T4 GPU"

SIZE, CLASSES = 128, ["disc", "square", "triangle"]
C = len(CLASSES)  # class index C (= 3) means "no object"

_DATASET_CACHE = None


def overlap(box, boxes):
    # IoU of one [x0, y0, x1, y1] box with each row of boxes (n, 4), in numpy (used only to place objects)
    w = (np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])).clip(0)
    h = (np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])).clip(0)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return w * h / (area(np.array(box)) + area(boxes) - w * h)


def make_scene(kind, rng):
    # kind - "scattered" or "flock"; rng - a np.random.Generator (the same seed gives the same scene)
    # returns: image (128, 128, 3) uint8, boxes (n, 4) as [x0, y0, x1, y1] in pixels, labels (n,) indices into CLASSES
    background = rng.uniform(.3, .6, 3) * 255 + rng.normal(0, 12, (SIZE, SIZE, 3))
    image = Image.fromarray(background.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    if kind == "scattered":
        objects = [(rng.integers(3), rng.uniform(14, 36), None) for _ in range(rng.integers(2, 7))]
    else:
        objects = []
        for _ in range(rng.integers(1, 3)):
            shape, centre = rng.integers(3), rng.uniform(25, SIZE - 25, 2)
            objects += [(shape, rng.uniform(6, 11), centre) for _ in range(rng.integers(6, 15))]
    boxes, labels = [], []
    for shape, size, centre in objects:
        for _ in range(30):  # objects may touch, but not pile up on each other
            x0, y0 = rng.uniform(0, SIZE - size, 2) if centre is None else (rng.normal(centre, 11) - size / 2).clip(0, SIZE - size)
            box = [x0, y0, x0 + size, y0 + size]
            if not boxes or overlap(box, np.array(boxes)).max() < .2:
                break
        else:
            continue  # no free spot found: skip this object
        colour = tuple(int(c) for c in rng.integers(0, 256, 3))
        if shape == 0:
            draw.ellipse(box, fill=colour)
        elif shape == 1:
            draw.rectangle(box, fill=colour)
        else:
            draw.polygon([(x0 + size / 2, y0), (x0, y0 + size), (x0 + size, y0 + size)], fill=colour)
        boxes.append(box)
        labels.append(int(shape))
    return np.asarray(image), torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), torch.tensor(labels, dtype=torch.long)


def make_set(kinds, n, seed):
    # returns: images (n, 3, 128, 128) uint8 on the GPU, and objects: a list of n (boxes, labels) pairs
    rng = np.random.default_rng(seed)
    scenes = [make_scene(kinds[i % len(kinds)], rng) for i in range(n)]
    images = torch.from_numpy(np.stack([s[0] for s in scenes])).permute(0, 3, 1, 2).contiguous().to(device)
    return images, [(s[1], s[2]) for s in scenes]


def to_targets(objects):
    # (boxes in pixels as x0, y0, x1, y1; labels) per image -> (labels, boxes as cx, cy, w, h in 0..1) per image, on the GPU
    return [(labels.to(device), box_convert(boxes, "xyxy", "cxcywh").to(device) / SIZE) for boxes, labels in objects]


def corners(boxes):
    return box_convert(boxes, "cxcywh", "xyxy")


def show(images, objects, detections=None, min_score=.3, n=4):
    # draws the first n images: true boxes in white, and detections with score >= min_score in red
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.3))
    for i, ax in enumerate(axes):
        ax.imshow(images[i].permute(1, 2, 0).cpu())
        ax.axis("off")
        for x0, y0, x1, y1 in objects[i][0].tolist():
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="white", lw=1))
        title = f"{len(objects[i][0])} objects"
        if detections is not None:
            keep = detections[i]["scores"] >= min_score
            for x0, y0, x1, y1 in detections[i]["boxes"][keep].tolist():
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="red", lw=1.5))
            title += f", {int(keep.sum())} detections"
        ax.set_title(title)
    plt.show()


def load_datasets() -> tuple:
    """Generate and cache in memory the fixed Task 7 train/test splits on CUDA.

    Returns:
        Tuple ``(train_images, train_objects, train_targets, test_sets)``.
    """
    global _DATASET_CACHE
    if _DATASET_CACHE is not None:
        return _DATASET_CACHE

    start = time.time()
    # Fixed seeds (0 train, 1 scattered test, 2 flock test) keep splits identical across every variant.
    train_images, train_objects = make_set(["scattered", "flock"], 6000, seed=0)
    test_sets = {
        "scattered": make_set(["scattered"], 400, seed=1),
        "flock": make_set(["flock"], 400, seed=2),
    }
    train_targets = to_targets(train_objects)
    logging.info(
        "Generated train %s, test %s (%.0f s)",
        tuple(train_images.shape),
        {split_name: len(split_data[0]) for split_name, split_data in test_sets.items()},
        time.time() - start,
    )
    _DATASET_CACHE = (train_images, train_objects, train_targets, test_sets)
    return _DATASET_CACHE

