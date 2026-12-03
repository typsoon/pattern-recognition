# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown] id="CNmdYg9V7Lpe"
# # **Task 7 — DETR**: does DETR really need no NMS?
#
# This week's seminar was about [DETR](https://arxiv.org/abs/2005.12872). It treats detection as predicting a **set**: a transformer outputs a fixed number of predictions, and during training the Hungarian matching gives each true object to exactly one of them; all the others must say "no object". The paper claims that this removes the need for NMS (§4.2, Fig. 4): *"DETR does not need NMS by design."*
#
# This notebook gives you the scenes from Task 6, a **small DETR built as in the paper**, its **matching loss**, a **training loop** and a **fixed evaluation without NMS**. The task is on the card.
#
# <details>
# <summary>Reach out here if you have any problems</summary>
# Taras Kutsyk — taras.kutsyk@doctoral.uj.edu.pl
# </details>

# %% [markdown] id="R5NAJd3D7Lpf"
# # Setup
#
# **Step 0.** Runtime → Change runtime type → **T4 GPU**. Everything we need is already installed on Colab.
#
# **Step 1. Data** (about 30 seconds), the same as in Task 6. 128×128 images with three kinds of objects: discs, squares and triangles, in random colours on a noisy background. There are two kinds of scenes:
#
# - **scattered**: 2–6 objects, 14–36 pixels wide, anywhere in the image;
# - **flock**: 1–2 tight clusters of 6–14 objects, each 6–11 pixels wide, one shape per cluster.
#
# The **training set** has 6,000 images (half scattered, half flocks). The **test sets** have 400 scattered and 400 flock images. All of them are generated from fixed seeds, so everyone has exactly the same data. `make_scene()` generates new scenes; use it for your Part 1 analysis if you like, but train only on the training set (card).

# %% colab={"base_uri": "https://localhost:8080/", "height": 656} id="ep8sqP2y7Lpf" outputId="3f3725bd-ac08-4065-a4d9-c5845b3de077"
import enum
import math
import time
from typing import Any  # noqa: E401
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F  # noqa: E401
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw
from torchvision.ops import box_iou, batched_nms

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", (
    "Switch to a GPU runtime: Runtime -> Change runtime type -> T4 GPU"
)

SIZE, CLASSES = 128, ["disc", "square", "triangle"]


def overlap(box, boxes):
    """Compute intersection over union (IoU) of one box with each row of boxes.

    The box uses [x0, y0, x1, y1] coordinates; boxes is a NumPy array of shape (n, 4).
    Used only to place objects.

    IoU = |A ∩ B| / |A ∪ B|
        = |A ∩ B| / (|A| + |B| - |A ∩ B|)

    Here, |A| denotes the area of box A.
    """

    # widths of the intersections of `box` with each of the boxes from `boxes`
    w = (np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])).clip(0)
    # heights of the intersections of `box` with each of the boxes from `boxes`
    h = (np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])).clip(0)

    # these are the areas of intersection of `box` with each of the boxes from `boxes` this has shape (n,)
    b_area = w * h

    def area(b):
        return (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])

    return b_area / (area(np.array(box)) + area(boxes) - b_area)


class ShapeType(enum.IntEnum):
    ELIPSE = 0
    RECTANGLE = 1
    POLYGON = 2

    @staticmethod
    def random(rng: Any) -> ShapeType:
        return rng.integers(len(ShapeType))


def make_scene(kind, rng):
    # kind - "scattered" or "flock"; rng - a np.random.Generator (the same seed gives the same scene)
    # returns: image (128, 128, 3) uint8, boxes (n, 4) as [x0, y0, x1, y1] in pixels, labels (n,) indices into CLASSES
    background = rng.uniform(0.3, 0.6, 3) * 255 + rng.normal(0, 12, (SIZE, SIZE, 3))
    image = Image.fromarray(background.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    if kind == "scattered":
        min_size, max_size = 14, 35

        # shape_type, size, center
        def random_object_scattered(rng):
            size = rng.uniform(min_size, max_size + 1)
            return ShapeType.random(rng), size, None

        min_objects_cnt, max_objects_cnt = 2, 6
        objects_cnt = rng.integers(min_objects_cnt, max_objects_cnt + 1)
        objects = [random_object_scattered(rng) for _ in range(objects_cnt)]
    else:
        objects = []

        objects_cnt = rng.integers(1, 3)
        for _ in range(objects_cnt):
            min_size, max_size = 6, 10
            shape, centre = ShapeType.random(rng), rng.uniform(25, SIZE - 25, 2)

            def random_object_flock(rng):
                size = rng.uniform(min_size, max_size + 1)
                return shape, size, centre

            objects += [random_object_flock(rng) for _ in range(rng.integers(6, 15))]

    boxes, labels = [], []
    for shape, size, centre in objects:
        for _ in range(30):  # objects may touch, but not pile up on each other
            x0, y0 = (
                rng.uniform(0, SIZE - size, 2)
                if centre is None
                else (rng.normal(centre, 11) - size / 2).clip(0, SIZE - size)
            )
            box = [x0, y0, x0 + size, y0 + size]
            if not boxes or overlap(box, np.array(boxes)).max() < 0.2:
                break
        else:
            continue  # no free spot found: skip this object
        colour = tuple(int(c) for c in rng.integers(0, 256, 3))
        match shape:
            case ShapeType.ELIPSE:
                draw.ellipse(box, fill=colour)
            case ShapeType.RECTANGLE:
                draw.rectangle(box, fill=colour)
            case ShapeType.POLYGON:
                draw.polygon(
                    [(x0 + size / 2, y0), (x0, y0 + size), (x0 + size, y0 + size)],
                    fill=colour,
                )
        boxes.append(box)
        labels.append(shape)

    return (
        np.asarray(image),
        torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        torch.tensor(labels, dtype=torch.long),
    )


def make_set(kinds, n, seed):
    # returns: images (n, 3, 128, 128) uint8 on the GPU, and objects: a list of n (boxes, labels) pairs
    rng = np.random.default_rng(seed)
    scenes = [make_scene(kinds[i % len(kinds)], rng) for i in range(n)]
    images = (
        torch.from_numpy(np.stack([s[0] for s in scenes]))
        .permute(0, 3, 1, 2)
        .contiguous()
        .to(device)
    )
    return images, [(s[1], s[2]) for s in scenes]


def show(images, objects, detections=None, min_score=0.3, n=4):
    # draws the first n images: true boxes in white, and detections with score >= min_score in red
    _fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.3))
    for i, ax in enumerate(axes):
        ax.imshow(images[i].permute(1, 2, 0).cpu())
        ax.axis("off")
        for x0, y0, x1, y1 in objects[i][0].tolist():
            ax.add_patch(
                Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="white", lw=1)
            )
        title = f"{len(objects[i][0])} objects"
        if detections is not None:
            keep = detections[i]["scores"] >= min_score
            for x0, y0, x1, y1 in detections[i]["boxes"][keep].tolist():
                ax.add_patch(
                    Rectangle(
                        (x0, y0), x1 - x0, y1 - y0, fill=False, color="red", lw=1.5
                    )
                )
            title += f", {int(keep.sum())} detections"
        ax.set_title(title)
    plt.show()


start = time.time()
train_images, train_objects = make_set(["scattered", "flock"], 6000, seed=0)
test_sets = {
    "scattered": make_set(["scattered"], 400, seed=1),
    "flock": make_set(["flock"], 400, seed=2),
}
print(
    f"train {tuple(train_images.shape)}, test: "
    + ", ".join(f"{len(v[0])} {k}" for k, v in test_sets.items())
    + f" ({time.time() - start:.0f} s)"
)
show(*test_sets["scattered"])
show(*test_sets["flock"])

# %% [markdown] id="1z5gR4X97Lpg"
# **Step 2. The detector**: DETR as in the paper (§3.2, Fig. 2), at our scale.
#
# ```
# image 128x128 -> 7 conv layers, 3 of them halve the size -> 16x16 feature map -> 1x1 conv to d = 128
# flatten -> 256 tokens (one per feature-map position) + fixed sine positional encoding
# encoder: 3 layers of self-attention over the 256 tokens
# decoder: 40 learned object queries, 3 layers (self-attention between the queries, then attention to the tokens)
# after EVERY decoder layer the same two heads give, for each query:
#     4 class scores (disc, square, triangle, "no object")  and  a box (cx, cy, w, h) as fractions of the image
# ```
#
# Differences from the paper, all for speed at our scale: a small CNN trained from scratch instead of a pretrained ResNet-50, width 128 instead of 256, 3 + 3 transformer layers instead of 6 + 6, 40 object queries instead of 100 (a flock image has at most 28 objects), and positional encodings added once at the input, as in the paper's own short code (Listing 1). The set of predictions, the object queries, the matching loss and the losses after every decoder layer are as in the paper.

# %% colab={"base_uri": "https://localhost:8080/"} id="gBB6GmhQ7Lpg" outputId="1ad9885d-2f38-4c34-c854-49d46cbaed29"
from scipy.optimize import linear_sum_assignment  # noqa: E402
from torchvision.ops import box_convert, generalized_box_iou  # noqa: E402

C = len(CLASSES)  # class index C (= 3) means "no object"


def sine_encoding(size, d):
    # fixed 2D sine positional encoding (paper §3.2 and A.4): d/2 channels encode the row, d/2 the column
    # returns: (size * size, d), one row per feature-map position
    position = torch.arange(size)[:, None] / size * 2 * math.pi
    frequency = 10000 ** (torch.arange(d // 4) / (d // 4))
    enc = torch.cat(
        [(position / frequency).sin(), (position / frequency).cos()], -1
    )  # (size, d / 2)
    return torch.cat(
        [enc[:, None].expand(-1, size, -1), enc[None].expand(size, -1, -1)], -1
    ).reshape(size * size, d)


def conv(c_in, c_out, stride):
    return [
        nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
    ]


class TinyDETR(nn.Module):
    def __init__(
        self, d=128, n_queries=40, n_encoder=3, n_decoder=3, heads=8, dropout=0.1
    ):
        super().__init__()
        self.backbone = nn.Sequential(
            *conv(3, 32, 1),
            *conv(32, 64, 2),
            *conv(64, 64, 1),
            *conv(64, 128, 2),
            *conv(128, 128, 1),
            *conv(128, 256, 2),
            *conv(256, 256, 1),
            nn.Conv2d(256, d, 1),
        )
        self.register_buffer("position", sine_encoding(SIZE // 8, d))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True),
            n_encoder,
        )
        self.decoder = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(d, heads, 4 * d, dropout, batch_first=True)
                for _ in range(n_decoder)
            ]
        )
        self.queries = nn.Parameter(
            torch.randn(n_queries, d)
        )  # the object queries: learned, the same for every image
        self.norm = nn.LayerNorm(
            d
        )  # shared by the outputs of all decoder layers (paper §3.2)
        self.class_head = nn.Linear(d, C + 1)
        self.box_head = nn.Sequential(
            nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 4)
        )

    def forward(self, images):
        # images - (batch, 3, 128, 128) uint8
        # returns: a list with one (logits (batch, queries, C + 1), boxes (batch, queries, 4)) pair per decoder layer, the last
        #          layer last; boxes are (cx, cy, w, h) as fractions of the image
        tokens = (
            self.backbone(images.float() / 255 - 0.5).flatten(2).transpose(1, 2)
        )  # (batch, 256, d)
        memory = self.encoder(tokens + self.position)
        h = self.queries.expand(len(images), -1, -1)
        outputs = []
        for layer in self.decoder:
            h = layer(h, memory)
            z = self.norm(h)
            outputs.append((self.class_head(z), self.box_head(z).sigmoid()))
        return outputs


print(
    f"TinyDETR: {sum(p.numel() for p in TinyDETR().parameters()) / 1e6:.1f}M parameters"
)


# %% [markdown] id="5FEKHpDG7Lpg"
# **Step 3. The matching and the loss** (paper §3.1, Eq. 1–2 and A.2).
#
# - `match` pairs every true object of an image with exactly one query, using the Hungarian algorithm (`linear_sum_assignment`): it finds the pairing with the lowest total cost. The cost of giving an object to a query = −(the query's probability of the object's class) + 5 × the L1 distance between the boxes − 2 × their GIoU, with the paper's weights.
# - `detr_loss` then scores every query: a matched query learns its object's class and box (L1 + GIoU loss); every other query learns "no object", with its weight lowered 10 times (paper §3.1). This is done after every decoder layer, and the losses are added (the paper's auxiliary losses).


# %% colab={"base_uri": "https://localhost:8080/"} id="zY8q-Zkv7Lpg" outputId="d1df7252-9e04-4bc9-9792-7b10fa2e5a5a"
def to_targets(objects):
    # (boxes in pixels as x0, y0, x1, y1; labels) per image -> (labels, boxes as cx, cy, w, h in 0..1) per image, on the GPU
    return [
        (labels.to(device), box_convert(boxes, "xyxy", "cxcywh").to(device) / SIZE)
        for boxes, labels in objects
    ]


def corners(boxes):
    return box_convert(boxes, "cxcywh", "xyxy")


@torch.no_grad()
def match(logits, boxes, targets, w_class=1.0, w_l1=5.0, w_giou=2.0):
    # logits, boxes - the outputs of one decoder layer; targets - a list of (labels, boxes), one per image
    # returns: three index tensors (image, query, object): in image `image`, query `query` is paired with object `object`,
    #          where `object` indexes the batch's objects concatenated image after image
    labels, true_boxes = (
        torch.cat([t[0] for t in targets]),
        torch.cat([t[1] for t in targets]),
    )
    probs, pred_boxes = (
        logits.float().flatten(0, 1).softmax(-1),
        boxes.float().flatten(0, 1),
    )
    cost = (
        -w_class * probs[:, labels]
        + w_l1 * torch.cdist(pred_boxes, true_boxes, p=1)
        - w_giou * generalized_box_iou(corners(pred_boxes), corners(true_boxes))
    )  # every query vs every object of the batch
    cost = cost.view(*logits.shape[:2], -1).cpu()
    image_idx, query_idx, object_idx, first = [], [], [], 0
    for i, image_cost in enumerate(cost.split([len(t[0]) for t in targets], -1)):
        query, obj = linear_sum_assignment(
            image_cost[i].numpy()
        )  # image i's queries vs image i's objects
        image_idx.append(torch.full((len(query),), i))
        query_idx.append(torch.as_tensor(query))
        object_idx.append(torch.as_tensor(obj) + first)
        first += image_cost.shape[-1]
    return [torch.cat(x).to(device) for x in (image_idx, query_idx, object_idx)]


def detr_loss(
    outputs, targets, no_object_weight=0.1, w_l1=5.0, w_giou=2.0
) -> torch.Tensor:
    # outputs - the model's list of (logits, boxes), one pair per decoder layer; targets - a list of (labels, boxes), one per image
    # returns: the paper's Hungarian loss (Eq. 2), added up over the decoder layers
    labels, true_boxes = (
        torch.cat([t[0] for t in targets]),
        torch.cat([t[1] for t in targets]),
    )
    class_weight = torch.ones(C + 1, device=device)
    class_weight[C] = no_object_weight
    loss = torch.tensor(0)
    for logits, boxes in outputs:
        logits, boxes = logits.float(), boxes.float()
        image, query, obj = match(logits, boxes, targets)
        target_class = torch.full(
            logits.shape[:2], C, device=device
        )  # every query should say "no object" ...
        target_class[image, query] = labels[obj]  # ... except the matched ones
        matched, true = boxes[image, query], true_boxes[obj]
        loss = loss + (
            F.cross_entropy(logits.flatten(0, 1), target_class.flatten(), class_weight)
            + w_l1 * (matched - true).abs().sum() / len(labels)
            + w_giou
            * (1 - generalized_box_iou(corners(matched), corners(true)).diag()).sum()
            / len(labels)
        )
    return loss


train_targets = to_targets(train_objects)
print(
    "training targets:",
    len(train_targets),
    "images,",
    sum(len(t[0]) for t in train_targets),
    "objects",
)


# %% [markdown] id="_j6jNx3e7Lpg"
# **Step 4. Detection and the fixed evaluation** (DON'T modify `evaluate`).
#
# - `detect(model, images)` turns every query into one detection: its most likely shape (never "no object"), scored by that shape's probability; detections scoring below 0.01 are dropped. **There is no NMS**, as in the paper. It returns one dict per image with `"boxes"` (pixels), `"scores"` and `"labels"`. Two options for your analysis: `layer=k` uses the outputs of decoder layer `k` (0, 1 or 2; the default −1 is the last one), and `nms_iou=0.7` applies NMS at that IoU, for comparisons only.
# - `evaluate(model)` runs `detect` on both test sets and returns their **mAP** in %, at IoU 0.5, exactly as in Task 6. If you change how your model's outputs become detections, pass your own function: `evaluate(model, detect=my_detect)`; it must return the same format and follow the card's rule (one detection per query, no NMS).


# %% id="7W6eJ0047Lpg"
@torch.no_grad()
def detect(model, images, layer=-1, nms_iou=None, min_score=0.01):
    # returns: a list with one dict per image: "boxes" (k, 4) in pixels as x0, y0, x1, y1, "scores" (k,), "labels" (k,), on the CPU
    model.eval()
    results = []
    for start in range(0, len(images), 256):
        with torch.autocast("cuda", dtype=torch.float16):
            logits, boxes = model(images[start : start + 256])[layer]
        scores, labels = logits.float().softmax(-1)[..., :C].max(-1)
        boxes = corners(boxes.float()) * SIZE
        for b, s, label in zip(boxes, scores, labels):
            keep = s >= min_score
            b, s, label = b[keep], s[keep], label[keep]
            if nms_iou is not None:
                keep = batched_nms(b, s, label, nms_iou)
                b, s, label = b[keep], s[keep], label[keep]
            results.append({"boxes": b.cpu(), "scores": s.cpu(), "labels": label.cpu()})
    return results


def average_precision(detections, objects, label, iou_threshold=0.5):
    # AP of one class: rank all detections by score; a detection is a hit if it overlaps a not yet matched
    # true box of that class by IoU >= 0.5; AP = area under the precision-recall curve (PASCAL VOC style)
    scored_hits, n_true = [], 0
    for found, (boxes, labels) in zip(detections, objects):
        true_boxes = boxes[labels == label]
        n_true += len(true_boxes)
        mine = found["labels"] == label
        scores, order = found["scores"][mine].sort(descending=True)
        matched = torch.zeros(len(true_boxes), dtype=torch.bool)
        ious = box_iou(found["boxes"][mine][order], true_boxes)
        for k, score in enumerate(scores.tolist()):
            hit = False
            if len(true_boxes):
                best_iou, j = ious[k].max(0)
                if best_iou >= iou_threshold and not matched[j]:
                    matched[j] = hit = True
            scored_hits.append((score, hit))
    scored_hits.sort(key=lambda sh: -sh[0])
    hits = np.array([h for _, h in scored_hits], dtype=float)
    recall = np.cumsum(hits) / max(n_true, 1)
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall, prepend=0) * precision))


def evaluate(model, detect=detect):
    # The fixed evaluation for task 7. Do not change it; report exactly what it returns.
    # returns: {"scattered": mAP, "flock": mAP} in %
    result = {}
    for kind, (images, objects) in test_sets.items():
        detections = detect(model, images)
        result[kind] = round(
            100
            * float(
                np.mean([average_precision(detections, objects, c) for c in range(C)])
            ),
            1,
        )
    return result


# %% [markdown] id="Y-yPhHOq7Lpg"
# **Step 5. Training.** `train_detr` trains a fresh `TinyDETR` on the training set with the loss above and returns the model. AdamW and gradient clipping at 0.1 as in the paper (A.4); a higher learning rate with a one-cycle schedule and mixed precision, because we train for minutes, not days. **The budget for Part 2 is 30 epochs per run** (card); for Part 1 you may train longer.
#
# For Part 2, copy the cells you need and change them: everything here is yours to modify, except the training set, the budget, `evaluate` and the card's rule on detections.

# %% id="AyYsvbwE7Lpg"
import warnings  # mixed precision may skip the first optimizer step; PyTorch then warns about the schedule order (harmless)  # noqa: E402

warnings.filterwarnings(
    "ignore", message=r"Detected call of `lr_scheduler.step\(\)` before"
)


def train_detr(epochs=30, seed=0, lr=5e-4, batch_size=64):
    # returns: the trained model
    torch.manual_seed(seed)
    model = TinyDETR().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(train_images) / batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, lr, total_steps=epochs * steps_per_epoch, pct_start=0.1
    )
    scaler = torch.amp.GradScaler()
    start = time.time()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(train_images), device=device).split(batch_size):
            with torch.autocast("cuda", dtype=torch.float16):
                outputs = model(train_images[batch])
            loss = detr_loss(outputs, [train_targets[i] for i in batch.tolist()])
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item()
        if epoch % 5 == 4 or epoch == 0:
            print(
                f"epoch {epoch + 1}: loss {total / steps_per_epoch:.3f} ({time.time() - start:.0f} s)"
            )
    return model


# %% [markdown] id="nvP0QBHz7Lpg"
# **Step 6. Reference run.** The starter's DETR, 30 epochs. It takes about 5–8 minutes, and you should get about **88** mAP on the scattered test set and **43** on flocks, without NMS (other seeds differ by up to about 3 points).

# %% colab={"base_uri": "https://localhost:8080/", "height": 778} id="MuDvjuZv7Lpg" outputId="3b5167c7-9dea-46b4-e06d-7bbf568d1c52"
model = train_detr()
print("mAP:", evaluate(model))
for kind in ["scattered", "flock"]:
    images, objects = test_sets[kind]
    show(images, objects, detect(model, images[:4]))

# %% [markdown] id="b-aEg-X67Lph"
# # Your solution
#
# **Part 1:** where do the duplicates come from? **Part 2:** make DETR work without NMS. Results vanish with the runtime, so save what you need to Drive. Good luck!

# %% id="E8kVsG9w7Lph"
# Part 1

# %% id="Dai1oMkc7Lph"
# Part 2
