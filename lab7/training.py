"""Shared training loop for Task 7 with exact starter defaults and extension hooks.

All personas and Part 1 diagnostics should call `train_detr(...)` instead of
reimplementing AdamW + OneCycleLR + AMP GradScaler + gradient clipping.
"""

import math
import time
import warnings

import torch
import torch.nn as nn

from common import device, load_datasets
from experiment_utils import set_all_seeds
from loss import detr_loss
from network import TinyDETR

# Mixed precision may skip the first optimizer step; PyTorch's schedule order warning is harmless.
warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler\.step\(\)` before")


def train_detr(
    *,
    train_images=None,
    train_targets=None,
    model_fn=TinyDETR,
    loss_fn=detr_loss,
    forward_fn=None,
    on_epoch_end=None,
    epochs=30,
    seed=0,
    lr=5e-4,
    batch_size=64,
    weight_decay=1e-4,
    grad_clip=0.1,
    pct_start=0.1,
    allow_long_part1=False,
    log_every=5,
    label="baseline",
):
    """Train a DETR-style model from scratch on the fixed Task 7 training set.

    Extension hooks for personas:
        model_fn: Zero-argument callable returning an initialized ``nn.Module``.
        forward_fn: Optional ``(model, images_batch, batch_targets) -> model_out``
            for training-time auxiliary inputs such as DN-DETR noisy queries.
        loss_fn: Callable ``(model_out, batch_targets) -> scalar_loss`` or
            ``(scalar_loss, metrics_dict)``.
        on_epoch_end: Optional ``(epoch_1based, model, entry_dict) -> dict | None``
            for Part 1 diagnostics (e.g., logging Hungarian flip rate per epoch).
        allow_long_part1: Must remain False in Part 2 to enforce the 30-epoch budget.

    Returns:
        ``{"model": model, "history": history, "train_time_sec": float, "epochs": int, "seed": int}``.
    """
    if not allow_long_part1:
        # Enforce the Task 7 card limit (max 30 epochs for Part 2 methods; longer runs only in Part 1).
        assert epochs <= 30, (
            f"Part 2 budget is at most 30 epochs per run (got {epochs}); "
            "pass allow_long_part1=True only for Part 1 analysis."
        )

    if train_images is None or train_targets is None:
        loaded_images, _, loaded_targets, _ = load_datasets()
        if train_images is None:
            train_images = loaded_images
        if train_targets is None:
            train_targets = loaded_targets

    set_all_seeds(seed)
    model = model_fn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(train_images) / batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, lr, total_steps=epochs * steps_per_epoch, pct_start=pct_start
    )
    scaler = torch.amp.GradScaler("cuda")
    history = []
    start = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        extra_sums = {}
        for batch in torch.randperm(len(train_images), device=device).split(batch_size):
            batch_images = train_images[batch]
            batch_targets = [train_targets[i] for i in batch.tolist()]
            with torch.autocast("cuda", dtype=torch.float16):
                # forward_fn lets training-only patches (e.g., DN-DETR noisy GT queries) consume batch_targets.
                outputs = (
                    model(batch_images)
                    if forward_fn is None
                    else forward_fn(model, batch_images, batch_targets)
                )
            # loss_fn may return either a scalar loss or (loss, metrics_dict) to log extra loss terms.
            raw_loss = loss_fn(outputs, batch_targets)
            if isinstance(raw_loss, tuple):
                loss, batch_extra = raw_loss
                for k, v in batch_extra.items():
                    extra_sums[k] = extra_sums.get(k, 0.0) + float(v)
            else:
                loss = raw_loss

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total_loss += float(loss.item())

        elapsed = time.time() - start
        entry = {
            "epoch": epoch + 1,
            "loss": round(total_loss / steps_per_epoch, 5),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "elapsed_sec": round(elapsed, 2),
        }
        for k, v in extra_sums.items():
            entry[k] = round(v / steps_per_epoch, 5)

        if on_epoch_end is not None:
            hook_out = on_epoch_end(epoch + 1, model, entry)
            if isinstance(hook_out, dict):
                entry.update(hook_out)

        history.append(entry)
        if epoch == 0 or (epoch + 1) % log_every == 0 or epoch + 1 == epochs:
            extras = ", ".join(
                f"{k}={entry[k]:.3f}"
                for k in entry
                if k not in {"epoch", "loss", "lr", "elapsed_sec"} and isinstance(entry[k], (int, float))
            )
            extra_txt = f" | {extras}" if extras else ""
            print(
                f"[{label} seed={seed}] epoch {epoch + 1:2d}/{epochs}: "
                f"loss {entry['loss']:.3f}{extra_txt} ({elapsed:.0f} s)",
                flush=True,
            )

    return {
        "model": model,
        "history": history,
        "train_time_sec": round(time.time() - start, 2),
        "epochs": int(epochs),
        "seed": int(seed),
    }

