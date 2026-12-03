"""Shared training loop for Task 7 with exact starter defaults and extension hooks.

All personas and Part 1 diagnostics should call `train_detr(...)` instead of
reimplementing AdamW + OneCycleLR + AMP GradScaler + gradient clipping.
"""

from __future__ import annotations

from collections.abc import Callable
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


def _format_epoch_log(
    label: str,
    seed: int,
    epoch_1based: int,
    total_epochs: int,
    entry: dict,
    elapsed: float,
) -> str:
    """Format a compact progress log line for console output and persistent Drive logs."""
    base_keys = {"epoch", "loss", "lr", "elapsed_sec"}
    extras = ", ".join(
        f"{k}={entry[k]:.3f}"
        for k in entry
        if k not in base_keys and isinstance(entry[k], (int, float))
    )
    extra_txt = f" | {extras}" if extras else ""
    return (
        f"[{label} seed={seed}] epoch {epoch_1based:2d}/{total_epochs}: "
        f"loss {entry['loss']:.3f}{extra_txt} ({elapsed:.0f} s)"
    )


def train_detr(
    *,
    train_images: torch.Tensor | None = None,
    train_targets: list | None = None,
    model_fn: Callable = TinyDETR,
    loss_fn: Callable = detr_loss,
    forward_fn: Callable | None = None,
    on_epoch_end: Callable | None = None,
    epochs: int = 30,
    seed: int = 0,
    lr: float = 5e-4,
    batch_size: int = 64,
    weight_decay: float = 1e-4,
    grad_clip: float = 0.1,
    pct_start: float = 0.1,
    allow_long_part1: bool = False,
    log_every: int = 5,
    label: str = "baseline",
) -> dict:
    """Train a DETR-style model from scratch on the fixed Task 7 training set."""
    if not allow_long_part1:
        assert epochs <= 30, (
            f"Part 2 budget is at most 30 epochs per run (got {epochs}); "
            "pass allow_long_part1=True only for Part 1 analysis."
        )

    if train_images is None or train_targets is None:
        loaded_images, _, loaded_targets, _ = load_datasets()
        train_images = loaded_images if train_images is None else train_images
        train_targets = loaded_targets if train_targets is None else train_targets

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
                outputs = (
                    model(batch_images)
                    if forward_fn is None
                    else forward_fn(model, batch_images, batch_targets)
                )
            raw_loss = loss_fn(outputs, batch_targets)
            loss, batch_extra = raw_loss if isinstance(raw_loss, tuple) else (raw_loss, {})

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()

            total_loss += float(loss.item())
            for key, value in batch_extra.items():
                extra_sums[key] = extra_sums.get(key, 0.0) + float(value)

        elapsed = time.time() - start
        extra_means = {k: round(v / steps_per_epoch, 5) for k, v in extra_sums.items()}
        entry = {
            "epoch": epoch + 1,
            "loss": round(total_loss / steps_per_epoch, 5),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "elapsed_sec": round(elapsed, 2),
            **extra_means,
        }
        if on_epoch_end is not None:
            hook_out = on_epoch_end(epoch + 1, model, entry)
            if isinstance(hook_out, dict):
                entry.update(hook_out)

        history.append(entry)
        if epoch == 0 or (epoch + 1) % log_every == 0 or epoch + 1 == epochs:
            print(_format_epoch_log(label, seed, epoch + 1, epochs, entry, elapsed), flush=True)

    return {
        "model": model,
        "history": history,
        "train_time_sec": round(time.time() - start, 2),
        "epochs": int(epochs),
        "seed": int(seed),
    }

