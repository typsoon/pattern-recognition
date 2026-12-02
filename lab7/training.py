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


def _unpack_loss(raw_loss: torch.Tensor | tuple) -> tuple:
    """Normalize custom or starter loss outputs into ``(scalar_loss, extra_metrics)``.

    Args:
        raw_loss: Either a scalar loss tensor or a ``(loss_tensor, metrics_dict)`` pair.

    Returns:
        Tuple ``(loss_tensor, extra_metrics_dict)``.
    """
    if isinstance(raw_loss, tuple):
        loss, extra = raw_loss
        return loss, extra
    return raw_loss, {}


def _train_step(
    model: nn.Module,
    batch_images: torch.Tensor,
    batch_targets: list,
    *,
    loss_fn: Callable,
    forward_fn: Callable | None,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    schedule: torch.optim.lr_scheduler.LRScheduler,
    grad_clip: float,
) -> tuple:
    """Run one mixed-precision forward/backward/optimizer step for a single mini-batch.

    Args:
        model: Model being trained.
        batch_images: Mini-batch tensor on the training device.
        batch_targets: List of target dictionaries for the mini-batch.
        loss_fn: Callable computing scalar loss or ``(loss, metrics_dict)``.
        forward_fn: Optional custom forward hook receiving ``(model, batch_images, batch_targets)``.
        optimizer: Optimizer instance updating ``model`` parameters.
        scaler: CUDA AMP gradient scaler.
        schedule: Learning-rate scheduler stepped once per batch.
        grad_clip: Maximum gradient norm threshold applied after unscaling.

    Returns:
        Tuple ``(loss_value, extra_metrics_dict)`` as Python scalars.
    """
    with torch.autocast("cuda", dtype=torch.float16):
        # forward_fn lets training-only patches (e.g., DN-DETR noisy GT queries) consume batch_targets.
        outputs = (
            model(batch_images)
            if forward_fn is None
            else forward_fn(model, batch_images, batch_targets)
        )
    loss, batch_extra = _unpack_loss(loss_fn(outputs, batch_targets))

    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    schedule.step()
    return float(loss.item()), batch_extra


def _train_one_epoch(
    model: nn.Module,
    train_images: torch.Tensor,
    train_targets: list,
    *,
    batch_size: int,
    steps_per_epoch: int,
    loss_fn: Callable,
    forward_fn: Callable | None,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    schedule: torch.optim.lr_scheduler.LRScheduler,
    grad_clip: float,
) -> tuple:
    """Train one full epoch over shuffled mini-batches and average logged losses.

    Args:
        model: Model in training mode.
        train_images: Full training image tensor.
        train_targets: Full list of training target dictionaries.
        batch_size: Mini-batch size.
        steps_per_epoch: Number of batches per epoch used for averaging.
        loss_fn: Loss callable passed to ``_train_step``.
        forward_fn: Optional forward hook passed to ``_train_step``.
        optimizer: Optimizer instance.
        scaler: AMP gradient scaler.
        schedule: Per-step learning-rate scheduler.
        grad_clip: Gradient norm clip value.

    Returns:
        Tuple ``(mean_loss, mean_extra_metrics)`` rounded to 5 decimal places.
    """
    model.train()
    total_loss = 0.0
    extra_sums = {}
    for batch in torch.randperm(len(train_images), device=device).split(batch_size):
        batch_images = train_images[batch]
        batch_targets = [train_targets[i] for i in batch.tolist()]
        loss_val, batch_extra = _train_step(
            model,
            batch_images,
            batch_targets,
            loss_fn=loss_fn,
            forward_fn=forward_fn,
            optimizer=optimizer,
            scaler=scaler,
            schedule=schedule,
            grad_clip=grad_clip,
        )
        total_loss += loss_val
        for key, value in batch_extra.items():
            extra_sums[key] = extra_sums.get(key, 0.0) + float(value)

    extra_means = {key: round(val / steps_per_epoch, 5) for key, val in extra_sums.items()}
    return round(total_loss / steps_per_epoch, 5), extra_means


def _format_epoch_log(
    label: str,
    seed: int,
    epoch_1based: int,
    total_epochs: int,
    entry: dict,
    elapsed: float,
) -> str:
    """Format a compact progress log line for console output and persistent Drive logs.

    Args:
        label: Variant or run display label.
        seed: Random seed of the current run.
        epoch_1based: Current epoch index starting at 1.
        total_epochs: Total configured epochs.
        entry: Epoch history dictionary containing ``loss`` and optional custom scalar terms.
        elapsed: Total wall-clock seconds elapsed since training start.

    Returns:
        Formatted single-line progress string.
    """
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
    """Train a DETR-style model from scratch on the fixed Task 7 training set.

    Args:
        train_images: Optional override tensor for training images. Loaded if omitted.
        train_targets: Optional override list for training targets. Loaded if omitted.
        model_fn: Zero-argument callable returning an initialized ``nn.Module``.
        loss_fn: Callable ``(model_out, batch_targets) -> scalar_loss`` or ``(loss, metrics_dict)``.
        forward_fn: Optional ``(model, images_batch, batch_targets) -> model_out`` hook.
        on_epoch_end: Optional ``(epoch_1based, model, entry_dict) -> dict | None`` hook.
        epochs: Number of training epochs (max 30 unless ``allow_long_part1=True``).
        seed: Reproducibility seed passed to ``set_all_seeds``.
        lr: Maximum OneCycleLR learning rate.
        batch_size: Mini-batch size.
        weight_decay: AdamW weight decay factor.
        grad_clip: Max L2 gradient norm before clipping.
        pct_start: OneCycleLR warmup fraction.
        allow_long_part1: Must stay ``False`` in Part 2 to enforce the 30-epoch budget.
        log_every: Console log frequency in epochs.
        label: Human-readable run tag included in log lines.

    Returns:
        Dictionary ``{"model": model, "history": history, "train_time_sec": float, "epochs": int, "seed": int}``.
    """
    if not allow_long_part1:
        # Enforce the Task 7 card limit (max 30 epochs for Part 2 methods; longer runs only in Part 1).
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
        mean_loss, extra_means = _train_one_epoch(
            model,
            train_images,
            train_targets,
            batch_size=batch_size,
            steps_per_epoch=steps_per_epoch,
            loss_fn=loss_fn,
            forward_fn=forward_fn,
            optimizer=optimizer,
            scaler=scaler,
            schedule=schedule,
            grad_clip=grad_clip,
        )
        elapsed = time.time() - start
        entry = {
            "epoch": epoch + 1,
            "loss": mean_loss,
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

