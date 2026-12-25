"""Training loop, learning rate schedule, and device helpers for Mini-GPT.

Provides beginner-friendly, deterministic training utilities with:
- Automatic or explicit CPU / Apple MPS device selection and synchronization
- Train/validation token splitting with clean fallback for tiny synthetic corpora
- AdamW optimization with linear warmup and cosine learning rate decay
- Gradient clipping and strict per-step NaN/Inf loss verification
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

from minigpt.model import MiniGPT


def select_device(requested: str = "auto") -> torch.device:
    """Select and validate the compute device ('auto', 'cpu', or 'mps')."""
    if not isinstance(requested, str):
        raise ValueError(
            f"Requested device must be a string ('auto', 'cpu', or 'mps'), got {requested!r}."
        )

    normalized = requested.strip().lower()
    mps_backend = getattr(torch.backends, "mps", None)
    mps_ready = bool(
        mps_backend is not None and mps_backend.is_available() and mps_backend.is_built()
    )

    if normalized == "auto":
        return torch.device("mps" if mps_ready else "cpu")
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized == "mps":
        if not mps_ready:
            raise ValueError("Requested device 'mps' is not available on this machine.")
        return torch.device("mps")

    raise ValueError(
        f"Unknown device {requested!r}. Expected 'auto', 'cpu', or 'mps'."
    )


def sync_device(device: torch.device) -> None:
    """Synchronize asynchronous device execution (MPS) before reading timers."""
    resolved = torch.device(device)
    if resolved.type == "mps":
        mps_mod = getattr(torch, "mps", None)
        if mps_mod is not None and hasattr(mps_mod, "synchronize"):
            mps_mod.synchronize()


@dataclass
class TrainConfig:
    """Hyperparameters controlling the Mini-GPT training loop."""

    batch_size: int = 32
    max_steps: int = 500
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 40
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_batches: int = 10
    val_fraction: float = 0.1
    seed: int = 42

    def validate(self) -> None:
        """Validate training hyperparameters and raise ValueError on invalid settings."""
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError(f"batch_size must be a positive int, got {self.batch_size!r}")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps <= 0:
            raise ValueError(f"max_steps must be a positive int, got {self.max_steps!r}")
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or not math.isfinite(float(self.learning_rate))
            or float(self.learning_rate) <= 0.0
        ):
            raise ValueError(f"learning_rate must be finite and > 0, got {self.learning_rate!r}")
        if (
            isinstance(self.min_lr, bool)
            or not isinstance(self.min_lr, (int, float))
            or not math.isfinite(float(self.min_lr))
            or float(self.min_lr) < 0.0
            or float(self.min_lr) > float(self.learning_rate)
        ):
            raise ValueError(
                f"min_lr must be in [0, learning_rate], got {self.min_lr!r}"
            )
        if isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int) or self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be a non-negative int, got {self.warmup_steps!r}")
        if (
            isinstance(self.weight_decay, bool)
            or not isinstance(self.weight_decay, (int, float))
            or not math.isfinite(float(self.weight_decay))
            or float(self.weight_decay) < 0.0
        ):
            raise ValueError(f"weight_decay must be finite and >= 0, got {self.weight_decay!r}")
        if (
            isinstance(self.grad_clip, bool)
            or not isinstance(self.grad_clip, (int, float))
            or not math.isfinite(float(self.grad_clip))
            or float(self.grad_clip) < 0.0
        ):
            raise ValueError(f"grad_clip must be finite and >= 0, got {self.grad_clip!r}")
        if isinstance(self.eval_interval, bool) or not isinstance(self.eval_interval, int) or self.eval_interval <= 0:
            raise ValueError(f"eval_interval must be a positive int, got {self.eval_interval!r}")
        if isinstance(self.eval_batches, bool) or not isinstance(self.eval_batches, int) or self.eval_batches <= 0:
            raise ValueError(f"eval_batches must be a positive int, got {self.eval_batches!r}")
        if (
            isinstance(self.val_fraction, bool)
            or not isinstance(self.val_fraction, (int, float))
            or not math.isfinite(float(self.val_fraction))
            or not (0.0 <= float(self.val_fraction) < 1.0)
        ):
            raise ValueError(f"val_fraction must be in [0.0, 1.0), got {self.val_fraction!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an int, got {self.seed!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-safe dictionary."""
        self.validate()
        raw = asdict(self)
        return {
            "batch_size": int(raw["batch_size"]),
            "max_steps": int(raw["max_steps"]),
            "learning_rate": float(raw["learning_rate"]),
            "min_lr": float(raw["min_lr"]),
            "warmup_steps": int(raw["warmup_steps"]),
            "weight_decay": float(raw["weight_decay"]),
            "grad_clip": float(raw["grad_clip"]),
            "eval_interval": int(raw["eval_interval"]),
            "eval_batches": int(raw["eval_batches"]),
            "val_fraction": float(raw["val_fraction"]),
            "seed": int(raw["seed"]),
        }


def _compute_lr(step: int, cfg: TrainConfig) -> float:
    """Compute learning rate at 1-indexed step using linear warmup + cosine decay."""
    if cfg.warmup_steps > 0 and step <= cfg.warmup_steps:
        return float(cfg.learning_rate) * (float(step) / float(cfg.warmup_steps))

    if cfg.max_steps <= cfg.warmup_steps:
        return float(cfg.learning_rate)

    decay_steps = cfg.max_steps - cfg.warmup_steps
    progress = float(step - cfg.warmup_steps) / float(decay_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(cfg.min_lr) + (float(cfg.learning_rate) - float(cfg.min_lr)) * cosine_factor


def _sample_batch(
    data_ids: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (input, target) token sequences deterministically on CPU."""
    max_start = int(data_ids.size(0)) - block_size
    if max_start <= 0:
        raise ValueError(
            f"Token sequence length ({data_ids.size(0)}) must exceed block_size ({block_size})."
        )

    starts = torch.randint(0, max_start, (batch_size,), generator=generator, device="cpu")
    offsets = torch.arange(block_size, dtype=torch.long, device="cpu")
    indices = starts.unsqueeze(1) + offsets.unsqueeze(0)
    x = data_ids[indices].to(device)
    y = data_ids[indices + 1].to(device)
    return x, y


@torch.no_grad()
def _evaluate_loss(
    model: MiniGPT,
    eval_ids: torch.Tensor,
    train_cfg: TrainConfig,
    device: torch.device,
) -> float:
    """Estimate mean cross-entropy loss over deterministic evaluation batches."""
    was_training = model.training
    model.eval()
    eval_generator = torch.Generator(device="cpu").manual_seed(train_cfg.seed + 1)
    total_loss = 0.0
    try:
        for _ in range(train_cfg.eval_batches):
            x, y = _sample_batch(
                data_ids=eval_ids,
                batch_size=train_cfg.batch_size,
                block_size=model.config.block_size,
                generator=eval_generator,
                device=device,
            )
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("Model returned None loss during evaluation.")
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite validation loss encountered: {loss_val!r}")
            total_loss += loss_val
    finally:
        model.train(was_training)

    return total_loss / float(train_cfg.eval_batches)


def train_model(
    model: MiniGPT,
    token_ids: torch.Tensor,
    train_cfg: TrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Train MiniGPT on 1D token IDs and return structured metrics and loss history."""
    train_cfg.validate()
    if not isinstance(token_ids, torch.Tensor) or token_ids.ndim != 1:
        raise ValueError("token_ids must be a 1D torch.Tensor of token IDs.")

    cpu_tokens = token_ids.detach().to(dtype=torch.long, device="cpu")
    block_size = model.config.block_size

    split_idx = int(len(cpu_tokens) * (1.0 - float(train_cfg.val_fraction)))
    train_ids = cpu_tokens[:split_idx]
    val_ids = cpu_tokens[split_idx:]

    if len(train_ids) <= block_size:
        raise ValueError(
            f"Insufficient training tokens ({len(train_ids)}) for block_size={block_size}. "
            "Provide a longer corpus or smaller block_size/val_fraction."
        )

    # For very short corpora (e.g., synthetic unit tests), fall back cleanly to train_ids.
    if len(val_ids) <= block_size:
        eval_ids = train_ids
        val_fallback_to_train = True
    else:
        eval_ids = val_ids
        val_fallback_to_train = False

    target_device = torch.device(device)
    model.to(target_device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.learning_rate),
        weight_decay=float(train_cfg.weight_decay),
    )
    batch_generator = torch.Generator(device="cpu").manual_seed(train_cfg.seed)

    history: list[dict[str, Any]] = []
    initial_loss: float = 0.0
    final_loss: float = 0.0
    total_tokens_processed = 0
    tokens_per_step = train_cfg.batch_size * block_size

    sync_device(target_device)
    start_time = time.perf_counter()

    model.train()
    for step in range(1, train_cfg.max_steps + 1):
        lr = _compute_lr(step, train_cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        x, y = _sample_batch(
            data_ids=train_ids,
            batch_size=train_cfg.batch_size,
            block_size=block_size,
            generator=batch_generator,
            device=target_device,
        )

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if loss is None:
            raise RuntimeError("Model returned None loss during training.")

        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            raise RuntimeError(
                f"Non-finite training loss at step {step}: {loss_val!r}"
            )

        loss.backward()
        if train_cfg.grad_clip > 0.0:
            nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.grad_clip))
        optimizer.step()

        total_tokens_processed += tokens_per_step
        if step == 1:
            initial_loss = loss_val
        if step == train_cfg.max_steps:
            final_loss = loss_val

        should_eval = (
            step == 1
            or (step % train_cfg.eval_interval == 0)
            or step == train_cfg.max_steps
        )
        if should_eval:
            val_loss = _evaluate_loss(model, eval_ids, train_cfg, target_device)
            sync_device(target_device)
            step_elapsed = max(time.perf_counter() - start_time, 1e-9)
            history.append(
                {
                    "step": int(step),
                    "train_loss": float(loss_val),
                    "val_loss": float(val_loss),
                    "lr": float(lr),
                    "elapsed_sec": float(step_elapsed),
                }
            )
            model.train()

    sync_device(target_device)
    total_elapsed = max(time.perf_counter() - start_time, 1e-9)
    model.eval()

    best_val_loss = min(entry["val_loss"] for entry in history)
    all_finite = all(
        math.isfinite(entry["train_loss"]) and math.isfinite(entry["val_loss"])
        for entry in history
    ) and math.isfinite(initial_loss) and math.isfinite(final_loss)

    return {
        "initial_loss": float(initial_loss),
        "final_loss": float(final_loss),
        "best_val_loss": float(best_val_loss),
        "all_finite": bool(all_finite),
        "val_fallback_to_train": bool(val_fallback_to_train),
        "total_tokens_processed": int(total_tokens_processed),
        "elapsed_sec": float(total_elapsed),
        "train_steps_per_sec": float(train_cfg.max_steps) / total_elapsed,
        "train_tokens_per_sec": float(total_tokens_processed) / total_elapsed,
        "history": history,
    }
