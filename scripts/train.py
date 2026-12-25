#!/usr/bin/env python3
"""Train Mini-GPT on the safety-verified TinyShakespeare corpus.

Safety gate runs first: verifies SAFETY_CHECK.md exists and checks the dataset
SHA-256 + UTF-8/payload safety via minigpt.safety.verify_dataset_file() before
tokenizing or training.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Optional

import torch

# Ensure the project root is importable regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minigpt.checkpoint import save_checkpoint  # noqa: E402
from minigpt.model import GPTConfig, MiniGPT  # noqa: E402
from minigpt.safety import SafetyCheckError, verify_dataset_file  # noqa: E402
from minigpt.tokenizer import CharTokenizer  # noqa: E402
from minigpt.trainer import TrainConfig, select_device, train_model  # noqa: E402

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "tinyshakespeare.txt"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "minigpt_shakespeare.pt"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "checkpoints" / "training_metrics.json"
SAFETY_REPORT_PATH = PROJECT_ROOT / "SAFETY_CHECK.md"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for Mini-GPT training."""
    parser = argparse.ArgumentParser(
        description="Train Mini-GPT on safety-checked TinyShakespeare text."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to verified training text file.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=500,
        help="Number of optimization steps to train (default: 500).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps"),
        default="auto",
        help="Compute device to train on (default: auto).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Output path for saved weights_only checkpoint.",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Output path for JSON training metrics.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training mini-batch size (default: 32).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Peak AdamW learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    return parser.parse_args(argv)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON dictionary with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(payload, tmp_file, indent=2)
            tmp_file.write("\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(str(tmp_path), str(path))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def main(argv: Optional[list[str]] = None) -> int:
    """Run safety checks, train MiniGPT, save checkpoint & metrics, and sample text."""
    args = parse_args(argv)

    # 1. Safety gate FIRST: confirm SAFETY_CHECK.md exists and dataset passes verification.
    if not SAFETY_REPORT_PATH.is_file():
        print(
            f"[ERROR] Safety report not found at {SAFETY_REPORT_PATH}. "
            "Run '.venv/bin/python scripts/safety_check.py --fetch-data --write-report --verify' first.",
            file=sys.stderr,
        )
        return 1

    try:
        data_check = verify_dataset_file(args.data)
    except SafetyCheckError as exc:
        print(f"[ERROR] Dataset safety verification failed: {exc}", file=sys.stderr)
        return 1

    print(
        "[SAFETY GATE PASSED] "
        f"path={data_check['path']} "
        f"bytes={data_check['byte_count']} "
        f"sha256={data_check['sha256'][:16]}..."
    )

    # 2. Load verified text, build tokenizer, encode corpus, and construct model.
    raw_text = args.data.read_text(encoding="utf-8", errors="strict")
    tokenizer = CharTokenizer.from_text(raw_text)
    token_ids = torch.tensor(
        tokenizer.encode(raw_text, add_bos=False, add_eos=False),
        dtype=torch.long,
    )

    gpt_cfg = GPTConfig(vocab_size=tokenizer.vocab_size)
    model = MiniGPT(gpt_cfg)
    param_count = int(model.count_parameters())
    device = select_device(args.device)

    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        max_steps=args.steps,
        learning_rate=args.lr,
        seed=args.seed,
    )

    print(
        f"[TRAINING START] device={device.type} params={param_count:,} "
        f"vocab_size={tokenizer.vocab_size} tokens={len(token_ids):,} "
        f"steps={train_cfg.max_steps} batch_size={train_cfg.batch_size}"
    )

    # 3. Run deterministic training loop.
    metrics = train_model(model, token_ids, train_cfg, device)

    if not metrics.get("all_finite", False):
        print("[ERROR] Training produced non-finite loss values.", file=sys.stderr)
        return 1
    if not (metrics["final_loss"] < metrics["initial_loss"]):
        print(
            f"[ERROR] Training loss did not decrease: "
            f"initial={metrics['initial_loss']:.4f}, final={metrics['final_loss']:.4f}",
            file=sys.stderr,
        )
        return 1

    # 4. Save checkpoint (strictly JSON-safe primitive metadata) and metrics JSON.
    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    checkpoint_metadata: dict[str, Any] = {
        "dataset": "tinyshakespeare",
        "dataset_sha256": str(data_check["sha256"]),
        "trained_at_utc": trained_at,
        "device": str(device.type),
        "param_count": int(param_count),
        "max_steps": int(train_cfg.max_steps),
        "batch_size": int(train_cfg.batch_size),
        "seed": int(train_cfg.seed),
        "initial_loss": float(metrics["initial_loss"]),
        "final_loss": float(metrics["final_loss"]),
        "best_val_loss": float(metrics["best_val_loss"]),
        "all_finite": bool(metrics["all_finite"]),
        "train_steps_per_sec": float(metrics["train_steps_per_sec"]),
        "train_tokens_per_sec": float(metrics["train_tokens_per_sec"]),
    }

    saved_ckpt = save_checkpoint(
        args.out,
        model=model,
        tokenizer=tokenizer,
        metadata=checkpoint_metadata,
    )

    metrics_payload: dict[str, Any] = {
        "trained_at_utc": trained_at,
        "dataset": "tinyshakespeare",
        "dataset_sha256": str(data_check["sha256"]),
        "checkpoint_path": str(saved_ckpt),
        "device": str(device.type),
        "param_count": int(param_count),
        "vocab_size": int(tokenizer.vocab_size),
        "corpus_tokens": int(len(token_ids)),
        "model_config": gpt_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        **metrics,
    }
    _write_json_atomic(args.metrics_out, metrics_payload)

    print(
        "[TRAINING COMPLETE] "
        f"initial_loss={metrics['initial_loss']:.4f} "
        f"final_loss={metrics['final_loss']:.4f} "
        f"best_val_loss={metrics['best_val_loss']:.4f} "
        f"steps_per_sec={metrics['train_steps_per_sec']:.2f} "
        f"tokens_per_sec={metrics['train_tokens_per_sec']:.1f} "
        f"elapsed={metrics['elapsed_sec']:.2f}s"
    )
    print(f"Saved checkpoint: {saved_ckpt}")
    print(f"Saved metrics: {args.metrics_out}")

    # 5. Print a sample generation for quick visual inspection.
    sample_prompt = "ROMEO:\n"
    prompt_ids = tokenizer.encode(sample_prompt, add_bos=False, add_eos=False)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    sample_gen = torch.Generator(device="cpu").manual_seed(args.seed)
    generated_tensor = model.generate(
        prompt_tensor,
        max_new_tokens=160,
        temperature=0.8,
        top_k=40,
        generator=sample_gen,
    )
    generated_text = tokenizer.decode(
        generated_tensor[0].tolist(),
        skip_special_tokens=True,
    )
    print("\n--- Sample Generation ---")
    print(generated_text)
    print("-------------------------")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
