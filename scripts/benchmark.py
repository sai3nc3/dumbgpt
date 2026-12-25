#!/usr/bin/env python3
"""Automated end-to-end training & inference throughput benchmark for Mini-GPT.

Measures:
1. Short reproducible training run (default 20 steps) verifying finite loss and
   computing train_steps_per_sec and train_tokens_per_sec.
2. Timed autoregressive inference (default max_new_tokens=100) using the saved
   checkpoint (if present) or a fresh MiniGPT instance, measuring
   inference_tokens_per_sec and verifying finite logits.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Optional

import torch

# Ensure the project root is importable regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minigpt.checkpoint import load_checkpoint  # noqa: E402
from minigpt.model import GPTConfig, MiniGPT  # noqa: E402
from minigpt.safety import SafetyCheckError, verify_dataset_file  # noqa: E402
from minigpt.tokenizer import CharTokenizer  # noqa: E402
from minigpt.trainer import TrainConfig, select_device, sync_device, train_model  # noqa: E402

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "tinyshakespeare.txt"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "minigpt_shakespeare.pt"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line options for the Mini-GPT benchmark."""
    parser = argparse.ArgumentParser(
        description="Run automated training and inference throughput benchmarks."
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=20,
        help="Number of training steps for the throughput benchmark (default: 20).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=100,
        help="Number of new tokens to generate during timed inference (default: 100).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for the training throughput check (default: 32).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps"),
        default="auto",
        help="Compute device ('auto', 'cpu', or 'mps').",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to trained checkpoint to benchmark for inference.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to safety-verified dataset file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    return parser.parse_args(argv)


def run_benchmark(
    *,
    steps: int = 20,
    max_new_tokens: int = 100,
    batch_size: int = 32,
    device_name: str = "auto",
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    data_path: Path = DEFAULT_DATA_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute training + inference benchmark and return structured metrics."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")

    device = select_device(device_name)

    # Verify dataset safety before reading tokens for the training throughput test.
    if data_path.is_file():
        verify_dataset_file(data_path)
        corpus_text = data_path.read_text(encoding="utf-8", errors="strict")
        tokenizer = CharTokenizer.from_text(corpus_text)
        token_ids = torch.tensor(
            tokenizer.encode(corpus_text, add_bos=False, add_eos=False),
            dtype=torch.long,
        )
    else:
        # Fallback synthetic corpus only when data file is absent (e.g., isolated env).
        fallback_chars = (
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?\n'-"
        )
        tokenizer = CharTokenizer.from_text(fallback_chars)
        repeated = (fallback_chars * 80)[:4096]
        token_ids = torch.tensor(
            tokenizer.encode(repeated, add_bos=False, add_eos=False),
            dtype=torch.long,
        )

    # 1. Reproducible short training throughput check.
    bench_cfg = GPTConfig(vocab_size=tokenizer.vocab_size)
    bench_model = MiniGPT(bench_cfg)
    bench_train_cfg = TrainConfig(
        batch_size=batch_size,
        max_steps=steps,
        learning_rate=1e-3,
        min_lr=1e-4,
        warmup_steps=min(5, steps),
        eval_interval=steps,
        eval_batches=4,
        seed=seed,
    )
    train_metrics = train_model(bench_model, token_ids, bench_train_cfg, device)

    loss_initial = float(train_metrics["initial_loss"])
    loss_final = float(train_metrics["final_loss"])
    train_all_finite = bool(train_metrics["all_finite"])

    # 2. Load checkpoint if present (otherwise benchmark a fresh model).
    checkpoint_loaded = False
    if checkpoint_path.is_file():
        inf_model, inf_tokenizer, _ = load_checkpoint(checkpoint_path, device=device)
        checkpoint_loaded = True
    else:
        inf_model = MiniGPT(GPTConfig(vocab_size=tokenizer.vocab_size)).to(device)
        inf_model.eval()
        inf_tokenizer = tokenizer

    param_count = int(inf_model.count_parameters())
    prompt_text = "ROMEO:\n"
    prompt_ids = inf_tokenizer.encode(prompt_text, add_bos=False, add_eos=False)
    if not prompt_ids:
        prompt_ids = [int(inf_tokenizer.bos_id)]

    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # Verify forward logits are finite on the inference model.
    with torch.no_grad():
        logits, _ = inf_model(prompt_tensor)
        logits_finite = bool(torch.isfinite(logits).all().item())

    # Warm up one short generation step so device kernel compilation doesn't skew timing.
    warmup_gen = torch.Generator(device="cpu").manual_seed(seed)
    _ = inf_model.generate(
        prompt_tensor,
        max_new_tokens=1,
        temperature=0.8,
        top_k=40,
        generator=warmup_gen,
    )

    inf_generator = torch.Generator(device="cpu").manual_seed(seed)
    sync_device(device)
    t0 = time.perf_counter()
    output_tensor = inf_model.generate(
        prompt_tensor,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        top_k=40,
        generator=inf_generator,
    )
    sync_device(device)
    inf_elapsed = max(time.perf_counter() - t0, 1e-9)

    generated_tokens = int(output_tensor.size(1) - prompt_tensor.size(1))
    inference_tokens_per_sec = float(generated_tokens) / inf_elapsed

    all_finite = (
        train_all_finite
        and logits_finite
        and math.isfinite(loss_initial)
        and math.isfinite(loss_final)
        and math.isfinite(float(train_metrics["train_steps_per_sec"]))
        and math.isfinite(float(train_metrics["train_tokens_per_sec"]))
        and math.isfinite(inference_tokens_per_sec)
    )

    return {
        "param_count": param_count,
        "device": str(device.type),
        "bench_steps": int(steps),
        "max_new_tokens": int(max_new_tokens),
        "train_steps_per_sec": round(float(train_metrics["train_steps_per_sec"]), 3),
        "train_tokens_per_sec": round(float(train_metrics["train_tokens_per_sec"]), 2),
        "inference_tokens_per_sec": round(inference_tokens_per_sec, 2),
        "loss_initial": round(loss_initial, 6),
        "loss_final": round(loss_final, 6),
        "all_finite": bool(all_finite),
        "checkpoint_loaded": bool(checkpoint_loaded),
        "train_elapsed_sec": round(float(train_metrics["elapsed_sec"]), 4),
        "inference_elapsed_sec": round(inf_elapsed, 4),
    }


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for running the benchmark and printing summary + JSON."""
    args = parse_args(argv)
    try:
        results = run_benchmark(
            steps=args.steps,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            device_name=args.device,
            checkpoint_path=args.checkpoint,
            data_path=args.data,
            seed=args.seed,
        )
    except (SafetyCheckError, ValueError, RuntimeError, OSError) as exc:
        print(f"[BENCHMARK ERROR] {exc}", file=sys.stderr)
        return 1

    print("Mini-GPT Benchmark Summary")
    print(f"  device:                   {results['device']}")
    print(f"  param_count:              {results['param_count']:,}")
    print(f"  checkpoint_loaded:        {results['checkpoint_loaded']}")
    print(f"  loss_initial:             {results['loss_initial']:.4f}")
    print(f"  loss_final:               {results['loss_final']:.4f}")
    print(f"  all_finite:               {results['all_finite']}")
    print(f"  train_steps_per_sec:      {results['train_steps_per_sec']:.2f}")
    print(f"  train_tokens_per_sec:     {results['train_tokens_per_sec']:.1f}")
    print(f"  inference_tokens_per_sec: {results['inference_tokens_per_sec']:.1f}")
    print("")
    print(json.dumps(results, indent=2))

    return 0 if results["all_finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
