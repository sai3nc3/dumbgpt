"""Black-box acceptance tests for training pipeline, saved checkpoint, and benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minigpt.checkpoint import load_checkpoint  # noqa: E402
from minigpt.model import GPTConfig, MiniGPT  # noqa: E402
from minigpt.tokenizer import CharTokenizer  # noqa: E402


def _extract_json_object(stdout: str) -> dict:
    """Parse JSON either from pure stdout or from an embedded JSON object."""
    text = stdout.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise AssertionError(f"Could not locate JSON object in stdout:\n{stdout}")


class TestTrainingAndBenchmark(unittest.TestCase):
    """Verify synthetic training behavior, saved Shakespeare artifacts, and benchmark."""

    def test_synthetic_training_decreasing_loss_and_val_fallback(self) -> None:
        from minigpt.trainer import TrainConfig, select_device, train_model

        # Repetitive synthetic text so a tiny model quickly reduces loss.
        corpus = "ROMEO: O, she doth teach the torches to burn bright!\n" * 8
        tokenizer = CharTokenizer.from_text(corpus)
        ids = torch.tensor(tokenizer.encode(corpus), dtype=torch.long)

        cfg = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=16,
            n_layer=2,
            n_head=2,
            n_embd=32,
            dropout=0.0,
        )
        model = MiniGPT(cfg)
        device = select_device("cpu")

        # Short corpus (~400 chars * 0.1 = 40 -> wait: make val_fraction small so val_ids <= block_size).
        short_corpus = "ROMEO: speak!\n" * 4  # 56 chars -> 90% = 50 > 16, 10% = 6 <= 16
        short_ids = torch.tensor(tokenizer.encode(short_corpus), dtype=torch.long)
        short_cfg = TrainConfig(
            batch_size=4,
            max_steps=25,
            learning_rate=3e-3,
            min_lr=1e-3,
            warmup_steps=5,
            eval_interval=10,
            eval_batches=2,
            val_fraction=0.1,
            seed=42,
        )
        metrics = train_model(model, short_ids, short_cfg, device)
        self.assertTrue(metrics["all_finite"])
        self.assertTrue(metrics["val_fallback_to_train"])
        self.assertTrue(math.isfinite(metrics["initial_loss"]))
        self.assertTrue(math.isfinite(metrics["final_loss"]))
        self.assertLess(metrics["final_loss"], metrics["initial_loss"])
        self.assertGreater(metrics["train_steps_per_sec"], 0.0)
        self.assertGreater(metrics["train_tokens_per_sec"], 0.0)

        history = metrics["history"]
        self.assertGreaterEqual(len(history), 2)
        self.assertEqual(history[0]["step"], 1)
        self.assertEqual(history[-1]["step"], short_cfg.max_steps)
        for entry in history:
            self.assertTrue(math.isfinite(entry["train_loss"]))
            self.assertTrue(math.isfinite(entry["val_loss"]))

        # Full split (val_ids > block_size) sets val_fallback_to_train=False.
        normal_cfg = TrainConfig(
            batch_size=4,
            max_steps=10,
            learning_rate=2e-3,
            warmup_steps=2,
            eval_interval=5,
            eval_batches=2,
            val_fraction=0.2,
            seed=42,
        )
        normal_metrics = train_model(MiniGPT(cfg), ids, normal_cfg, device)
        self.assertFalse(normal_metrics["val_fallback_to_train"])
        self.assertTrue(normal_metrics["all_finite"])

        # Too-short train_ids <= block_size raises ValueError.
        too_short = torch.tensor(tokenizer.encode("abcde"), dtype=torch.long)
        with self.assertRaises(ValueError):
            train_model(MiniGPT(cfg), too_short, short_cfg, device)

    def test_saved_shakespeare_checkpoint_and_metrics_exist_and_are_valid(self) -> None:
        ckpt_path = PROJECT_ROOT / "checkpoints" / "minigpt_shakespeare.pt"
        metrics_path = PROJECT_ROOT / "checkpoints" / "training_metrics.json"

        self.assertTrue(ckpt_path.is_file(), f"Missing trained checkpoint: {ckpt_path}")
        self.assertTrue(metrics_path.is_file(), f"Missing training metrics JSON: {metrics_path}")

        model, tokenizer, metadata = load_checkpoint(ckpt_path, device="cpu")
        self.assertGreater(model.count_parameters(), 100_000)
        self.assertGreaterEqual(tokenizer.vocab_size, 68)
        self.assertIsInstance(metadata, dict)

        prompt_ids = torch.tensor([tokenizer.encode("ROMEO:\n")], dtype=torch.long)
        out = model.generate(prompt_ids, max_new_tokens=16, temperature=0.8, top_k=20)
        self.assertEqual(out.shape, (1, prompt_ids.size(1) + 16))
        reply = tokenizer.decode(out[0, prompt_ids.size(1) :].tolist(), skip_special_tokens=True)
        self.assertIsInstance(reply, str)

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertTrue(metrics["all_finite"])
        self.assertTrue(math.isfinite(metrics["initial_loss"]))
        self.assertTrue(math.isfinite(metrics["final_loss"]))
        self.assertLess(metrics["final_loss"], metrics["initial_loss"])
        self.assertGreater(len(metrics["history"]), 1)
        for row in metrics["history"]:
            self.assertTrue(math.isfinite(row["train_loss"]))
            self.assertTrue(math.isfinite(row["val_loss"]))

    def test_benchmark_script_reports_finite_throughput_and_params(self) -> None:
        bench_script = PROJECT_ROOT / "scripts" / "benchmark.py"
        self.assertTrue(bench_script.is_file(), f"Missing benchmark script: {bench_script}")

        proc = subprocess.run(
            [sys.executable, str(bench_script)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"benchmark.py failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

        report = _extract_json_object(proc.stdout)
        required_keys = (
            "param_count",
            "device",
            "train_steps_per_sec",
            "train_tokens_per_sec",
            "inference_tokens_per_sec",
            "loss_initial",
            "loss_final",
            "all_finite",
        )
        for key in required_keys:
            self.assertIn(key, report, f"Missing key {key!r} in benchmark output")

        self.assertTrue(report["all_finite"])
        self.assertGreater(report["param_count"], 100_000)
        for numeric_key in (
            "train_steps_per_sec",
            "train_tokens_per_sec",
            "inference_tokens_per_sec",
            "loss_initial",
            "loss_final",
        ):
            val = float(report[numeric_key])
            self.assertTrue(math.isfinite(val), f"{numeric_key} is not finite: {val}")
            self.assertGreater(val, 0.0, f"{numeric_key} must be positive: {val}")


if __name__ == "__main__":
    unittest.main()
