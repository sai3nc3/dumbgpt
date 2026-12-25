"""Black-box acceptance tests for CharTokenizer, MiniGPT, and safe checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minigpt.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from minigpt.model import GPTConfig, MiniGPT  # noqa: E402
from minigpt.tokenizer import BOS_TOKEN, EOS_TOKEN, UNK_TOKEN, CharTokenizer  # noqa: E402


class TestCharTokenizer(unittest.TestCase):
    """Test character-level tokenization, OOD handling, and JSON round-trip."""

    def setUp(self) -> None:
        self.tokenizer = CharTokenizer.from_text("Hello, world!\n")

    def test_special_token_ids_and_round_trip(self) -> None:
        self.assertEqual(self.tokenizer.unk_id, 0)
        self.assertEqual(self.tokenizer.bos_id, 1)
        self.assertEqual(self.tokenizer.eos_id, 2)
        self.assertEqual(self.tokenizer.vocab_size, 3 + len(set("Hello, world!\n")))

        sample = "Hello, world!"
        ids = self.tokenizer.encode(sample)
        self.assertEqual(self.tokenizer.decode(ids), sample)

        bos_eos_ids = self.tokenizer.encode(sample, add_bos=True, add_eos=True)
        self.assertEqual(bos_eos_ids[0], self.tokenizer.bos_id)
        self.assertEqual(bos_eos_ids[-1], self.tokenizer.eos_id)
        self.assertEqual(self.tokenizer.decode(bos_eos_ids, skip_special_tokens=True), sample)

        rendered = self.tokenizer.decode(bos_eos_ids, skip_special_tokens=False)
        self.assertTrue(rendered.startswith(BOS_TOKEN))
        self.assertTrue(rendered.endswith(EOS_TOKEN))

    def test_ood_emoji_and_out_of_range_ids_are_safe(self) -> None:
        ood_text = "Hello 🚀 世界"
        self.assertGreaterEqual(self.tokenizer.count_unknowns(ood_text), 3)

        ids = self.tokenizer.encode(ood_text)
        self.assertEqual(len(ids), len(ood_text))
        self.assertIn(self.tokenizer.unk_id, ids)

        decoded_skipped = self.tokenizer.decode(ids, skip_special_tokens=True)
        self.assertIn("Hello", decoded_skipped)
        self.assertNotIn(UNK_TOKEN, decoded_skipped)

        decoded_kept = self.tokenizer.decode(ids, skip_special_tokens=False)
        self.assertIn(UNK_TOKEN, decoded_kept)

        # Out-of-range IDs must never raise IndexError/KeyError.
        safe_out = self.tokenizer.decode([-5, self.tokenizer.vocab_size + 100, ids[0]], skip_special_tokens=True)
        self.assertEqual(safe_out, "H")
        safe_out_kept = self.tokenizer.decode([-1, 99999], skip_special_tokens=False)
        self.assertEqual(safe_out_kept, UNK_TOKEN + UNK_TOKEN)

    def test_dict_and_json_round_trip(self) -> None:
        payload = self.tokenizer.to_dict()
        serialized = json.dumps(payload)
        reconstructed = CharTokenizer.from_dict(json.loads(serialized))
        self.assertEqual(reconstructed.vocab_size, self.tokenizer.vocab_size)
        self.assertEqual(reconstructed.chars, self.tokenizer.chars)
        self.assertEqual(reconstructed.encode("Hello!"), self.tokenizer.encode("Hello!"))


class TestMiniGPTAndCheckpoint(unittest.TestCase):
    """Test MiniGPT architecture invariants, causal masking, generation, and checkpoints."""

    def test_config_validation_and_default_param_count(self) -> None:
        with self.assertRaises(ValueError):
            GPTConfig(n_embd=10, n_head=3).validate()
        with self.assertRaises(ValueError):
            GPTConfig(dropout=1.0).validate()
        with self.assertRaises(ValueError):
            MiniGPT(GPTConfig(block_size=0))

        default_model = MiniGPT(GPTConfig())
        param_count = default_model.count_parameters()
        self.assertGreater(param_count, 100_000)
        self.assertLess(param_count, 1_500_000)
        self.assertEqual(param_count, 812_672)

    def test_forward_shapes_validation_weight_tying_and_finite_logits(self) -> None:
        cfg = GPTConfig(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
        model = MiniGPT(cfg)
        model.eval()

        # Weight tying check.
        self.assertIs(model.lm_head.weight, model.token_emb.weight)
        self.assertEqual(model.lm_head.weight.data_ptr(), model.token_emb.weight.data_ptr())

        idx = torch.randint(0, cfg.vocab_size, (2, 10))
        targets = torch.randint(0, cfg.vocab_size, (2, 10))
        logits, loss = model(idx, targets=targets)

        self.assertEqual(logits.shape, (2, 10, cfg.vocab_size))
        self.assertIsNotNone(loss)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(logits).all().item())
        self.assertTrue(torch.isfinite(loss).item())

        # Input validation errors.
        with self.assertRaises(ValueError):
            model(torch.zeros((4,), dtype=torch.long))  # 1D
        with self.assertRaises(ValueError):
            model(torch.zeros((1, 0), dtype=torch.long))  # T == 0
        with self.assertRaises(ValueError):
            model(torch.zeros((1, cfg.block_size + 1), dtype=torch.long))  # T > block_size

    def test_causal_mask_prevents_future_leakage(self) -> None:
        torch.manual_seed(7)
        cfg = GPTConfig(vocab_size=24, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
        model = MiniGPT(cfg)
        model.eval()

        seq_a = torch.tensor([[1, 5, 9, 12, 3, 7, 11, 15]], dtype=torch.long)
        seq_b = seq_a.clone()
        seq_b[0, 4:] = torch.tensor([20, 21, 22, 23], dtype=torch.long)

        with torch.no_grad():
            logits_a, _ = model(seq_a)
            logits_b, _ = model(seq_b)

        # Logits at positions 0..3 must be invariant to changes at positions 4..7.
        self.assertTrue(torch.allclose(logits_a[:, :4, :], logits_b[:, :4, :], atol=1e-5))
        # Logits at later positions should differ.
        self.assertFalse(torch.allclose(logits_a[:, 4:, :], logits_b[:, 4:, :], atol=1e-5))

    def test_deterministic_seeded_generation_and_edge_cases(self) -> None:
        cfg = GPTConfig(vocab_size=24, block_size=8, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
        model = MiniGPT(cfg)
        model.train()  # Confirm generate() restores training mode cleanly.

        prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
        gen1 = torch.Generator(device="cpu").manual_seed(1234)
        gen2 = torch.Generator(device="cpu").manual_seed(1234)

        out1 = model.generate(prompt, max_new_tokens=10, temperature=0.8, top_k=10, generator=gen1)
        out2 = model.generate(prompt, max_new_tokens=10, temperature=0.8, top_k=10, generator=gen2)
        self.assertTrue(model.training)
        self.assertEqual(out1.shape, (1, 13))
        self.assertTrue(torch.equal(out1, out2))

        # Greedy decoding when temperature <= 0.
        greedy1 = model.generate(prompt, max_new_tokens=5, temperature=0.0)
        greedy2 = model.generate(prompt, max_new_tokens=5, temperature=-1.0)
        self.assertTrue(torch.equal(greedy1, greedy2))

        # max_new_tokens <= 0 returns idx unchanged.
        unchanged = model.generate(prompt, max_new_tokens=0)
        self.assertTrue(torch.equal(unchanged, prompt))

        # Prompt exceeding block_size is safely cropped without error.
        long_prompt = torch.randint(0, cfg.vocab_size, (1, cfg.block_size + 5))
        long_out = model.generate(long_prompt, max_new_tokens=3, temperature=0.8, top_k=5)
        self.assertEqual(long_out.shape, (1, cfg.block_size + 8))

        # Invalid prompt raises ValueError.
        with self.assertRaises(ValueError):
            model.generate(torch.zeros((1, 0), dtype=torch.long), max_new_tokens=3)

        # Cross-device CPU generator with MPS model if MPS is available.
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available() and mps_backend.is_built():
            mps_model = MiniGPT(cfg).to("mps")
            mps_prompt = prompt.to("mps")
            mps_gen1 = torch.Generator(device="cpu").manual_seed(99)
            mps_gen2 = torch.Generator(device="cpu").manual_seed(99)
            mps_out1 = mps_model.generate(mps_prompt, max_new_tokens=6, generator=mps_gen1)
            mps_out2 = mps_model.generate(mps_prompt, max_new_tokens=6, generator=mps_gen2)
            self.assertEqual(mps_out1.device.type, "mps")
            self.assertTrue(torch.equal(mps_out1.cpu(), mps_out2.cpu()))

    def test_checkpoint_weights_only_round_trip_and_metadata_validation(self) -> None:
        tokenizer = CharTokenizer.from_text("abcdefg\n")
        cfg = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=16,
            n_layer=2,
            n_head=2,
            n_embd=32,
            dropout=0.0,
        )
        model = MiniGPT(cfg)
        model.eval()
        metadata = {"dataset": "synthetic", "steps": 10, "all_finite": True, "loss": 1.23}

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "test_ckpt.pt"
            save_checkpoint(ckpt_path, model, tokenizer, metadata=metadata)

            # Directly verify PyTorch weights_only=True succeeds.
            raw_payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            self.assertEqual(raw_payload["format_version"], 1)

            loaded_model, loaded_tok, loaded_meta = load_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(loaded_meta, metadata)
            self.assertEqual(loaded_tok.chars, tokenizer.chars)
            self.assertFalse(loaded_model.training)

            probe = torch.tensor([[1, 3, 4, 5]], dtype=torch.long)
            with torch.no_grad():
                orig_logits, _ = model(probe)
                load_logits, _ = loaded_model(probe)
            self.assertTrue(torch.allclose(orig_logits, load_logits, atol=1e-6))

            # Non-primitive metadata must raise TypeError.
            with self.assertRaises(TypeError):
                save_checkpoint(ckpt_path, model, tokenizer, metadata={"bad_path": Path(".")})
            with self.assertRaises(TypeError):
                save_checkpoint(ckpt_path, model, tokenizer, metadata={"bad_obj": object()})
            with self.assertRaises(TypeError):
                save_checkpoint(ckpt_path, model, tokenizer, metadata={123: "non_str_key"})  # type: ignore[dict-item]
            with self.assertRaises(ValueError):
                save_checkpoint(ckpt_path, model, tokenizer, metadata={"bad_float": float("nan")})


if __name__ == "__main__":
    unittest.main()
