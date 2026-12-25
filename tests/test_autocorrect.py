"""Unit and integration tests for the post-space English dictionary autocorrect layer."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minigpt.autocorrect import (  # noqa: E402
    DEFAULT_DICT_PATH,
    LightweightAutocorrector,
    damerau_levenshtein,
    get_default_autocorrector,
)
from minigpt.model import GPTConfig, MiniGPT  # noqa: E402
from minigpt.safety import scan_text_safety  # noqa: E402
from minigpt.tokenizer import CharTokenizer  # noqa: E402
from server import HOST, create_server  # noqa: E402


class TestLightweightAutocorrector(unittest.TestCase):
    """Test dictionary safety, edit distance, casing/punctuation, and speed."""

    def test_dictionary_file_passes_strict_ascii_safety_and_loads(self) -> None:
        self.assertTrue(DEFAULT_DICT_PATH.is_file())
        raw = DEFAULT_DICT_PATH.read_bytes()
        safety = scan_text_safety(raw, strict_ascii_corpus=True)
        self.assertTrue(safety["ok"])

        ac = get_default_autocorrector()
        self.assertGreaterEqual(ac.vocab_count, 9000)

    def test_damerau_levenshtein_transposition_and_edits(self) -> None:
        self.assertEqual(damerau_levenshtein("teh", "the"), 1)
        self.assertEqual(damerau_levenshtein("throgh", "through"), 1)
        self.assertEqual(damerau_levenshtein("love", "love"), 0)

    def test_word_boundary_rewrites_preserve_case_punctuation_and_contractions(self) -> None:
        ac = get_default_autocorrector()

        cases = [
            ("Hello teh ", "Hello the ", True),
            ("Light throgh, ", "Light through, ", True),
            ("O Wherfore ", "O Wherefore ", True),
            ("ROMEOO: ", "ROMEO: ", True),
            ("I lovvvve! ", "I love! ", True),
            ("We don't ", "We don't ", False),
            ("Romeo's ", "Romeo's ", False),
            ("Romeoo's ", "Romeo's ", True),
        ]
        for text_in, expected_out, expected_changed in cases:
            with self.subTest(text_in=text_in):
                rewritten, event = ac.correct_last_word_after_space(text_in)
                self.assertIsNotNone(event)
                assert event is not None
                self.assertEqual(event.changed, expected_changed)
                self.assertEqual(rewritten, expected_out)


class TestModelAutocorrectRecalculation(unittest.TestCase):
    """Prove MiniGPT rewrites words after a space and recalculates subsequent tokens."""

    def test_recalculates_next_token_conditioned_on_rewritten_word(self) -> None:
        vocab_text = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ :\n"
        tok = CharTokenizer.from_text(vocab_text)
        cfg = GPTConfig(
            vocab_size=tok.vocab_size,
            block_size=32,
            n_layer=1,
            n_head=2,
            n_embd=16,
            dropout=0.0,
        )
        model = MiniGPT(cfg)
        model.eval()

        mini_ac = LightweightAutocorrector(
            dictionary_path=None,
            word_freqs={"what": 500, "light": 400},
        )

        # Force greedy sequence of characters: 'w', 'h', 't', ' ', then 'l'
        forced_chars = ["w", "h", "t", " ", "l"]
        seen_contexts: list[str] = []
        orig_forward = model.forward

        def scripted_forward(idx: torch.Tensor, targets=None):
            decoded_ctx = tok.decode(idx[0].tolist(), skip_special_tokens=True)
            seen_contexts.append(decoded_ctx)
            logits, loss = orig_forward(idx, targets=targets)
            step_num = len(seen_contexts) - 1
            forced_logits = torch.full_like(logits, -50.0)
            target_ch = forced_chars[min(step_num, len(forced_chars) - 1)]
            forced_logits[:, -1, tok.char_to_id[target_ch]] = 50.0
            return forced_logits, loss

        prompt = "O "
        prompt_tensor = torch.tensor([tok.encode(prompt)], dtype=torch.long)

        with patch.object(model, "forward", side_effect=scripted_forward):
            out, corrections = model.generate_with_autocorrect(
                prompt_tensor,
                tokenizer=tok,
                max_new_tokens=6,
                temperature=0.0,
                autocorrect_enabled=True,
                autocorrector=mini_ac,
            )

        generated_str = tok.decode(out[0].tolist()[len(prompt) :], skip_special_tokens=True)
        # 'wht ' (4 tokens) was rewritten to 'what ' (5 tokens), then 'l' became token 6 -> 'what l'
        self.assertEqual(generated_str, "what l")
        self.assertEqual(len(corrections), 1)
        self.assertEqual(corrections[0]["original"], "wht")
        self.assertEqual(corrections[0]["corrected"], "what")

        # Crucial check: the forward pass immediately AFTER the space saw "O what ", NOT "O wht "!
        self.assertEqual(seen_contexts[0], "O ")
        self.assertEqual(seen_contexts[1], "O w")
        self.assertEqual(seen_contexts[2], "O wh")
        self.assertEqual(seen_contexts[3], "O wht")
        self.assertEqual(seen_contexts[4], "O what ")


class TestServerAutocorrectAPI(unittest.TestCase):
    """Test /api/chat and /api/inspect autocorrect fields and space recalculation."""

    @classmethod
    def setUpClass(cls) -> None:
        vocab_text = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,!?:;'\n"
        cls.tokenizer = CharTokenizer.from_text(vocab_text)
        cfg = GPTConfig(
            vocab_size=cls.tokenizer.vocab_size,
            block_size=32,
            n_layer=1,
            n_head=2,
            n_embd=16,
            dropout=0.0,
        )
        cls.model = MiniGPT(cfg)
        cls.server = create_server(
            port=0,
            model=cls.model,
            tokenizer=cls.tokenizer,
            model_device="cpu",
        )
        cls.port = cls.server.server_port
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        conn = http.client.HTTPConnection(HOST, self.port, timeout=10)
        try:
            raw = json.dumps(payload).encode("utf-8")
            conn.request(
                "POST",
                path,
                body=raw,
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": str(len(raw)),
                },
            )
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

    def test_inspect_space_rewrite_recalculates_probabilities(self) -> None:
        # 1. Without apply_space_autocorrect, flags 'wht' -> 'what' suggestion
        st1, d1 = self._post_json("/api/inspect", {"message": "O wht "})
        self.assertEqual(st1, 200)
        self.assertIn("word_check", d1)
        self.assertTrue(d1["word_check"]["changed"])
        self.assertEqual(d1["word_check"]["corrected_token"], "what")
        self.assertEqual(d1.get("suggested_rewrite"), "O what ")

        # 2. With apply_space_autocorrect=True, rewrites AND recalculates probabilities to match "O what "
        st2, d2 = self._post_json(
            "/api/inspect",
            {"message": "O wht ", "apply_space_autocorrect": True},
        )
        st_expected, d_expected = self._post_json(
            "/api/inspect",
            {"message": "O what "},
        )
        self.assertEqual(st2, 200)
        self.assertEqual(st_expected, 200)
        self.assertEqual(d2.get("rewritten_message"), "O what ")
        self.assertEqual(d2["top_predictions"], d_expected["top_predictions"])

    def test_chat_autocorrect_boolean_validation_and_response_fields(self) -> None:
        st_ok, d_ok = self._post_json(
            "/api/chat",
            {"message": "ROMEO: ", "max_new_tokens": 12, "autocorrect": True},
        )
        self.assertEqual(st_ok, 200)
        self.assertTrue(d_ok["autocorrect_enabled"])
        self.assertIsInstance(d_ok["autocorrections"], list)
        self.assertEqual(d_ok["generated_tokens"], 12)

        st_off, d_off = self._post_json(
            "/api/chat",
            {"message": "ROMEO: ", "max_new_tokens": 12, "autocorrect": False},
        )
        self.assertEqual(st_off, 200)
        self.assertFalse(d_off["autocorrect_enabled"])
        self.assertEqual(d_off["autocorrect_count"], 0)

        st_bad, _ = self._post_json(
            "/api/chat",
            {"message": "ROMEO: ", "autocorrect": "yes"},
        )
        self.assertEqual(st_bad, 400)


if __name__ == "__main__":
    unittest.main()
