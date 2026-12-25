"""Black-box acceptance and regression tests for the local Mini-GPT HTTP server."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import socket
import sys
import threading
import unittest
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minigpt.model import GPTConfig, MiniGPT  # noqa: E402
from minigpt.tokenizer import CharTokenizer  # noqa: E402
from server import HOST, create_server, parse_port  # noqa: E402


class TestServerPortValidation(unittest.TestCase):
    """Verify port 8765 rejection and port range/type validation."""

    def test_parse_port_accepts_valid_and_rejects_forbidden_or_invalid(self) -> None:
        self.assertEqual(parse_port("8766"), 8766)
        self.assertEqual(parse_port(8766), 8766)

        for bad_port in ("8765", 8765, "80", 80, "70000", 70000, "abc", "", True):
            with self.subTest(bad_port=bad_port):
                with self.assertRaises(SystemExit) as ctx:
                    parse_port(bad_port)  # type: ignore[arg-type]
                self.assertEqual(ctx.exception.code, 2)

    def test_create_server_rejects_8765_and_out_of_range(self) -> None:
        tok = CharTokenizer.from_text("abc ")
        model = MiniGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=16, n_layer=1, n_head=2, n_embd=16))

        with self.assertRaises(ValueError):
            create_server(port=8765, model=model, tokenizer=tok, model_device="cpu")
        with self.assertRaises(ValueError):
            create_server(port=-1, model=model, tokenizer=tok, model_device="cpu")
        with self.assertRaises(ValueError):
            create_server(port=70000, model=model, tokenizer=tok, model_device="cpu")


class TestServerHTTPAPI(unittest.TestCase):
    """Spin up ThreadingHTTPServer on ephemeral 127.0.0.1:0 and test all endpoints."""

    @classmethod
    def setUpClass(cls) -> None:
        vocab_text = "ROMEO:First Citizen\nabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,!?\n"
        cls.tokenizer = CharTokenizer.from_text(vocab_text)
        cfg = GPTConfig(
            vocab_size=cls.tokenizer.vocab_size,
            block_size=32,
            n_layer=2,
            n_head=2,
            n_embd=32,
            dropout=0.0,
        )
        cls.model = MiniGPT(cfg)
        cls.server = create_server(
            port=0,
            model=cls.model,
            tokenizer=cls.tokenizer,
            model_device="cpu",
            dataset_name="tinyshakespeare-test",
        )
        cls.port = cls.server.server_port
        cls.base_url = f"http://{HOST}:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection(HOST, self.port, timeout=10)
        try:
            req_headers = dict(headers or {})
            if body is not None and "Content-Length" not in req_headers:
                req_headers["Content-Length"] = str(len(body))
            conn.request(method, path, body=body, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, raw
        finally:
            conn.close()

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        raw_body = json.dumps(payload).encode("utf-8")
        status, _, raw = self._request(
            "POST",
            path,
            body=raw_body,
            headers={"Content-Type": "application/json"},
        )
        return status, json.loads(raw.decode("utf-8"))

    def test_binds_strictly_to_localhost_and_serves_static_ui(self) -> None:
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        self.assertGreater(self.port, 0)

        for path, expected_ctype in (
            ("/", "text/html"),
            ("/styles.css", "text/css"),
            ("/app.js", "application/javascript"),
        ):
            with self.subTest(path=path):
                status, headers, raw = self._request("GET", path)
                self.assertEqual(status, 200)
                self.assertIn(expected_ctype, headers.get("content-type", ""))
                self.assertGreater(len(raw), 0)
                if path == "/":
                    html = raw.decode("utf-8")
                    self.assertNotIn("cdn.", html.lower())
                    self.assertNotIn("https://", html.lower())

    def test_health_and_info_endpoints(self) -> None:
        for endpoint in ("/api/health", "/api/info"):
            with self.subTest(endpoint=endpoint):
                status, _, raw = self._request("GET", endpoint)
                self.assertEqual(status, 200)
                data = json.loads(raw.decode("utf-8"))
                self.assertEqual(data["status"], "ok")
                self.assertTrue(data["model_loaded"])
                self.assertEqual(data["host"], "127.0.0.1")
                self.assertEqual(data["port"], self.port)
                self.assertEqual(data["vocab_size"], self.tokenizer.vocab_size)
                self.assertEqual(data["block_size"], self.model.config.block_size)
                self.assertEqual(data["param_count"], self.model.count_parameters())
                self.assertEqual(data["device"], "cpu")

    def test_chat_normal_continuation_only_and_short_prompt(self) -> None:
        # 24-char prompt with max_new_tokens=8 proves reply is continuation-only (len <= 8).
        long_enough_prompt = "ROMEO: First Citizen!   "
        status, data = self._post_json(
            "/api/chat",
            {"message": long_enough_prompt, "max_new_tokens": 8, "temperature": 0.8, "top_k": 10},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["generated_tokens"], 8)
        self.assertLessEqual(len(data["reply"]), 8)
        self.assertFalse(data["truncated"])
        self.assertEqual(data["unknown_char_count"], 0)
        self.assertGreater(data["tokens_per_sec"], 0.0)

        # 1-char prompt.
        status_short, data_short = self._post_json(
            "/api/chat",
            {"message": "a", "max_new_tokens": 6},
        )
        self.assertEqual(status_short, 200)
        self.assertEqual(data_short["prompt_tokens"], 1)
        self.assertEqual(data_short["generated_tokens"], 6)

    def test_chat_whitespace_empty_long_and_ood_emoji_inputs(self) -> None:
        # Whitespace-only -> 200 fallback.
        ws_status, ws_data = self._post_json(
            "/api/chat",
            {"message": "   ", "max_new_tokens": 5},
        )
        self.assertEqual(ws_status, 200)
        self.assertIn("whitespace_only_fallback", ws_data["warnings"])
        self.assertEqual(ws_data["generated_tokens"], 5)

        # Empty string -> 400 empty_message.
        empty_status, empty_data = self._post_json("/api/chat", {"message": ""})
        self.assertEqual(empty_status, 400)
        self.assertEqual(empty_data["code"], "empty_message")

        # Very long >4000 chars -> 200 truncated.
        long_status, long_data = self._post_json(
            "/api/chat",
            {"message": "a" * 4150, "max_new_tokens": 4},
        )
        self.assertEqual(long_status, 200)
        self.assertTrue(long_data["truncated"])
        self.assertIn("prompt_truncated", long_data["warnings"])

        # Non-ASCII / emoji -> 200 with OOD warning and count.
        ood_status, ood_data = self._post_json(
            "/api/chat",
            {"message": "Hello 🚀 世界", "max_new_tokens": 5},
        )
        self.assertEqual(ood_status, 200)
        self.assertGreaterEqual(ood_data["unknown_char_count"], 3)
        self.assertIn("out_of_distribution_chars", ood_data["warnings"])

    def test_chat_malformed_json_nan_infinity_and_booleans(self) -> None:
        bad_bodies = [
            b"{not valid json",
            b'{"message": "hi", "temperature": NaN}',
            b'{"message": "hi", "temperature": Infinity}',
            b'{"message": "hi", "temperature": -Infinity}',
            b'{"message": "hi", "temperature": true}',
            b'{"message": "hi", "max_new_tokens": false}',
            b'{"message": 123}',
            b"{}",
        ]
        for body in bad_bodies:
            with self.subTest(body=body):
                status, _, raw = self._request(
                    "POST",
                    "/api/chat",
                    body=body,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(status, 400)
                err = json.loads(raw.decode("utf-8"))
                self.assertIn("error", err)

    def test_post_missing_and_oversized_content_length(self) -> None:
        # Missing Content-Length -> 411 via raw socket.
        with socket.create_connection((HOST, self.port), timeout=5) as sock:
            sock.sendall(
                f"POST /api/chat HTTP/1.1\r\nHost: {HOST}:{self.port}\r\nConnection: close\r\n\r\n".encode("ascii")
            )
            response = sock.recv(4096).decode("utf-8", errors="replace")
        self.assertIn("411", response.splitlines()[0])

        # Oversized Content-Length (> 65536) -> 413 via raw socket.
        with socket.create_connection((HOST, self.port), timeout=5) as sock:
            sock.sendall(
                (
                    f"POST /api/chat HTTP/1.1\r\n"
                    f"Host: {HOST}:{self.port}\r\n"
                    f"Content-Length: 70000\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii")
            )
            response = sock.recv(4096).decode("utf-8", errors="replace")
        self.assertIn("413", response.splitlines()[0])

    def test_static_path_traversal_and_disallowed_files_rejected(self) -> None:
        for bad_path in ("/../server.py", "/../../etc/passwd", "/%2e%2e/server.py", "/._index.html", "/foo.py"):
            with self.subTest(bad_path=bad_path):
                status, _, _ = self._request("GET", bad_path)
                self.assertIn(status, (403, 404))

    def test_concurrent_chat_requests_do_not_crash(self) -> None:
        def call_chat(idx: int) -> int:
            status, _ = self._post_json(
                "/api/chat",
                {"message": f"ROMEO {idx}:", "max_new_tokens": 5},
            )
            return status

        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses = list(pool.map(call_chat, range(6)))
        self.assertEqual(statuses, [200] * 6)

    def test_inspect_endpoint_and_chat_trace_frames(self) -> None:
        # Live keystroke inspect on normal text
        status, data = self._post_json(
            "/api/inspect",
            {"message": "ROMEO", "temperature": 0.8, "top_k": 10},
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(data["layers"]), self.model.config.n_layer + 2)
        for layer in data["layers"]:
            self.assertEqual(len(layer["neurons"]), 12)
        self.assertEqual(len(data["attention_heads"]), self.model.config.n_head)
        self.assertGreater(len(data["top_predictions"]), 0)
        prob_sum = sum(p["prob"] for p in data["top_predictions"])
        self.assertAlmostEqual(prob_sum, 1.0, places=2)

        # Empty input string gracefully inspects <bos> so live visualizer never errors
        status_empty, data_empty = self._post_json("/api/inspect", {"message": ""})
        self.assertEqual(status_empty, 200)
        self.assertEqual(data_empty["seq_len"], 1)

        # Chat with include_inspection=True returns trace_frames
        c_status, c_data = self._post_json(
            "/api/chat",
            {"message": "ROMEO:", "max_new_tokens": 10, "include_inspection": True},
        )
        self.assertEqual(c_status, 200)
        self.assertIn("trace_frames", c_data)
        self.assertGreaterEqual(len(c_data["trace_frames"]), 1)


if __name__ == "__main__":
    unittest.main()
