#!/usr/bin/env python3
"""Local HTTP server for the custom_NeuralNet Mini-GPT chat interface.

This module uses only Python's standard library HTTP server (`ThreadingHTTPServer`)
plus PyTorch and the local `minigpt` package. It binds strictly to `127.0.0.1`
and never allows port 8765 (reserved by another local workspace app).
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Optional, Union
from urllib.parse import unquote, urlsplit

import torch

from minigpt.autocorrect import LightweightAutocorrector, get_default_autocorrector
from minigpt.checkpoint import load_checkpoint
from minigpt.model import GPTConfig, MiniGPT
from minigpt.tokenizer import CharTokenizer

# Network & safety constants
HOST = "127.0.0.1"
DEFAULT_PORT = 8766
FORBIDDEN_PORT = 8765
MAX_BODY_BYTES = 65536  # 64 KB limit on POST request bodies
MAX_PROMPT_CHARS = 4000

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
DEFAULT_CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "minigpt_shakespeare.pt"

ALLOWED_STATIC_EXTENSIONS = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
}

_INT_PATTERN = re.compile(r"^[+-]?\d+$")


def parse_port(raw_port: Union[str, int]) -> int:
    """Parse and validate a CLI/environment TCP port for the server.

    Valid ports must be integers in [1024, 65535] and must never be 8765.
    Exits with status code 2 on invalid input.
    """
    if isinstance(raw_port, bool) or raw_port is None:
        print("Error: Port must be an integer between 1024 and 65535 (not 8765).", file=sys.stderr)
        sys.exit(2)

    if isinstance(raw_port, int):
        port = raw_port
    elif isinstance(raw_port, str):
        stripped = raw_port.strip()
        if not _INT_PATTERN.match(stripped):
            print(f"Error: Invalid port {raw_port!r}. Expected an integer in 1024..65535.", file=sys.stderr)
            sys.exit(2)
        port = int(stripped)
    else:
        print(f"Error: Invalid port type {type(raw_port).__name__}.", file=sys.stderr)
        sys.exit(2)

    if port == FORBIDDEN_PORT:
        print("Error: Port 8765 is forbidden. Choose another port such as 8766.", file=sys.stderr)
        sys.exit(2)

    if not (1024 <= port <= 65535):
        print(f"Error: Port {port} out of range. Must be between 1024 and 65535.", file=sys.stderr)
        sys.exit(2)

    return port


def resolve_device(requested: str = "auto") -> torch.device:
    """Select PyTorch compute device ('auto', 'cpu', or 'mps')."""
    if requested == "auto":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available() and mps_backend.is_built():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not (mps_backend.is_available() and mps_backend.is_built()):
            raise ValueError("Requested device 'mps' is not available on this machine.")
        return torch.device("mps")
    raise ValueError(f"Unsupported device {requested!r}; expected 'auto', 'cpu', or 'mps'.")


def synchronize_device(device: torch.device) -> None:
    """Synchronize asynchronous device execution (MPS) before timing."""
    if device.type == "mps":
        mps_mod = getattr(torch, "mps", None)
        if mps_mod is not None and hasattr(mps_mod, "synchronize"):
            mps_mod.synchronize()


def _reject_json_constant(constant: str) -> None:
    """Reject non-standard JSON constants such as NaN, Infinity, -Infinity."""
    raise ValueError(f"Non-standard JSON constant {constant!r} is not allowed.")


def _parse_finite_float(value: Any, name: str, default: float) -> float:
    """Validate an optional JSON float/int parameter (rejecting booleans and NaN/Inf)."""
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Parameter '{name}' must be a finite number.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Parameter '{name}' must be finite.")
    return num


def _parse_finite_int(value: Any, name: str, default: int) -> int:
    """Validate an optional JSON integer parameter (rejecting booleans, strings, NaN/Inf)."""
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Parameter '{name}' must be an integer.")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"Parameter '{name}' must be an integer.")
        return int(value)
    return int(value)


def _format_checkpoint_label(checkpoint_path: Optional[Union[str, Path]]) -> str:
    """Return a clean workspace-relative checkpoint path when applicable."""
    if checkpoint_path is None:
        return "in-memory"
    path_obj = Path(checkpoint_path)
    try:
        return path_obj.resolve().relative_to(BASE_DIR.resolve()).as_posix()
    except ValueError:
        return str(path_obj)


def _display_token_glyph(token_str: str) -> str:
    """Convert raw character/special token to a crisp printable glyph for the UI."""
    if token_str == "\n":
        return "↵"
    if token_str == " ":
        return "␣"
    if token_str == "\t":
        return "⇥"
    return token_str


def _build_inspection_payload(
    model: MiniGPT,
    tokenizer: CharTokenizer,
    token_ids: list[int],
    device: torch.device,
    temperature: float,
    top_k: int,
) -> dict[str, Any]:
    """Run MiniGPT.inspect_state on `token_ids` and attach human-readable token labels."""
    cropped = token_ids[-int(model.config.block_size) :]
    idx = torch.tensor([cropped], dtype=torch.long, device=device)
    state = model.inspect_state(
        idx,
        temperature=temperature,
        top_k=top_k,
        neuron_groups=12,
        top_n_preds=10,
    )
    vocab_list = tokenizer.id_to_token
    for pred in state["top_predictions"]:
        tid = int(pred["token_id"])
        tok_str = vocab_list[tid] if 0 <= tid < len(vocab_list) else "<unk>"
        pred["token"] = tok_str
        pred["display"] = _display_token_glyph(tok_str)

    tail_ids = cropped[-int(state["tail_len"]) :]
    state["context_tokens"] = [
        {
            "token_id": int(tid),
            "token": vocab_list[tid] if 0 <= tid < len(vocab_list) else "<unk>",
            "display": _display_token_glyph(
                vocab_list[tid] if 0 <= tid < len(vocab_list) else "<unk>"
            ),
        }
        for tid in tail_ids
    ]
    return state


class MiniGPTHTTPServer(ThreadingHTTPServer):
    """Threaded localhost HTTP server carrying shared model, tokenizer, and lock."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        request_handler_class: type[BaseHTTPRequestHandler],
        *,
        model: MiniGPT,
        tokenizer: CharTokenizer,
        device: torch.device,
        dataset_name: str,
        checkpoint_label: str,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.param_count = int(model.count_parameters())
        self.dataset_name = dataset_name
        self.checkpoint_label = checkpoint_label
        self.autocorrector: LightweightAutocorrector = get_default_autocorrector()
        self.generate_lock = threading.Lock()
        super().__init__(server_address, request_handler_class)


class MiniGPTRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving static frontend assets and Mini-GPT JSON APIs."""

    server: MiniGPTHTTPServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        """Emit concise server request logs to stderr."""
        sys.stderr.write(f"[MiniGPT] {self.address_string()} - {format % args}\n")

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        """Send an HTTP response safely, ignoring client disconnects."""
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if extra_headers:
                for key, val in extra_headers.items():
                    self.send_header(key, val)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        """Serialize a dict as UTF-8 JSON and send it with HTTP status."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_error_json(self, status: int, message: str, code: str) -> None:
        """Send a structured JSON error response."""
        self._send_json(status, {"error": message, "code": code})

    def _serve_static(self, raw_path: str) -> None:
        """Serve allowed static assets (.html, .css, .js) under web/ safely."""
        decoded_path = unquote(raw_path)
        if "\x00" in decoded_path or "\\" in decoded_path:
            self._send_error_json(HTTPStatus.FORBIDDEN, "Forbidden path.", "forbidden")
            return

        rel = "index.html" if decoded_path == "/" else decoded_path.lstrip("/")
        if not rel or rel.endswith("/"):
            self._send_error_json(HTTPStatus.FORBIDDEN, "Forbidden path.", "forbidden")
            return

        web_root = WEB_DIR.resolve()
        try:
            target = (web_root / rel).resolve()
        except OSError:
            self._send_error_json(HTTPStatus.FORBIDDEN, "Invalid path.", "forbidden")
            return

        if not target.is_relative_to(web_root):
            self._send_error_json(HTTPStatus.FORBIDDEN, "Path traversal denied.", "forbidden")
            return

        if target.name.startswith("._"):
            self._send_error_json(HTTPStatus.NOT_FOUND, "File not found.", "not_found")
            return

        content_type = ALLOWED_STATIC_EXTENSIONS.get(target.suffix.lower())
        if content_type is None:
            self._send_error_json(HTTPStatus.FORBIDDEN, "File type not allowed.", "forbidden")
            return

        if not target.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "Static file not found.", "not_found")
            return

        try:
            data = target.read_bytes()
        except OSError:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "Unable to read asset.", "internal_error")
            return

        self._send_bytes(HTTPStatus.OK, data, content_type)

    def _handle_health(self) -> None:
        """Handle GET /api/health and GET /api/info."""
        model = self.server.model
        cfg = model.config
        payload = {
            "status": "ok",
            "model_loaded": True,
            "param_count": self.server.param_count,
            "vocab_size": int(cfg.vocab_size),
            "block_size": int(cfg.block_size),
            "n_layer": int(cfg.n_layer),
            "n_head": int(cfg.n_head),
            "n_embd": int(cfg.n_embd),
            "device": str(self.server.device.type),
            "dataset": self.server.dataset_name,
            "checkpoint": self.server.checkpoint_label,
            "autocorrect_supported": True,
            "dictionary_words": int(self.server.autocorrector.vocab_count),
            "host": HOST,
            "port": int(self.server.server_port),
        }
        self._send_json(HTTPStatus.OK, payload)

    def do_GET(self) -> None:
        """Route GET requests for API info and static UI assets."""
        path = urlsplit(self.path).path
        if path in ("/api/health", "/api/info"):
            self._handle_health()
            return
        if path.startswith("/api/"):
            self._send_error_json(HTTPStatus.NOT_FOUND, "API endpoint not found.", "not_found")
            return
        self._serve_static(path)

    def do_HEAD(self) -> None:
        """Support HEAD checks using GET routing without sending a body."""
        self.do_GET()

    def do_POST(self) -> None:
        """Route POST requests to /api/chat and /api/inspect with strict validation."""
        path = urlsplit(self.path).path
        if path not in ("/api/chat", "/api/inspect"):
            self._send_error_json(HTTPStatus.NOT_FOUND, "API endpoint not found.", "not_found")
            return

        raw_content_length = self.headers.get("Content-Length")
        if raw_content_length is None:
            self._send_error_json(
                HTTPStatus.LENGTH_REQUIRED,
                "Content-Length header is required.",
                "length_required",
            )
            return

        stripped_len = raw_content_length.strip()
        if not _INT_PATTERN.match(stripped_len):
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "Content-Length must be a non-negative integer.",
                "invalid_request",
            )
            return

        content_length = int(stripped_len)
        if content_length < 0:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "Content-Length cannot be negative.",
                "invalid_request",
            )
            return

        if content_length > MAX_BODY_BYTES:
            self._send_error_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"Payload exceeds maximum size of {MAX_BODY_BYTES} bytes.",
                "payload_too_large",
            )
            return

        try:
            raw_body = self.rfile.read(content_length)
        except OSError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Failed to read request body.", "invalid_request")
            return

        if len(raw_body) != content_length:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Incomplete request body.", "invalid_request")
            return

        try:
            body_text = raw_body.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Request body must be valid UTF-8.", "invalid_request")
            return

        try:
            payload = json.loads(body_text, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Malformed JSON payload.", "invalid_request")
            return

        if not isinstance(payload, dict):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "JSON body must be an object.", "invalid_request")
            return

        if path == "/api/inspect":
            self._handle_inspect(payload)
            return

        if "message" in payload:
            raw_message = payload["message"]
        elif "prompt" in payload:
            raw_message = payload["prompt"]
        else:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "Request JSON must include a 'message' string.",
                "invalid_request",
            )
            return

        if not isinstance(raw_message, str):
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "Field 'message' must be a string.",
                "invalid_request",
            )
            return

        model = self.server.model
        tokenizer = self.server.tokenizer
        vocab_size = int(model.config.vocab_size)

        try:
            temperature = _parse_finite_float(payload.get("temperature"), "temperature", 0.8)
            top_k = _parse_finite_int(payload.get("top_k"), "top_k", min(40, vocab_size))
            max_new_tokens = _parse_finite_int(payload.get("max_new_tokens"), "max_new_tokens", 120)
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc), "invalid_request")
            return

        raw_autocorrect = payload.get("autocorrect", True)
        if not isinstance(raw_autocorrect, bool):
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "Parameter 'autocorrect' must be a boolean.",
                "invalid_request",
            )
            return
        autocorrect_enabled = bool(raw_autocorrect)

        # Clamp generation hyperparameters to safe interactive bounds
        temperature = max(0.1, min(2.0, temperature))
        top_k = max(0, min(vocab_size, top_k))
        max_new_tokens = max(1, min(256, max_new_tokens))

        if len(raw_message) == 0:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "Message cannot be empty.",
                "empty_message",
            )
            return

        warnings: list[str] = []
        truncated = len(raw_message) > MAX_PROMPT_CHARS
        if truncated:
            prompt_text = raw_message[-MAX_PROMPT_CHARS:]
            warnings.append("prompt_truncated")
        else:
            prompt_text = raw_message

        if prompt_text.strip() == "":
            # Whitespace-only prompt falls back safely to <bos> token
            prompt_ids = [int(tokenizer.bos_id)]
            unknown_char_count = 0
            warnings.append("whitespace_only_fallback")
        else:
            unknown_char_count = int(tokenizer.count_unknowns(prompt_text))
            if unknown_char_count > 0:
                warnings.append("out_of_distribution_chars")
            prompt_ids = tokenizer.encode(prompt_text, add_bos=False, add_eos=False)
            if not prompt_ids:
                prompt_ids = [int(tokenizer.bos_id)]

        # Keep at most block_size context tokens so out[0, prompt_len:] is exact
        context_ids = prompt_ids[-int(model.config.block_size):]
        prompt_len = len(context_ids)

        include_inspection = payload.get("include_inspection") is True
        trace_frames: list[dict[str, Any]] = []
        corrections: list[dict[str, Any]] = []

        try:
            with self.server.generate_lock:
                idx = torch.tensor([context_ids], dtype=torch.long, device=self.server.device)
                synchronize_device(self.server.device)
                t0 = time.perf_counter()
                out, corrections = model.generate_with_autocorrect(
                    idx,
                    tokenizer=tokenizer,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    autocorrect_enabled=autocorrect_enabled,
                    autocorrector=self.server.autocorrector,
                )
                synchronize_device(self.server.device)
                elapsed = max(time.perf_counter() - t0, 1e-9)
                full_ids = out[0].detach().cpu().tolist()
                generated_ids = full_ids[prompt_len:]

                if include_inspection and len(full_ids) > 0:
                    # Sample up to 6 progressive frames across generation so the UI
                    # animates neuron firing and next-token predictions live!
                    num_frames = min(6, max(1, len(generated_ids)))
                    for f_idx in range(num_frames):
                        end_pos = prompt_len + int(
                            round((f_idx / max(1, num_frames - 1)) * max(0, len(generated_ids) - 1))
                        )
                        prefix_slice = full_ids[: max(1, end_pos)]
                        frame = _build_inspection_payload(
                            model=model,
                            tokenizer=tokenizer,
                            token_ids=prefix_slice,
                            device=self.server.device,
                            temperature=temperature,
                            top_k=top_k,
                        )
                        if end_pos < len(full_ids):
                            chosen_id = int(full_ids[end_pos])
                            vocab_list = tokenizer.id_to_token
                            chosen_tok = (
                                vocab_list[chosen_id]
                                if 0 <= chosen_id < len(vocab_list)
                                else "<unk>"
                            )
                            frame["chosen_token"] = _display_token_glyph(chosen_tok)
                        trace_frames.append(frame)

            reply = tokenizer.decode(generated_ids, skip_special_tokens=True)
            generated_tokens = len(generated_ids)
            tokens_per_sec = round(generated_tokens / elapsed, 2)
        except Exception:
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "Model generation failed unexpectedly.",
                "internal_error",
            )
            return

        resp_payload: dict[str, Any] = {
            "reply": reply,
            "prompt_tokens": prompt_len,
            "generated_tokens": generated_tokens,
            "unknown_char_count": unknown_char_count,
            "truncated": truncated,
            "warnings": warnings,
            "tokens_per_sec": tokens_per_sec,
            "autocorrect_enabled": autocorrect_enabled,
            "autocorrect_count": len(corrections),
            "autocorrections": corrections,
        }
        if include_inspection:
            resp_payload["trace_frames"] = trace_frames

        self._send_json(HTTPStatus.OK, resp_payload)

    def _handle_inspect(self, payload: dict[str, Any]) -> None:
        """Handle POST /api/inspect for live keystroke next-token & neuron visualization."""
        raw_message = payload.get("message", "")
        if not isinstance(raw_message, str):
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "Field 'message' must be a string.",
                "invalid_request",
            )
            return

        model = self.server.model
        tokenizer = self.server.tokenizer
        vocab_size = int(model.config.vocab_size)

        try:
            temperature = _parse_finite_float(payload.get("temperature"), "temperature", 0.8)
            top_k = _parse_finite_int(payload.get("top_k"), "top_k", min(40, vocab_size))
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc), "invalid_request")
            return

        temperature = max(0.1, min(2.0, temperature))
        top_k = max(0, min(vocab_size, top_k))
        apply_space_ac = payload.get("apply_space_autocorrect") is True

        prompt_text = raw_message[-MAX_PROMPT_CHARS:] if len(raw_message) > MAX_PROMPT_CHARS else raw_message
        word_check_dict: Optional[dict[str, Any]] = None
        rewritten_message: Optional[str] = None
        suggested_rewrite: Optional[str] = None

        if prompt_text.endswith((" ", "\n", "\t")):
            allowed_chars = set(tokenizer.char_to_id.keys())
            candidate_text, ac_event = self.server.autocorrector.correct_last_word_after_space(
                prompt_text,
                allowed_chars=allowed_chars,
            )
            if ac_event is not None:
                word_check_dict = ac_event.to_dict()
                if ac_event.changed:
                    if apply_space_ac:
                        prompt_text = candidate_text
                        rewritten_message = candidate_text
                    else:
                        suggested_rewrite = candidate_text

        if prompt_text == "":
            token_ids = [int(tokenizer.bos_id)]
            unknown_char_count = 0
        else:
            unknown_char_count = int(tokenizer.count_unknowns(prompt_text))
            token_ids = tokenizer.encode(prompt_text, add_bos=False, add_eos=False)
            if not token_ids:
                token_ids = [int(tokenizer.bos_id)]

        try:
            with self.server.generate_lock:
                synchronize_device(self.server.device)
                t0 = time.perf_counter()
                state = _build_inspection_payload(
                    model=model,
                    tokenizer=tokenizer,
                    token_ids=token_ids,
                    device=self.server.device,
                    temperature=temperature,
                    top_k=top_k,
                )
                synchronize_device(self.server.device)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        except Exception:
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "Live model inspection failed unexpectedly.",
                "internal_error",
            )
            return

        state["unknown_char_count"] = unknown_char_count
        state["latency_ms"] = latency_ms
        if word_check_dict is not None:
            state["word_check"] = word_check_dict
        if rewritten_message is not None:
            state["rewritten_message"] = rewritten_message
        if suggested_rewrite is not None:
            state["suggested_rewrite"] = suggested_rewrite
        self._send_json(HTTPStatus.OK, state)


def create_server(
    port: int = DEFAULT_PORT,
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: str = "auto",
    model: Optional[MiniGPT] = None,
    tokenizer: Optional[CharTokenizer] = None,
    model_device: Optional[Union[str, torch.device]] = None,
    dataset_name: str = "tinyshakespeare",
    allow_untrained: bool = False,
) -> MiniGPTHTTPServer:
    """Create and configure a ThreadingHTTPServer bound strictly to 127.0.0.1.

    Permits `port == 0` for ephemeral test binding, while rejecting `port == 8765`
    or values outside `0..65535` with `ValueError`.
    """
    if isinstance(port, bool) or not isinstance(port, int):
        raise ValueError(f"Port must be an integer, got {type(port).__name__}.")
    if port == FORBIDDEN_PORT:
        raise ValueError("Port 8765 is reserved and cannot be used by custom_NeuralNet.")
    if not (0 <= port <= 65535):
        raise ValueError(f"Port {port} is out of valid range 0..65535.")

    if (model is None) != (tokenizer is None):
        raise ValueError("Both 'model' and 'tokenizer' must be provided together when injecting.")

    resolved_checkpoint = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT_PATH
    resolved_dataset = dataset_name

    if model is not None and tokenizer is not None:
        if model_device is not None:
            target_device = torch.device(model_device)
        else:
            first_param = next(model.parameters(), None)
            target_device = first_param.device if first_param is not None else resolve_device(device)
        model.to(target_device)
        model.eval()
        checkpoint_label = _format_checkpoint_label(checkpoint_path)
    else:
        target_device = resolve_device(device)
        if resolved_checkpoint.is_file():
            model, tokenizer, metadata = load_checkpoint(resolved_checkpoint, device=target_device)
            if isinstance(metadata, dict) and isinstance(metadata.get("dataset"), str):
                resolved_dataset = metadata["dataset"]
            checkpoint_label = _format_checkpoint_label(resolved_checkpoint)
        elif allow_untrained:
            sample_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?\n'-"
            tokenizer = CharTokenizer.from_text(sample_chars)
            cfg = GPTConfig(vocab_size=tokenizer.vocab_size)
            model = MiniGPT(cfg).to(target_device)
            model.eval()
            checkpoint_label = "untrained-in-memory"
        else:
            raise FileNotFoundError(
                f"Checkpoint not found at {resolved_checkpoint}. "
                "Run '.venv/bin/python scripts/train.py' first."
            )

    return MiniGPTHTTPServer(
        (HOST, port),
        MiniGPTRequestHandler,
        model=model,
        tokenizer=tokenizer,
        device=target_device,
        dataset_name=resolved_dataset,
        checkpoint_label=checkpoint_label,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the local Mini-GPT server."""
    parser = argparse.ArgumentParser(
        description="Serve the custom_NeuralNet Mini-GPT local web chat interface on 127.0.0.1."
    )
    parser.add_argument(
        "--port",
        default=os.environ.get("MINIGPT_PORT", str(DEFAULT_PORT)),
        help=f"Local TCP port to bind on 127.0.0.1 (default: {DEFAULT_PORT}; 8765 is forbidden).",
    )
    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("MINIGPT_CHECKPOINT", str(DEFAULT_CHECKPOINT_PATH)),
        help="Path to the trained weights_only checkpoint file.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps"),
        default="auto",
        help="Compute device for model inference (default: auto).",
    )
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="Start with an untrained in-memory model if the checkpoint file is missing.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for launching the local Mini-GPT chat server."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    port = parse_port(args.port)

    try:
        server = create_server(
            port=port,
            checkpoint_path=args.checkpoint,
            device=args.device,
            allow_untrained=args.allow_untrained,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error starting server on {HOST}:{port}: {exc}", file=sys.stderr)
        return 1

    print(
        f"Mini-GPT chat server listening on http://{HOST}:{server.server_port} "
        f"(device={server.device.type}, params={server.model.count_parameters():,}, "
        f"checkpoint={server.checkpoint_label})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Mini-GPT server...")
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
