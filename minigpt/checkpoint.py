"""Safe model checkpoint serialization and loading.

All saved metadata, config, and tokenizer fields are strictly validated to be
plain JSON-safe primitives, and checkpoints are loaded with torch.load(...,
weights_only=True) to prevent arbitrary pickle code execution.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Optional, Union

import torch

from minigpt.model import GPTConfig, MiniGPT
from minigpt.tokenizer import CharTokenizer

CHECKPOINT_FORMAT_VERSION = 1


def _validate_json_safe(value: Any, location: str = "root") -> Any:
    """Verify value contains strictly plain JSON-safe primitives and str-keyed dicts."""
    if value is None:
        return None
    if type(value) is bool:
        return value
    if type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {location}: {value!r}")
        return value
    if type(value) is str:
        return value
    if type(value) is list:
        return [
            _validate_json_safe(item, f"{location}[{idx}]")
            for idx, item in enumerate(value)
        ]
    if type(value) is dict:
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            if type(k) is not str:
                raise TypeError(
                    f"Dictionary keys at {location} must be plain str, got {type(k).__name__}"
                )
            sanitized[k] = _validate_json_safe(v, f"{location}.{k}")
        return sanitized

    raise TypeError(
        f"Unsupported non-JSON-safe type at {location}: {type(value).__name__}"
    )


def save_checkpoint(
    path: Union[str, Path],
    model: MiniGPT,
    tokenizer: CharTokenizer,
    metadata: Optional[dict[str, Any]] = None,
) -> Path:
    """Atomically save model weights, config, tokenizer, and validated metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    config_dict = _validate_json_safe(model.config.to_dict(), "config")
    tokenizer_dict = _validate_json_safe(tokenizer.to_dict(), "tokenizer")
    raw_metadata = {} if metadata is None else metadata
    if type(raw_metadata) is not dict:
        raise TypeError(
            f"metadata must be a plain dict or None, got {type(raw_metadata).__name__}"
        )
    metadata_dict = _validate_json_safe(raw_metadata, "metadata")

    cpu_state_dict = {
        name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
    }

    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "config": config_dict,
        "tokenizer": tokenizer_dict,
        "model_state_dict": cpu_state_dict,
        "metadata": metadata_dict,
    }

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(out_path.parent),
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            torch.save(payload, tmp_file)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(str(tmp_path), str(out_path))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()

    return out_path


def load_checkpoint(
    path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> tuple[MiniGPT, CharTokenizer, dict[str, Any]]:
    """Safely load a MiniGPT checkpoint with weights_only=True onto target device."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {ckpt_path}")

    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Invalid checkpoint format: expected top-level dict.")

    version = payload.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format_version {version!r}; "
            f"expected {CHECKPOINT_FORMAT_VERSION}"
        )

    config = GPTConfig.from_dict(payload["config"])
    tokenizer = CharTokenizer.from_dict(payload["tokenizer"])
    model = MiniGPT(config)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Invalid checkpoint metadata: expected dict.")

    return model, tokenizer, metadata
