#!/usr/bin/env python3
"""Export the trained Mini-GPT checkpoint and English dictionary to `docs/` for GitHub Pages.

Creates a 100% static, serverless deployment bundle in `docs/`:
- `docs/.nojekyll`              (disables Jekyll processing on GitHub Pages)
- `docs/model_meta.json`        (config, tokenizer vocabulary, tensor byte offsets, training info)
- `docs/model_weights.f32.bin`  (packed little-endian float32 parameter buffer, ~3.10 MB)
- `docs/english_dictionary.txt` (9.5K-word frequency-ranked dictionary for post-space autocorrect)
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minigpt.checkpoint import load_checkpoint  # noqa: E402


def export_to_docs(
    checkpoint_path: Path,
    dict_path: Path,
    docs_dir: Path,
) -> dict[str, Any]:
    """Export model weights, metadata, and dictionary into `docs_dir`."""
    model, tokenizer, metadata = load_checkpoint(checkpoint_path, device="cpu")
    cfg = model.config
    state = model.state_dict()

    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    # Ordered list of unique parameter tensors (lm_head shares token_emb.weight).
    ordered_keys: list[str] = [
        "token_emb.weight",
        "pos_emb.weight",
    ]
    for layer_idx in range(cfg.n_layer):
        prefix = f"blocks.{layer_idx}"
        ordered_keys.extend(
            [
                f"{prefix}.norm1.weight",
                f"{prefix}.attn.q_proj.weight",
                f"{prefix}.attn.k_proj.weight",
                f"{prefix}.attn.v_proj.weight",
                f"{prefix}.attn.out_proj.weight",
                f"{prefix}.norm2.weight",
                f"{prefix}.ffn.fc_in.weight",
                f"{prefix}.ffn.fc_out.weight",
            ]
        )
    ordered_keys.append("norm_f.weight")

    chunks: list[bytes] = []
    tensor_index: dict[str, dict[str, Any]] = {}
    float_offset = 0

    for key in ordered_keys:
        if key not in state:
            raise KeyError(f"Expected tensor {key!r} missing from checkpoint state_dict.")
        arr = state[key].detach().cpu().to(dtype=model.token_emb.weight.dtype).numpy().astype("<f4")
        arr_c = np.ascontiguousarray(arr, dtype="<f4")
        numel = int(arr_c.size)
        tensor_index[key] = {
            "shape": list(arr_c.shape),
            "offset": float_offset,
            "length": numel,
        }
        chunks.append(arr_c.tobytes())
        float_offset += numel

    weights_bin_path = docs_dir / "model_weights.f32.bin"
    weights_bin_path.write_bytes(b"".join(chunks))

    shutil.copyfile(dict_path, docs_dir / "english_dictionary.txt")

    meta_payload: dict[str, Any] = {
        "format": "dumbgpt-web-f32-v1",
        "param_count": int(model.count_parameters()),
        "total_floats": float_offset,
        "config": cfg.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "training_metadata": metadata,
        "tensors": tensor_index,
    }
    meta_path = docs_dir / "model_meta.json"
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "weights_bytes": weights_bin_path.stat().st_size,
        "total_floats": float_offset,
        "meta_path": str(meta_path),
    }


def main() -> int:
    ckpt = PROJECT_ROOT / "checkpoints" / "minigpt_shakespeare.pt"
    dict_file = PROJECT_ROOT / "data" / "english_dictionary.txt"
    docs_dir = PROJECT_ROOT / "docs"

    summary = export_to_docs(ckpt, dict_file, docs_dir)
    print(
        f"[EXPORT OK] floats={summary['total_floats']:,} "
        f"bytes={summary['weights_bytes']:,} -> {docs_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
