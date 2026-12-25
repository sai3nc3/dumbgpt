# Safety & Provenance Verification Report (`custom_NeuralNet`)

- **Generated (UTC)**: `2026-12-25T11:34:55Z`
- **Overall Status**: `PASS`
- **Python Executable**: `/Volumes/Extreme SSD/NeuralNet/custom_NeuralNet/.venv/bin/python`
- **Python Version**: `3.9.6 (default, Nov 10 2026, 20:15:48) `
- **Platform**: `macOS-27.3.1-arm64-arm-64bit`

---

## 1. Pinned Package & Wheel Hash Audit (`requirements.txt`)

All third-party dependencies are installed strictly from binary wheels with
`--only-binary=:all: --require-hashes` (no arbitrary `setup.py` execution).

| Package | Pinned Version | Installed Version | SHA-256 Wheel Hash(es) | Status |
| :--- | :--- | :--- | :--- | :--- |
| `filelock` | `3.19.1` | `3.19.1` | `d38e30481def2077...` | `VERIFIED` |
| `fsspec` | `2025.10.0` | `2025.10.0` | `7c7712353ae7d875...` | `VERIFIED` |
| `jinja2` | `3.1.6` | `3.1.6` | `85ece4451f492d0c...` | `VERIFIED` |
| `MarkupSafe` | `3.0.4` | `3.0.4` | `ac0c7c9f1609b0c4...` | `VERIFIED` |
| `mpmath` | `1.3.0` | `1.3.0` | `a0b2b9fe80bbcd81...` | `VERIFIED` |
| `networkx` | `3.2.1` | `3.2.1` | `f18c69adc97877c4...` | `VERIFIED` |
| `numpy` | `2.0.2` | `2.0.2` | `2b2955fa6f11907c...`, `423e89b23490805d...` | `VERIFIED` |
| `sympy` | `1.14.0` | `1.14.0` | `e091cc3e99d2141a...` | `VERIFIED` |
| `torch` | `2.8.0` | `2.8.0` | `e9f071f5b52a9f69...` | `VERIFIED` |
| `typing-extensions` | `4.16.0` | `4.16.0` | `481caa481374e813...` | `VERIFIED` |

- **Unexpected Third-Party Packages**: `0`

---

## 2. Open-Source Training Dataset Provenance & Payload Scan

- **Dataset**: `TinyShakespeare`
- **Origin URL**: `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`
- **License / Provenance**: Public domain works of William Shakespeare (d. 1616), redistributed via karpathy/char-rnn (MIT License)
- **Local File**: `/Volumes/Extreme SSD/NeuralNet/custom_NeuralNet/data/tinyshakespeare.txt`
- **Expected Bytes**: `1115394`
- **Verified Bytes**: `1115394`
- **Expected SHA-256**: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`
- **Actual SHA-256**: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`
- **Strict UTF-8 & ASCII Printable Check**: `PASS`
- **Characters / Unique Chars / Lines**: `1115394` / `65` / `40000`
- **Payload Checks Passed**: No NUL bytes, no Trojan-Source bidi controls, no HTML/script/executable/code-injection signatures.

---

## 3. Project Source AST Integrity Scan

- **Files Scanned**: `12`
- **Server Required**: `True`
- **Forbidden Calls / Parent Repo References**: `0`
- **Scanned Files**:
  - `minigpt/__init__.py`
  - `minigpt/autocorrect.py`
  - `minigpt/checkpoint.py`
  - `minigpt/model.py`
  - `minigpt/safety.py`
  - `minigpt/tokenizer.py`
  - `minigpt/trainer.py`
  - `scripts/benchmark.py`
  - `scripts/export_github_pages.py`
  - `scripts/safety_check.py`
  - `scripts/train.py`
  - `server.py`
