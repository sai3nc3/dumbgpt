# custom_NeuralNet — Beginner-Friendly Mini-GPT & Local Web Chat

`custom_NeuralNet` is a self-contained, educational character-level Mini-GPT language model built from scratch with PyTorch and Python's standard library. It trains a lightweight (~0.81M parameter) causal Transformer on TinyShakespeare and serves a local web chat interface on `http://127.0.0.1:8766`.

## Key Features

- **Beginner-Friendly Architecture (`minigpt/model.py`)**: Clean pre-norm causal Transformer with `RMSNorm`, multi-head `CausalSelfAttention`, `GELU` feed-forward layers, and weight-tied token embeddings (`GPTConfig`, `MiniGPT`).
- **Post-Space English Dictionary Autocorrect Layer (`minigpt/autocorrect.py`, `data/english_dictionary.txt`)**: After each generated space (`␣`), validates the previous word against a 9.5K-word frequency-ranked English dictionary using SymSpell + Damerau-Levenshtein edit distance, rewrites typos in-place to the closest match, and recalculates subsequent Transformer next-token probabilities.
- **Character Tokenizer (`minigpt/tokenizer.py`)**: Deterministic character vocabulary with `<unk>`, `<bos>`, and `<eos>` special tokens and safe out-of-distribution fallback.
- **Safety & Provenance Gate (`minigpt/safety.py`, `scripts/safety_check.py`)**:
  - Pinned binary-only dependencies with SHA-256 hashes (`requirements.txt`).
  - SHA-256 and text payload verification for TinyShakespeare (`data/tinyshakespeare.txt`), documented in `SAFETY_CHECK.md`.
  - AST source audit ensuring no unsafe dynamic execution (`eval`, `exec`, `compile`, `__import__`, `os.system`, `shell=True`).
  - Safe `weights_only=True` checkpoint loading (`minigpt/checkpoint.py`).
- **Localhost-Only Web Chat UI (`server.py`, `web/`)**:
  - Pure Python `ThreadingHTTPServer` bound strictly to `127.0.0.1` (default port `8766`; port `8765` is explicitly rejected).
  - 100% offline HTML/CSS/JS UI with starter prompt chips, sampling sliders (`temperature`, `top_k`, `max_new_tokens`), and safe `textContent` rendering.

## Project Layout

```text
custom_NeuralNet/
├── minigpt/
│   ├── __init__.py
│   ├── autocorrect.py   # Post-space English dictionary & SymSpell autocorrector
│   ├── safety.py        # Dependency, dataset, and AST safety verification
│   ├── tokenizer.py     # Character-level tokenizer with <unk>/<bos>/<eos>
│   ├── model.py         # GPTConfig & MiniGPT causal Transformer
│   ├── checkpoint.py    # Atomic & weights_only=True checkpoint I/O
│   └── trainer.py       # Warmup + cosine decay training loop
├── scripts/
│   ├── safety_check.py  # Fetch/verify dataset & write SAFETY_CHECK.md
│   ├── train.py         # Train Mini-GPT and save checkpoint + metrics
│   └── benchmark.py     # Measure parameter count and train/inference throughput
├── web/
│   ├── index.html       # Local chat UI page
│   ├── styles.css       # Offline styling
│   └── app.js           # Safe DOM chat client
├── tests/               # Unit and integration tests
├── server.py            # Localhost HTTP server & /api/chat endpoint
├── start.sh             # Safety-checked launcher script
└── requirements.txt     # Hash-pinned Python wheels
```

## Quick Start

Run all commands from inside `custom_NeuralNet/`:

### 1. Create the Virtual Environment & Install Hash-Pinned Wheels

```bash
python3 -m venv .venv
.venv/bin/pip install --only-binary=:all: --require-hashes -r requirements.txt
```

### 2. Run Safety & Provenance Verification

Downloads TinyShakespeare over HTTPS, verifies its SHA-256 hash and text safety, audits packages and Python ASTs, and generates `SAFETY_CHECK.md`:

```bash
.venv/bin/python scripts/safety_check.py --fetch-data --write-report --verify
```

### 3. Train the Checkpoint

```bash
.venv/bin/python scripts/train.py
```

This writes `checkpoints/minigpt_shakespeare.pt` and `checkpoints/training_metrics.json`.

### 4. Benchmark Throughput & Run Tests

```bash
.venv/bin/python scripts/benchmark.py
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

### 5. Launch the Local Web Chat UI

```bash
./start.sh
```

Then open **http://127.0.0.1:8766** in your browser.

Optional flags:

- `./start.sh 8770` — use an alternate port (port `8765` is always rejected).
- `./start.sh --train-if-missing` — automatically run `scripts/train.py` if no checkpoint exists yet.
- `.venv/bin/python server.py --port 8766` — run the server directly.

## GitHub Pages Serverless Deployment (`docs/`)

`docs/` contains a 100% client-side `Float32Array` port of `MiniGPT` (with incremental KV-cache and the 9.5K-word post-space SymSpell autocorrector) plus the exported `model_weights.f32.bin` (`3.1 MB`), running directly inside the visitor's browser with zero backend servers:

- **Live Demo (once Pages is enabled on `/docs`)**: `https://sai3nc3.github.io/dumbgpt/`
- **Re-export after training a new checkpoint**: `.venv/bin/python scripts/export_github_pages.py`

## HTTP API Reference (Local Python Server)

- `GET /` — serves `web/index.html`.
- `GET /api/health` (or `GET /api/info`) — returns model metadata, parameter count, dictionary word count, device, dataset, and host/port.
- `POST /api/inspect` — returns live pooled neuron activations across all layers, causal attention weights, top next-token probabilities, and space-boundary dictionary checks.
- `POST /api/chat` — accepts JSON `{"message": "...", "temperature": 0.8, "top_k": 40, "max_new_tokens": 120, "autocorrect": true}` and returns the generated continuation (`"reply"`), rewrite trail (`"autocorrections"`), token counts, throughput (`"tokens_per_sec"`), and any diagnostic warnings (`"whitespace_only_fallback"`, `"prompt_truncated"`, `"out_of_distribution_chars"`).
