#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
SAFETY_SCRIPT="$SCRIPT_DIR/scripts/safety_check.py"
TRAIN_SCRIPT="$SCRIPT_DIR/scripts/train.py"
CHECKPOINT_PATH="$SCRIPT_DIR/checkpoints/minigpt_shakespeare.pt"
SERVER_SCRIPT="$SCRIPT_DIR/server.py"

TRAIN_IF_MISSING=0
PORT="${MINIGPT_PORT:-8766}"
PORT_SET=0

for arg in "$@"; do
  case "$arg" in
    --train-if-missing)
      TRAIN_IF_MISSING=1
      ;;
    -h|--help)
      echo "Usage: $0 [PORT] [--train-if-missing]"
      echo "  PORT                Local TCP port on 127.0.0.1 (default: 8766; 8765 is forbidden)"
      echo "  --train-if-missing  Run scripts/train.py automatically if checkpoint is missing"
      exit 0
      ;;
    *)
      if [ "$PORT_SET" -eq 1 ]; then
        echo "Error: Unexpected extra argument '$arg'." >&2
        exit 2
      fi
      PORT="$arg"
      PORT_SET=1
      ;;
  esac
done

if [ "$PORT" = "8765" ]; then
  echo "Error: Port 8765 is reserved and forbidden. Use another port such as 8766." >&2
  exit 2
fi

# 1. Clean macOS ExFAT AppleDouble (._*) metadata files safely
dot_clean -m "$SCRIPT_DIR" 2>/dev/null || true
find "$SCRIPT_DIR" -maxdepth 4 -name '._*' -delete 2>/dev/null || true

# 2. Verify virtual environment Python exists
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Error: Virtual environment Python not found at '$PYTHON_BIN'." >&2
  echo "Create it with:" >&2
  echo "  python3 -m venv \"$SCRIPT_DIR/.venv\"" >&2
  echo "  \"$SCRIPT_DIR/.venv/bin/pip\" install --only-binary=:all: --require-hashes -r \"$SCRIPT_DIR/requirements.txt\"" >&2
  exit 1
fi

# 3. Verify safety & provenance checks before running model or server
if [ ! -f "$SAFETY_SCRIPT" ]; then
  echo "Error: Safety verification script missing at '$SAFETY_SCRIPT'." >&2
  exit 1
fi
"$PYTHON_BIN" "$SAFETY_SCRIPT" --verify

# 4. Verify trained checkpoint exists (or train if --train-if-missing was passed)
if [ ! -f "$CHECKPOINT_PATH" ]; then
  if [ "$TRAIN_IF_MISSING" -eq 1 ]; then
    echo "Checkpoint not found; training Mini-GPT now..."
    "$PYTHON_BIN" "$TRAIN_SCRIPT"
  else
    echo "Error: Trained checkpoint not found at '$CHECKPOINT_PATH'." >&2
    echo "Run training first:" >&2
    echo "  \"$PYTHON_BIN\" \"$TRAIN_SCRIPT\"" >&2
    echo "Or launch with:" >&2
    echo "  \"$0\" --train-if-missing" >&2
    exit 1
  fi
fi

# 5. Launch localhost-only web chat server
exec "$PYTHON_BIN" "$SERVER_SCRIPT" --port "$PORT"
