#!/usr/bin/env bash
set -euo pipefail

# Start a local OpenAI-compatible mlx-audio TTS server on Apple Silicon
# for A/B expressive voice testing (zero cost, offline after first download).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MLX_TTS_PORT="${MLX_TTS_PORT:-8000}"

find_python310_plus() {
  for candidate in python3.12 python3.11 python3.13 python3.10 /opt/homebrew/bin/python3 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
        command -v "$candidate"
        return 0
      fi
    fi
  done
  return 1
}

needs_setup=0
if [ ! -x ".venv-mlx/bin/python" ]; then
  needs_setup=1
elif ! .venv-mlx/bin/python -c "import sys, mlx_audio, soundfile; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
  needs_setup=1
fi

if [ "$needs_setup" -eq 1 ]; then
  rm -rf .venv-mlx
  if command -v uv >/dev/null 2>&1; then
    echo "==> Creating Python 3.12 venv (.venv-mlx) with uv..."
    uv venv --python 3.12 .venv-mlx
    echo "==> Installing mlx-audio[tts,server] and soundfile..."
    uv pip install --python .venv-mlx/bin/python "mlx-audio[tts,server]" soundfile
  else
    if ! PY_BIN="$(find_python310_plus)"; then
      echo "Error: mlx-audio with Qwen3-TTS requires Python 3.10+ (found only macOS Python 3.9)." >&2
      echo "Install Python 3.12 with: brew install python@3.12" >&2
      exit 1
    fi
    echo "==> Creating venv (.venv-mlx) with ${PY_BIN}..."
    "$PY_BIN" -m venv .venv-mlx
    echo "==> Installing mlx-audio[tts,server] and soundfile..."
    .venv-mlx/bin/python -m pip install --upgrade pip
    .venv-mlx/bin/python -m pip install "mlx-audio[tts,server]" soundfile
  fi
fi

echo "==> Starting mlx-audio server on http://127.0.0.1:${MLX_TTS_PORT}"
echo "    (The model is downloaded automatically on the first /v1/audio/speech request.)"
exec .venv-mlx/bin/mlx_audio.server \
  --host 127.0.0.1 \
  --port "$MLX_TTS_PORT"
