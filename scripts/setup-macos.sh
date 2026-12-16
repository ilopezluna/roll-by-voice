#!/usr/bin/env bash
set -euo pipefail

# Local macOS setup for the Audio RPG audio spike (zero cost, fully offline).
# Installs whisper.cpp (via Homebrew) and downloads the Spanish STT model.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

WHISPER_MODEL_NAME="${WHISPER_MODEL_NAME:-ggml-small.bin}"
WHISPER_DIR="models/whisper"

echo "==> Checking Homebrew and whisper-cpp..."
if ! command -v brew >/dev/null 2>&1; then
  echo "Error: Homebrew is required on macOS (https://brew.sh)." >&2
  exit 1
fi

if ! command -v whisper-cli >/dev/null 2>&1; then
  brew install whisper-cpp
else
  echo "    whisper-cli already installed: $(command -v whisper-cli)"
fi

mkdir -p "$WHISPER_DIR"

download_if_missing() {
  local url="$1"
  local dest="$2"
  if [ -f "$dest" ]; then
    echo "    Already present: $dest"
  else
    echo "    Downloading $dest ..."
    curl -fL --progress-bar "$url" -o "$dest"
  fi
}

echo "==> Downloading whisper.cpp model ($WHISPER_MODEL_NAME)..."
download_if_missing \
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/${WHISPER_MODEL_NAME}" \
  "${WHISPER_DIR}/${WHISPER_MODEL_NAME}"

echo ""
echo "Setup complete! Start the local server with:"
echo "  cargo run"
echo "Then open http://127.0.0.1:3000 in your browser."
