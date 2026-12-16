#!/usr/bin/env bash
set -euo pipefail

# Start a local OpenAI-compatible LLM via Ollama for natural turn interpretation
# and Narrator / Character dialogue (zero cost, offline after first pull).
# Any OpenAI-compatible server (e.g. mlx_lm.server or llama-server) also works by setting
# LLM_BASE_URL and LLM_MODEL.

LLM_MODEL="${LLM_MODEL:-gemma3:4b}"

if ! command -v ollama >/dev/null 2>&1; then
  echo "Error: Ollama is not installed." >&2
  echo "Install it on macOS with: brew install ollama" >&2
  echo "Or point LLM_BASE_URL to another local OpenAI-compatible server (e.g. mlx_lm.server)." >&2
  exit 1
fi

if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "==> Starting ollama serve in the background..."
  ollama serve >/tmp/audio-rpg-ollama.log 2>&1 &
  for _ in $(seq 1 20); do
    if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
fi

echo "==> Ensuring local model ${LLM_MODEL} is pulled..."
ollama pull "$LLM_MODEL"

echo "==> Local LLM ready at http://127.0.0.1:11434/v1 (model: ${LLM_MODEL})"
