#!/usr/bin/env bash
set -euo pipefail

# Generate locked reference voice samples using Qwen3-TTS VoiceDesign via the local mlx-audio server.
#
# Usage:
#   ./scripts/generate-reference-voices.sh                # generate English voices (voices/narrator.wav, voices/maren.wav)
#   ./scripts/generate-reference-voices.sh es             # generate native Spanish voices (voices/es/narrator.wav, voices/es/maren.wav)
#   ./scripts/generate-reference-voices.sh es narrator    # re-roll Spanish narrator only
#   ./scripts/generate-reference-voices.sh es maren       # re-roll Spanish Maren only
#   ./scripts/generate-reference-voices.sh narrator       # re-roll English narrator only
#   ./scripts/generate-reference-voices.sh maren          # re-roll English Maren only
#   ./scripts/generate-reference-voices.sh all            # generate both English and Spanish voices
#
# Set NO_PLAY=1 to skip macOS afplay auditioning.
# Existing non-empty WAV files matching the current request hash (*.wav.sha256) are skipped;
# files without a matching sidecar are regenerated, and FORCE=1 always overwrites them.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ARG1="${1:-en}"
ARG2="${2:-both}"

if [ "$ARG1" = "en" ] || [ "$ARG1" = "es" ] || [ "$ARG1" = "all" ]; then
  LANG_MODE="$ARG1"
  TARGET="$ARG2"
else
  LANG_MODE="en"
  TARGET="$ARG1"
fi

MLX_TTS_URL="${MLX_TTS_URL:-http://127.0.0.1:8000}"
MLX_DESIGN_MODEL="${MLX_DESIGN_MODEL:-mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit}"

EN_NARRATOR_TEXT="Salt mist drifts across the concrete seawall, while an amber beacon blinks above the locked gate of Relay Nine."
EN_NARRATOR_INSTRUCT="${MLX_NARRATOR_DESIGN_INSTRUCT:-Deep, calm, gravelly American male voice in his late 40s, slow cinematic post-apocalyptic storytelling tone, clear articulation.}"

EN_MAREN_TEXT="This is Dock Three watch. Keep your hands where the lens can see them and state your business."
EN_MAREN_INSTRUCT="${MLX_MAREN_DESIGN_INSTRUCT:-Firm, tense, guarded American female voice in her 30s, sharp watch engineer tone, crisp and authoritative.}"

EN_TECH_TEXT="We have ten minutes left on air. Leave the archive alone and just read the sign-off."
EN_TECH_INSTRUCT="${MLX_TECH_DESIGN_INSTRUCT:-Tense, hushed, guarded American female voice in her late 40s, veteran sound engineer behind studio glass, cautious and low.}"

EN_CALLER_TEXT="Please, don't hang up. Tonight is the last time anyone will ever find that tape."
EN_CALLER_INSTRUCT="${MLX_CALLER_DESIGN_INSTRUCT:-Urgent, emotional, restrained American female voice in her 30s, late-night phone caller trying not to break down.}"

ES_NARRATOR_TEXT="La bruma salina barre el espigón de hormigón, mientras una baliza ámbar parpadea sobre la esclusa cerrada del Repetidor Nueve."
ES_NARRATOR_INSTRUCT="${MLX_ES_NARRATOR_DESIGN_INSTRUCT:-Deep, calm, gravelly native European Spanish male voice from Spain in his late 40s, authentic Castilian Spanish accent, speaking fluent Spanish in a slow cinematic post-apocalyptic storytelling tone with clear articulation.}"

ES_MAREN_TEXT="Aquí guardia del Muelle Tres. Mantén las manos donde la cámara pueda verlas y dime qué buscas."
ES_MAREN_INSTRUCT="${MLX_ES_MAREN_DESIGN_INSTRUCT:-Firm, tense, guarded native European Spanish female voice from Spain in her 30s, authentic Castilian Spanish accent, speaking fluent Spanish with a sharp, crisp, authoritative watch engineer tone.}"

ES_TECH_TEXT="Nos quedan diez minutos en antena. Deja el archivo en paz y lee la despedida de una vez."
ES_TECH_INSTRUCT="${MLX_ES_TECH_DESIGN_INSTRUCT:-Tense, hushed, guarded native European Spanish female voice from Spain in her late 40s, authentic Castilian Spanish accent, speaking fluent Spanish in the cautious low tone of a veteran sound engineer.}"

ES_CALLER_TEXT="Por favor, no cuelgues. Esta noche es la última oportunidad de encontrar esa cinta."
ES_CALLER_INSTRUCT="${MLX_ES_CALLER_DESIGN_INSTRUCT:-Urgent, emotional, restrained native European Spanish female voice from Spain in her early 30s, authentic Castilian Spanish accent, speaking fluent Spanish like a late-night phone caller trying not to break down.}"

mkdir -p voices voices/es voices/last-broadcast voices/es/last-broadcast

if ! curl -sf "${MLX_TTS_URL%/}/v1/models" >/dev/null 2>&1; then
  echo "Error: mlx-audio server is not reachable at ${MLX_TTS_URL}" >&2
  echo "Start it first in another terminal: ./scripts/run-mlx-tts.sh" >&2
  exit 1
fi

generate_voice() {
  local name="$1"
  local out_path="$2"
  local text="$3"
  local instruct="$4"
  local lang_name="$5"
  local lang_code="$6"
  local spec_file="${out_path}.sha256"
  local lock_dir="${out_path}.lock"
  local tmp_path=""
  local spec_tmp=""

  cleanup_voice() {
    rm -f "$tmp_path" "$spec_tmp"
    rmdir "$lock_dir" 2>/dev/null || true
  }

  while ! mkdir "$lock_dir" 2>/dev/null; do
    sleep 0.2
  done
  trap cleanup_voice EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  local payload
  payload="$(python3 -c '
import json, sys
print(json.dumps({
    "model": sys.argv[1],
    "input": sys.argv[2],
    "response_format": "wav",
    "language": sys.argv[4],
    "lang_code": sys.argv[4],
    "instruct": sys.argv[3],
}, sort_keys=True))
' "$MLX_DESIGN_MODEL" "$text" "$instruct" "$lang_name" "$lang_code")"

  local spec_hash
  spec_hash="$(printf '%s' "$payload" | python3 -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())')"

  if [ -s "$out_path" ] && [ "${FORCE:-0}" != "1" ] && [ -f "$spec_file" ] && [ "$(cat "$spec_file")" = "$spec_hash" ]; then
    echo "==> Skipping '${name}' (${lang_code}) -> ${out_path} already matches current prompt (set FORCE=1 to overwrite)"
    cleanup_voice
    trap - EXIT INT TERM
    return 0
  fi

  tmp_path="$(mktemp "${out_path}.tmp.XXXXXX")"
  spec_tmp="$(mktemp "${spec_file}.tmp.XXXXXX")"

  echo "==> Generating reference voice '${name}' (${lang_code}) -> ${out_path}"
  echo "    Model: ${MLX_DESIGN_MODEL}"

  local http_code
  http_code="$(curl -sS -o "$tmp_path" -w "%{http_code}" \
    -X POST "${MLX_TTS_URL%/}/v1/audio/speech" \
    -H "Content-Type: application/json" \
    -d "$payload")"

  if [ "$http_code" -lt 200 ] || [ "$http_code" -ge 300 ]; then
    echo "Error: mlx-audio returned HTTP ${http_code}:" >&2
    cat "$tmp_path" >&2
    exit 1
  fi

  if [ "$(head -c 4 "$tmp_path" | tr -d '\0')" != "RIFF" ]; then
    echo "Error: response was not a valid WAV file:" >&2
    head -c 300 "$tmp_path" >&2
    exit 1
  fi

  rm -f "$spec_file"
  mv "$tmp_path" "$out_path"
  tmp_path=""
  printf '%s\n' "$spec_hash" > "$spec_tmp"
  mv "$spec_tmp" "$spec_file"
  spec_tmp=""
  cleanup_voice
  trap - EXIT INT TERM
  echo "    Saved ${out_path} ($(wc -c < "$out_path" | tr -d ' ') bytes)"

  if [ "${NO_PLAY:-0}" != "1" ] && command -v afplay >/dev/null 2>&1; then
    echo "    Playing ${out_path}..."
    afplay "$out_path"
  fi
}

run_for_lang() {
  local lang_code="$1"
  local lang_name narr_out maren_out tech_out caller_out
  local narr_text narr_inst maren_text maren_inst tech_text tech_inst caller_text caller_inst
  if [ "$lang_code" = "es" ]; then
    lang_name="Spanish"
    narr_out="voices/es/narrator.wav"
    maren_out="voices/es/maren.wav"
    tech_out="voices/es/last-broadcast/technician.wav"
    caller_out="voices/es/last-broadcast/caller.wav"
    narr_text="$ES_NARRATOR_TEXT"
    narr_inst="$ES_NARRATOR_INSTRUCT"
    maren_text="$ES_MAREN_TEXT"
    maren_inst="$ES_MAREN_INSTRUCT"
    tech_text="$ES_TECH_TEXT"
    tech_inst="$ES_TECH_INSTRUCT"
    caller_text="$ES_CALLER_TEXT"
    caller_inst="$ES_CALLER_INSTRUCT"
  else
    lang_name="English"
    narr_out="voices/narrator.wav"
    maren_out="voices/maren.wav"
    tech_out="voices/last-broadcast/technician.wav"
    caller_out="voices/last-broadcast/caller.wav"
    narr_text="$EN_NARRATOR_TEXT"
    narr_inst="$EN_NARRATOR_INSTRUCT"
    maren_text="$EN_MAREN_TEXT"
    maren_inst="$EN_MAREN_INSTRUCT"
    tech_text="$EN_TECH_TEXT"
    tech_inst="$EN_TECH_INSTRUCT"
    caller_text="$EN_CALLER_TEXT"
    caller_inst="$EN_CALLER_INSTRUCT"
  fi

  case "$TARGET" in
    both|all)
      generate_voice "narrator" "$narr_out" "$narr_text" "$narr_inst" "$lang_name" "$lang_code"
      generate_voice "maren" "$maren_out" "$maren_text" "$maren_inst" "$lang_name" "$lang_code"
      generate_voice "technician" "$tech_out" "$tech_text" "$tech_inst" "$lang_name" "$lang_code"
      generate_voice "caller" "$caller_out" "$caller_text" "$caller_inst" "$lang_name" "$lang_code"
      ;;
    narrator)
      generate_voice "narrator" "$narr_out" "$narr_text" "$narr_inst" "$lang_name" "$lang_code"
      ;;
    maren|character)
      generate_voice "maren" "$maren_out" "$maren_text" "$maren_inst" "$lang_name" "$lang_code"
      ;;
    technician)
      generate_voice "technician" "$tech_out" "$tech_text" "$tech_inst" "$lang_name" "$lang_code"
      ;;
    caller)
      generate_voice "caller" "$caller_out" "$caller_text" "$caller_inst" "$lang_name" "$lang_code"
      ;;
    *)
      echo "Usage: $0 [en|es|all] [both|all|narrator|maren|technician|caller]" >&2
      exit 1
      ;;
  esac
}

case "$LANG_MODE" in
  all)
    run_for_lang "en"
    run_for_lang "es"
    ;;
  en|es)
    run_for_lang "$LANG_MODE"
    ;;
esac

echo ""
echo "Done! If you want to re-roll an existing voice, run with FORCE=1:"
echo "  FORCE=1 ./scripts/generate-reference-voices.sh en narrator   # or: maren, technician, caller"
echo "  FORCE=1 ./scripts/generate-reference-voices.sh es narrator   # or: maren, technician, caller"
