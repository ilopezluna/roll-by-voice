# Audio Spike Report (Issue #2)

## Test Environment
- **Host:** Apple MacBook Pro M1 Pro (16 GB unified memory)
- **STT:** `whisper.cpp` (`whisper-cli`) with `ggml-large-v3-turbo-q5_0.bin` (Spanish, Metal GPU)
- **TTS A (Baseline):** Piper TTS (`es_ES-davefx-medium.onnx` + `es_ES-sharvard-medium.onnx` speaker `1`)
- **TTS B (Expressive):** `mlx-audio` local server with `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit` (Spanish, style-directed via `instruct`)

## Observations
- **Browser audio capture:** Switching from `ScriptProcessorNode` to `MediaRecorder` + `OfflineAudioContext` (16 kHz mono WAV) with a warm mic stream fixed dropped initial syllables and eliminated empty-frame WAV errors (`exit 11` in `miniaudio`).
- **Push-to-talk STT (Spanish):** Works cleanly and accurately with `ggml-large-v3-turbo-q5_0.bin` on M1 Pro Metal at zero cost.
- **TTS A/B comparison:**
  - **Piper (A):** Low latency and clearly distinct voices, but flat/artificial prosody for dramatic RPG narration.
  - **Qwen3-TTS via `mlx-audio` (B):** Dramatic leap in intonation, pacing, and immersion for both narrator and character handoff. First request downloads/loads the ~2.9 GB weights (covered by 300s HTTP timeout); subsequent turns reuse the warm model in memory.

## Decision
- [x] **Passed — proceed to #3 (Scene and turn engine)**
- **Selected v1 audio stack (zero cost, 100% local):**
  - STT: `whisper.cpp` (`ggml-large-v3-turbo-q5_0.bin`)
  - TTS: `mlx-audio` (`Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit`) as the sole TTS engine.
