# Roll by Voice

An AI-powered, local-first, zero-cost voice-driven audio RPG built in Rust.

## Current Status
**Playable Scenes (`Relay Nine` / `Repetidor Nueve` & `The Last Broadcast` / `La última emisión`):** Local-first, zero-cost bilingual (English & Spanish) voice-driven audio RPG powered by `whisper.cpp` (STT), `mlx-audio` with Qwen3-TTS (expressive narrator + character voices), and a deterministic/LLM-assisted turn engine.

## Architecture
- **Scene data (`scenes/en/relay-nine.json`, `scenes/es/repetidor-nueve.json`, `scenes/en/last-broadcast.json`, `scenes/es/ultima-emision.json`):** All story dialogue, authored facts/topics, choices, endings, redirects, and voice style instructions live in data files so additional stories or languages can be added without Rust code changes (`AUDIO_RPG_SCENE`).
- **Turn engine (`src/scene.rs`, `src/game.rs`):** Deterministic intent/paraphrase matcher with Spanish accent normalization, in-world off-topic redirects, and two scripted endings (`POST /api/game/start`, `POST /api/game/turn`).
- **Server & UI (`src/lib.rs`, `static/index.html`):** Rust (`axum`) serving a local push-to-talk web client on `http://127.0.0.1:3000` that records 16 kHz mono WAV in-browser and plays narrator + character segments sequentially.
- **STT (`POST /api/transcribe`):** Local `whisper-cli` (`whisper.cpp`) in Spanish (`-l es`, recommended `ggml-large-v3-turbo-q5_0.bin`).
- **TTS (`POST /api/speak`):** Local `mlx-audio` with Qwen3-TTS, returning `audio/wav`.

## Quickstart (macOS)

1. Install dependencies and download default Spanish models:
   ```sh
   chmod +x scripts/setup-macos.sh
   ./scripts/setup-macos.sh
   ```
2. Start the local `mlx-audio` server and generate the reference voices as described below.
3. Run the game server:
   ```sh
   cargo run
   ```
4. Open `http://127.0.0.1:3000` in Safari or Chrome.
   - Verify all items under **Local Runtime Health** show `OK`.
   - Hold **Hold to Talk** (or Spacebar), speak in Spanish, and release to verify `whisper.cpp` transcription and latency.

### Local LLM Turn Interpreter (Enabled by Default)
By default (`LLM_ENABLED=true`), `audio-rpg` connects to a local OpenAI-compatible LLM (`http://127.0.0.1:11434/v1`, model `gemma3:4b` via Ollama) to drive natural conversation with either the **Narrator** or the active **Character** (e.g. Maren) while keeping the authored scene facts and endings strictly enforced in Rust. If no local LLM is running, it automatically falls back to deterministic keyword matching.

Start the local LLM with:
```sh
./scripts/run-local-llm.sh
```
You can also point `LLM_BASE_URL` and `LLM_MODEL` to any other local OpenAI-compatible server (e.g. `mlx_lm.server` or `llama-server`), or set `LLM_ENABLED=0` to force keyword fallback.

### Bilingual Scenes (English & Spanish)
The web UI includes a **Language** selector (`English` / `Español`) next to **Start / Restart Scene**:
- **English (`en`):** `scenes/en/relay-nine.json`
- **Spanish (`es`):** `scenes/es/repetidor-nueve.json`

Switching the language updates the active scene, `whisper.cpp` transcription (`-l`), LLM prompt language, and `Qwen3-TTS` synthesis language. Each language uses its own locked reference voices (`voices/narrator.wav` + `voices/maren.wav` for English; `voices/es/narrator.wav` + `voices/es/maren.wav` for Spanish) so Spanish does not inherit an English accent:
```sh
./scripts/generate-reference-voices.sh es
```

### Talking to the Narrator vs. Characters
- When only the **Narrator** has spoken in a scene, the player only talks to the Narrator (asking about the surroundings, gear, or options).
- Once a **Character** (like Maren) enters the scene, the UI shows a **Talking to** selector so you can choose who to address on each turn:
  - Click **Narrator** or **Maren**, or use keyboard shortcuts **`1`** (Narrator) / **`2`** (Maren), then hold **`Space`** to talk.

### Locked Expressive Voices (Qwen3-TTS Base + Reference Cloning via `mlx-audio`)
To prevent voice drift between turns, `audio-rpg` defaults to `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` with fixed reference voice samples (`voices/narrator.wav` and `voices/maren.wav`):

1. Start the local `mlx-audio` server in one terminal:
   ```sh
   ./scripts/run-mlx-tts.sh
   ```
2. Generate (and audition) the locked reference voices once using `VoiceDesign`:
   ```sh
   ./scripts/generate-reference-voices.sh
   ```
   You can re-roll either character independently (`./scripts/generate-reference-voices.sh narrator` or `./scripts/generate-reference-voices.sh maren`) until you love both voices.
3. Run the game server:
   ```sh
   WHISPER_MODEL=models/whisper/ggml-large-v3-turbo-q5_0.bin cargo run
   ```
   Every turn now clones from those exact WAV references so the narrator and Maren keep a consistent voice across the entire scene.

## Configuration (Environment Variables)
All paths and defaults can be overridden via environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AUDIO_RPG_BIND` | `127.0.0.1:3000` | Local HTTP bind address |
| `AUDIO_RPG_LANG` | `es` | Language code passed to `whisper-cli` |
| `WHISPER_BIN` | `whisper-cli` | Path or binary name for `whisper.cpp` CLI |
| `WHISPER_MODEL` | `models/whisper/ggml-small.bin` | Path to GGML Whisper model |
| `MLX_TTS_URL` | `http://127.0.0.1:8000` | Base URL for the local `mlx-audio` server |
| `MLX_TTS_MODEL` | `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` | Qwen3-TTS model served by `mlx-audio` |

## Development & Tests
```sh
cargo fmt --check
cargo clippy -- -D warnings
cargo test
```
Unit and HTTP integration tests use mock binaries and do not require downloaded models.

## License & Third-Party Notices

- **Project code & bundled story scripts:** Licensed under the [MIT License](LICENSE).
- **Rust dependencies:** Declared in `Cargo.toml` / `Cargo.lock` and distributed under their respective open-source licenses (primarily MIT / Apache-2.0).
- **External local tools & models (not bundled):** Running the full audio pipeline requires installing external tools and model weights separately (`whisper.cpp`, `mlx-audio`, Qwen3-TTS weights, and optionally Ollama with a local model such as `gemma3:4b`). Each remains subject to its own license and model terms.
