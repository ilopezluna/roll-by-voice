# Roll by Voice

An AI-powered, local-first, zero-cost voice-driven audio RPG built in Rust. Play both bundled stories in English or Spanish.

## Current Status
**Playable Scenes (`Relay Nine` / `Repetidor Nueve` & `The Last Broadcast` / `La última emisión`):** Local-first, zero-cost bilingual (English & Spanish) voice-driven audio RPG powered by `whisper.cpp` (STT), `mlx-audio` with Qwen3-TTS (expressive narrator + character voices), and a deterministic/LLM-assisted turn engine.

## Architecture
- **Scene data (`scenes/en/relay-nine.json`, `scenes/es/repetidor-nueve.json`, `scenes/en/last-broadcast.json`, `scenes/es/ultima-emision.json`):** All story dialogue, authored facts/topics, choices, endings, redirects, and voice style instructions live in data files so additional stories or languages can be added without Rust code changes (`AUDIO_RPG_SCENE`).
- **Turn engine (`src/scene.rs`, `src/game.rs`):** Deterministic intent/paraphrase matcher with Spanish accent normalization, in-world off-topic redirects, and two scripted endings (`POST /api/game/start`, `POST /api/game/turn`).
- **Server & UI (`src/lib.rs`, `static/index.html`):** Rust (`axum`) serving a local push-to-talk web client on `http://127.0.0.1:3000` that records 16 kHz mono WAV in-browser and plays narrator + character segments sequentially.
- **STT (`POST /api/transcribe`):** Local `whisper-cli` (`whisper.cpp`) transcribes in the selected language (`-l en` or `-l es`).
- **TTS (`POST /api/speak`):** Local `mlx-audio` with Qwen3-TTS, returning `audio/wav`.

## Quickstart (macOS)

1. Install dependencies and download the default multilingual Whisper model:
   ```sh
   chmod +x scripts/setup-macos.sh
   ./scripts/setup-macos.sh
   ```
2. Start the local `mlx-audio` server and generate the reference voices for both languages as described under **Locked Expressive Voices** below.
3. Run the game server:
   ```sh
   cargo run
   ```
4. Open `http://127.0.0.1:3000` in Safari or Chrome.
   - Verify all items under **Local Runtime Health** show `OK`.
   - Choose a story and select **English** or **Español**, then start the scene. Hold the push-to-talk button (or Spacebar), speak in the selected language, and release to check transcription.

### Local LLM Turn Interpreter (Enabled by Default)
By default (`LLM_ENABLED=true`), `audio-rpg` connects to a local OpenAI-compatible LLM (`http://127.0.0.1:11434/v1`, model `gemma3:4b` via Ollama) to drive natural conversation with either the **Narrator** or the active **Character** (e.g. Maren) while keeping the authored scene facts and endings strictly enforced in Rust. If no local LLM is running, it automatically falls back to deterministic keyword matching. Explicit decisive commits are matched deterministically *before* the LLM: when an utterance strongly matches an authored choice's keywords (`DECISIVE_COMMIT_MIN_SCORE` in `src/game.rs`), the scripted ending plays regardless of the LLM's answer — so small local models that misclassify a commit still reach the endings.

Start the local LLM with:
```sh
./scripts/run-local-llm.sh
```
You can also point `LLM_BASE_URL` and `LLM_MODEL` to any other local OpenAI-compatible server (e.g. `mlx_lm.server` or `llama-server`), or set `LLM_ENABLED=0` to force keyword fallback.

### Bilingual Scenes (English & Spanish)
Select **English** (`en`) or **Español** (`es`) for either bundled story. Your selection sets the story dialogue, the main game controls, `whisper.cpp` transcription, the LLM prompt language (if enabled), and `Qwen3-TTS` speech. Each language uses its own reference voices.

### Talking to the Narrator vs. Characters
- When only the **Narrator** has spoken in a scene, the player only talks to the Narrator (asking about the surroundings, gear, or options).
- Once a **Character** (like Maren) enters the scene, the UI shows a **Talking to** selector so you can choose who to address on each turn:
  - Click **Narrator** or **Maren**, or use keyboard shortcuts **`1`** (Narrator) / **`2`** (Maren), then hold **`Space`** to talk.

### Locked Expressive Voices (Qwen3-TTS Base + Reference Cloning via `mlx-audio`)
To prevent voice drift between turns, Roll by Voice defaults to `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` with reference voice samples for the narrator and characters in each language.

1. Start the local `mlx-audio` server in one terminal:
   ```sh
   ./scripts/run-mlx-tts.sh
   ```
2. Generate (and audition) the locked reference voices once using `VoiceDesign`:
   ```sh
   ./scripts/generate-reference-voices.sh all
   ```
   Use `en` or `es` instead of `all` to set up just one language. To regenerate a specific voice, use `FORCE=1 ./scripts/generate-reference-voices.sh en narrator`, replacing the language and voice as needed.
3. Run the game server:
   ```sh
   cargo run
   ```
   To use a different multilingual Whisper model, download it first and set `WHISPER_MODEL` to its local path. Each turn reuses the matching reference samples to keep narrator and character voices consistent.

## Configuration (Environment Variables)
All paths and defaults can be overridden via environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AUDIO_RPG_BIND` | `127.0.0.1:3000` | Local HTTP bind address |
| `AUDIO_RPG_LANG` | `en` | Default language when no language is selected or supplied |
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
