use std::env;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Speaker role for TTS voice selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Speaker {
    Narrator,
    Character,
}

/// Configuration for the local `mlx-audio` OpenAI-compatible TTS server (e.g. Qwen3-TTS).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MlxAudioConfig {
    pub base_url: String,
    pub model: String,
    pub narrator_voice: String,
    pub character_voice: String,
    pub narrator_instruct: String,
    pub character_instruct: String,
    pub narrator_ref_audio: PathBuf,
    pub character_ref_audio: PathBuf,
    pub narrator_ref_text: String,
    pub character_ref_text: String,
}

impl MlxAudioConfig {
    pub fn is_base_model(&self) -> bool {
        self.model.to_ascii_lowercase().contains("base")
    }

    pub fn voice_for(&self, speaker: Speaker) -> &str {
        match speaker {
            Speaker::Narrator => &self.narrator_voice,
            Speaker::Character => &self.character_voice,
        }
    }

    pub fn instruct_for(&self, speaker: Speaker) -> &str {
        match speaker {
            Speaker::Narrator => &self.narrator_instruct,
            Speaker::Character => &self.character_instruct,
        }
    }

    pub fn ref_audio_for(&self, speaker: Speaker) -> &std::path::Path {
        match speaker {
            Speaker::Narrator => &self.narrator_ref_audio,
            Speaker::Character => &self.character_ref_audio,
        }
    }

    pub fn ref_text_for(&self, speaker: Speaker) -> &str {
        match speaker {
            Speaker::Narrator => &self.narrator_ref_text,
            Speaker::Character => &self.character_ref_text,
        }
    }
}

/// Configuration for an OpenAI-compatible local LLM server (Ollama, mlx_lm.server, llama-server).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LocalLlmConfig {
    pub enabled: bool,
    pub base_url: String,
    pub model: String,
}

/// Runtime configuration loaded from environment variables with local defaults.
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub bind_addr: String,
    pub language: String,
    pub scene_path: Option<PathBuf>,
    pub whisper_bin: PathBuf,
    pub whisper_model: PathBuf,
    pub mlx_audio: MlxAudioConfig,
    pub llm: LocalLlmConfig,
    pub max_audio_bytes: usize,
}

impl AppConfig {
    /// Load configuration from environment variables, falling back to local defaults.
    pub fn from_env() -> Self {
        let bind_addr = env::var("AUDIO_RPG_BIND").unwrap_or_else(|_| "127.0.0.1:3000".to_string());
        let language = env::var("AUDIO_RPG_LANG").unwrap_or_else(|_| "en".to_string());
        let scene_path = env::var("AUDIO_RPG_SCENE")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from);

        let whisper_bin = env_path("WHISPER_BIN", "whisper-cli");
        let whisper_model = env_path("WHISPER_MODEL", "models/whisper/ggml-small.bin");

        let mlx_audio = MlxAudioConfig {
            base_url: env_str("MLX_TTS_URL", "http://127.0.0.1:8000"),
            model: env_str(
                "MLX_TTS_MODEL",
                "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
            ),
            narrator_voice: env_str("MLX_NARRATOR_VOICE", "Ryan"),
            character_voice: env_str("MLX_CHARACTER_VOICE", "Vivian"),
            narrator_instruct: env_str(
                "MLX_NARRATOR_INSTRUCT",
                "Speak with a deep, calm, slow cinematic storytelling tone.",
            ),
            character_instruct: env_str(
                "MLX_CHARACTER_INSTRUCT",
                "Speak in a tense, cautious, guarded tone.",
            ),
            narrator_ref_audio: env_path("MLX_NARRATOR_REF_AUDIO", "voices/narrator.wav"),
            character_ref_audio: env_path("MLX_CHARACTER_REF_AUDIO", "voices/maren.wav"),
            narrator_ref_text: env_str(
                "MLX_NARRATOR_REF_TEXT",
                "The old blast door stands silent against the wind, its amber beacon blinking slowly through the ochre ash.",
            ),
            character_ref_text: env_str(
                "MLX_CHARACTER_REF_TEXT",
                "This is Sector seven security. Keep your hands where the camera can see them and state your business.",
            ),
        };

        let llm = LocalLlmConfig {
            enabled: env::var("LLM_ENABLED")
                .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
                .unwrap_or(true),
            base_url: env_str("LLM_BASE_URL", "http://127.0.0.1:11434/v1"),
            model: env_str("LLM_MODEL", "gemma3:4b"),
        };

        let max_audio_bytes = env::var("AUDIO_RPG_MAX_AUDIO_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10 * 1024 * 1024);

        Self {
            bind_addr,
            language,
            scene_path,
            whisper_bin,
            whisper_model,
            mlx_audio,
            llm,
            max_audio_bytes,
        }
    }
}

fn env_str(key: &str, default: &str) -> String {
    env::var(key)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| default.to_string())
}

fn env_path(key: &str, default: &str) -> PathBuf {
    PathBuf::from(env_str(key, default))
}
