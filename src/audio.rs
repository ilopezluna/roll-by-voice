use std::env;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde::Serialize;
use tempfile::NamedTempFile;
use thiserror::Error;
use tokio::process::Command;

use crate::config::{AppConfig, Speaker};
use crate::llm::check_llm_reachable;

const MIN_WAV_BYTES: usize = 44;
const MAX_TTS_CHARS: usize = 2_000;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("invalid WAV payload: {0}")]
    InvalidInput(String),
    #[error("missing local dependency: {0}")]
    MissingDependency(String),
    #[error("audio process failed: {0}")]
    ProcessFailed(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize)]
pub struct TranscriptionResult {
    pub text: String,
    pub language: String,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthStatus {
    pub status: &'static str,
    pub language: String,
    pub whisper_bin_found: bool,
    pub whisper_model_found: bool,
    pub mlx_tts_reachable: bool,
    pub mlx_tts_model: String,
    pub mlx_tts_uses_ref_voices: bool,
    pub narrator_ref_voice_found: bool,
    pub character_ref_voice_found: bool,
    pub llm_enabled: bool,
    pub llm_reachable: bool,
    pub llm_model: String,
    pub llm_base_url: String,
}

/// Check whether a binary path exists directly or on `PATH`.
pub fn binary_available(bin: &Path) -> bool {
    if bin.components().count() > 1 {
        return bin.is_file();
    }
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_var).any(|dir| dir.join(bin).is_file())
}

/// Inspect local runtime binaries, model files, and the `mlx-audio` server.
pub async fn check_health(config: &AppConfig, http: &reqwest::Client) -> HealthStatus {
    let whisper_bin_found = binary_available(&config.whisper_bin);
    let whisper_model_found = config.whisper_model.is_file();
    let mlx_tts_reachable = check_mlx_reachable(http, &config.mlx_audio.base_url).await;
    let mlx_tts_uses_ref_voices = config.mlx_audio.is_base_model();
    let narrator_ref_voice_found = config.mlx_audio.narrator_ref_audio.is_file();
    let character_ref_voice_found = config.mlx_audio.character_ref_audio.is_file();
    let llm_reachable = check_llm_reachable(http, &config.llm).await;

    let mlx_ready = mlx_tts_reachable
        && (!mlx_tts_uses_ref_voices || (narrator_ref_voice_found && character_ref_voice_found));
    let all_ready = whisper_bin_found && whisper_model_found && mlx_ready;

    HealthStatus {
        status: if all_ready { "ok" } else { "degraded" },
        language: config.language.clone(),
        whisper_bin_found,
        whisper_model_found,
        mlx_tts_reachable,
        mlx_tts_model: config.mlx_audio.model.clone(),
        mlx_tts_uses_ref_voices,
        narrator_ref_voice_found,
        character_ref_voice_found,
        llm_enabled: config.llm.enabled,
        llm_reachable,
        llm_model: config.llm.model.clone(),
        llm_base_url: config.llm.base_url.clone(),
    }
}

async fn check_mlx_reachable(http: &reqwest::Client, base_url: &str) -> bool {
    let url = format!("{}/v1/models", base_url.trim_end_matches('/'));
    match http
        .get(url)
        .timeout(Duration::from_millis(350))
        .send()
        .await
    {
        Ok(resp) => resp.status().is_success() || resp.status().as_u16() == 404,
        Err(_) => false,
    }
}

/// Validate a WAV byte slice before handing it to `whisper.cpp`.
pub fn validate_wav(bytes: &[u8], max_bytes: usize) -> Result<(), AudioError> {
    if bytes.len() <= MIN_WAV_BYTES {
        return Err(AudioError::InvalidInput(
            "audio payload has no audio frames (recording too short)".to_string(),
        ));
    }
    if bytes.len() > max_bytes {
        return Err(AudioError::InvalidInput(format!(
            "audio payload exceeds limit of {max_bytes} bytes"
        )));
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(AudioError::InvalidInput(
            "expected RIFF/WAVE header".to_string(),
        ));
    }
    Ok(())
}

/// Transcribe a 16 kHz mono WAV buffer using the local `whisper.cpp` CLI.
pub async fn transcribe_wav(
    config: &AppConfig,
    wav_bytes: &[u8],
    language_override: Option<&str>,
) -> Result<TranscriptionResult, AudioError> {
    validate_wav(wav_bytes, config.max_audio_bytes)?;

    if !config.whisper_model.is_file() {
        return Err(AudioError::MissingDependency(format!(
            "whisper model not found at {}",
            config.whisper_model.display()
        )));
    }

    let language = normalize_lang_code(language_override.unwrap_or(&config.language));
    let tmp_wav = NamedTempFile::with_suffix(".wav")?;
    tokio::fs::write(tmp_wav.path(), wav_bytes).await?;

    let started = Instant::now();
    let output = Command::new(&config.whisper_bin)
        .arg("-m")
        .arg(&config.whisper_model)
        .arg("-l")
        .arg(language)
        .arg("-f")
        .arg(tmp_wav.path())
        .arg("--no-timestamps")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|err| {
            AudioError::MissingDependency(format!(
                "failed to run {}: {err}",
                config.whisper_bin.display()
            ))
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(AudioError::ProcessFailed(format!(
            "whisper exited with {}: {}",
            output.status,
            stderr.trim()
        )));
    }

    let raw = String::from_utf8_lossy(&output.stdout);
    let text = clean_transcript(&raw);

    Ok(TranscriptionResult {
        text,
        language: language.to_string(),
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

#[derive(Debug, Default, Clone, Copy)]
pub struct MlxSynthesisOverrides<'a> {
    pub language: Option<&'a str>,
    pub voice: Option<&'a str>,
    pub instruct: Option<&'a str>,
    pub ref_audio: Option<&'a str>,
    pub ref_text: Option<&'a str>,
}

/// Synthesize speech into WAV bytes using the local `mlx-audio` server.
pub async fn synthesize_speech(
    config: &AppConfig,
    http: &reqwest::Client,
    speaker: Speaker,
    text: &str,
    overrides: MlxSynthesisOverrides<'_>,
) -> Result<Vec<u8>, AudioError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(AudioError::InvalidInput("text cannot be empty".to_string()));
    }
    if trimmed.chars().count() > MAX_TTS_CHARS {
        return Err(AudioError::InvalidInput(format!(
            "text exceeds maximum length of {MAX_TTS_CHARS} characters"
        )));
    }

    synthesize_with_mlx(config, http, speaker, trimmed, overrides).await
}

#[derive(Debug, Serialize)]
struct MlxSpeechRequest<'a> {
    model: &'a str,
    input: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    voice: Option<&'a str>,
    response_format: &'a str,
    language: &'a str,
    lang_code: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    instruct: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ref_audio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ref_text: Option<&'a str>,
}

fn normalize_lang_code(code: &str) -> &str {
    match code.trim().to_ascii_lowercase().as_str() {
        "es" | "spanish" | "español" => "es",
        "en" | "english" => "en",
        _ => code.trim(),
    }
}

fn qwen_language_name(code: &str) -> String {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return "Auto".to_string();
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "auto" => "Auto".to_string(),
        "es" | "spanish" | "español" => "Spanish".to_string(),
        "en" | "english" => "English".to_string(),
        "fr" | "french" => "French".to_string(),
        "de" | "german" => "German".to_string(),
        "it" | "italian" => "Italian".to_string(),
        "pt" | "portuguese" => "Portuguese".to_string(),
        "zh" | "chinese" => "Chinese".to_string(),
        "ja" | "japanese" => "Japanese".to_string(),
        "ko" | "korean" => "Korean".to_string(),
        "ru" | "russian" => "Russian".to_string(),
        _ => trimmed.to_string(),
    }
}

async fn synthesize_with_mlx(
    config: &AppConfig,
    http: &reqwest::Client,
    speaker: Speaker,
    trimmed: &str,
    overrides: MlxSynthesisOverrides<'_>,
) -> Result<Vec<u8>, AudioError> {
    let url = format!(
        "{}/v1/audio/speech",
        config.mlx_audio.base_url.trim_end_matches('/')
    );
    let lang_code = normalize_lang_code(overrides.language.unwrap_or(&config.language));
    let language_name = qwen_language_name(lang_code);

    let payload = if config.mlx_audio.is_base_model() {
        let ref_audio_path = overrides
            .ref_audio
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| config.mlx_audio.ref_audio_for(speaker).to_path_buf());

        if !ref_audio_path.is_file() {
            return Err(AudioError::MissingDependency(format!(
                "reference voice audio not found at {} (generate it with ./scripts/generate-reference-voices.sh)",
                ref_audio_path.display()
            )));
        }

        let resolved_ref_audio = std::fs::canonicalize(&ref_audio_path)
            .unwrap_or(ref_audio_path)
            .to_string_lossy()
            .into_owned();

        let ref_text = overrides
            .ref_text
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| config.mlx_audio.ref_text_for(speaker));

        MlxSpeechRequest {
            model: &config.mlx_audio.model,
            input: trimmed,
            voice: None,
            response_format: "wav",
            language: &language_name,
            lang_code: &language_name,
            instruct: None,
            ref_audio: Some(resolved_ref_audio),
            ref_text: Some(ref_text),
        }
    } else {
        let voice = overrides
            .voice
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| config.mlx_audio.voice_for(speaker));
        let instruct = overrides
            .instruct
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| config.mlx_audio.instruct_for(speaker));

        MlxSpeechRequest {
            model: &config.mlx_audio.model,
            input: trimmed,
            voice: Some(voice),
            response_format: "wav",
            language: &language_name,
            lang_code: &language_name,
            instruct: Some(instruct),
            ref_audio: None,
            ref_text: None,
        }
    };

    let resp = http
        .post(&url)
        .json(&payload)
        .timeout(Duration::from_secs(300))
        .send()
        .await
        .map_err(|err| {
            AudioError::MissingDependency(format!(
                "mlx-audio server unreachable at {url} (start it with ./scripts/run-mlx-tts.sh): {err}"
            ))
        })?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(AudioError::ProcessFailed(format!(
            "mlx-audio returned {status}: {}",
            body.trim()
        )));
    }

    let wav_bytes = resp
        .bytes()
        .await
        .map_err(|err| AudioError::ProcessFailed(format!("failed reading mlx-audio body: {err}")))?
        .to_vec();

    validate_wav(&wav_bytes, config.max_audio_bytes)?;
    Ok(wav_bytes)
}

fn clean_transcript(raw: &str) -> String {
    raw.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && *line != "[BLANK_AUDIO]")
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_minimal_wav_header() {
        let mut wav = vec![0u8; 48];
        wav[0..4].copy_from_slice(b"RIFF");
        wav[8..12].copy_from_slice(b"WAVE");
        assert!(validate_wav(&wav, 1024).is_ok());
    }

    #[test]
    fn rejects_empty_frame_wav_payload() {
        let mut wav = vec![0u8; 44];
        wav[0..4].copy_from_slice(b"RIFF");
        wav[8..12].copy_from_slice(b"WAVE");
        assert!(matches!(
            validate_wav(&wav, 1024),
            Err(AudioError::InvalidInput(_))
        ));
    }

    #[test]
    fn rejects_short_or_non_wav_payloads() {
        assert!(matches!(
            validate_wav(b"tiny", 1024),
            Err(AudioError::InvalidInput(_))
        ));
        let bad = vec![0u8; 64];
        assert!(matches!(
            validate_wav(&bad, 1024),
            Err(AudioError::InvalidInput(_))
        ));
    }

    #[test]
    fn cleans_whisper_blank_audio_lines() {
        let raw = "\n  [BLANK_AUDIO]  \n  ¿Qué hay detrás de la puerta? \n\n";
        assert_eq!(clean_transcript(raw), "¿Qué hay detrás de la puerta?");
    }
}
