pub mod audio;
pub mod config;
pub mod game;
pub mod llm;
pub mod scene;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::{StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;

use crate::audio::{
    AudioError, MlxSynthesisOverrides, check_health, synthesize_speech, transcribe_wav,
};
use crate::config::{AppConfig, Speaker};
use crate::game::{GameSession, GameStatus, TurnResponse};
use crate::llm::evaluate_turn_with_llm;
use crate::scene::Scene;

const INDEX_HTML: &str = include_str!("../static/index.html");
const MAX_TTS_CACHE_ENTRIES: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TtsCacheKey {
    speaker: Speaker,
    language: String,
    text: String,
    voice: String,
    instruct: String,
    ref_audio: String,
    ref_text: String,
}

struct SessionState {
    game: GameSession,
    generation: u64,
}

struct AppState {
    config: AppConfig,
    http: reqwest::Client,
    session: Mutex<SessionState>,
    tts_cache: Mutex<HashMap<TtsCacheKey, Vec<u8>>>,
}

#[derive(Debug, Deserialize)]
struct SpeakRequest {
    speaker: Speaker,
    text: String,
    #[serde(default)]
    language: Option<String>,
    voice: Option<String>,
    #[serde(default)]
    instruct: Option<String>,
    #[serde(default)]
    ref_audio: Option<String>,
    #[serde(default)]
    ref_text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct LangQuery {
    #[serde(default)]
    lang: Option<String>,
}

#[derive(Debug, Deserialize)]
struct StartQuery {
    #[serde(default)]
    story: Option<String>,
    #[serde(default)]
    lang: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TurnRequest {
    text: String,
    #[serde(default)]
    target: Option<Speaker>,
    #[serde(default)]
    target_character_id: Option<String>,
}

/// Build the Axum HTTP router for the Audio RPG local server.
pub fn build_router(config: AppConfig) -> Router {
    let loaded_scene = match &config.scene_path {
        Some(path) => Scene::load_from_path(path).unwrap_or_else(|err| {
            tracing::warn!(
                "Failed to load scene at {}: {err}; falling back to default scene",
                path.display()
            );
            Scene::load_for_language(&config.language).expect("default bundled scene must be valid")
        }),
        None => {
            Scene::load_for_language(&config.language).expect("default bundled scene must be valid")
        }
    };

    let max_body = config.max_audio_bytes;
    let state = Arc::new(AppState {
        config,
        http: reqwest::Client::new(),
        session: Mutex::new(SessionState {
            game: GameSession::new(loaded_scene),
            generation: 0,
        }),
        tts_cache: Mutex::new(HashMap::new()),
    });

    Router::new()
        .route("/", get(index))
        .route("/api/health", get(health))
        .route("/api/stories", get(stories))
        .route("/api/transcribe", post(transcribe))
        .route("/api/speak", post(speak))
        .route("/api/game/start", post(game_start))
        .route("/api/game/turn", post(game_turn))
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state)
}

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn stories(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut catalog = Scene::list_stories();
    if let Some(path) = state.config.scene_path.as_deref()
        && let Ok(scene) = Scene::load_from_path(path)
    {
        let mut title = std::collections::HashMap::new();
        title.insert(scene.language.clone(), scene.title.clone());
        title.insert("en".to_string(), scene.title.clone());
        let label = format!("Custom scene ({})", path.display());
        let mut synopsis = std::collections::HashMap::new();
        synopsis.insert(scene.language.clone(), label.clone());
        synopsis.insert("en".to_string(), label);
        catalog.insert(
            0,
            crate::scene::StorySummary {
                id: "custom".to_string(),
                title,
                synopsis,
                duration: std::collections::HashMap::new(),
                languages: vec![scene.language],
            },
        );
    }
    Json(catalog)
}

async fn health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(check_health(&state.config, &state.http).await)
}

async fn transcribe(
    State(state): State<Arc<AppState>>,
    Query(query): Query<LangQuery>,
    body: Bytes,
) -> Result<impl IntoResponse, ApiError> {
    let lang = query.lang.as_deref().filter(|s| !s.trim().is_empty());
    let result = transcribe_wav(&state.config, &body, lang).await?;
    Ok(Json(result))
}

async fn speak(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SpeakRequest>,
) -> Result<Response, ApiError> {
    let lang_key = req
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.config.language)
        .to_ascii_lowercase();

    let cache_key = TtsCacheKey {
        speaker: req.speaker,
        language: lang_key.clone(),
        text: req.text.trim().to_string(),
        voice: req.voice.as_deref().unwrap_or("").trim().to_string(),
        instruct: req.instruct.as_deref().unwrap_or("").trim().to_string(),
        ref_audio: req.ref_audio.as_deref().unwrap_or("").trim().to_string(),
        ref_text: req.ref_text.as_deref().unwrap_or("").trim().to_string(),
    };

    if let Some(cached) = state
        .tts_cache
        .lock()
        .expect("tts cache lock poisoned")
        .get(&cache_key)
        .cloned()
    {
        return Ok((
            [
                (header::CONTENT_TYPE, "audio/wav"),
                (header::HeaderName::from_static("x-tts-cache"), "hit"),
            ],
            cached,
        )
            .into_response());
    }

    let wav = synthesize_speech(
        &state.config,
        &state.http,
        req.speaker,
        &req.text,
        MlxSynthesisOverrides {
            language: Some(lang_key.as_str()),
            voice: req.voice.as_deref(),
            instruct: req.instruct.as_deref(),
            ref_audio: req.ref_audio.as_deref(),
            ref_text: req.ref_text.as_deref(),
        },
    )
    .await?;

    {
        let mut cache = state.tts_cache.lock().expect("tts cache lock poisoned");
        if cache.len() >= MAX_TTS_CACHE_ENTRIES {
            cache.clear();
        }
        cache.insert(cache_key, wav.clone());
    }

    Ok((
        [
            (header::CONTENT_TYPE, "audio/wav"),
            (header::HeaderName::from_static("x-tts-cache"), "miss"),
        ],
        wav,
    )
        .into_response())
}

async fn game_start(
    State(state): State<Arc<AppState>>,
    Query(query): Query<StartQuery>,
) -> Result<Json<TurnResponse>, StatusCode> {
    let mut state_guard = state.session.lock().expect("game session lock poisoned");
    state_guard.generation = state_guard.generation.wrapping_add(1);
    let requested_story = query
        .story
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let requested_lang = query
        .lang
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if let Some(story_id) = requested_story {
        let scene = if story_id == "custom" {
            let path = state
                .config
                .scene_path
                .as_deref()
                .ok_or(StatusCode::BAD_REQUEST)?;
            Scene::load_from_path(path).map_err(|_| StatusCode::BAD_REQUEST)?
        } else {
            let lang = requested_lang.unwrap_or_else(|| state_guard.game.scene().language.as_str());
            Scene::load_story(story_id, lang).map_err(|_| StatusCode::BAD_REQUEST)?
        };
        state_guard.game = GameSession::new(scene);
    } else if let Some(lang) = requested_lang {
        let custom = state
            .config
            .scene_path
            .as_deref()
            .and_then(|p| Scene::load_from_path(p).ok())
            .filter(|s| s.language.eq_ignore_ascii_case(lang));
        if let Some(scene) = custom.or_else(|| Scene::load_for_language(lang).ok()) {
            state_guard.game = GameSession::new(scene);
        }
    }
    Ok(Json(state_guard.game.start()))
}

async fn game_turn(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TurnRequest>,
) -> Result<Json<TurnResponse>, StatusCode> {
    // Explicit decisive commits play their authored ending deterministically,
    // even when a (small) local LLM would misclassify them.
    if state.config.llm.enabled {
        let mut state_guard = state.session.lock().expect("game session lock poisoned");
        if state_guard.game.status() != GameStatus::Ended
            && let Some(res) = state_guard.game.try_decisive_commit(
                &req.text,
                req.target,
                req.target_character_id.as_deref(),
            )
        {
            return Ok(Json(res));
        }
    }

    let (generation, snapshot) = {
        let state_guard = state.session.lock().expect("game session lock poisoned");
        let snap = if state_guard.game.status() == GameStatus::Ended {
            None
        } else {
            let (resolved_target, resolved_char_id) = state_guard
                .game
                .resolve_target_ref(req.target, req.target_character_id.as_deref());
            Some((
                state_guard.game.scene().clone(),
                state_guard.game.history().to_vec(),
                resolved_target,
                resolved_char_id,
                state_guard.game.present_characters().to_vec(),
            ))
        };
        (state_guard.generation, snap)
    };

    if let Some((scene, history, resolved_target, resolved_char_id, present_characters)) = snapshot
        && state.config.llm.enabled
    {
        match evaluate_turn_with_llm(
            &state.http,
            &state.config.llm,
            &scene,
            &history,
            &req.text,
            resolved_target,
            resolved_char_id.as_deref(),
            &present_characters,
        )
        .await
        {
            Ok(action) => {
                let mut state_guard = state.session.lock().expect("game session lock poisoned");
                if state_guard.generation != generation {
                    return Err(StatusCode::CONFLICT);
                }
                return Ok(Json(state_guard.game.apply_llm_action_addressed(
                    &req.text,
                    req.target,
                    req.target_character_id.as_deref(),
                    action,
                )));
            }
            Err(err) => {
                tracing::warn!("Local LLM unavailable or invalid ({err}); using keyword fallback");
            }
        }
    }

    let mut state_guard = state.session.lock().expect("game session lock poisoned");
    if state_guard.generation != generation {
        return Err(StatusCode::CONFLICT);
    }
    Ok(Json(state_guard.game.handle_turn_addressed(
        &req.text,
        req.target,
        req.target_character_id.as_deref(),
    )))
}

struct ApiError(AudioError);

impl From<AudioError> for ApiError {
    fn from(err: AudioError) -> Self {
        Self(err)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match self.0 {
            AudioError::InvalidInput(_) => StatusCode::BAD_REQUEST,
            AudioError::MissingDependency(_) => StatusCode::SERVICE_UNAVAILABLE,
            AudioError::ProcessFailed(_) | AudioError::Io(_) => StatusCode::BAD_GATEWAY,
        };
        (status, self.0.to_string()).into_response()
    }
}
