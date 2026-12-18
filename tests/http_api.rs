use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use serde_json::Value;
use tempfile::TempDir;
use tower::ServiceExt;

use audio_rpg::build_router;
use audio_rpg::config::{AppConfig, LocalLlmConfig, MlxAudioConfig};

fn write_executable(path: &Path, script: &str) {
    fs::write(path, script).expect("write mock script");
    let mut perms = fs::metadata(path).expect("metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms).expect("chmod +x");
}

fn minimal_wav() -> Vec<u8> {
    let mut wav = vec![0u8; 48];
    wav[0..4].copy_from_slice(b"RIFF");
    wav[8..12].copy_from_slice(b"WAVE");
    wav
}

fn mock_config(dir: &TempDir) -> AppConfig {
    let whisper_bin = dir.path().join("mock-whisper");
    let whisper_model = dir.path().join("ggml-small.bin");

    fs::write(&whisper_model, b"fake-whisper-model").unwrap();

    write_executable(
        &whisper_bin,
        r#"#!/usr/bin/env bash
set -euo pipefail
echo "[BLANK_AUDIO]"
echo "¿Qué hay detrás de la puerta?"
"#,
    );

    AppConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        language: "es".to_string(),
        scene_path: None,
        whisper_bin,
        whisper_model,
        mlx_audio: MlxAudioConfig {
            base_url: "http://127.0.0.1:1".to_string(),
            model: "mock-qwen3-tts".to_string(),
            narrator_voice: "Ryan".to_string(),
            character_voice: "Vivian".to_string(),
            narrator_instruct: "narrator style".to_string(),
            character_instruct: "character style".to_string(),
            narrator_ref_audio: dir.path().join("narrator_ref.wav"),
            character_ref_audio: dir.path().join("maren_ref.wav"),
            narrator_ref_text: "Reference narrator line.".to_string(),
            character_ref_text: "Reference Maren line.".to_string(),
        },
        llm: LocalLlmConfig {
            enabled: false,
            base_url: "http://127.0.0.1:1/v1".to_string(),
            model: "mock-llm".to_string(),
        },
        max_audio_bytes: 1024 * 1024,
    }
}

#[tokio::test]
async fn health_endpoint_reports_ok_when_dependencies_exist() {
    use axum::Router;
    use axum::routing::get;
    use tokio::net::TcpListener;

    let dir = TempDir::new().unwrap();
    let mlx_server = Router::new().route("/v1/models", get(|| async { StatusCode::OK }));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, mlx_server).await.unwrap();
    });

    let mut cfg = mock_config(&dir);
    cfg.mlx_audio.base_url = format!("http://{addr}");
    let app = build_router(cfg);

    let res = app
        .oneshot(
            Request::builder()
                .uri("/api/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["status"], "ok");
    assert_eq!(json["whisper_bin_found"], true);
    assert_eq!(json["mlx_tts_reachable"], true);
}

#[tokio::test]
async fn transcribe_endpoint_returns_spanish_transcript() {
    let dir = TempDir::new().unwrap();
    let app = build_router(mock_config(&dir));

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/transcribe")
                .header(header::CONTENT_TYPE, "audio/wav")
                .body(Body::from(minimal_wav()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["text"], "¿Qué hay detrás de la puerta?");
    assert_eq!(json["language"], "es");
}

#[tokio::test]
async fn transcribe_rejects_invalid_wav() {
    let dir = TempDir::new().unwrap();
    let app = build_router(mock_config(&dir));

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/transcribe")
                .body(Body::from("not a wav"))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn speak_endpoint_returns_wav_for_narrator_and_character() {
    use axum::Router;
    use axum::routing::{get, post};
    use tokio::net::TcpListener;

    let dir = TempDir::new().unwrap();
    let mlx_server = Router::new()
        .route("/v1/models", get(|| async { StatusCode::OK }))
        .route(
            "/v1/audio/speech",
            post(|| async { ([(header::CONTENT_TYPE, "audio/wav")], minimal_wav()) }),
        );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, mlx_server).await.unwrap();
    });

    let mut cfg = mock_config(&dir);
    cfg.mlx_audio.base_url = format!("http://{addr}");
    let app = build_router(cfg);

    for speaker in ["narrator", "character"] {
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/speak")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(format!(
                        r#"{{"speaker":"{speaker}","text":"Hola viajero."}}"#
                    )))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(
            res.headers().get(header::CONTENT_TYPE).unwrap(),
            "audio/wav"
        );
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
    }
}

#[tokio::test]
async fn speak_rejects_empty_text() {
    let dir = TempDir::new().unwrap();
    let app = build_router(mock_config(&dir));

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/speak")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"speaker":"narrator","text":"   "}"#))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn speak_with_mlx_audio_forwards_instruct_and_returns_wav() {
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use tokio::net::TcpListener;

    let mock_mlx = Router::new()
        .route("/v1/models", get(|| async { StatusCode::OK }))
        .route(
            "/v1/audio/speech",
            post(|Json(payload): Json<Value>| async move {
                assert_eq!(payload["model"], "mock-qwen3-tts");
                assert_eq!(payload["input"], "La lluvia golpea la puerta.");
                assert_eq!(payload["instruct"], "voz misteriosa");
                ([(header::CONTENT_TYPE, "audio/wav")], minimal_wav())
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, mock_mlx).await.unwrap();
    });

    let dir = TempDir::new().unwrap();
    let mut cfg = mock_config(&dir);
    cfg.mlx_audio.base_url = format!("http://{addr}");
    let app = build_router(cfg);

    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/speak")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"speaker":"narrator","text":"La lluvia golpea la puerta.","instruct":"voz misteriosa"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
}

#[tokio::test]
async fn speak_with_mlx_base_model_sends_ref_audio_and_omits_voice_and_instruct() {
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use tokio::net::TcpListener;

    let dir = TempDir::new().unwrap();
    let ref_wav = dir.path().join("narrator_ref.wav");
    fs::write(&ref_wav, minimal_wav()).unwrap();
    let expected_abs = fs::canonicalize(&ref_wav)
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let expected_abs_clone = expected_abs.clone();

    let mock_mlx = Router::new()
        .route("/v1/models", get(|| async { StatusCode::OK }))
        .route(
            "/v1/audio/speech",
            post(move |Json(payload): Json<Value>| {
                let expected_ref = expected_abs_clone.clone();
                async move {
                    assert_eq!(
                        payload["model"],
                        "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
                    );
                    assert_eq!(payload["input"], "Ash falls across the ridge.");
                    assert_eq!(payload["ref_audio"], expected_ref);
                    assert_eq!(payload["ref_text"], "Reference narrator line.");
                    assert!(payload.get("voice").is_none());
                    assert!(payload.get("instruct").is_none());
                    ([(header::CONTENT_TYPE, "audio/wav")], minimal_wav())
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, mock_mlx).await.unwrap();
    });

    let mut cfg = mock_config(&dir);
    cfg.mlx_audio.base_url = format!("http://{addr}");
    cfg.mlx_audio.model = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit".to_string();
    let app = build_router(cfg);

    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/speak")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"speaker":"narrator","text":"Ash falls across the ridge.","voice":"Ryan","instruct":"deep tone"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
}

#[tokio::test]
async fn speak_with_mlx_base_model_returns_503_when_ref_audio_is_missing() {
    let dir = TempDir::new().unwrap();
    let mut cfg = mock_config(&dir);
    cfg.mlx_audio.model = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit".to_string();
    let app = build_router(cfg);

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/speak")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"speaker":"narrator","text":"Hello."}"#))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body =
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(body.contains("generate-reference-voices.sh"));
}

#[tokio::test]
async fn game_endpoints_play_full_scene_and_both_endings() {
    let dir = TempDir::new().unwrap();
    let mut cfg = mock_config(&dir);
    cfg.language = "en".to_string();
    let app = build_router(cfg);

    // Start scene -> narrator + Maren handoff.
    let start_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/start")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(start_res.status(), StatusCode::OK);
    let start_json: Value =
        serde_json::from_slice(&start_res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(start_json["scene_id"], "relay-nine");
    assert_eq!(start_json["status"], "active");
    assert_eq!(start_json["segments"].as_array().unwrap().len(), 2);

    // Off-topic question -> in-world redirect.
    let off_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/turn")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"text":"What is the capital of France?"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let off_json: Value =
        serde_json::from_slice(&off_res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(off_json["status"], "active");
    assert_eq!(off_json["matched_intent"], "off_topic_redirect");

    // Choice A -> access_granted ending.
    let end_a_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/turn")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"text":"I show the dockmaster key and give code Four-Seven"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let end_a_json: Value =
        serde_json::from_slice(&end_a_res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(end_a_json["status"], "ended");
    assert_eq!(end_a_json["ending_id"], "access_granted");

    // Restart and reach Choice B -> lower_conduit_intruder ending.
    let _ = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/start")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    let end_b_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/turn")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"text":"I will force the panel and use the cell"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let end_b_json: Value =
        serde_json::from_slice(&end_b_res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(end_b_json["status"], "ended");
    assert_eq!(end_b_json["ending_id"], "lower_conduit_intruder");
}

#[tokio::test]
async fn game_turn_uses_local_llm_and_enforces_scripted_endings() {
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use serde_json::json;
    use tokio::net::TcpListener;

    let mock_llm = Router::new()
        .route("/v1/models", get(|| async { StatusCode::OK }))
        .route(
            "/v1/chat/completions",
            post(|Json(payload): Json<Value>| async move {
                let user_msg = payload["messages"]
                    .as_array()
                    .unwrap()
                    .last()
                    .unwrap()["content"]
                    .as_str()
                    .unwrap();

                let content = if user_msg.contains("deal") {
                    r#"{"action":"choose","choice_id":"negotiate_key","segments":[]}"#
                } else if user_msg.starts_with("[Addressing Narrator (narrator)]") {
                    r#"{"action":"in_world","choice_id":null,"segments":[{"speaker":"narrator","text":"Ash whips across the maintenance panel beside the blast door."}]}"#
                } else {
                    r#"{"action":"in_world","choice_id":null,"segments":[{"speaker":"character","text":"Keep your hands where the camera can see them."}]}"#
                };

                Json(json!({
                    "choices": [{ "message": { "content": content } }]
                }))
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, mock_llm).await.unwrap();
    });

    let dir = TempDir::new().unwrap();
    let mut cfg = mock_config(&dir);
    cfg.language = "en".to_string();
    cfg.llm = LocalLlmConfig {
        enabled: true,
        base_url: format!("http://{addr}/v1"),
        model: "mock-llm".to_string(),
    };
    let app = build_router(cfg);

    let _ = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/start")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    // Ask the exact same question ("What happened here?") to Narrator vs Maren:
    // both should reply in-role with distinct answers without triggering a choice.
    let narr_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/turn")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"text":"What happened here?","target":"narrator"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let narr_json: Value =
        serde_json::from_slice(&narr_res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(narr_json["interpreter"], "local_llm");
    assert_eq!(narr_json["addressed_to"], "narrator");
    assert_eq!(narr_json["status"], "active");
    assert_eq!(narr_json["segments"][0]["speaker"], "narrator");

    // Address Maren (Character) with the same question.
    let talk_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/turn")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"text":"What happened here?","target":"character"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let talk_json: Value =
        serde_json::from_slice(&talk_res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(talk_json["interpreter"], "local_llm");
    assert_eq!(talk_json["addressed_to"], "character");
    assert_eq!(talk_json["status"], "active");
    assert_eq!(talk_json["segments"][0]["speaker"], "character");
    assert_ne!(
        narr_json["segments"][0]["text"],
        talk_json["segments"][0]["text"]
    );

    // LLM chooses negotiate_key -> Rust plays scripted ending.
    let end_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/turn")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"text":"Let's make a deal, here is the pass","target":"character"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let end_json: Value =
        serde_json::from_slice(&end_res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(end_json["interpreter"], "local_llm");
    assert_eq!(end_json["status"], "ended");
    assert_eq!(end_json["ending_id"], "access_granted");
    assert_eq!(end_json["segments"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn decisive_commit_ends_scene_even_when_llm_misses_the_choice() {
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use serde_json::json;
    use tokio::net::TcpListener;

    // Simulates a small model that never returns "choose" (qwen3-style misclassification).
    let mock_llm = Router::new()
        .route("/v1/models", get(|| async { StatusCode::OK }))
        .route(
            "/v1/chat/completions",
            post(|| async {
                Json(json!({
                    "choices": [{ "message": { "content": r#"{"action":"in_world","choice_id":null,"segments":[{"speaker":"character","text":"Tell me more about that key."}]}"# } }]
                }))
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, mock_llm).await.unwrap();
    });

    let dir = TempDir::new().unwrap();
    let mut cfg = mock_config(&dir);
    cfg.language = "en".to_string();
    cfg.llm = LocalLlmConfig {
        enabled: true,
        base_url: format!("http://{addr}/v1"),
        model: "mock-llm".to_string(),
    };
    let app = build_router(cfg);

    let _ = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/start")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/turn")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"text":"I show the key and give her code Four Seven","target":"character"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let body: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["status"], "ended");
    assert_eq!(body["ending_id"], "access_granted");
    assert_eq!(body["interpreter"], "keyword_commit");
}

#[tokio::test]
async fn speak_caches_identical_requests() {
    use axum::Router;
    use axum::routing::{get, post};
    use tokio::net::TcpListener;

    let dir = TempDir::new().unwrap();
    let mlx_server = Router::new()
        .route("/v1/models", get(|| async { StatusCode::OK }))
        .route(
            "/v1/audio/speech",
            post(|| async { ([(header::CONTENT_TYPE, "audio/wav")], minimal_wav()) }),
        );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, mlx_server).await.unwrap();
    });

    let mut cfg = mock_config(&dir);
    cfg.mlx_audio.base_url = format!("http://{addr}");
    let app = build_router(cfg);
    let payload = r#"{"speaker":"narrator","text":"El viento levanta ceniza."}"#;

    let first = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/speak")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(first.status(), StatusCode::OK);
    assert_eq!(first.headers().get("x-tts-cache").unwrap(), "miss");

    let second = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/speak")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(second.status(), StatusCode::OK);
    assert_eq!(second.headers().get("x-tts-cache").unwrap(), "hit");
}

#[tokio::test]
async fn game_start_and_audio_endpoints_support_en_and_es_switching() {
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use tokio::net::TcpListener;

    let mock_mlx = Router::new()
        .route("/v1/models", get(|| async { StatusCode::OK }))
        .route(
            "/v1/audio/speech",
            post(|Json(payload): Json<Value>| async move {
                assert_eq!(payload["language"], "Spanish");
                assert_eq!(payload["lang_code"], "Spanish");
                ([(header::CONTENT_TYPE, "audio/wav")], minimal_wav())
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, mock_mlx).await.unwrap();
    });

    let dir = TempDir::new().unwrap();
    let mut cfg = mock_config(&dir);
    cfg.language = "en".to_string();
    cfg.mlx_audio.base_url = format!("http://{addr}");
    let app = build_router(cfg);

    // Start in Spanish.
    let es_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/start?lang=es")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let es_json: Value =
        serde_json::from_slice(&es_res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(es_json["scene_id"], "repetidor-nueve");
    assert_eq!(es_json["language"], "es");

    // Transcribe with explicit ?lang=es override.
    let tr_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/transcribe?lang=es")
                .header(header::CONTENT_TYPE, "audio/wav")
                .body(Body::from(minimal_wav()))
                .unwrap(),
        )
        .await
        .unwrap();
    let tr_json: Value =
        serde_json::from_slice(&tr_res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(tr_json["language"], "es");

    // Speak with explicit language="es" forwards Spanish to mlx-audio.
    let sp_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/speak")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"language":"es","speaker":"narrator","text":"El viento levanta ceniza."}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sp_res.status(), StatusCode::OK);

    // Switch back to English.
    let en_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/start?lang=en")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let en_json: Value =
        serde_json::from_slice(&en_res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(en_json["scene_id"], "relay-nine");
    assert_eq!(en_json["language"], "en");
}

#[tokio::test]
async fn llm_turn_strips_speaker_tags_before_tts_receives_text() {
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use serde_json::json;
    use tokio::net::TcpListener;

    let dir = TempDir::new().unwrap();
    let maren_ref = dir.path().join("maren_ref.wav");
    fs::write(&maren_ref, minimal_wav()).unwrap();
    let expected_maren_ref = fs::canonicalize(&maren_ref)
        .unwrap()
        .to_string_lossy()
        .into_owned();

    let mock_llm = Router::new()
        .route("/v1/models", get(|| async { StatusCode::OK }))
        .route(
            "/v1/chat/completions",
            post(|| async {
                Json(json!({
                    "choices": [{
                        "message": {
                            "content": r#"{"action":"in_world","choice_id":null,"segments":[{"speaker":"character","text":"[character] [Maren]: Mantén las manos donde la cámara pueda verlas."}]}"#
                        }
                    }]
                }))
            }),
        );

    let llm_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llm_addr = llm_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(llm_listener, mock_llm).await.unwrap();
    });

    let expected_ref_clone = expected_maren_ref.clone();
    let mock_mlx = Router::new()
        .route("/v1/models", get(|| async { StatusCode::OK }))
        .route(
            "/v1/audio/speech",
            post(move |Json(payload): Json<Value>| {
                let expected_ref = expected_ref_clone.clone();
                async move {
                    assert_eq!(
                        payload["input"],
                        "Mantén las manos donde la cámara pueda verlas."
                    );
                    assert_eq!(payload["ref_audio"], expected_ref);
                    assert_eq!(payload["language"], "Spanish");
                    assert_eq!(payload["lang_code"], "Spanish");
                    ([(header::CONTENT_TYPE, "audio/wav")], minimal_wav())
                }
            }),
        );

    let mlx_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mlx_addr = mlx_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(mlx_listener, mock_mlx).await.unwrap();
    });

    let mut cfg = mock_config(&dir);
    cfg.language = "es".to_string();
    cfg.mlx_audio.base_url = format!("http://{mlx_addr}");
    cfg.mlx_audio.model = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit".to_string();
    cfg.llm = LocalLlmConfig {
        enabled: true,
        base_url: format!("http://{llm_addr}/v1"),
        model: "mock-llm".to_string(),
    };
    let app = build_router(cfg);

    let _ = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/start?lang=es")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    let turn_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/turn")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"text":"¿Quién eres?","target":"character"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let turn_json: Value =
        serde_json::from_slice(&turn_res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let seg = &turn_json["segments"][0];
    assert_eq!(seg["speaker"], "character");
    assert_eq!(
        seg["text"],
        "Mantén las manos donde la cámara pueda verlas."
    );

    let speak_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/speak")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_string(&json!({
                        "language": "es",
                        "speaker": seg["speaker"],
                        "text": seg["text"],
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(speak_res.status(), StatusCode::OK);
}

#[tokio::test]
async fn stories_endpoint_lists_both_games_and_starts_last_broadcast() {
    let dir = TempDir::new().unwrap();
    let app = build_router(mock_config(&dir));

    let stories_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/stories")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(stories_res.status(), StatusCode::OK);
    let stories_body = stories_res.into_body().collect().await.unwrap().to_bytes();
    let stories: Value = serde_json::from_slice(&stories_body).unwrap();
    let arr = stories.as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["id"], "relay-nine");
    assert_eq!(arr[1]["id"], "last-broadcast");

    let start_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/start?story=last-broadcast&lang=es")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(start_res.status(), StatusCode::OK);
    let start_body = start_res.into_body().collect().await.unwrap().to_bytes();
    let start_json: Value = serde_json::from_slice(&start_body).unwrap();
    assert_eq!(start_json["scene_id"], "last-broadcast");
    assert_eq!(start_json["language"], "es");
    assert_eq!(start_json["available_targets"].as_array().unwrap().len(), 3);

    let turn_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/turn")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"text":"¿Quién eres?","target":"character","target_character_id":"caller"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(turn_res.status(), StatusCode::OK);
    let turn_body = turn_res.into_body().collect().await.unwrap().to_bytes();
    let turn_json: Value = serde_json::from_slice(&turn_body).unwrap();
    assert_eq!(turn_json["addressed_character_id"], "caller");
    assert_eq!(turn_json["segments"][0]["speaker_name"], "Marta");
}

#[tokio::test]
async fn stories_endpoint_exposes_and_starts_configured_custom_scene() {
    let dir = TempDir::new().unwrap();
    let custom_path = dir.path().join("custom.json");
    std::fs::copy("scenes/en/relay-nine.json", &custom_path).unwrap();

    let mut cfg = mock_config(&dir);
    cfg.scene_path = Some(custom_path);
    let app = build_router(cfg);

    let stories_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/stories")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(stories_res.status(), StatusCode::OK);
    let body = stories_res.into_body().collect().await.unwrap().to_bytes();
    let arr: Vec<Value> = serde_json::from_slice(&body).unwrap();
    assert_eq!(arr[0]["id"], "custom");

    let start_res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/game/start?story=custom&lang=en")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(start_res.status(), StatusCode::OK);
}
