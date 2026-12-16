use tokio::net::TcpListener;
use tracing::info;
use tracing_subscriber::EnvFilter;

use audio_rpg::build_router;
use audio_rpg::config::AppConfig;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let config = AppConfig::from_env();
    let bind_addr = config.bind_addr.clone();
    let app = build_router(config);

    let listener = TcpListener::bind(&bind_addr).await?;
    info!("Audio RPG local server listening on http://{bind_addr}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    info!("Shutting down Audio RPG server");
}
