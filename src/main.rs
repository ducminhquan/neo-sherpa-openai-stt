//! neo-sherpa-openai-stt: OpenAI-compatible speech-to-text for sherpa-onnx models.

mod api;
mod audio;
mod config;
mod diarize;
mod download;
mod engine;
mod format;
mod hotwords;
mod pipeline;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Parser;
use tracing_subscriber::EnvFilter;

use crate::config::Config;

#[derive(Parser, Debug)]
#[command(version, about)]
struct Cli {
    /// TOML configuration file. Without it the built-in Gipformer 1.5 configuration is used.
    #[arg(long, short, env = "NEO_STT_CONFIG")]
    config: Option<PathBuf>,
    #[arg(long, env = "NEO_STT_HOST")]
    host: Option<String>,
    #[arg(long, env = "NEO_STT_PORT")]
    port: Option<u16>,
    /// Require `Authorization: Bearer <key>` on /v1 routes.
    #[arg(long, env = "NEO_STT_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    #[arg(long, env = "NEO_STT_MODELS_DIR")]
    models_dir: Option<PathBuf>,
    #[arg(long, env = "NEO_STT_DEFAULT_MODEL")]
    default_model: Option<String>,
    /// Only load the listed model ids (comma-separated).
    #[arg(long, env = "NEO_STT_MODELS", value_delimiter = ',')]
    models: Option<Vec<String>>,
    /// Download missing model files and exit.
    #[arg(long)]
    download_only: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();
    let cli = Cli::parse();
    let config = load_config(&cli)?;

    fetch_files(&config).await?;
    if cli.download_only {
        tracing::info!("all model files present");
        return Ok(());
    }

    let state = tokio::task::spawn_blocking(move || build_state(config))
        .await?
        .context("start-up failed")?;
    let (addr, state) = state;
    let app = api::router(Arc::new(state));
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("cannot listen on {addr}"))?;
    tracing::info!(%addr, "listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

fn load_config(cli: &Cli) -> Result<Config> {
    let mut c = Config::load(cli.config.as_deref())?;
    if let Some(h) = &cli.host {
        c.server.host = h.clone();
    }
    if let Some(p) = cli.port {
        c.server.port = p;
    }
    if let Some(k) = &cli.api_key {
        c.server.api_key = Some(k.clone());
    }
    if let Some(d) = &cli.models_dir {
        c.server.models_dir = d.clone();
    }
    if let Some(only) = &cli.models {
        c.models.retain(|m| only.contains(&m.id));
        if c.server
            .default_model
            .as_ref()
            .is_some_and(|d| !only.contains(d))
        {
            c.server.default_model = None;
        }
    }
    if let Some(d) = &cli.default_model {
        c.server.default_model = Some(d.clone());
    }
    c.validate()?;
    Ok(c)
}

async fn fetch_files(c: &Config) -> Result<()> {
    let dl = c.server.download;
    download::ensure_file(&c.vad_path(), c.vad.url.as_deref(), dl).await?;
    for (path, url) in c.diarization_files() {
        download::ensure_file(&path, url.as_deref(), dl).await?;
    }
    for m in &c.models {
        for (path, url) in m.file_list(&c.server.models_dir) {
            download::ensure_file(&path, url.as_deref(), dl).await?;
        }
    }
    Ok(())
}

fn build_state(c: Config) -> Result<(String, api::AppState)> {
    let segmenter = audio::Segmenter::new(&c.vad_path().to_string_lossy(), &c.vad)?;
    let mut loaded = HashMap::new();
    let mut infos = Vec::new();
    for m in &c.models {
        tracing::info!(
            model = m.id,
            license = m.license.as_deref().unwrap_or("see model card"),
            "loading model"
        );
        let decoder = engine::SherpaDecoder::new(&m.recognizer_config(&c.server.models_dir))
            .with_context(|| format!("model {}", m.id))?;
        let batcher = engine::Batcher::new(
            &m.id,
            Arc::new(decoder),
            m.decoder_thread_count(),
            m.batch_size,
            Duration::from_millis(m.batch_wait_ms),
        );
        loaded.insert(
            m.id.clone(),
            pipeline::LoadedModel {
                batcher,
                language: m.language.clone().unwrap_or_default(),
                lowercase: m.lowercase,
                hotwords: m.hotword_vocab(&c.server.models_dir)?,
            },
        );
        infos.push(api::ModelInfo {
            id: m.id.clone(),
            aliases: m.aliases.clone(),
            license: m.license.clone(),
        });
    }
    let diarizer = match c.diarization_files().as_slice() {
        [(segmentation, _), (embedding, _)] => {
            let d = c.diarization.clone();
            let threads = d.thread_count();
            let (segmentation, embedding) = (
                segmentation.to_string_lossy().into_owned(),
                embedding.to_string_lossy().into_owned(),
            );
            tracing::info!(
                threads,
                "loading speaker diarization (MIT + Apache-2.0 models)"
            );
            Some(
                diarize::DiarizerPool::new(threads, move || {
                    diarize::SherpaDiarizer::new(&d, &segmentation, &embedding)
                })
                .context("speaker diarization")?,
            )
        }
        _ => None,
    };
    let backend = pipeline::Pipeline {
        ffmpeg: c.server.ffmpeg.clone(),
        max_audio_seconds: c.server.max_audio_seconds,
        segmenter: Arc::new(segmenter),
        diarizer,
        models: loaded,
    };
    let state = api::AppState::new(
        Arc::new(backend),
        infos,
        c.default_model_id().to_string(),
        api::Limits {
            api_key: c.server.api_key.clone(),
            max_upload_bytes: (c.server.max_upload_mb as usize).saturating_mul(1 << 20),
            max_concurrent_requests: c.server.max_concurrent_requests,
            max_queued_requests: c.server.max_queued_requests,
        },
    );
    Ok((format!("{}:{}", c.server.host, c.server.port), state))
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            s.recv().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! { _ = ctrl_c => {}, _ = term => {} }
    tracing::info!("shutting down");
}
