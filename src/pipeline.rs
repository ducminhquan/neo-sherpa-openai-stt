//! The real transcription path: ffmpeg → VAD segments → batched decoding → transcript.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use crate::audio::{self, AudioError, Segmenter};
use crate::engine::{Batcher, SAMPLE_RATE};
use crate::format::{SegmentText, Transcript};

#[derive(Debug, thiserror::Error)]
pub enum TranscribeError {
    #[error(transparent)]
    Audio(#[from] AudioError),
    #[error("transcription failed: {0}")]
    Internal(String),
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// What the HTTP layer needs; tests substitute a fake.
pub trait Backend: Send + Sync + 'static {
    /// `model` is an id the HTTP layer has already resolved.
    fn transcribe<'a>(
        &'a self,
        model: &'a str,
        audio: Vec<u8>,
    ) -> BoxFuture<'a, Result<Transcript, TranscribeError>>;
}

pub struct LoadedModel {
    pub batcher: Batcher,
    pub language: String,
    pub lowercase: bool,
}

pub struct Pipeline {
    pub ffmpeg: String,
    pub max_audio_seconds: u64,
    pub segmenter: Arc<Segmenter>,
    pub models: HashMap<String, LoadedModel>,
}

impl Backend for Pipeline {
    fn transcribe<'a>(
        &'a self,
        model: &'a str,
        audio: Vec<u8>,
    ) -> BoxFuture<'a, Result<Transcript, TranscribeError>> {
        Box::pin(async move {
            let internal = |e: &dyn std::fmt::Display| TranscribeError::Internal(e.to_string());
            let m = self
                .models
                .get(model)
                .ok_or_else(|| internal(&format!("model {model} not loaded")))?;
            let samples = audio::decode(&self.ffmpeg, audio, self.max_audio_seconds).await?;
            let duration = samples.len() as f64 / SAMPLE_RATE as f64;
            let segmenter = self.segmenter.clone();
            let segments = tokio::task::spawn_blocking(move || segmenter.segments(&samples))
                .await
                .map_err(|e| internal(&e))?
                .map_err(|e| internal(&e))?;

            // Queue every segment first so they can share batches, then collect in order.
            let mut pending = Vec::with_capacity(segments.len());
            for seg in segments {
                let times = (seg.start_seconds(), seg.end_seconds());
                pending.push((
                    times,
                    m.batcher.submit(seg.samples).map_err(|e| internal(&e))?,
                ));
            }
            let mut out = Vec::with_capacity(pending.len());
            for ((start, end), p) in pending {
                let mut text = p.text().await.map_err(|e| internal(&e))?;
                if m.lowercase {
                    text = text.to_lowercase();
                }
                out.push(SegmentText { start, end, text });
            }
            Ok(Transcript {
                duration,
                language: m.language.clone(),
                segments: out,
            })
        })
    }
}
