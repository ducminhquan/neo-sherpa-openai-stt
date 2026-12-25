//! The real transcription path: ffmpeg → VAD segments → batched decoding → transcript.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use crate::audio::{self, AudioError, Segmenter};
use crate::diarize::{self, Ask, DiarizerPool};
use crate::engine::{Batcher, SAMPLE_RATE};
use crate::format::{LabelledVoice, SegmentText, Transcript};
use crate::hotwords::Vocab;

#[derive(Debug, thiserror::Error)]
pub enum TranscribeError {
    #[error(transparent)]
    Audio(#[from] AudioError),
    #[error("transcription failed: {0}")]
    Internal(String),
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Per-request options beyond the model.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Options {
    /// Label each segment with its speaker.
    pub diarize: bool,
    /// Known number of speakers, when `diarize` is set.
    pub num_speakers: Option<u32>,
    /// Describe the voice behind each label, when `diarize` is set.
    pub voices: bool,
    /// Key words that are likely to be said, as a list.
    pub prompt: Option<String>,
}

/// What the HTTP layer needs; tests substitute a fake.
pub trait Backend: Send + Sync + 'static {
    /// `model` is an id the HTTP layer has already resolved.
    fn transcribe<'a>(
        &'a self,
        model: &'a str,
        audio: Vec<u8>,
        options: Options,
    ) -> BoxFuture<'a, Result<Transcript, TranscribeError>>;

    /// Whether `Options::diarize` can be honoured.
    fn can_diarize(&self) -> bool;
}

pub struct LoadedModel {
    pub batcher: Batcher,
    pub language: String,
    pub lowercase: bool,
    /// Set when the model can favour the key words in `Options::prompt`.
    pub hotwords: Option<Vocab>,
}

pub struct Pipeline {
    pub ffmpeg: String,
    pub max_audio_seconds: u64,
    pub segmenter: Arc<Segmenter>,
    pub diarizer: Option<DiarizerPool>,
    pub models: HashMap<String, LoadedModel>,
}

impl Backend for Pipeline {
    fn transcribe<'a>(
        &'a self,
        model: &'a str,
        audio: Vec<u8>,
        options: Options,
    ) -> BoxFuture<'a, Result<Transcript, TranscribeError>> {
        Box::pin(async move {
            let internal = |e: &dyn std::fmt::Display| TranscribeError::Internal(e.to_string());
            let m = self
                .models
                .get(model)
                .ok_or_else(|| internal(&format!("model {model} not loaded")))?;
            let samples = audio::decode(&self.ffmpeg, audio, self.max_audio_seconds).await?;
            let duration = samples.len() as f64 / SAMPLE_RATE as f64;

            // Speaker turns covering the whole audio; one unlabelled turn without diarization.
            let mut voices = Vec::new();
            let (samples, turns) = match (&self.diarizer, options.diarize) {
                (Some(pool), true) if !samples.is_empty() => {
                    let ask = Ask {
                        num_speakers: options.num_speakers,
                        voices: options.voices,
                    };
                    let (samples, turns, found) =
                        pool.diarize(samples, ask).await.map_err(|e| internal(&e))?;
                    voices = found;
                    let turns: Vec<_> = turns
                        .into_iter()
                        .map(|t| (t.start, t.end, Some(t.speaker)))
                        .collect();
                    (samples, turns)
                }
                (None, true) => return Err(internal(&"diarization is disabled")),
                _ => {
                    let len = samples.len();
                    (samples, vec![(0, len, None)])
                }
            };
            let segmenter = self.segmenter.clone();
            let pieces = tokio::task::spawn_blocking(move || {
                let mut pieces = Vec::new();
                for (start, end, speaker) in turns {
                    for mut seg in segmenter.segments(&samples[start..end])? {
                        seg.start += start;
                        pieces.push((seg, speaker));
                    }
                }
                anyhow::Ok(pieces)
            })
            .await
            .map_err(|e| internal(&e))?
            .map_err(|e| internal(&e))?;

            let hotwords: Arc<str> = match (&m.hotwords, &options.prompt) {
                (Some(vocab), Some(prompt)) => vocab.encode(prompt).into(),
                _ => "".into(),
            };

            // Queue every piece first so they can share batches, then collect in order.
            let mut pending = Vec::with_capacity(pieces.len());
            for (seg, speaker) in pieces {
                let times = (seg.start_seconds(), seg.end_seconds());
                pending.push((
                    times,
                    speaker,
                    m.batcher
                        .submit(seg.samples, hotwords.clone())
                        .map_err(|e| internal(&e))?,
                ));
            }
            let mut out = Vec::with_capacity(pending.len());
            for ((start, end), speaker, p) in pending {
                let mut text = p.text().await.map_err(|e| internal(&e))?;
                if m.lowercase {
                    text = text.to_lowercase();
                }
                out.push(SegmentText {
                    start,
                    end,
                    text,
                    speaker: speaker.map(diarize::label),
                });
            }
            Ok(Transcript {
                duration,
                language: m.language.clone(),
                segments: out,
                voices: (options.diarize && options.voices).then(|| {
                    voices
                        .into_iter()
                        .map(|v| LabelledVoice {
                            label: diarize::label(v.speaker),
                            seconds: v.seconds,
                            vector: v.vector,
                        })
                        .collect()
                }),
            })
        })
    }

    fn can_diarize(&self) -> bool {
        self.diarizer.is_some()
    }
}
