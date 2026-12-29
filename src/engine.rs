//! Decoding: a model behind the `Decoder` trait, and a batcher that groups segments from
//! concurrent requests into one decode call.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use tokio::sync::oneshot;

pub const SAMPLE_RATE: i32 = 16_000;

/// Segments shorter than this, 0.1 s, are not decoded and have no text. They are real: diarization can leave a few
/// milliseconds of a turn between two other speakers. They hold no word, and a Zipformer encoder fails on less than
/// 0.085 s with a C++ exception, which ends the whole process. Padding them with silence made the model invent words.
const MIN_SEGMENT_SAMPLES: usize = SAMPLE_RATE as usize / 10;

/// Something that turns 16 kHz mono segments into text, one result per segment.
pub trait Decoder: Send + Sync + 'static {
    fn decode_batch(&self, segments: &[Segment]) -> Vec<String>;
}

pub struct Segment {
    pub samples: Vec<f32>,
    /// Phrases to favour, from `Vocab::encode`; empty for none.
    pub hotwords: Arc<str>,
}

/// A sherpa-onnx offline recognizer.
pub struct SherpaDecoder {
    recognizer: sherpa_onnx::OfflineRecognizer,
}

impl SherpaDecoder {
    pub fn new(config: &sherpa_onnx::OfflineRecognizerConfig) -> Result<Self> {
        let recognizer = sherpa_onnx::OfflineRecognizer::create(config)
            .ok_or_else(|| anyhow!("sherpa-onnx could not load the model (see log above)"))?;
        Ok(Self { recognizer })
    }
}

impl Decoder for SherpaDecoder {
    fn decode_batch(&self, segments: &[Segment]) -> Vec<String> {
        let streams: Vec<_> = segments
            .iter()
            .map(|s| {
                let stream = if s.hotwords.is_empty() {
                    self.recognizer.create_stream()
                } else {
                    self.recognizer.create_stream_with_hotwords(&s.hotwords)
                };
                stream.accept_waveform(SAMPLE_RATE, &s.samples);
                stream
            })
            .collect();
        let refs: Vec<_> = streams.iter().collect();
        self.recognizer.decode_multiple_streams(&refs);
        streams
            .iter()
            .map(|s| {
                s.get_result()
                    .map(|r| r.text.trim().to_string())
                    .unwrap_or_default()
            })
            .collect()
    }
}

struct Job {
    segment: Segment,
    reply: oneshot::Sender<String>,
}

/// Runs `threads` decoder threads that each take up to `batch_size` queued segments,
/// waiting at most `batch_wait` for a batch to fill.
pub struct Batcher {
    tx: Sender<Job>,
}

impl Batcher {
    pub fn new(
        name: &str,
        decoder: Arc<dyn Decoder>,
        threads: usize,
        batch_size: usize,
        batch_wait: Duration,
    ) -> Self {
        let (tx, rx) = crossbeam_channel::unbounded::<Job>();
        for i in 0..threads.max(1) {
            let rx = rx.clone();
            let decoder = decoder.clone();
            std::thread::Builder::new()
                .name(format!("decode-{name}-{i}"))
                .spawn(move || worker(rx, decoder, batch_size.max(1), batch_wait))
                .expect("cannot spawn decoder thread");
        }
        Self { tx }
    }

    /// Queue one segment and return a handle to its text, which is empty for one shorter than
    /// `MIN_SEGMENT_SAMPLES`. Queue every segment of a request before awaiting any of them, so
    /// they can share batches.
    pub fn submit(&self, samples: Vec<f32>, hotwords: Arc<str>) -> Result<Pending> {
        let (reply, rx) = oneshot::channel();
        if samples.len() < MIN_SEGMENT_SAMPLES {
            let _ = reply.send(String::new());
            return Ok(Pending(rx));
        }
        self.tx
            .send(Job {
                segment: Segment { samples, hotwords },
                reply,
            })
            .map_err(|_| anyhow!("decoder stopped"))?;
        Ok(Pending(rx))
    }

    /// Transcribe one segment. Resolves when its batch has been decoded.
    #[cfg(test)]
    pub async fn transcribe(&self, samples: Vec<f32>) -> Result<String> {
        self.submit(samples, "".into())?.text().await
    }
}

/// The text of a queued segment, once decoded.
pub struct Pending(oneshot::Receiver<String>);

impl Pending {
    pub async fn text(self) -> Result<String> {
        self.0.await.map_err(|_| anyhow!("decoder failed"))
    }
}

fn worker(rx: Receiver<Job>, decoder: Arc<dyn Decoder>, batch_size: usize, wait: Duration) {
    while let Ok(first) = rx.recv() {
        let mut batch = vec![first];
        let deadline = Instant::now() + wait;
        while batch.len() < batch_size {
            match rx.recv_deadline(deadline) {
                Ok(job) => batch.push(job),
                Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        let (inputs, replies): (Vec<_>, Vec<_>) =
            batch.into_iter().map(|j| (j.segment, j.reply)).unzip();
        let started = Instant::now();
        let texts = decoder.decode_batch(&inputs);
        let audio_s: f64 =
            inputs.iter().map(|s| s.samples.len() as f64).sum::<f64>() / SAMPLE_RATE as f64;
        tracing::debug!(
            batch = inputs.len(),
            audio_s,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "decoded batch"
        );
        let mut texts = texts.into_iter();
        for reply in replies {
            // A receiver may be gone if the client disconnected; nothing to do then.
            let _ = reply.send(texts.next().unwrap_or_default());
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Returns "len=<n>" for each segment and records batch sizes.
    #[derive(Default)]
    pub struct FakeDecoder {
        pub batches: Mutex<Vec<usize>>,
        pub delay: Duration,
    }

    impl Decoder for FakeDecoder {
        fn decode_batch(&self, segments: &[Segment]) -> Vec<String> {
            std::thread::sleep(self.delay);
            self.batches.lock().unwrap().push(segments.len());
            segments
                .iter()
                .map(|s| format!("len={}", s.samples.len()))
                .collect()
        }
    }

    #[tokio::test]
    async fn each_caller_gets_its_own_result() {
        let fake = Arc::new(FakeDecoder::default());
        let b = Arc::new(Batcher::new("t", fake, 2, 4, Duration::from_millis(5)));
        let tasks: Vec<_> = (1..=20)
            .map(|n| {
                let b = b.clone();
                tokio::spawn(async move {
                    let n = MIN_SEGMENT_SAMPLES + n;
                    (n, b.transcribe(vec![0.0; n]).await.unwrap())
                })
            })
            .collect();
        for t in tasks {
            let (n, text) = t.await.unwrap();
            assert_eq!(text, format!("len={n}"));
        }
    }

    #[tokio::test]
    async fn too_short_segments_have_no_text_and_are_not_decoded() {
        let fake = Arc::new(FakeDecoder::default());
        let b = Batcher::new("t", fake.clone(), 1, 4, Duration::ZERO);
        for len in [0, 1, MIN_SEGMENT_SAMPLES - 1] {
            assert_eq!(b.transcribe(vec![0.0; len]).await.unwrap(), "");
        }
        assert!(fake.batches.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn concurrent_segments_are_batched_up_to_the_limit() {
        let fake = Arc::new(FakeDecoder {
            delay: Duration::from_millis(30),
            ..Default::default()
        });
        let b = Arc::new(Batcher::new(
            "t",
            fake.clone(),
            1,
            4,
            Duration::from_millis(20),
        ));
        let tasks: Vec<_> = (0..9)
            .map(|_| {
                let b = b.clone();
                tokio::spawn(
                    async move { b.transcribe(vec![0.0; MIN_SEGMENT_SAMPLES]).await.unwrap() },
                )
            })
            .collect();
        for t in tasks {
            t.await.unwrap();
        }
        let batches = fake.batches.lock().unwrap().clone();
        assert_eq!(batches.iter().sum::<usize>(), 9);
        assert!(batches.iter().all(|&n| n <= 4), "{batches:?}");
        assert!(batches.len() < 9, "no batching happened: {batches:?}");
    }
}
