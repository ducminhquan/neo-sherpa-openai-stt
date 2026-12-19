//! Speaker diarization: who spoke when, for `response_format=diarized_json`.
//!
//! sherpa-onnx finds speech per speaker; [`turns`] turns its output into speaker turns that
//! cover every sample exactly once, so the recognizer never loses audio the speaker models
//! missed.

use std::sync::Arc;

use anyhow::{Result, anyhow};
use crossbeam_channel::{Receiver, Sender};
use tokio::sync::oneshot;

use crate::config::DiarizationConfig;
use crate::engine::SAMPLE_RATE;

/// A speaker's speech found by a [`Diarizer`], in samples. Speakers are numbered by the
/// diarizer in any order; ranges may overlap and leave gaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawTurn {
    pub start: usize,
    pub end: usize,
    pub speaker: usize,
}

/// A speaker turn in samples, `speaker` numbered from 0 in order of first appearance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Turn {
    pub start: usize,
    pub end: usize,
    pub speaker: usize,
}

/// Something that finds speaker turns in 16 kHz mono audio.
pub trait Diarizer: Send + 'static {
    /// `num_speakers`: the known speaker count, or `None` to let clustering decide.
    fn diarize(&self, samples: &[f32], num_speakers: Option<u32>) -> Result<Vec<RawTurn>>;
}

/// sherpa-onnx offline diarization (pyannote segmentation + speaker embeddings).
pub struct SherpaDiarizer {
    config: sherpa_onnx::OfflineSpeakerDiarizationConfig,
    inner: sherpa_onnx::OfflineSpeakerDiarization,
}

impl SherpaDiarizer {
    pub fn new(d: &DiarizationConfig, segmentation: &str, embedding: &str) -> Result<Self> {
        let mut config = sherpa_onnx::OfflineSpeakerDiarizationConfig::default();
        config.segmentation.pyannote.model = Some(segmentation.to_string());
        config.segmentation.num_threads = d.num_threads;
        config.segmentation.provider = Some("cpu".into());
        config.embedding.model = Some(embedding.to_string());
        config.embedding.num_threads = d.num_threads;
        config.embedding.provider = Some("cpu".into());
        config.clustering.num_clusters = -1;
        config.clustering.threshold = d.threshold;
        config.min_duration_on = d.min_duration_on;
        config.min_duration_off = d.min_duration_off;
        let inner = sherpa_onnx::OfflineSpeakerDiarization::create(&config)
            .ok_or_else(|| anyhow!("sherpa-onnx could not load the diarization models"))?;
        if inner.sample_rate() != SAMPLE_RATE {
            return Err(anyhow!(
                "diarization model expects {} Hz audio",
                inner.sample_rate()
            ));
        }
        Ok(Self { config, inner })
    }
}

impl Diarizer for SherpaDiarizer {
    fn diarize(&self, samples: &[f32], num_speakers: Option<u32>) -> Result<Vec<RawTurn>> {
        // Each worker owns its diarizer, so changing the clustering per request is safe.
        let mut config = self.config.clone();
        config.clustering.num_clusters = num_speakers.map_or(-1, |n| n as i32);
        self.inner.set_config(&config);
        let result = self
            .inner
            .process(samples)
            .ok_or_else(|| anyhow!("diarization failed"))?;
        let to_sample = |t: f32| ((t.max(0.0) * SAMPLE_RATE as f32) as usize).min(samples.len());
        Ok(result
            .sort_by_start_time()
            .into_iter()
            .map(|s| RawTurn {
                start: to_sample(s.start),
                end: to_sample(s.end),
                speaker: s.speaker.max(0) as usize,
            })
            .collect())
    }
}

struct Job {
    samples: Vec<f32>,
    num_speakers: Option<u32>,
    reply: oneshot::Sender<(Vec<f32>, Result<Vec<Turn>>)>,
}

/// `threads` worker threads, each with its own diarizer, so at most `threads`
/// diarizations run at once; further requests wait in the queue.
pub struct DiarizerPool {
    tx: Sender<Job>,
}

impl DiarizerPool {
    /// `make` builds one diarizer per thread; it is called once up front so a model that
    /// cannot load fails start-up.
    pub fn new<D: Diarizer>(
        threads: usize,
        make: impl Fn() -> Result<D> + Send + Sync + 'static,
    ) -> Result<Self> {
        let (tx, rx) = crossbeam_channel::unbounded::<Job>();
        let make = Arc::new(make);
        let mut first = Some(make()?);
        for i in 0..threads.max(1) {
            let rx = rx.clone();
            let diarizer = match first.take() {
                Some(d) => d,
                None => make()?,
            };
            std::thread::Builder::new()
                .name(format!("diarize-{i}"))
                .spawn(move || worker(rx, diarizer))?;
        }
        Ok(Self { tx })
    }

    /// Diarize `samples`; they are handed back with the turns so the caller can cut them.
    pub async fn diarize(
        &self,
        samples: Vec<f32>,
        num_speakers: Option<u32>,
    ) -> Result<(Vec<f32>, Vec<Turn>)> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(Job {
                samples,
                num_speakers,
                reply,
            })
            .map_err(|_| anyhow!("diarizer stopped"))?;
        let (samples, turns) = rx.await.map_err(|_| anyhow!("diarizer failed"))?;
        Ok((samples, turns?))
    }
}

fn worker<D: Diarizer>(rx: Receiver<Job>, diarizer: D) {
    while let Ok(job) = rx.recv() {
        let started = std::time::Instant::now();
        let turns = diarizer
            .diarize(&job.samples, job.num_speakers)
            .map(|raw| turns(raw, job.samples.len()));
        tracing::debug!(
            audio_s = job.samples.len() as f64 / SAMPLE_RATE as f64,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "diarized"
        );
        // The receiver is gone if the client disconnected; nothing to do then.
        let _ = job.reply.send((job.samples, turns));
    }
}

/// Speaker turns covering `0..len` without gaps or overlaps:
/// - overlapping speech goes to the speaker whose turn started first;
/// - a gap between turns is split at its middle (the first turn starts at 0, the last ends
///   at `len`), so audio the diarizer called silence is still transcribed;
/// - neighbouring turns of one speaker are merged;
/// - speakers are renumbered in order of first appearance.
///
/// With no speech found, the whole audio is one turn of speaker 0.
pub fn turns(mut raw: Vec<RawTurn>, len: usize) -> Vec<Turn> {
    raw.retain(|t| t.start < t.end && t.start < len);
    raw.sort_by_key(|t| (t.start, t.end));

    // Remove overlaps: each turn starts where the previous one ends.
    let mut clean: Vec<RawTurn> = Vec::with_capacity(raw.len());
    for mut t in raw {
        t.end = t.end.min(len);
        if let Some(prev) = clean.last() {
            if t.end <= prev.end {
                continue; // inside the previous turn
            }
            t.start = t.start.max(prev.end);
        }
        clean.push(t);
    }
    if clean.is_empty() {
        return if len == 0 {
            Vec::new()
        } else {
            vec![Turn {
                start: 0,
                end: len,
                speaker: 0,
            }]
        };
    }

    // Close gaps at their middle and stretch to both ends.
    let n = clean.len();
    for i in 0..n {
        if i == 0 {
            clean[i].start = 0;
        }
        if i + 1 < n {
            let mid = clean[i].end + (clean[i + 1].start - clean[i].end) / 2;
            clean[i].end = mid;
            clean[i + 1].start = mid;
        } else {
            clean[i].end = len;
        }
    }

    // Merge same-speaker neighbours and renumber by first appearance.
    let mut order: Vec<usize> = Vec::new();
    let mut out: Vec<Turn> = Vec::with_capacity(n);
    for t in clean {
        let speaker = match order.iter().position(|&s| s == t.speaker) {
            Some(i) => i,
            None => {
                order.push(t.speaker);
                order.len() - 1
            }
        };
        match out.last_mut() {
            Some(last) if last.speaker == speaker => last.end = t.end,
            _ => out.push(Turn {
                start: t.start,
                end: t.end,
                speaker,
            }),
        }
    }
    out
}

/// Speaker label for index `i`: `A`…`Z`, then `AA`, `AB`, … like spreadsheet columns.
pub fn label(mut i: usize) -> String {
    let mut out = Vec::new();
    loop {
        out.push(b'A' + (i % 26) as u8);
        if i < 26 {
            break;
        }
        i = i / 26 - 1;
    }
    out.reverse();
    String::from_utf8(out).expect("ASCII")
}

#[cfg(test)]
pub mod tests {
    use super::*;

    fn raw(start: usize, end: usize, speaker: usize) -> RawTurn {
        RawTurn {
            start,
            end,
            speaker,
        }
    }
    fn turn(start: usize, end: usize, speaker: usize) -> Turn {
        Turn {
            start,
            end,
            speaker,
        }
    }

    /// Every sample belongs to exactly one turn, in order.
    fn assert_covers(t: &[Turn], len: usize) {
        assert_eq!(t.first().map(|t| t.start), Some(0));
        assert_eq!(t.last().map(|t| t.end), Some(len));
        for w in t.windows(2) {
            assert_eq!(w[0].end, w[1].start, "{t:?}");
        }
    }

    #[test]
    fn gaps_are_split_and_ends_stretched() {
        let t = turns(vec![raw(10, 20, 1), raw(30, 40, 0)], 50);
        assert_eq!(t, vec![turn(0, 25, 0), turn(25, 50, 1)]);
    }

    #[test]
    fn overlaps_go_to_the_earlier_speaker() {
        let t = turns(vec![raw(0, 30, 0), raw(20, 50, 1)], 50);
        assert_eq!(t, vec![turn(0, 30, 0), turn(30, 50, 1)]);
        // A short interjection inside someone else's turn is not transcribed twice.
        let t = turns(vec![raw(0, 40, 0), raw(10, 20, 1), raw(40, 50, 2)], 50);
        assert_eq!(t, vec![turn(0, 40, 0), turn(40, 50, 1)]);
        assert_covers(&t, 50);
    }

    #[test]
    fn same_speaker_neighbours_merge_and_labels_follow_first_appearance() {
        let t = turns(
            vec![
                raw(0, 10, 7),
                raw(12, 20, 7),
                raw(20, 30, 3),
                raw(30, 40, 7),
            ],
            40,
        );
        assert_eq!(t, vec![turn(0, 20, 0), turn(20, 30, 1), turn(30, 40, 0)]);
    }

    #[test]
    fn unsorted_and_out_of_range_input() {
        let t = turns(
            vec![
                raw(30, 90, 1),
                raw(5, 10, 0),
                raw(80, 80, 2),
                raw(200, 300, 3),
            ],
            60,
        );
        assert_eq!(t, vec![turn(0, 20, 0), turn(20, 60, 1)]);
    }

    #[test]
    fn no_speech_is_one_turn() {
        assert_eq!(turns(vec![], 100), vec![turn(0, 100, 0)]);
        assert_eq!(turns(vec![], 0), vec![]);
    }

    #[test]
    fn random_input_always_covers_the_audio() {
        // Small deterministic generator; no extra crate needed.
        let mut seed = 42u64;
        let mut next = |m: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % m
        };
        for _ in 0..500 {
            let len = 1 + next(1000);
            let n = next(12);
            let input: Vec<_> = (0..n)
                .map(|_| {
                    let s = next(len + 50);
                    raw(s, s + next(300), next(4))
                })
                .collect();
            let t = turns(input, len);
            assert_covers(&t, len);
            assert!(t.iter().all(|t| t.start < t.end), "{t:?}");
            for w in t.windows(2) {
                assert_ne!(w[0].speaker, w[1].speaker, "{t:?}");
            }
            // First appearance order: speaker k appears only after 0..k.
            let mut seen = 0;
            for x in &t {
                assert!(x.speaker <= seen, "{t:?}");
                seen = seen.max(x.speaker + 1);
            }
        }
    }

    #[test]
    fn labels() {
        assert_eq!(label(0), "A");
        assert_eq!(label(25), "Z");
        assert_eq!(label(26), "AA");
        assert_eq!(label(27), "AB");
        assert_eq!(label(26 + 26 * 26), "AAA");
    }

    /// Splits the audio into `n` equal turns (or 2 when no count is given), speaker = index.
    pub struct FakeDiarizer;

    impl Diarizer for FakeDiarizer {
        fn diarize(&self, samples: &[f32], num_speakers: Option<u32>) -> Result<Vec<RawTurn>> {
            let n = num_speakers.unwrap_or(2) as usize;
            let step = samples.len() / n;
            Ok((0..n)
                .map(|i| raw(i * step, (i + 1) * step, n - 1 - i))
                .collect())
        }
    }

    #[tokio::test]
    async fn pool_returns_samples_and_normalised_turns() {
        let pool = DiarizerPool::new(2, || Ok(FakeDiarizer)).unwrap();
        let (samples, t) = pool.diarize(vec![0.0; 90], Some(3)).await.unwrap();
        assert_eq!(samples.len(), 90);
        assert_eq!(t, vec![turn(0, 30, 0), turn(30, 60, 1), turn(60, 90, 2)]);
    }

    #[test]
    fn pool_start_fails_when_the_model_cannot_load() {
        let r = DiarizerPool::new(1, || -> Result<FakeDiarizer> { Err(anyhow!("no model")) });
        assert!(r.is_err());
    }
}
