//! Audio input: decode any format with ffmpeg, then cut speech into bounded segments.

use std::process::Stdio;
use std::sync::Mutex;

use anyhow::{Result, anyhow};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::config::VadConfig;
use crate::engine::SAMPLE_RATE;

#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("could not decode audio: {0}")]
    Undecodable(String),
    #[error("audio processing failed: {0}")]
    Internal(String),
}

/// Decode `bytes` (any container/codec ffmpeg knows) to 16 kHz mono f32 samples,
/// keeping at most `max_seconds`.
pub async fn decode(
    ffmpeg: &str,
    bytes: Vec<u8>,
    max_seconds: u64,
) -> Result<Vec<f32>, AudioError> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut child = tokio::process::Command::new(ffmpeg)
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
        ])
        .args(["-t", &max_seconds.to_string()])
        .args(["-vn", "-ac", "1", "-ar", &SAMPLE_RATE.to_string()])
        .args(["-f", "f32le", "pipe:1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| AudioError::Internal(format!("cannot run {ffmpeg}: {e}")))?;

    let mut stdin = child.stdin.take().expect("piped stdin");
    let writer = tokio::spawn(async move {
        // ffmpeg may stop reading early (e.g. bad input or -t reached): ignore broken pipes.
        let _ = stdin.write_all(&bytes).await;
        let _ = stdin.shutdown().await;
    });
    let mut stderr = child.stderr.take().expect("piped stderr");
    let err_reader = tokio::spawn(async move {
        let mut s = String::new();
        let _ = stderr.read_to_string(&mut s).await;
        s
    });
    let mut out = Vec::new();
    child
        .stdout
        .take()
        .expect("piped stdout")
        .read_to_end(&mut out)
        .await
        .map_err(|e| AudioError::Internal(e.to_string()))?;
    let status = child
        .wait()
        .await
        .map_err(|e| AudioError::Internal(e.to_string()))?;
    let _ = writer.await;
    let stderr = err_reader.await.unwrap_or_default();
    if !status.success() {
        let msg = stderr
            .lines()
            .last()
            .unwrap_or("unknown error")
            .trim()
            .to_string();
        return Err(AudioError::Undecodable(msg));
    }
    Ok(pcm_f32le_to_samples(&out))
}

fn pcm_f32le_to_samples(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// A piece of the input: offset of its first sample, and the samples.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub start: usize,
    pub samples: Vec<f32>,
}

impl Segment {
    pub fn start_seconds(&self) -> f64 {
        self.start as f64 / SAMPLE_RATE as f64
    }
    pub fn end_seconds(&self) -> f64 {
        (self.start + self.samples.len()) as f64 / SAMPLE_RATE as f64
    }
}

/// Cuts long audio into pieces at pauses. No audio is ever dropped: Silero VAD only
/// chooses *where* to cut (the middle of each pause), so speech it misses is still
/// transcribed. Measured on Gipformer 1.5: dropping non-speech lost ~15 WER points on
/// short clips; cutting at pauses costs ~1 point and keeps memory bounded.
///
/// Silero VAD instances are reused across requests; each call takes one from the pool.
pub struct Segmenter {
    config: sherpa_onnx::VadModelConfig,
    max_samples: usize,
    pool: Mutex<Vec<sherpa_onnx::VoiceActivityDetector>>,
}

const VAD_WINDOW: usize = 512;

impl Segmenter {
    pub fn new(model_path: &str, vad: &VadConfig) -> Result<Self> {
        let mut config = sherpa_onnx::VadModelConfig::default();
        config.silero_vad.model = Some(model_path.to_string());
        config.silero_vad.threshold = vad.threshold;
        config.silero_vad.min_silence_duration = vad.min_silence_duration;
        config.silero_vad.min_speech_duration = vad.min_speech_duration;
        // Only pause positions matter; long speech runs are cut by `split_at_quietest`.
        config.silero_vad.max_speech_duration = 3600.0;
        config.silero_vad.window_size = VAD_WINDOW as i32;
        config.sample_rate = SAMPLE_RATE;
        config.num_threads = 1;
        config.provider = Some("cpu".into());
        let s = Self {
            config,
            max_samples: (vad.max_segment_seconds * SAMPLE_RATE as f32) as usize,
            pool: Mutex::new(Vec::new()),
        };
        // Fail at start-up, not on the first request, if the model cannot load.
        let vad = s.take()?;
        s.give_back(vad);
        Ok(s)
    }

    fn take(&self) -> Result<sherpa_onnx::VoiceActivityDetector> {
        if let Some(v) = self.pool.lock().unwrap().pop() {
            return Ok(v);
        }
        sherpa_onnx::VoiceActivityDetector::create(&self.config, 30.0)
            .ok_or_else(|| anyhow!("cannot load the Silero VAD model"))
    }

    fn give_back(&self, vad: sherpa_onnx::VoiceActivityDetector) {
        vad.reset();
        self.pool.lock().unwrap().push(vad);
    }

    /// Speech runs found by the VAD, as sample ranges. CPU-bound.
    fn speech_ranges(&self, samples: &[f32]) -> Result<Vec<(usize, usize)>> {
        let vad = self.take()?;
        let mut found = Vec::new();
        let drain = |vad: &sherpa_onnx::VoiceActivityDetector, found: &mut Vec<(usize, usize)>| {
            while !vad.is_empty() {
                if let Some(seg) = vad.front() {
                    let start = seg.start().max(0) as usize;
                    found.push((start, start + seg.samples().len()));
                }
                vad.pop();
            }
        };
        for chunk in samples.chunks(VAD_WINDOW) {
            vad.accept_waveform(chunk);
            drain(&vad, &mut found);
        }
        vad.flush();
        drain(&vad, &mut found);
        self.give_back(vad);
        Ok(found)
    }

    /// Pieces covering all of `samples`, each at most `max_segment_seconds`. Audio that
    /// already fits is returned whole. CPU-bound: call it from a blocking thread.
    pub fn segments(&self, samples: &[f32]) -> Result<Vec<Segment>> {
        if samples.len() <= self.max_samples {
            return Ok(whole(samples));
        }
        let speech = self.speech_ranges(samples)?;
        Ok(cut(
            samples,
            &pause_cuts(&speech, samples.len()),
            self.max_samples,
        ))
    }
}

fn whole(samples: &[f32]) -> Vec<Segment> {
    if samples.is_empty() {
        return Vec::new();
    }
    vec![Segment {
        start: 0,
        samples: samples.to_vec(),
    }]
}

/// Cut points: 0, the middle of every pause between speech runs, and the end.
pub fn pause_cuts(speech: &[(usize, usize)], len: usize) -> Vec<usize> {
    let mut cuts = vec![0];
    for w in speech.windows(2) {
        let mid = (w[0].1 + w[1].0) / 2;
        if mid > *cuts.last().unwrap() && mid < len {
            cuts.push(mid);
        }
    }
    cuts.push(len);
    cuts
}

/// Slice `samples` at `cuts`, splitting any piece longer than `max_samples` at its
/// quietest point.
pub fn cut(samples: &[f32], cuts: &[usize], max_samples: usize) -> Vec<Segment> {
    let mut out = Vec::new();
    for w in cuts.windows(2) {
        for (b, e) in split_at_quietest(samples, w[0], w[1], max_samples) {
            if e > b {
                out.push(Segment {
                    start: b,
                    samples: samples[b..e].to_vec(),
                });
            }
        }
    }
    out
}

const FRAME: usize = 320; // 20 ms

/// Split `[begin, end)` into ranges of at most `max_samples`, cutting each at the 20 ms
/// frame with the lowest energy in the last quarter of the allowed length.
pub fn split_at_quietest(
    samples: &[f32],
    begin: usize,
    end: usize,
    max_samples: usize,
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut pos = begin;
    let search = (max_samples / 4).max(FRAME);
    while max_samples > FRAME && end - pos > max_samples {
        let lo = pos + max_samples - search;
        let hi = pos + max_samples;
        let quietest = samples[lo..hi]
            .chunks_exact(FRAME)
            .enumerate()
            .map(|(i, f)| (i, f.iter().map(|x| x * x).sum::<f32>()))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let cut = lo + quietest * FRAME + FRAME / 2;
        out.push((pos, cut));
        pos = cut;
    }
    out.push((pos, end));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32le_bytes_become_samples() {
        let mut b = Vec::new();
        b.extend_from_slice(&0.5f32.to_le_bytes());
        b.extend_from_slice(&(-1.0f32).to_le_bytes());
        b.push(7); // trailing partial sample is dropped
        assert_eq!(pcm_f32le_to_samples(&b), vec![0.5, -1.0]);
    }

    #[test]
    fn cuts_fall_in_the_middle_of_pauses() {
        let speech = [(100, 200), (300, 400), (401, 500)];
        assert_eq!(pause_cuts(&speech, 1000), vec![0, 250, 400, 1000]);
        assert_eq!(pause_cuts(&[], 50), vec![0, 50]);
    }

    #[test]
    fn cut_covers_every_sample_in_order() {
        let samples: Vec<f32> = (0..1000).map(|i| (i % 7) as f32).collect();
        let segs = cut(&samples, &[0, 250, 400, 1000], 10_000);
        assert_eq!(segs.len(), 3);
        let joined: Vec<f32> = segs.iter().flat_map(|s| s.samples.clone()).collect();
        assert_eq!(joined, samples);
        assert_eq!(segs[1].start, 250);
    }

    #[test]
    fn long_pieces_are_cut_at_the_quietest_frame() {
        // 4000 loud samples; the search window starts at 2700, its second frame is quiet.
        let mut samples = vec![1.0f32; 4000];
        samples[3020..3340].iter_mut().for_each(|x| *x = 0.0);
        let ranges = split_at_quietest(&samples, 0, 4000, 3600);
        assert_eq!(ranges, vec![(0, 3180), (3180, 4000)]);
    }

    #[test]
    fn every_range_respects_the_limit() {
        let samples = vec![0.5f32; 100_000];
        let ranges = split_at_quietest(&samples, 0, 100_000, 16_000);
        assert!(ranges.iter().all(|(b, e)| e - b <= 16_000), "{ranges:?}");
        assert_eq!(ranges.first().unwrap().0, 0);
        assert_eq!(ranges.last().unwrap().1, 100_000);
        assert!(ranges.windows(2).all(|w| w[0].1 == w[1].0));
    }

    #[test]
    fn short_audio_is_kept_whole() {
        assert_eq!(whole(&[]), vec![]);
        assert_eq!(whole(&[1.0, 2.0])[0].samples, vec![1.0, 2.0]);
    }

    #[tokio::test]
    async fn empty_input_needs_no_ffmpeg() {
        assert!(
            decode("/nonexistent/ffmpeg", vec![], 10)
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn garbage_is_undecodable() {
        if which_ffmpeg().is_none() {
            eprintln!("ffmpeg not installed, skipping");
            return;
        }
        let err = decode("ffmpeg", b"definitely not audio".to_vec(), 10)
            .await
            .unwrap_err();
        assert!(matches!(err, AudioError::Undecodable(_)), "{err:?}");
    }

    #[tokio::test]
    async fn wav_is_decoded_and_resampled() {
        if which_ffmpeg().is_none() {
            eprintln!("ffmpeg not installed, skipping");
            return;
        }
        // 0.5 s of 8 kHz stereo 16-bit silence → 8000 samples at 16 kHz mono.
        let wav = wav_bytes(8000, 2, 4000);
        let samples = decode("ffmpeg", wav, 10).await.unwrap();
        assert_eq!(samples.len(), 8000);
    }

    fn which_ffmpeg() -> Option<()> {
        std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|_| ())
    }

    fn wav_bytes(rate: u32, channels: u16, frames: u32) -> Vec<u8> {
        let data_len = frames * channels as u32 * 2;
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data_len).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&channels.to_le_bytes());
        b.extend_from_slice(&rate.to_le_bytes());
        b.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());
        b.extend_from_slice(&(channels * 2).to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&data_len.to_le_bytes());
        b.resize(b.len() + data_len as usize, 0);
        b
    }
}
