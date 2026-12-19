# Research: OpenAI-compatible transcription server

Measured on a 4-vCPU Xeon 2.3 GHz cloud container with Python sherpa-onnx 2.0.4 (see the
Neo Attendee evaluation, 2026-12-19).

## Decision: segment long audio with Silero VAD, max 20 s
- Offline Gipformer 1.5 int8, one thread: 30 s → 1.1 s / 664 MB; 60 s → 3.5 s / 1.6 GB;
  120 s → 11 s / 5.4 GB; 300 s → killed at ~14 GB. Memory and RTF grow super-linearly.
- 20 s keeps RTF near 0.03 and peak memory per segment under ~0.6 GB.
- Alternatives: fixed-length chunking (cuts words), asking clients to send short audio
  (breaks OpenAI compatibility).

## Decision: batch segments across requests on a few decoder threads
- Streaming test: one thread with batching kept up with ~32 real-time streams (load 0.77);
  4 threads in one process were only 2× faster than 1. Several decoder threads with 1–2
  intra-op threads each use cores better than one big pool.
- Default: `decoder_threads = max(1, cores/2)`, `num_threads = 2`, `batch_size = 8`,
  `batch_wait_ms = 10`.

## Decision: ffmpeg subprocess for decoding
- Neo Attendee sends MP3; OpenAI accepts mp3, mp4, mpeg, mpga, m4a, wav, webm, flac, ogg.
  ffmpeg covers all; a pure-Rust decoder (symphonia) lacks webm/opus coverage.

## Decision: official `sherpa-onnx` crate (static link)
- Safe wrapper, `OfflineRecognizer` is `Send + Sync`, VAD included. Static build gives a
  single self-contained binary. `sherpa-rs` (community) lags upstream.

## Model presets
| id | files | license |
|---|---|---|
| gipformer-1.5 (default) | hf g-group-ai-lab/gipformer1.5-68M-rnnt `*.int8.onnx`, tokens.txt | CC BY-NC 4.0 |
| vietasr-68m | hf zzasdf/viet_iter3_pseudo_label `exp/*.int8.onnx` | Apache-2.0 |
| Silero VAD | k2-fsa/sherpa-onnx release `silero_vad.onnx` | MIT |
