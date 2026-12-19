# Research: OpenAI-compatible transcription server

Measured on a 4-vCPU Xeon 2.3 GHz cloud container with Python sherpa-onnx 2.0.4 (see the
Neo Attendee evaluation, 2026-12-19).

## Decision: cut long audio at pauses, max 20 s, never drop audio
- Offline Gipformer 1.5 int8, one thread: 30 s → 1.1 s / 664 MB; 60 s → 3.5 s / 1.6 GB;
  120 s → 11 s / 5.4 GB; 300 s → killed at ~14 GB. Memory and RTF grow super-linearly.
- Classic VAD segmentation (keep only speech) on 400 short clips: WER 46.8% vs 29.0% whole
  clip, even with 0.3 s padding 42.2%: Silero misses real speech in noisy, spontaneous audio.
- Cutting at the middle of VAD pauses but keeping every sample: 30.1% / 17.0% on short clips
  (vs 29.0% / 15.9%). Clips that fit are therefore decoded whole (no loss at all).
- On 13 min of clips joined with 0.5 s gaps: pause cuts 20.6% (pubadmin), fixed 20 s cuts at
  the quietest frame 24.2%, fixed 8 s 19.5%, 30 s 26.3%: this model degrades on long input,
  so pauses are the preferred cut points and the quietest-frame split is only a fallback.
- VAD settings for cut points: `min_silence_duration = 0.5`, `min_speech_duration = 0.1`.

## Decision: decoder thread per core, no batching by default
- HTTP test, 16 concurrent clients, 4 vCPU:
  | batch | decoder threads | intra threads | × real time | 300 s file | peak RSS |
  |---|---|---|---|---|---|
  | 8 | 2 | 2 | 64× | 9.1 s | 1.82 GB |
  | 4 | 4 | 1 | 98× | 5.9 s | 1.39 GB |
  | 1 | 2 | 2 | 66× | 5.8 s | 0.51 GB |
  | 1 | 4 | 1 | 103× | 4.6 s | 0.55 GB |
- A batch is padded to its longest piece, so batching costs memory and time on CPU.
- Default: `decoder_threads = 0` (one per core), `num_threads = 1`, `batch_size = 1`. The
  batcher stays (bounded thread pool, optional batching for GPU providers).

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
