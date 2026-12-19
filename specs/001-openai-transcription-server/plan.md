# Implementation Plan: OpenAI-compatible transcription server for sherpa-onnx models

**Branch**: `claude/project-thread-4aj54f` | **Date**: 2026-12-19 | **Spec**: [spec.md](spec.md)

## Summary

A single Rust binary (`neo-sherpa-openai-stt`) built on axum and the official `sherpa-onnx`
crate. A request is decoded to 16 kHz mono f32 by an `ffmpeg` subprocess. Audio up to 20 s is
decoded whole; longer audio is cut at pauses found by Silero VAD (no samples dropped), with a
quietest-frame split as fallback. Pieces are queued to the model's decoder pool (one thread
per core by default; optional batching via `decode_multiple_streams`). Results are joined in order and rendered in the requested
OpenAI format. See [research.md](research.md) for the measurements behind the defaults.

## Technical Context

**Language/Version**: Rust 1.85+ (edition 2021)
**Primary Dependencies**: `sherpa-onnx` 2.0 (static libs, official safe wrapper), `axum`
0.8 (multipart), `tokio`, `serde` + `toml`, `clap`, `reqwest` (rustls, downloads), `tracing`
**Storage**: model files on disk (`models/<id>/`), nothing else
**Testing**: `cargo test` (unit, no models), `#[ignore]` end-to-end test with real models
**Target Platform**: Linux x86_64/arm64 (Docker), macOS for development
**Project Type**: single binary web service
**Performance Goals**: 300 s file < 15 s on 4 vCPU; WER within 1 point of direct sherpa-onnx
**Constraints**: peak RSS < 1.5 GB with default settings; no `unsafe`; no weights in repo
**Scale/Scope**: tens of concurrent clients per instance; scale out with replicas

## Constitution Check

| Principle | How the plan complies |
|---|---|
| I. OpenAI compatibility | Same multipart fields and response shapes; unknown params ignored; unknown model → default; OpenAI error bodies (contract in `contracts/`). |
| II. Models are configuration | `[[models]]` table in TOML; presets in `config.example.toml`; downloads at start-up; README lists each model's license. |
| III. Bounded resources | pieces ≤ 20 s; `max_upload_mb`; semaphore + queue limit → 503; ffmpeg output capped by `max_audio_seconds`. |
| IV. Tests | Unit tests for config parsing, format rendering, multipart handling, cut points, auth, limits, batcher (with a fake decoder trait); `#[ignore]` e2e test with real models. |
| V. Simplicity | One crate, ~6 modules; the decoder is behind a tiny trait only so tests can run without models. |
| VI. Conventional history | Conventional Commits; `Cargo.toml` version starts at 0.1.0. |

## Project Structure

```text
specs/001-openai-transcription-server/  spec.md plan.md research.md contracts/ tasks.md
src/
├── main.rs        # CLI, start-up, router
├── config.rs      # TOML + env config, model entries → sherpa configs
├── download.rs    # fetch missing model files
├── audio.rs       # ffmpeg decode, VAD segmentation
├── engine.rs      # Decoder trait, sherpa recognizer, decoder pool / batcher
├── pipeline.rs    # ffmpeg → cut → decode → transcript (Backend trait for tests)
├── api.rs         # axum handlers, auth, limits, errors
└── format.rs      # json / text / verbose_json / srt / vtt
tests/e2e.rs (ignored, real models)
config/default.toml, config.example.toml, Dockerfile, docker-compose.yml, deny.toml,
.github/workflows/ci.yml, README.md
```

## Complexity Tracking

| Item | Why needed | Simpler alternative rejected because |
|---|---|---|
| Decoder thread pool | Bounds CPU use to one decode per core (103× real time with 16 clients) | `spawn_blocking` per request oversubscribes cores under load |
