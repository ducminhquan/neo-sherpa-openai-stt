# Implementation Plan: OpenAI-compatible transcription server for sherpa-onnx models

**Branch**: `claude/project-thread-4aj54f` | **Date**: 2026-12-19 | **Spec**: [spec.md](spec.md)

## Summary

A single Rust binary (`neo-sherpa-openai-stt`) built on axum and the official `sherpa-onnx`
crate. A request is decoded to 16 kHz mono f32 by an `ffmpeg` subprocess, cut into speech
segments of at most 20 s by Silero VAD, and each segment is queued to the model's batcher.
Decoder threads pull up to `batch_size` segments (waiting at most `batch_wait_ms`) and call
`decode_multiple_streams`. Results are joined in order and rendered in the requested
OpenAI format. See [research.md](research.md) for the measurements behind the defaults.

## Technical Context

**Language/Version**: Rust 1.85+ (edition 2021)
**Primary Dependencies**: `sherpa-onnx` 2.0 (static libs, official safe wrapper), `axum`
0.8 (multipart), `tokio`, `serde` + `toml`, `clap`, `reqwest` (rustls, downloads), `tracing`
**Storage**: model files on disk (`models/<id>/`), nothing else
**Testing**: `cargo test` (unit, no models), `#[ignore]` end-to-end test with real models
**Target Platform**: Linux x86_64/arm64 (Docker), macOS for development
**Project Type**: single binary web service
**Performance Goals**: RTF ≤ 0.03 per decoder thread on short segments; 300 s file < 15 s on 4 vCPU
**Constraints**: peak RSS < 1.5 GB with default settings; no `unsafe`; no weights in repo
**Scale/Scope**: tens of concurrent clients per instance; scale out with replicas

## Constitution Check

| Principle | How the plan complies |
|---|---|
| I. OpenAI compatibility | Same multipart fields and response shapes; unknown params ignored; unknown model → default; OpenAI error bodies (contract in `contracts/`). |
| II. Models are configuration | `[[models]]` table in TOML; presets in `config.example.toml`; downloads at start-up; README lists each model's license. |
| III. Bounded resources | VAD max segment 20 s; `max_upload_mb`; semaphore + queue limit → 503; ffmpeg output capped by duration limit. |
| IV. Tests | Unit tests for config parsing, format rendering, multipart handling, segmentation fallback, auth, limits, batcher (with a fake decoder trait). |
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
├── engine.rs      # Decoder trait, sherpa recognizer, batcher
├── api.rs         # axum handlers, auth, limits, errors
└── format.rs      # json / text / verbose_json / srt / vtt
config.example.toml, Dockerfile, docker-compose.yml, .github/workflows/ci.yml, README.md
```

## Complexity Tracking

| Item | Why needed | Simpler alternative rejected because |
|---|---|---|
| Batcher with decoder threads | Measured 30–40 concurrent streams per thread with batching vs. ~1 without contention control | Calling `decode` per request in `spawn_blocking` oversubscribes cores under load |
