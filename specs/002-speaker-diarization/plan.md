# Implementation Plan: Speaker diarization (`diarized_json`)

**Branch**: `claude/project-thread-7iniu1` | **Date**: 2026-12-19 | **Spec**: [spec.md](./spec.md)

## Summary

Add `response_format=diarized_json`. For such requests the pipeline runs sherpa-onnx's offline
speaker diarization (pyannote segmentation 3.0 + 3D-Speaker CAM++) on the decoded audio, turns
its segments into non-overlapping speaker turns that cover the whole timeline, cuts each turn
with the existing VAD segmenter, decodes the pieces with the existing batcher, and renders
OpenAI's diarized shape. Other formats keep the current path untouched.

## Technical Context

**Language/Version**: Rust 2024, MSRV 1.85
**Primary Dependencies**: `sherpa-onnx` 2.0.4 crate (`OfflineSpeakerDiarization`, already a
dependency), axum, crossbeam-channel, tokio. No new crates.
**Storage**: model files in `models_dir/diarization/`
**Testing**: `cargo test` (turn logic, labels, rendering, form parsing, pool with a fake);
`#[ignore]` e2e with real models
**Target Platform**: Linux server, CPU
**Project Type**: web service
**Performance Goals**: diarization RTF ≤ 0.2 per core (measured 0.12)
**Constraints**: bounded concurrent diarizations; no audio dropped; no cost for other formats
**Scale/Scope**: utterances up to `max_audio_seconds` (default 3600 s)

## Constitution Check

| Principle | Status |
|---|---|
| I. OpenAI compatibility | `diarized_json` follows OpenAI's shape; `known_speaker_*`, `chunking_strategy` accepted and ignored; `num_speakers` is an additive extension. |
| II. Models are configuration | `[diarization]` section with file names and URLs; weights downloaded at start-up; README lists MIT / Apache-2.0. |
| III. Bounded resources | `diarization.threads` workers, each owning one diarizer; requests already capped by `max_concurrent_requests`; recognizer still never sees more than `max_segment_seconds`. |
| IV. Tests for risky logic | Turn normalisation, labels, rendering, field validation and the pool are unit-tested without models. |
| V. Simplicity | One new module `diarize.rs`; no new dependencies. |
| VI. Versioning | `feat` → 0.1.0 → 0.2.0. |

No violations.

## Design

- `config.rs`: `DiarizationConfig { enabled, segmentation, segmentation_url, embedding,
  embedding_url, threshold, min_duration_on, min_duration_off, threads, num_threads }`,
  default enabled; `[diarization]` in `config/default.toml`.
- `diarize.rs`:
  - `trait Diarizer { fn diarize(&self, samples, num_speakers) -> Result<Vec<RawTurn>> }`,
    `SherpaDiarizer` wraps `OfflineSpeakerDiarization`; `set_config` per call is safe because
    each worker owns its instance.
  - `DiarizerPool`: N threads, job = (samples, num_speakers, oneshot reply returning the samples
    and the turns) — same pattern as `Batcher`.
  - `turns(raw, len) -> Vec<Turn>`: sort; drop parts that overlap an earlier turn; extend
    boundaries to the middle of gaps, first to 0 and last to `len`; merge neighbours with the
    same speaker; relabel speakers by first appearance. Empty input → one turn over all audio.
  - `label(i) -> "A".."Z","AA",…`.
- `pipeline.rs`: `Backend::transcribe` gains `Options { diarize: bool, num_speakers }`. With
  `diarize`, run the pool, then segment each turn's samples, offset by the turn start, submit
  all pieces, collect in order with the turn's label.
- `format.rs`: `SegmentText.speaker: Option<String>`; `ResponseFormat::DiarizedJson`.
- `api.rs`: parse `num_speakers` (1–32, 400 otherwise); `diarized_json` when disabled → 400.

## Project Structure

```text
src/diarize.rs        # new: pool, sherpa wrapper, turn logic
src/{api,config,format,pipeline,main}.rs
config/default.toml, config.example.toml, README.md
tests/e2e.rs          # ignored test for diarized_json
specs/002-speaker-diarization/
```

## Complexity Tracking

None.
