# Implementation Plan: Speaker embeddings with `diarized_json`

**Branch**: `claude/project-thread-j9x825` | **Date**: 2026-12-25 | **Spec**: [spec.md](./spec.md)

## Summary

After diarization, run the embedding model once more over each label's joined speech and return the unit vector.

## Technical Context

Rust 2024, `sherpa-onnx` 2.0.4 (`SpeakerEmbeddingExtractor`, already a dependency). No new crates, no new files to
download. Numbers behind the default: [research.md](./research.md).

## Constitution Check

| Principle | Status |
|---|---|
| I. OpenAI compatibility | Asked for with the standard `include[]`; unknown values are ignored; the answer only gains a field. |
| II. Models are configuration | `voice_threshold` next to `threshold`; the embedding model is the configured one. |
| III. Bounded resources | Runs in the diarization pool, under its limit. |
| IV. Tests for risky logic | Turning turns into speech, labels without text, form parsing and configuration run without models; the e2e test finds the same voice in two requests with a real model. |
| V. Simplicity | One function beside the diarizer, no dependency. |
| VI. Versioning | `feat` → 0.3.0 → 0.4.0. |

No violations.

## Design

- `diarize.rs`: `Ask { num_speakers, voices }` goes to the pool; `voices()` joins each speaker's speech and embeds it.
- `format.rs`: `Transcript.voices`, rendered only for `diarized_json` and only for labels that appear in the text.
- `api.rs`: `include[]`.
- `config.rs`: `voice_threshold`.
