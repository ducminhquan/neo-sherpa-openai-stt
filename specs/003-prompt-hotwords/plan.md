# Implementation Plan: Key words in `prompt`

**Branch**: `claude/project-thread-ixdueo` | **Date**: 2026-12-25 | **Spec**: [spec.md](./spec.md)

## Summary

Split the entries of `prompt` into the model's tokens and hand them to sherpa-onnx as per-stream
hotwords. The default model moves from greedy to beam search, which hotwords need.

## Technical Context

Rust 2024, `sherpa-onnx` 2.0.4 (`create_stream_with_hotwords`, already a dependency). No new crates,
no new files to download. Numbers behind the defaults: [research.md](./research.md).

## Constitution Check

| Principle | Status |
|---|---|
| I. OpenAI compatibility | `prompt` is a standard field; it was ignored and still never causes an error. |
| II. Models are configuration | `decoding_method`, `max_active_paths`, `hotwords_score` per model. |
| III. Bounded resources | 100 phrases, 10 000 characters, 50 characters per phrase. |
| IV. Tests for risky logic | Splitting, skipping, limits, form parsing and configuration run without models; the e2e test covers a real model. |
| V. Simplicity | One module, no dependency. |
| VI. Versioning | `feat` → 0.2.0 → 0.3.0. |

No violations.

## Design

- `hotwords.rs`: `Vocab::load(tokens, uppercase)` and `Vocab::encode(prompt) -> String`
  (`/`-separated phrases of tokens).
- `config.rs`: the two new keys; `hotword_vocab()` gives a `Vocab` only for a transducer with
  `modified_beam_search` and a positive score.
- `pipeline.rs`: `Options.prompt`; encoded once per request and shared by its segments.
- `engine.rs`: a queued `Segment` carries its hotwords, so requests can still share a batch.
