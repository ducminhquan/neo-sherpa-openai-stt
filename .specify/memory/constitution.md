<!--
Sync Impact Report
- Version change: template → 1.0.0 (initial ratification)
- Principles added: I–VI (all new)
- Sections added: Development Workflow, Quality Gates, Governance
- Templates checked: plan-template.md, spec-template.md, tasks-template.md ✅ — no edits needed
- Follow-ups: none
-->

# neo-sherpa-openai-stt Constitution

neo-sherpa-openai-stt is a small Rust HTTP server that exposes speech-to-text models run by
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) behind the OpenAI audio transcription
API. It ships as one binary and one Docker image, released under the MIT license. These
principles govern `/speckit-plan` and `/speckit-analyze`.

## Core Principles

### I. OpenAI API compatibility
Clients written for `POST /v1/audio/transcriptions` MUST work unchanged: same multipart
fields, same response shapes for every supported `response_format`, OpenAI-style error
bodies. Parameters the server cannot honour are accepted and ignored, never rejected.
Extensions are additive. A breaking change needs a `!` and a migration note.

### II. Models are configuration, not code
Any sherpa-onnx offline model type the server supports is selected by configuration.
No model weights are committed or baked into the default image; they are downloaded at
run time or mounted. The README states each preset model's own license, which may differ
from the server's MIT license.

### III. Bounded resources
A request MUST NOT be able to exhaust memory or block the server: audio is split into
segments of bounded length before decoding, uploads and concurrent requests are capped,
and limits return clear HTTP errors (413, 429/503) instead of crashes.

### IV. Tests for risky logic
Parsing, audio handling, segmentation, batching, limits and auth MUST have unit tests
that run without model files (`cargo test`). End-to-end tests that need real models are
marked `#[ignore]`. Tests are never skipped to get CI green.

### V. Simplicity first
Write only what the task needs: prefer the standard library, sherpa-onnx itself and
already-used crates before adding dependencies. No speculative abstractions. Validation,
error handling and security are never cut to make code shorter. No `unsafe` in this crate.

### VI. Conventional history and versioning
Commit messages and PR titles follow Conventional Commits (commitizen,
`cz_conventional_commits`). The `version` in `Cargo.toml` is bumped to match the PR title:
`feat` → minor, `fix`/`perf` → patch, `!` → major, anything else → no bump.

## Development Workflow

- New features and non-trivial changes go through Spec Kit:
  `/speckit-specify` → (`/speckit-clarify`) → `/speckit-plan` → `/speckit-tasks` →
  (`/speckit-analyze`) → `/speckit-implement`. Specs live in `specs/NNN-short-name/`.
- Small bug fixes, dependency bumps and docs-only changes may skip the spec.
- Before opening a PR, run `/ponytail-review` and resolve every "must fix" finding.

## Quality Gates

A PR is mergeable only when `cargo fmt --check`, `cargo clippy -- -D warnings` and
`cargo test` pass in CI, and the PR title passes the Conventional Commits check.

## Governance

This constitution takes precedence over other practice documents in this repository.
Amend it through a PR that updates this file and bumps the version: MAJOR for removing or
redefining a principle, MINOR for adding one, PATCH for wording.

**Version**: 1.0.0 | **Ratified**: 2026-12-19 | **Last Amended**: 2026-12-19
