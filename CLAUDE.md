# neo-sherpa-openai-stt: working rules for coding agents

Read `.specify/memory/constitution.md` first. It holds the project's principles.

## Commits
- Every commit message follows Conventional Commits (commitizen `cz_conventional_commits`):
  `type(scope)!: subject`, types `feat fix perf refactor docs test build ci chore style revert`.
- Run `pre-commit install` once per checkout; the commit-msg hook rejects other messages.
- PR titles use the same format, and the `version` in `Cargo.toml` is bumped to match
  (`feat` minor, `fix`/`perf` patch, `!` major, others none).

## Spec Kit
- New features: `/speckit-specify` → `/speckit-clarify` (optional) → `/speckit-plan` →
  `/speckit-tasks` → `/speckit-analyze` (optional) → `/speckit-implement`.
- Specs live in `specs/NNN-short-name/` and are committed with the code.

## Review
- Run `/ponytail-review` before opening a PR.

## Commands
- Format and lint: `cargo fmt --all && cargo clippy --all-targets -- -D warnings`
- Tests: `cargo test` (unit tests need no model; `tests/e2e.rs` is `#[ignore]` and needs models,
  run with `cargo test -- --ignored`)
- sherpa-onnx static libs are downloaded by `sherpa-onnx-sys` at build time; behind a proxy set
  `SHERPA_ONNX_ARCHIVE_DIR` to a folder holding the release archive.
