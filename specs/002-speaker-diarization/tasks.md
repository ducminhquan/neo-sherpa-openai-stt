# Tasks: Speaker diarization (`diarized_json`)

**Input**: [spec.md](spec.md), [plan.md](plan.md), [research.md](research.md), [contracts/](contracts/)

## Phase 1: Foundational
- [x] T001 `DiarizationConfig` with defaults, validation and file list; `[diarization]` in config/default.toml and config.example.toml (src/config.rs) + tests
- [x] T002 Turn normalisation (overlaps, gaps, merge, relabel) and speaker labels (src/diarize.rs) + tests
- [x] T003 `Diarizer` trait, sherpa-onnx implementation, `DiarizerPool` worker threads (src/diarize.rs) + pool test with a fake

## Phase 2: US1 Speaker labels (P1) 🎯 MVP
- [x] T004 `speaker` on segments and `diarized_json` rendering (src/format.rs) + tests
- [x] T005 Diarized path in the pipeline: diarize, cut turns, decode, label (src/pipeline.rs); covered by the e2e test (the segmenter needs the VAD model)
- [x] T006 Accept `diarized_json`; 400 when disabled; ignore `known_speaker_*`/`chunking_strategy` (src/api.rs) + router tests
- [x] T007 Load the pool and download files at start-up (src/main.rs)

## Phase 3: US2 Known speaker count (P2)
- [x] T008 `num_speakers` field 1–32, 400 otherwise, passed to the diarizer (src/api.rs, src/pipeline.rs) + tests

## Phase 4: US3 Operator control (P3)
- [x] T009 README: usage, configuration, Neo Attendee setting, benchmark, model licenses
- [x] T010 Ignored e2e test for `diarized_json` (tests/e2e.rs)

## Phase 5: Polish
- [x] T011 Measure confusion and RTF through the server on the synthetic benchmark (SC-001, SC-002)
- [x] T012 `cargo fmt`, `cargo clippy -D warnings`, `cargo test`; bump version to 0.2.0
