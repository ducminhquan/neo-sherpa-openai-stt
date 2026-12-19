# Tasks: OpenAI-compatible transcription server for sherpa-onnx models

**Input**: [spec.md](spec.md), [plan.md](plan.md), [research.md](research.md), [contracts/](contracts/)

## Phase 1: Setup
- [x] T001 Create Cargo project `neo-sherpa-openai-stt` with dependencies from plan.md (Cargo.toml)
- [x] T002 [P] Add `config.example.toml` with gipformer-1.5 and vietasr-68m presets

## Phase 2: Foundational
- [x] T003 Config types, TOML loading, env overrides, model entry → `OfflineRecognizerConfig` (src/config.rs) + unit tests
- [x] T004 [P] Model/VAD file download with atomic rename (src/download.rs) + unit test for URL building
- [x] T005 `Decoder` trait, sherpa implementation, batcher with decoder threads (src/engine.rs) + batcher tests with a fake decoder

## Phase 3: US1 Transcribe a file (P1) 🎯 MVP
- [x] T006 ffmpeg decode to 16 kHz mono f32 (src/audio.rs) + tests for error mapping
- [x] T007 Response formats json/text/verbose_json/srt/vtt (src/format.rs) + tests
- [x] T008 Handlers `/v1/audio/transcriptions`, `/v1/models`, `/v1/models/{id}`, `/health`, OpenAI errors (src/api.rs) + router tests with fake engine
- [x] T009 Wire start-up in src/main.rs

## Phase 4: US2 Long audio (P1)
- [x] T010 Cut long audio at VAD pauses without dropping samples, quietest-frame fallback (src/audio.rs) + tests

## Phase 5: US3 Models by configuration (P2)
- [x] T011 Multiple models, default + fallback for unknown names, download at start-up (src/main.rs, src/config.rs)

## Phase 6: US4 Load and safety (P2)
- [x] T012 Bearer API key, upload cap (413), request semaphore + queue cap (503) (src/api.rs) + tests

## Phase 7: Polish
- [x] T013 [P] Dockerfile (multi-stage, ffmpeg) and docker-compose.yml
- [x] T014 [P] CI: fmt, clippy, test, cargo-deny, cargo-machete, Docker build, conventional PR title (.github/workflows/ci.yml, deny.toml)
- [x] T015 [P] README (usage, config, Neo Attendee setup, model licenses, benchmarks)
- [x] T016 End-to-end test with real models (`#[ignore]`, tests/e2e.rs) and benchmark against spec SC-002..SC-004
