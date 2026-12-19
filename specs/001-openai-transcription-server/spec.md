# Feature Specification: OpenAI-compatible transcription server for sherpa-onnx models

**Feature Branch**: `claude/project-thread-4aj54f`

**Created**: 2026-12-19

**Status**: Draft

**Input**: User description: "Wrap sherpa-onnx offline speech recognition models (default: the Vietnamese Zipformer Gipformer 1.5) in a server that speaks OpenAI's `POST /v1/audio/transcriptions`, so Neo Attendee (and any OpenAI client) can transcribe on our own CPUs. Split long audio with VAD so memory stays bounded, batch concurrent work, download models at run time, MIT license, written in Rust."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Transcribe a file through the OpenAI API (Priority: P1)

An operator points an OpenAI-compatible client (Neo Attendee's OpenAI provider with a custom
base URL, the `openai` SDK, curl) at the server and sends an audio file. The server returns
the transcript in the OpenAI response shape.

**Why this priority**: This is the whole reason for the server: Neo Attendee's per-speaker
utterances get transcribed without a third-party API.

**Independent Test**: Start the server with the default model, `curl -F file=@sample.mp3
-F model=gipformer-1.5 http://localhost:8000/v1/audio/transcriptions`, get `{"text": "..."}`.

**Acceptance Scenarios**:

1. **Given** a running server with model `gipformer-1.5`, **When** a client posts an MP3 or
   WAV file with `model=gipformer-1.5`, **Then** it gets HTTP 200 and `{"text": "<transcript>"}`.
2. **Given** the same server, **When** the client posts `model=whisper-1` or any name the
   server does not know, **Then** the server's default model transcribes it (clients with
   hard-coded OpenAI model names still work).
3. **Given** `response_format` is `text`, `verbose_json`, `srt` or `vtt`, **When** a file is
   posted, **Then** the body follows OpenAI's shape for that format, with segment timings.
4. **Given** the client sends `language`, `prompt`, `temperature` or
   `timestamp_granularities[]`, **When** the server cannot use them, **Then** they are ignored,
   not rejected.

---

### User Story 2 - Long recordings do not exhaust memory (Priority: P1)

Neo Attendee sends utterances up to 300 seconds long. Offline Zipformer memory grows
quadratically with input length (measured: 120 s needs 5.4 GB, 300 s exceeds 14 GB), so the
server cuts long audio into pieces of bounded length at pauses and joins the text. No audio is
dropped: Silero VAD only chooses where to cut.

**Why this priority**: Without it a single long utterance can kill the server.

**Independent Test**: Post a 5-minute file; peak memory stays under 1.5 GB and the transcript
covers the whole file.

**Acceptance Scenarios**:

1. **Given** a 300 s file, **When** it is transcribed, **Then** no decode call sees more than
   the configured maximum segment length (default 20 s) and the response contains the text of
   all pieces in order.
2. **Given** a file no longer than the maximum segment length, **When** it is transcribed,
   **Then** it is decoded whole, with the same accuracy as calling sherpa-onnx directly.
3. **Given** a file that is pure silence, **When** it is transcribed, **Then** the response is
   HTTP 200 with no hallucinated sentences.

---

### User Story 3 - Choose and fetch models by configuration (Priority: P2)

An operator lists one or more models in a TOML file (type, file names, download source).
Missing files are downloaded on start-up. Presets ship for Gipformer 1.5 (CC BY-NC 4.0) and
VietASR 68M (Apache-2.0), so a commercial user can switch by changing one line.

**Why this priority**: Model licensing differs; the server must not hard-code one model.

**Independent Test**: Start with a config that lists VietASR only; `GET /v1/models` lists
it and transcription uses it.

**Acceptance Scenarios**:

1. **Given** a config listing two models, **When** the server starts, **Then** both are loaded
   and `GET /v1/models` returns both ids in OpenAI's list shape.
2. **Given** a model's files are absent and a download source is set, **When** the server
   starts, **Then** it downloads them into the model directory and loads them; if the download
   fails, start-up fails with a message naming the file.

---

### User Story 4 - Operate safely under load (Priority: P2)

Several Celery workers send requests at once. The server decodes pieces from concurrent
requests on a bounded pool of decoder threads, caps concurrent requests and upload size, and
can require an API key.

**Independent Test**: Fire 16 concurrent requests; all succeed, throughput is higher than
sequential, and a request over the size limit gets 413.

**Acceptance Scenarios**:

1. **Given** `api_key` is configured, **When** a request lacks `Authorization: Bearer <key>`,
   **Then** it gets 401 with an OpenAI-style error body.
2. **Given** more requests are waiting than the queue allows, **When** another arrives,
   **Then** it gets 503 with a `Retry-After` header instead of piling up.
3. **Given** a file larger than `max_upload_mb`, **When** it is posted, **Then** it gets 413.
4. **Given** a file ffmpeg cannot decode, **When** it is posted, **Then** it gets 400.

### Edge Cases

- Empty file or a file shorter than 80 ms → 200 with empty text.
- Multi-channel or non-16 kHz input → down-mixed and resampled by ffmpeg.
- A single speech run longer than the maximum segment length → cut at its quietest 20 ms frame.
- `GET /health` answers only once models are loaded (the port opens after loading).

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The server MUST implement `POST /v1/audio/transcriptions` (multipart: `file`
  required, `model`, `language`, `prompt`, `response_format`, `temperature`,
  `timestamp_granularities[]` optional) and return `json`, `text`, `verbose_json`, `srt`,
  `vtt`.
- **FR-002**: The server MUST implement `GET /v1/models`, `GET /v1/models/{id}` and
  `GET /health`.
- **FR-003**: Unknown `model` names MUST fall back to the default model.
- **FR-004**: Audio in any format ffmpeg reads MUST be accepted and converted to 16 kHz mono.
- **FR-005**: Audio longer than a configurable maximum (default 20 s) MUST be cut into pieces
  no longer than that maximum, at pauses found by Silero VAD (or the quietest frame when a
  speech run is too long), without discarding audio.
- **FR-006**: Pieces from concurrent requests MUST be decoded on a bounded pool of decoder
  threads; batching several pieces per decode call MUST be optional (default off).
- **FR-007**: The server MUST support sherpa-onnx offline model types: transducer (Zipformer),
  zipformer CTC, NeMo CTC, paraformer, SenseVoice and Whisper, selected in config.
- **FR-008**: Model files MUST be downloadable at start-up from a configured base URL
  (Hugging Face `resolve/main` URLs included); weights MUST NOT be stored in the repository.
- **FR-009**: Optional bearer API key; upload size cap; concurrent request cap with 503.
- **FR-010**: Errors MUST use OpenAI's body: `{"error": {"message", "type", "param", "code"}}`.
- **FR-011**: All settings MUST be readable from a TOML file whose path is given by flag or
  environment variable; the main server settings MUST also be overridable by environment
  variables.

### Key Entities

- **Model entry**: id, type, file names, download base URL, decoding options, threads.
- **Segment**: a run of speech with start offset and samples; decoded into text.
- **Transcription**: ordered segments with start/end times and text; rendered per format.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Neo Attendee's OpenAI provider (PR 2) transcribes through the server with only a
  credential change (base URL + model name).
- **SC-002**: On a 4-vCPU machine, a 300 s file finishes in under 15 s and peak resident
  memory stays under 1.5 GB. (Measured: 5.4 s; 0.78 GB peak over all tests.)
- **SC-003**: Word error rate on the first 200 utterances of vi-asr-tech-test with the default
  model is within 1 point of the Python sherpa-onnx baseline (28.95%). (Measured over HTTP with
  WAV: 28.82%; with MP3: 30.04%, the extra error coming from MP3 encoding.)
- **SC-004**: Throughput with 16 concurrent clients is at least 2× sequential throughput.
  (Measured: ~90× vs 25× real time.)

## Assumptions

- ffmpeg is available on PATH (installed in the Docker image).
- Streaming (WebSocket) recognition is out of scope for this feature; sherpa-onnx's own
  online websocket server covers it.
- Default model is Gipformer 1.5 int8; its CC BY-NC 4.0 license is the operator's
  responsibility and is stated in the README.
