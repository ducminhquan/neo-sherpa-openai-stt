# Feature Specification: Speaker diarization (`diarized_json`)

**Feature Branch**: `claude/project-thread-7iniu1`

**Created**: 2026-12-19

**Status**: Draft

**Input**: User description: "Speaker diarization for neo-sherpa-openai-stt. Clients can request
response_format=diarized_json (OpenAI gpt-4o-transcribe-diarize shape) and get each segment
labelled with a speaker (A, B, C… in order of first appearance). Runs on CPU with an open-license
segmentation model and speaker-embedding model, configured in its own config section, downloaded
at start-up like other models, enabled by default. Optional additive form field num_speakers;
known_speaker_names/references and chunking_strategy accepted and ignored. Audio is never
dropped. Concurrent diarizations are bounded. If diarization is disabled, diarized_json returns
400. Neo Attendee already parses diarized_json, so it needs no change."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Transcript with speaker labels (Priority: P1)

Several people talk into one microphone (a meeting room, a dial-in line, an uploaded
recording). A client posts the audio with `response_format=diarized_json` and gets the
transcript split into segments, each labelled with who spoke it (`A`, `B`, …).

**Why this priority**: Neo Attendee already knows who speaks when a platform gives one audio
stream per participant, but not when several people share one stream. This is the only gap.

**Independent Test**: Post a two-speaker recording with `response_format=diarized_json`; the
response has segments whose `speaker` alternates in step with the voices.

**Acceptance Scenarios**:

1. **Given** a running server with diarization enabled, **When** a client posts audio with
   `response_format=diarized_json`, **Then** it gets HTTP 200 with `task`, `duration`, `text`,
   `usage` and `segments`, each segment carrying `type: "transcript.text.segment"`, `id`,
   `start`, `end`, `text` and `speaker`.
2. **Given** the same request, **When** labels are assigned, **Then** the first voice heard is
   `A`, the next new voice `B`, and so on.
3. **Given** Neo Attendee configured with model `gpt-4o-transcribe-diarize` and this server's
   URL, **When** it sends an utterance, **Then** it parses the response without changes on its
   side (it sends `chunking_strategy`, which is ignored).

---

### User Story 2 - Known number of speakers (Priority: P2)

The caller knows how many people were in the room (for instance from the participant list)
and passes `num_speakers`, which makes labels more accurate.

**Why this priority**: Measured: speaker confusion drops from 9.5% to 7.3% when the count is
known. Optional, additive.

**Independent Test**: Post the same file with `num_speakers=2` and check that exactly two
labels (or fewer, if one is silent) appear.

**Acceptance Scenarios**:

1. **Given** `num_speakers=N` (1 ≤ N ≤ 32), **When** a file is diarized, **Then** at most N
   distinct labels appear.
2. **Given** `num_speakers` is not a whole number in that range, **When** the request arrives,
   **Then** the server answers 400 naming `num_speakers`.

---

### User Story 3 - Operator control (Priority: P3)

An operator can turn diarization off, point it at other model files, tune the clustering
threshold and limit how many diarizations run at once.

**Independent Test**: Start with diarization disabled; `diarized_json` returns 400 and other
formats keep working.

**Acceptance Scenarios**:

1. **Given** diarization is disabled, **When** a client asks for `diarized_json`, **Then** it
   gets HTTP 400 with an OpenAI-style error naming `response_format`.
2. **Given** diarization is enabled, **When** the server starts and its model files are
   missing, **Then** they are downloaded like the speech model files.

### Edge Cases

- Audio with no speech: HTTP 200, empty `text`, no segments.
- Overlapping speech: each moment of audio is transcribed once, attributed to one speaker.
- A speaker turn longer than the maximum segment length: cut at pauses, every piece keeps the
  turn's speaker.
- Pauses between turns: audio there is still transcribed (attached to the nearer turn), so no
  words are lost when the speaker detector misses quiet speech.
- `diarized_json` with other formats' params (`timestamp_granularities[]`, `prompt`): ignored.
- Many concurrent diarization requests: they wait for a free diarization slot; the existing
  request limits still apply (503 beyond the queue).

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The server MUST accept `response_format=diarized_json` and return OpenAI's
  diarized shape: `task` ("transcribe"), `duration`, `text`, `segments[]` (`type`, `id`,
  `start`, `end`, `text`, `speaker`) and `usage` (`type: "duration"`, `seconds`).
- **FR-002**: Speaker labels MUST be capital letters in order of first appearance (`A`…`Z`,
  then `AA`, `AB`, …).
- **FR-003**: Every sample of the decoded audio MUST be transcribed exactly once; speaker turns
  cover the whole timeline without overlap.
- **FR-004**: No single recognition call may receive more audio than the configured maximum
  segment length.
- **FR-005**: The server MUST accept an optional `num_speakers` field (1–32) and reject other
  values with 400.
- **FR-006**: `known_speaker_names[]`, `known_speaker_references[]` and `chunking_strategy`
  MUST be accepted and ignored.
- **FR-007**: Diarization MUST be configurable (enabled flag, model files and download URLs,
  clustering threshold, minimum durations, number of parallel diarizations) and enabled in the
  built-in configuration.
- **FR-008**: When diarization is disabled, `diarized_json` MUST return 400; other formats are
  unaffected.
- **FR-009**: The number of diarizations running at the same time MUST be bounded by
  configuration.
- **FR-010**: Requests that do not ask for `diarized_json` MUST NOT run diarization (no added
  cost).
- **FR-011**: The README MUST state the licenses of the diarization models.

### Key Entities

- **Speaker turn**: a time range of the audio attributed to one speaker label.
- **Diarized segment**: a transcribed piece of a turn: start, end, text, speaker.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: On the synthetic Vietnamese benchmark (10 conversations of ~3 minutes, 2–6
  speakers), speaker confusion measured through the API is at most 10% with a speaker count
  and at most 13% without, and the speaker count is never underestimated without it.
- **SC-002**: Diarization adds no more than 0.2× the audio length in processing time per CPU
  core (a 1-hour recording diarizes in under 12 minutes on one core).
- **SC-003**: Requests without `diarized_json` are as fast as before.
- **SC-004**: Neo Attendee receives speaker-labelled words with no code change on its side.

## Assumptions

- Models: pyannote segmentation 3.0 (MIT) and 3D-Speaker CAM++ zh_en "advanced" speaker
  embedding (Apache-2.0), both as ONNX files published for sherpa-onnx. Measured best of the
  open-license options (see the benchmark in the PR).
- Default clustering threshold 0.6 (measured best DER among 0.5/0.6/0.7/0.85).
- Labels are per request; the same person may get different letters in different requests.
- Real meeting-room recordings will be tested later by the operator; the synthetic benchmark is
  for comparison only.
