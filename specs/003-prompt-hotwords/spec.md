# Feature Specification: Key words in `prompt`

**Feature Branch**: `claude/project-thread-ixdueo`

**Created**: 2026-12-25

**Status**: Implemented

**Input**: User description: "The speech-to-text server should use the meeting's list of key words."
Neo Attendee can already send that list in the OpenAI `prompt` field, and this server ignored it, so
product names and English terms were often misspelled.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Names and terms are written correctly (Priority: P1)

A client posts audio with `prompt` holding the names and terms likely to be said ("Kubernetes, API
gateway, Nguyễn Huệ"). When one of them is said, the transcript has it, spelled as the model can spell it.

**Independent Test**: post clips of Vietnamese speech with English terms, with and without a list of
40 terms, and count the terms found.

**Acceptance Scenarios**:

1. **Given** the default configuration, **When** a clip is posted with a list that includes the terms
   said in it, **Then** clearly more of them are transcribed than without the list.
2. **Given** a list of terms nobody said, **When** a clip is posted, **Then** the transcript stays
   about as accurate as without the list.
3. **Given** no `prompt`, **When** a clip is posted, **Then** accuracy is no worse than before.

### User Story 2 - Any prompt is safe (Priority: P1)

OpenAI clients put free text in `prompt`. No prompt makes a request fail.

**Acceptance Scenarios**:

1. **Given** a term the model cannot spell ("B2B"), **When** it is in the list, **Then** it is skipped
   and the other terms still work.
2. **Given** a sentence rather than a list, **When** it is posted, **Then** it is ignored.

### User Story 3 - Operator control (Priority: P3)

An operator sets how strongly key words are favoured per model, or turns the feature off.

### Edge Cases

- A term with digits ("Phase 2"): the words that can be spelled are used ("Phase").
- A lone letter is ignored: it would match far too much.
- Characters with a meaning for sherpa-onnx (`/`, `:`, `#`, `@`) and NUL never reach it.
- Several requests at once, each with its own list: lists never mix.
- A model type that cannot be biased (CTC, Whisper, ...): `prompt` is ignored as before.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The server MUST read key words from `prompt`: entries separated by commas, semicolons,
  slashes or line breaks, of at most 5 words and 50 characters. Other entries are ignored.
- **FR-002**: Key words MUST apply to that request only.
- **FR-003**: An entry that cannot be used MUST be skipped without affecting the others, and no
  `prompt` may cause an error response.
- **FR-004**: At most 100 key words and 10 000 characters of one prompt are used.
- **FR-005**: The strength and the search width MUST be configurable per model; strength 0 turns the
  feature off. It is on for the default model.
- **FR-006**: No file beyond the model's existing ones may be needed.
- **FR-007**: The content of `prompt` MUST NOT be logged.

## Success Criteria *(mandatory)*

- **SC-001**: With a 40-term list, at least 60% of the terms said are found (a third without).
- **SC-002**: With 60 terms that were not said, WER rises by less than 1 point.
- **SC-003**: The median request takes at most 1.5 times as long as before.

## Assumptions

- Terms are spoken roughly as the model learned to spell them. A term the room pronounces in an
  unusual way still needs correction after transcription, which is the client's job.
