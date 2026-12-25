# Feature Specification: Speaker embeddings with `diarized_json`

**Feature Branch**: `claude/project-thread-j9x825`

**Created**: 2026-12-25

**Status**: Implemented

**Input**: Quân (2026-12-25): "Mình có tự detect được đâu là mic chung của phòng họp không, thì áp dụng tách người
nói vào đó." Neo Attendee sends each account's audio in pieces of at most 15 s while the meeting runs. Labels of one
request say nothing about the next, so nobody can tell that five people share the account "Phòng Đoàn Kết".

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Follow a voice across requests (Priority: P1)

A client posts the utterances of one account one by one with `response_format=diarized_json` and
`include[]=speaker_embeddings`. Each answer has one vector per speaker label. By comparing vectors the client finds
how many people share the microphone and which utterances belong together.

**Acceptance Scenarios**:

1. **Given** two requests with the same person, **When** their vectors are compared, **Then** the cosine is high; with
   two different people it is low.
2. **Given** a request without `include[]`, **Then** the answer and its cost are exactly as before.

### Edge Cases

- No clear speech ("dạ", noise): the vector comes from the whole turn and `seconds` is 0, so the client knows not to
  build on it.
- Audio too short for a vector, or silent: the label has no entry.
- A speaker whose segments are all blank: no entry.
- `include[]=logprobs` (OpenAI's own value) or another format: accepted, no vectors.

## Requirements *(mandatory)*

- **FR-001**: With `diarized_json`, `include[]=speaker_embeddings` MUST add `speaker_embeddings`: an object from label
  to `{seconds, embedding}`; `embedding` has unit length.
- **FR-002**: A vector MUST come only from that label's speech, without pauses and counting overlapped speech once.
- **FR-003**: These requests MUST use their own, lower clustering threshold (`voice_threshold`): a client can join two
  labels of one person but cannot take apart a label that holds two.
- **FR-004**: Vectors MUST NOT be stored or logged.
- **FR-005**: No new model file may be needed.

## Success Criteria *(mandatory)*

- **SC-001**: Grouping the vectors never splits an account with one voice, and finds every real meeting room of Neo
  Attendee's research.
- **SC-002**: Vectors and labels together take at most 0.1x the audio length of one CPU core.
