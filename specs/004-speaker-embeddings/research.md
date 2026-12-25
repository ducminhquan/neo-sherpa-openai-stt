# Research: speaker embeddings per request

Accounts of several people, mixed from [VIVOS](https://huggingface.co/datasets/AILAB-VNUHCM/vivos) (Vietnamese read speech,
12 minutes each, short replies, echo, unequal shares), cut into utterances of at most 15 s as Neo Attendee does and sent
as MP3. The client groups the vectors; how it does that and results on real meetings are in Neo Attendee's
`specs/006-shared-microphones/research.md`.

## R1. Clustering threshold inside one request

Speech that ends up with the wrong voice after the client has grouped the vectors, 12 accounts with 2 to 7 voices:

| `threshold` inside the request | Wrong voice |
|---|---|
| 0.5 | 11% |
| **0.3** | **9.9%** |

**Decision**: a separate `voice_threshold` of 0.3. Without vectors 0.6 stays right (spec 002): nobody joins the labels
afterwards.

## R2. What the vector is made of

The label's own speech, joined, without pauses and with overlapped speech counted once. `seconds` says how much that was:
under about 1.5 s a vector is a weak hint.

## R3. Cost

Diarization with vectors takes 0.05x the audio length on one core for a busy room and 0.01x for one speaker. No new model:
the vectors come from the embedding model diarization already loads.

## R4. Shape of the answer

OpenAI's `include[]` asks for extra parts of an answer ("logprobs"), so the extension uses it with a value of its own
instead of a new field. Clients that do not ask see no difference.
