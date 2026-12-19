# Contract: `response_format=diarized_json`

Request: as in `../001-openai-transcription-server/contracts/openai-transcriptions.md`, plus

| Field | Type | Notes |
|---|---|---|
| `response_format` | `diarized_json` | 400 (`param: response_format`) if diarization is disabled |
| `num_speakers` | integer 1–32 | extension; 400 (`param: num_speakers`) otherwise |
| `known_speaker_names[]`, `known_speaker_references[]`, `chunking_strategy` | | accepted, ignored |

Response `200 application/json`:

```json
{
  "task": "transcribe",
  "duration": 12.48,
  "text": "xin chào mọi người hôm nay chúng ta họp",
  "segments": [
    {"type": "transcript.text.segment", "id": "seg_0", "start": 0.0, "end": 4.1,
     "text": "xin chào mọi người", "speaker": "A"},
    {"type": "transcript.text.segment", "id": "seg_1", "start": 4.1, "end": 12.48,
     "text": "hôm nay chúng ta họp", "speaker": "B"}
  ],
  "usage": {"type": "duration", "seconds": 13}
}
```

- Segments with empty text are omitted; `id`s are consecutive after omission.
- `speaker`: `A`…`Z`, `AA`… in order of first appearance within this response.
- `usage.seconds`: duration rounded up to whole seconds (OpenAI bills whole seconds).
