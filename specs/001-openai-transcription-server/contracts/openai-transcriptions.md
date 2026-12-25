# Contract: HTTP API

## POST /v1/audio/transcriptions  (multipart/form-data)
| field | required | handling |
|---|---|---|
| file | yes | any ffmpeg-readable audio; > `max_upload_mb` → 413 |
| model | no | known id → that model; else default model |
| response_format | no | `json` (default), `text`, `verbose_json`, `srt`, `vtt`; other → 400 |
| prompt | no | list of key words to favour, for models that can (spec 003); else ignored |
| language, temperature, timestamp_granularities[], chunking_strategy, stream | no | ignored |

Responses
- json: `{"text": "..."}`
- text: `text/plain` body
- verbose_json: `{"task":"transcribe","language":"<lang or model language>","duration":<s>,"text":"...","segments":[{"id":0,"seek":0,"start":<s>,"end":<s>,"text":"...","tokens":[],"temperature":0.0,"avg_logprob":0.0,"compression_ratio":0.0,"no_speech_prob":0.0}]}`
- srt / vtt: subtitles, one cue per segment.

Errors: `{"error":{"message":"...","type":"invalid_request_error|server_error","param":null,"code":null}}`
- 400 bad input / undecodable audio, 401 bad key, 413 too large, 503 overloaded (`Retry-After: 1`) or not ready.

## GET /v1/models → `{"object":"list","data":[{"id":"gipformer-1.5","object":"model","created":0,"owned_by":"neo-sherpa-openai-stt"}]}`
## GET /v1/models/{id} → model object or 404
## GET /health → 200 `{"status":"ok"}` when models are loaded, else 503
