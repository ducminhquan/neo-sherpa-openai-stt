# neo-sherpa-openai-stt

An OpenAI-compatible speech-to-text server for [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
models, written in Rust. Point any client that speaks `POST /v1/audio/transcriptions` at it
and transcribe on your own CPUs.

- **Drop-in API**: `/v1/audio/transcriptions` (`json`, `text`, `verbose_json`, `srt`, `vtt`),
  `/v1/models`, `/health`. Unknown model names such as `whisper-1` fall back to the default
  model, and parameters the model cannot use (`temperature`, ...) are ignored.
- **Key words**: list names and terms in `prompt` and the model favours them
  ([details](#key-words-prompt)).
- **Any audio format** ffmpeg reads (mp3, wav, m4a, ogg/opus, webm, flac, ...).
- **Long audio stays cheap**: offline models need memory that grows quickly with input length.
  Audio longer than 20 s is cut at pauses found by Silero VAD, and no audio is dropped.
  A 10-minute file uses under 0.8 GB.
- **Models are configuration**: transducer (Zipformer), Zipformer CTC, NeMo CTC, Paraformer,
  SenseVoice and Whisper models from sherpa-onnx. Files are downloaded on first start.
- **Safe under load**: a bounded pool of decoder threads, upload size cap (413), queue cap
  (503 + `Retry-After`) and an optional API key.

The default model is **Gipformer 1.5**, a Vietnamese Zipformer. Please read
[Model licenses](#model-licenses) before using it in production.

## Quick start

```sh
docker compose up --build
# first start downloads ~75 MB of model files into the stt-models volume

curl http://localhost:8000/v1/audio/transcriptions \
  -F file=@meeting.mp3 -F model=gipformer-1.5
# {"text":"xin chào các bạn ..."}
```

Or from source (needs Rust 1.85+ and `ffmpeg` on `PATH`):

```sh
cargo run --release                                # built-in config: Gipformer 1.5
cargo run --release -- --config config.example.toml
```

With the OpenAI SDK:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
text = client.audio.transcriptions.create(model="gipformer-1.5", file=open("a.mp3", "rb")).text
```

## Configuration

Without `--config` the server uses [`config/default.toml`](config/default.toml) (Gipformer 1.5).
[`config.example.toml`](config.example.toml) documents every key and adds the Apache-2.0
VietASR model plus examples for other model families.

| Flag | Environment variable | Meaning |
|---|---|---|
| `--config` | `NEO_STT_CONFIG` | TOML configuration file |
| `--host`, `--port` | `NEO_STT_HOST`, `NEO_STT_PORT` | listen address (default `0.0.0.0:8000`) |
| `--api-key` | `NEO_STT_API_KEY` | require `Authorization: Bearer <key>` on `/v1/*` |
| `--models-dir` | `NEO_STT_MODELS_DIR` | where model files live (default `models/`) |
| `--default-model` | `NEO_STT_DEFAULT_MODEL` | model for requests with no or unknown `model` |
| `--models` | `NEO_STT_MODELS` | load only these ids (comma-separated) |
| `--download-only` | | fetch missing files and exit (useful in image builds) |

Logging follows `RUST_LOG` (default `info`).

A model entry:

```toml
[[models]]
id = "gipformer-1.5"
aliases = ["whisper-1"]
type = "transducer"            # transducer | zipformer_ctc | nemo_ctc | paraformer | sense_voice | whisper
language = "vi"                # reported in verbose_json; passed to Whisper / SenseVoice
license = "CC-BY-NC-4.0"
source = "https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt/resolve/main"
files = { encoder = "encoder.int8.onnx", decoder = "decoder.int8.onnx", joiner = "joiner.int8.onnx", tokens = "tokens.txt" }
decoder_threads = 0            # decode calls at once; 0 = one per CPU core
num_threads = 1                # threads inside one decode call
batch_size = 1                 # segments per decode call
decoding_method = "modified_beam_search"   # or greedy_search; key words need beam search
max_active_paths = 16          # beam width
hotwords_score = 3.0           # how strongly key words are favoured; 0 ignores `prompt`
```

File paths are relative to `models_dir/<id>/` unless absolute. A missing file is fetched from
`<source>/<file>` when `download = true`.

## Using it from Neo Attendee

Neo Attendee's OpenAI provider accepts a custom base URL per project. In *Settings → Credentials →
OpenAI*, set the base URL to `http://<host>:8000/v1`, any API key (or the one you configured),
and set `transcription_settings.openai.model` to `gipformer-1.5`.

Neo Attendee sends each speaker's utterance (up to 300 s) as MP3. MP3 costs about 1.2 WER points
compared with WAV in our test, so lossless upload is worth adding later.

## Key words (`prompt`)

Put the names and terms that are likely to be said in `prompt`, separated by commas, semicolons,
slashes or line breaks:

```sh
curl -F file=@meeting.mp3 -F prompt="Kubernetes, API gateway, Nguyễn Huệ" \
  http://localhost:8000/v1/audio/transcriptions
```

- Up to 100 entries of at most 5 words and 50 characters. Sentences are ignored.
- A word the model has no letters for is skipped: the Vietnamese presets have no digits, so
  "Phase 2" is used as "Phase".
- Works for transducer models with `decoding_method = "modified_beam_search"`, as set for the
  default model. It assumes a sentencepiece *unigram* vocabulary, which icefall recipes use.
- Raise `hotwords_score` if terms are still missed, lower it if they show up when nobody said them.

On 127 clips of Vietnamese tech talk sent as MP3 with 40 terms each, the share of English terms
transcribed correctly went from 34% to 70% and WER from 29.5% to 22.7%. 60 terms that nobody said
cost less than one point of WER. See `specs/003-prompt-hotwords/research.md`.

**Neo Attendee** sends `transcription_settings.openai.prompt` with every utterance.

## Speaker labels (`diarized_json`)

Ask for `response_format=diarized_json` and each segment carries a `speaker` (`A`, `B`, … in
order of first appearance), in the shape of OpenAI's `gpt-4o-transcribe-diarize`. Use it when
several people share one microphone (a meeting room, a phone line, a recording). Platforms that
give one audio stream per participant do not need it.

```sh
curl -s -F file=@meeting.wav -F response_format=diarized_json -F num_speakers=3 \
  http://localhost:8000/v1/audio/transcriptions | jq -c '.segments[] | [.speaker, .start, .text]'
```

- `num_speakers` (1–32) is an extension: pass it when the speaker count is known, it lowers
  speaker confusion by about 3 points. Without it, the `[diarization] threshold` decides.
- `known_speaker_names[]`, `known_speaker_references[]` and `chunking_strategy` are accepted and
  ignored.
- `include[]=speaker_embeddings` is an extension: the answer also has
  `speaker_embeddings: {"A": {"seconds": 4.2, "embedding": [...]}}`, one unit vector per label.
  Labels only hold within one request; compare the vectors (dot product) to follow a person across
  requests, for example over the short utterances of a live meeting. `seconds` is the clear speech
  behind the vector: below about 1.5 it is a weak hint. Voices are split more eagerly here
  (`voice_threshold`), so expect to join labels. A vector describes a person's voice: treat it as
  personal data. The server neither stores nor logs it.
- Every moment of audio is transcribed once and given to one speaker: pauses go to the nearer
  turn, overlapping speech to whoever started first. Long turns are cut at pauses like any audio.
- Only `diarized_json` requests run diarization. With `[diarization] enabled = false` they get
  400.
- Models: pyannote segmentation 3.0 and 3D-Speaker CAM++ (zh/en "advanced"), run by sherpa-onnx
  on CPU and downloaded on first start (30 MB).

**Neo Attendee**: set `transcription_settings.openai.model` to `gpt-4o-transcribe-diarize`.
Neo Attendee then asks for `diarized_json` and stores each word's speaker; the unknown model name
falls back to the server's default model.

Measured on 10 synthetic Vietnamese conversations (~3 minutes, 2–6 speakers, built from the
VIVOS test set, overlaps included), through the API, 4 vCPU:

| | Speaker confusion | Speakers found (error per conversation) |
|---|---|---|
| `num_speakers` given | 9.9% | exact in 10/10 |
| threshold 0.6 (default) | 12.9% | exact in 6/10, never too few |

Transcription plus diarization ran at 0.14× real time per request (a 3-minute recording in 25 s).
The same models scored 7.3% / 9.5% when scored on their raw output; the API is a few points
higher because it must give every pause and overlap to a single speaker. These are synthetic
conversations; check the threshold on your own room recordings. Other open models we compared
(WeSpeaker, NeMo TitaNet, Rev reverb segmentation) were no better; see
`specs/002-speaker-diarization/research.md`.

## Performance

Measured with version 0.2.0 (greedy search; beam search, now the default, is about 25% slower) on a
4-vCPU Intel Xeon 2.3 GHz cloud VM, default settings, Gipformer 1.5 int8,
the first 200 utterances of
[vi-asr-tech-test](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-tech-test) and of
[vi-asr-pubadmin-test](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-pubadmin-test)
(22 minutes), sent over HTTP.

| Test | Result |
|---|---|
| WER tech / pubadmin, WAV upload | 28.8% / 16.1% (sherpa-onnx Python baseline: 29.0% / 15.9%) |
| WER tech / pubadmin, MP3 upload | 30.0% / 17.2% |
| Throughput, 16 concurrent clients | ~90× real time |
| 5-minute file, one request | 5.4 s |
| 10-minute file, one request | 11.4 s |
| Peak resident memory over all tests | 0.78 GB |

### Comparing the Vietnamese presets

Same machine and test set, one model loaded per run, default settings (greedy search unless
noted). "1 client" is requests sent one at a time (WAV); "16 clients" is 16 at a time (MP3, as
Neo Attendee sends). Peak memory covers all three runs including a 5-minute file.

| Model | WER tech / pubadmin, WAV | WER tech / pubadmin, MP3 | Speed, 1 client | Speed, 16 clients | 5-min file | Idle / peak memory |
|---|---|---|---|---|---|---|
| `gipformer-1.5` | **28.8% / 16.1%** | **30.0% / 17.2%** | 22× | 92× | 6.0 s | 0.27 / 0.56 GB |
| `vietasr-68m` | 37.6% / 19.5% | 38.1% / 21.2% | 21× | 91× | 5.4 s | 0.28 / 0.56 GB |
| `zipformer-vi-30m` | 30.3% / 17.9% | 34.7% / 22.7% | 27× | 103× | 5.7 s | 0.17 / 0.48 GB |
| `zipformer-vi-30m`, `modified_beam_search` | 29.6% / 17.9% | 34.4% / 21.6% | 24× | 102× | 5.0 s | 0.17 / 0.48 GB |

The 30M model is close to Gipformer on clean WAV but loses 4 to 5 points on MP3 (Gipformer
loses about 1), so send it WAV or FLAC. Despite its size it is only 10 to 20% faster here.

Batching several segments into one decode call was slower and used more memory on CPU
(a batch is padded to its longest segment), so `batch_size = 1` is the default.

## Known limitations

- Pure silence or noise can come back as a stray word (for example "ừ"): transducer models
  always emit their best guess. Silero VAD is not used to drop "silent" pieces because, on
  real spontaneous speech, it found no speech at all in about 10% of clips that had some.
  Clients that send only speech (like Neo Attendee) are not affected.
- Output is lower-case words without punctuation or digits for the Vietnamese presets
  (their vocabulary is upper-case; `lowercase = true` converts it).
- The model itself can skip a short, unclear sentence when other speech follows it closely.
  Seen with Gipformer 1.5 on test clips spliced back to back: the same sentence alone is
  recognised, followed by another clip it is dropped, with greedy and beam search, in the
  server and in sherpa-onnx's Python API alike.
- Streaming (WebSocket) recognition is not provided; use sherpa-onnx's own
  `sherpa-onnx-online-websocket-server` for live captions.

## Model licenses

This server is MIT-licensed. **Model weights are not part of this repository and keep their own
licenses**, which you must check for your use:

| Preset | Weights | License |
|---|---|---|
| `gipformer-1.5` (default) | [g-group-ai-lab/gipformer1.5-68M-rnnt](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) | **CC BY-NC 4.0, non-commercial** |
| `vietasr-68m` | [zzasdf/viet_iter3_pseudo_label](https://huggingface.co/zzasdf/viet_iter3_pseudo_label) | Apache-2.0 |
| `zipformer-vi-30m` | [hynt/Zipformer-30M-RNNT-6000h](https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h) | **CC BY-NC-ND 4.0, non-commercial, no derivatives** |
| Silero VAD | [sherpa-onnx release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) | MIT |
| Diarization: pyannote segmentation 3.0 | [csukuangfj/sherpa-onnx-pyannote-segmentation-3-0](https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0) | MIT |
| Diarization: 3D-Speaker CAM++ zh_en advanced | [sherpa-onnx release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models), [ModelScope](https://modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced) | Apache-2.0 |

For commercial use, either obtain a license from the model's authors or switch the default to an
Apache-2.0 model (`--default-model vietasr-68m --config config.example.toml`).

## Development

```sh
pre-commit install            # cargo fmt, clippy and the commitizen commit-msg check
cargo test                    # unit tests, no models needed (ffmpeg tests skip if absent)
cargo deny check && cargo machete
```

- Commits and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/).
- Features go through [Spec Kit](https://github.com/github/spec-kit): see `specs/` and
  `.specify/memory/constitution.md`.
- Behind a TLS-intercepting proxy, `sherpa-onnx-sys` cannot download its static libraries; put
  the release archive in a folder and set `SHERPA_ONNX_ARCHIVE_DIR` to it.

## License

[MIT](LICENSE)
