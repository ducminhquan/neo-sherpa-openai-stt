# Research: Speaker diarization

Measured 2026-12-19 on synthetic Vietnamese conversations: 10 × ~3 min, 2–6 speakers, built
from the VIVOS test set (19 speakers), with turn gaps of −0.4…0.8 s (overlaps included),
per-speaker gain differences and light noise. sherpa-onnx 2.0.4 Python, 4 vCPU, one thread per
process, `pyannote.metrics` DER with no collar. The reference marks the silence inside each
VIVOS clip as speech, which inflates "missed speech" (~21%) for every system, so speaker
**confusion** is the number to compare.

## Decision: pyannote segmentation 3.0 + 3D-Speaker CAM++ zh_en advanced

| Segmentation | Embedding | Speakers | Confusion | RTF |
|---|---|---|---|---|
| pyannote-3.0 int8 | CAM++ zh_en advanced (3D-Speaker) | known | 7.3% | 0.12 |
| pyannote-3.0 fp32 | CAM++ zh_en advanced | known | 6.8% | 0.13 |
| pyannote-3.0 int8 | TitaNet small (NeMo) | known | 7.8% | 0.11 |
| reverb-diarization-v1 | CAM++ zh_en advanced | known | 11.0% | 0.14 |
| pyannote-3.0 int8 | CAM++ zh_en advanced | threshold 0.5 / 0.6 / 0.7 / 0.85 | 16.1 / 9.5 / 9.9 / 18.4% | 0.12 |

WeSpeaker ResNet34 and 3D-Speaker ERes2Net gave similar DER at 2–2.5× the cost; ERes2Net-v2
was too slow (> 0.5 RTF). Four threads per diarization only took RTF from 0.12 to 0.09, so
parallelism across requests is the better use of cores.

- **Rationale**: best accuracy/cost among open-license models; both run in sherpa-onnx, which
  the server already links, and the Rust crate exposes `OfflineSpeakerDiarization`.
- **Licenses**: segmentation 3.0 MIT (CNRS); CAM++ Apache-2.0 (3D-Speaker / ModelScope).
- **Alternatives rejected**: pyannote community-1 (needs PyTorch and a gated Hugging Face
  token); NVIDIA Sortformer (max 4 speakers, English-trained, GPU-oriented, NVIDIA Open Model
  License); Rev reverb-diarization (non-production license); DiariZen (non-commercial).

## Decision: int8 segmentation, threshold 0.6

int8 vs fp32 differs by 0.5 points of confusion and fp32 is ~5× larger; keep int8 default,
configurable. 0.6 gave the lowest DER without a known count; 0.7 guessed the number of speakers
slightly better. Operators can tune it after testing real rooms.

## Decision: turns cover the whole timeline

Spec 001 measured that dropping non-speech found by VAD loses ~15 WER points. Diarization also
leaves gaps, so gaps are split at their middle and given to the neighbouring turns; overlaps go
to the earlier speaker. Every sample is transcribed once.

## Decision: separate diarizer per worker thread

`OfflineSpeakerDiarization::set_config` changes shared state (needed for `num_speakers` per
request). Giving each worker its own instance avoids races without locks.
