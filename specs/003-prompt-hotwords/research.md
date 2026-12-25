# Research: key words in `prompt`

Test set: [vi-asr-tech-test](https://huggingface.co/datasets/g-group-ai-lab/vi-asr-tech-test), 508
clips, 30 minutes of Vietnamese tech talk. A *term* is a run of up to three words that are not
Vietnamese syllables (784 occurrences, 655 different). Each clip gets its own terms plus random
others up to the list size. "Not said" counts listed terms that appear although nobody said them.
Model: Gipformer 1.5 int8.

## R1. Does biasing help, and how strong should it be?

sherpa-onnx biases transducers during `modified_beam_search`. 30 terms per clip, all clips:

| Decoding | Score | WER | WER on Vietnamese words | Terms found | Not said |
|---|---|---|---|---|---|
| greedy (before) | - | 28.2% | 22.6% | 32.3% | 1 |
| beam 8, no list | - | 27.7% | 22.5% | 34.1% | 1 |
| beam 4 | 1.5 | 24.8% | 21.5% | 49.4% | 3 |
| beam 8 | 2 | 23.3% | 20.9% | 57.4% | 4 |
| beam 8 | 3 | 22.9% | 20.9% | 61.2% | 7 |
| beam 8 | 5 | 23.5% | 21.9% | 63.9% | 12 |
| **beam 16** | **3** | **21.4%** | **20.4%** | **67.3%** | 10 |
| beam 12 | 4 | 22.1% | 20.8% | 67.9% | 19 |

60 terms per clip, every second clip:

| List | Score | WER | Terms found | Not said |
|---|---|---|---|---|
| terms said + others | 3 | 22.0% | 65.7% | 18 |
| terms said + others | 4 | 22.0% | 70.6% | 25 |
| only terms that were not said | 3 | 28.5% | - | 28 |
| only terms that were not said | 2 | 28.3% | - | 15 |

**Decision**: beam 16, score 3. A long useless list costs well under a point.

## R2. How to turn a term into tokens

sherpa-onnx can do it from a `bpe.vocab` file, which none of the preset models publish, and its
encoder drops the *whole* list when one term has an unknown character. sherpa-onnx 2.0.4 also takes
phrases that are already tokens ("▁MA P P I NG").

**Decision**: split terms in the server with the usual unigram (Viterbi) search over `tokens.txt`.
That file has no probabilities, but sentencepiece writes it in order of falling probability. A cost
that grows linearly with the position finds 60.3% of the terms against 61.2% with the real
probabilities (beam 8, score 3).

**Rejected**: offering the 3 or 5 likeliest splits of each term instead of one: no gain (67.3% and
67.0% against 67.3%). Treating the vocabulary as BPE merges: 38.5%.

## R3. Over HTTP, MP3 upload as Neo Attendee sends

Every fourth clip, 40 terms, 4 vCPU:

| Server | WER | Terms found | Median, 1 client | Speed, 16 clients |
|---|---|---|---|---|
| 0.2.0 (greedy) | 29.5% | 33.7% | 0.14 s | 86× |
| 0.3.0, no `prompt` | 29.3% | 38.0% | 0.17 s | 64× |
| 0.3.0, 40 terms | 22.7% | 69.5% | 0.16 s | 66× |

Peak memory is unchanged (0.5 GB).
