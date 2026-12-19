# Quickstart: check diarization

1. `cargo run --release` (default config downloads the diarization models into
   `models/diarization/`).
2. Two-speaker file:
   `curl -s -F file=@meeting.wav -F response_format=diarized_json http://localhost:8000/v1/audio/transcriptions | jq '.segments[] | [.speaker, .start, .text]'`
   → speakers alternate with the voices.
3. Same with `-F num_speakers=2` → at most labels A and B.
4. `-F num_speakers=0` → 400 with `"param": "num_speakers"`.
5. Start with `[diarization] enabled = false` → `diarized_json` gives 400, `json` still works.
6. `cargo test -- --ignored diarized` runs the end-to-end check with real models.
