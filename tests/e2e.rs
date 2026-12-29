//! End-to-end test against real models. Not run by default:
//!
//! ```sh
//! NEO_STT_E2E_MODELS_DIR=/path/to/models cargo test --release -- --ignored
//! ```
//!
//! The directory must hold (or be allowed to download) the default Gipformer 1.5 files and
//! `silero_vad.onnx` and the diarization models under `diarization/`. The test speech is
//! the first sample of sherpa-onnx's Vietnamese test set.

use std::process::{Child, Command};
use std::time::{Duration, Instant};

const SAMPLE_URL: &str = "https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-vi-2025-04-20/resolve/main/test_wavs/0.wav";

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
    }
}

#[tokio::test]
#[ignore = "needs model files; set NEO_STT_E2E_MODELS_DIR"]
async fn transcribes_real_speech() {
    let models = std::env::var("NEO_STT_E2E_MODELS_DIR").unwrap_or_else(|_| "models".into());
    let port = 18_000 + (std::process::id() % 1000) as u16;
    let _server = Server(
        Command::new(env!("CARGO_BIN_EXE_neo-sherpa-openai-stt"))
            .args(["--models-dir", &models, "--port", &port.to_string()])
            .spawn()
            .expect("start server"),
    );
    let base = format!("http://127.0.0.1:{port}");
    let client = reqwest::Client::new();

    let started = Instant::now();
    loop {
        if let Ok(r) = client.get(format!("{base}/health")).send().await {
            if r.status().is_success() {
                break;
            }
        }
        assert!(
            started.elapsed() < Duration::from_secs(300),
            "server did not start"
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    let wav = client
        .get(SAMPLE_URL)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let form = |format: &'static str| {
        reqwest::multipart::Form::new()
            .part(
                "file",
                reqwest::multipart::Part::bytes(wav.to_vec()).file_name("0.wav"),
            )
            .text("model", "whisper-1")
            .text("response_format", format)
    };
    let resp = client
        .post(format!("{base}/v1/audio/transcriptions"))
        .multipart(form("verbose_json"))
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success(), "{}", resp.text().await.unwrap());
    let v: serde_json::Value = serde_json::from_slice(&resp.bytes().await.unwrap()).unwrap();
    let text = v["text"].as_str().unwrap();
    assert!(
        text.split_whitespace().count() >= 3,
        "transcript too short: {text:?}"
    );
    assert_eq!(
        text,
        text.to_lowercase(),
        "transcript should be lower-case: {text:?}"
    );
    assert_eq!(v["language"], "vi");
    assert!(v["duration"].as_f64().unwrap() > 1.0);

    // Speaker labels: the clip is one voice, so with num_speakers=1 every segment is "A"
    // and the text matches the plain transcript.
    let resp = client
        .post(format!("{base}/v1/audio/transcriptions"))
        .multipart(form("diarized_json").text("num_speakers", "1"))
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success(), "{}", resp.text().await.unwrap());
    let v: serde_json::Value = serde_json::from_slice(&resp.bytes().await.unwrap()).unwrap();
    let segments = v["segments"].as_array().unwrap();
    assert!(!segments.is_empty(), "{v}");
    assert!(segments.iter().all(|s| s["speaker"] == "A"), "{v}");
    assert_eq!(segments[0]["type"], "transcript.text.segment");
    assert_eq!(
        v["text"], text,
        "diarized text should match the plain transcript"
    );

    // The same person in two requests gives nearly the same voice.
    let mut voices = Vec::new();
    for _ in 0..2 {
        let resp = client
            .post(format!("{base}/v1/audio/transcriptions"))
            .multipart(form("diarized_json").text("include[]", "speaker_embeddings"))
            .send()
            .await
            .unwrap();
        assert!(resp.status().is_success(), "{}", resp.text().await.unwrap());
        let v: serde_json::Value = serde_json::from_slice(&resp.bytes().await.unwrap()).unwrap();
        let a = &v["speaker_embeddings"]["A"];
        assert!(a["seconds"].as_f64().unwrap() > 0.5, "{v}");
        let vector = a["embedding"].as_array().unwrap();
        voices.push(
            vector
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect::<Vec<_>>(),
        );
    }
    let cosine: f64 = voices[0].iter().zip(&voices[1]).map(|(a, b)| a * b).sum();
    assert!((cosine - 1.0).abs() < 0.01, "{cosine}");

    // Key words: a list, terms the model cannot spell and prose all give a transcript.
    let resp = client
        .post(format!("{base}/v1/audio/transcriptions"))
        .multipart(form("json").text(
            "prompt",
            "Kubernetes, B2B; :#@/\n Đây là một câu văn, không phải từ khoá",
        ))
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success(), "{}", resp.text().await.unwrap());
    let v: serde_json::Value = serde_json::from_slice(&resp.bytes().await.unwrap()).unwrap();
    assert!(v["text"].as_str().unwrap().split_whitespace().count() >= 3);

    // Clips too short for the encoder must not end the server.
    for samples in [1, 16, 160, 1_359, 1_362] {
        for format in ["json", "diarized_json"] {
            let part = reqwest::multipart::Part::bytes(short_wav(samples)).file_name("0.wav");
            let mut form = reqwest::multipart::Form::new()
                .part("file", part)
                .text("model", "whisper-1")
                .text("response_format", format);
            if format == "diarized_json" {
                form = form.text("include[]", "speaker_embeddings");
            }
            let resp = client
                .post(format!("{base}/v1/audio/transcriptions"))
                .multipart(form)
                .send()
                .await
                .unwrap_or_else(|e| panic!("{samples} samples, {format}: {e}"));
            assert!(resp.status().is_success(), "{samples} samples, {format}");
        }
    }
}

/// A 16 kHz mono 16-bit WAV with a quiet square wave.
fn short_wav(samples: u32) -> Vec<u8> {
    let bytes = samples * 2;
    let mut wav = Vec::new();
    wav.extend(b"RIFF");
    wav.extend((36 + bytes).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes()); // PCM
    wav.extend(1u16.to_le_bytes()); // mono
    wav.extend(16_000u32.to_le_bytes());
    wav.extend(32_000u32.to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend(bytes.to_le_bytes());
    for i in 0..samples {
        let sample: i16 = if i / 40 % 2 == 0 { 1_000 } else { -1_000 };
        wav.extend(sample.to_le_bytes());
    }
    wav
}
