//! Render a transcription in the OpenAI `response_format`s.

use serde::Serialize;
use serde_json::json;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseFormat {
    Json,
    Text,
    VerboseJson,
    Srt,
    Vtt,
    /// OpenAI's `gpt-4o-transcribe-diarize` shape, with a speaker per segment.
    DiarizedJson,
}

impl ResponseFormat {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim() {
            "" | "json" => Self::Json,
            "text" => Self::Text,
            "verbose_json" => Self::VerboseJson,
            "srt" => Self::Srt,
            "vtt" => Self::Vtt,
            "diarized_json" => Self::DiarizedJson,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SegmentText {
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// Speaker label (`A`, `B`, …) when the audio was diarized.
    pub speaker: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    pub duration: f64,
    pub language: String,
    pub segments: Vec<SegmentText>,
    /// The voice behind each speaker label, when the request asked for it.
    pub voices: Option<Vec<LabelledVoice>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LabelledVoice {
    pub label: String,
    pub seconds: f64,
    pub vector: Vec<f32>,
}

impl Transcript {
    pub fn text(&self) -> String {
        self.segments
            .iter()
            .map(|s| s.text.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// (content type, body)
pub fn render(t: &Transcript, format: ResponseFormat) -> (&'static str, String) {
    match format {
        ResponseFormat::Json => ("application/json", json!({ "text": t.text() }).to_string()),
        ResponseFormat::Text => ("text/plain; charset=utf-8", t.text()),
        ResponseFormat::VerboseJson => {
            let segments: Vec<_> = spoken(t)
                .enumerate()
                .map(|(i, s)| {
                    json!({
                        "id": i,
                        "seek": 0,
                        "start": round3(s.start),
                        "end": round3(s.end),
                        "text": s.text.trim(),
                        "tokens": [],
                        "temperature": 0.0,
                        "avg_logprob": 0.0,
                        "compression_ratio": 0.0,
                        "no_speech_prob": 0.0,
                    })
                })
                .collect();
            let body = json!({
                "task": "transcribe",
                "language": t.language,
                "duration": round3(t.duration),
                "text": t.text(),
                "segments": segments,
            });
            ("application/json", body.to_string())
        }
        ResponseFormat::DiarizedJson => {
            let segments: Vec<_> = spoken(t)
                .enumerate()
                .map(|(i, s)| {
                    json!({
                        "type": "transcript.text.segment",
                        "id": format!("seg_{i}"),
                        "start": round3(s.start),
                        "end": round3(s.end),
                        "text": s.text.trim(),
                        "speaker": s.speaker.as_deref().unwrap_or("A"),
                    })
                })
                .collect();
            let mut body = json!({
                "task": "transcribe",
                "duration": round3(t.duration),
                "text": t.text(),
                "segments": segments,
                "usage": { "type": "duration", "seconds": t.duration.ceil() as u64 },
            });
            if let Some(voices) = &t.voices {
                body["speaker_embeddings"] = voices
                    .iter()
                    .filter(|v| spoken(t).any(|s| s.speaker.as_ref() == Some(&v.label)))
                    .map(|v| {
                        let vector: Vec<_> = v.vector.iter().map(|x| round4(*x)).collect();
                        let voice = json!({ "seconds": round3(v.seconds), "embedding": vector });
                        (v.label.clone(), voice)
                    })
                    .collect::<serde_json::Map<_, _>>()
                    .into();
            }
            ("application/json", body.to_string())
        }
        ResponseFormat::Srt => {
            let mut out = String::new();
            for (i, s) in spoken(t).enumerate() {
                out.push_str(&format!(
                    "{}\n{} --> {}\n{}\n\n",
                    i + 1,
                    timestamp(s.start, ','),
                    timestamp(s.end, ','),
                    s.text.trim()
                ));
            }
            ("text/plain; charset=utf-8", out)
        }
        ResponseFormat::Vtt => {
            let mut out = String::from("WEBVTT\n\n");
            for s in spoken(t) {
                out.push_str(&format!(
                    "{} --> {}\n{}\n\n",
                    timestamp(s.start, '.'),
                    timestamp(s.end, '.'),
                    s.text.trim()
                ));
            }
            ("text/vtt; charset=utf-8", out)
        }
    }
}

fn spoken(t: &Transcript) -> impl Iterator<Item = &SegmentText> {
    t.segments.iter().filter(|s| !s.text.trim().is_empty())
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// Four decimals keep the cosine of two unit vectors to about 0.0001.
fn round4(x: f32) -> f64 {
    (f64::from(x) * 10_000.0).round() / 10_000.0
}

fn timestamp(seconds: f64, sep: char) -> String {
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{sep}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Transcript {
        Transcript {
            duration: 75.5,
            language: "vi".into(),
            segments: vec![
                SegmentText {
                    start: 0.25,
                    end: 2.0,
                    text: "xin chào".into(),
                    speaker: Some("A".into()),
                },
                SegmentText {
                    start: 3.0,
                    end: 3.5,
                    text: "  ".into(),
                    speaker: Some("B".into()),
                },
                SegmentText {
                    start: 61.0,
                    end: 75.5004,
                    text: "các bạn".into(),
                    speaker: Some("B".into()),
                },
            ],
            voices: None,
        }
    }

    #[test]
    fn formats_parse() {
        assert_eq!(ResponseFormat::parse(""), Some(ResponseFormat::Json));
        assert_eq!(
            ResponseFormat::parse("verbose_json"),
            Some(ResponseFormat::VerboseJson)
        );
        assert_eq!(ResponseFormat::parse("xml"), None);
    }

    #[test]
    fn json_and_text_join_non_empty_segments() {
        let (ct, body) = render(&sample(), ResponseFormat::Json);
        assert_eq!(ct, "application/json");
        assert_eq!(body, r#"{"text":"xin chào các bạn"}"#);
        assert_eq!(
            render(&sample(), ResponseFormat::Text).1,
            "xin chào các bạn"
        );
    }

    #[test]
    fn verbose_json_has_openai_fields() {
        let v: serde_json::Value =
            serde_json::from_str(&render(&sample(), ResponseFormat::VerboseJson).1).unwrap();
        assert_eq!(v["task"], "transcribe");
        assert_eq!(v["language"], "vi");
        assert_eq!(v["duration"], 75.5);
        assert_eq!(v["segments"].as_array().unwrap().len(), 2);
        assert_eq!(v["segments"][1]["id"], 1);
        assert_eq!(v["segments"][1]["end"], 75.5);
    }

    #[test]
    fn voices_without_words_are_left_out() {
        let voice = |label: &str| LabelledVoice {
            label: label.into(),
            seconds: 1.0,
            vector: vec![1.0],
        };
        let mut t = sample();
        t.voices = Some(vec![voice("A"), voice("B"), voice("C")]);
        t.segments[2].speaker = Some("A".into()); // B now has only a blank segment
        let v: serde_json::Value =
            serde_json::from_str(&render(&t, ResponseFormat::DiarizedJson).1).unwrap();
        let labels: Vec<_> = v["speaker_embeddings"]
            .as_object()
            .unwrap()
            .keys()
            .collect();
        assert_eq!(labels, ["A"]);
    }

    #[test]
    fn diarized_json_has_openai_fields() {
        assert_eq!(
            ResponseFormat::parse("diarized_json"),
            Some(ResponseFormat::DiarizedJson)
        );
        let v: serde_json::Value =
            serde_json::from_str(&render(&sample(), ResponseFormat::DiarizedJson).1).unwrap();
        assert_eq!(v["task"], "transcribe");
        assert_eq!(v["duration"], 75.5);
        assert_eq!(v["text"], "xin chào các bạn");
        assert_eq!(v["usage"], json!({ "type": "duration", "seconds": 76 }));
        let segs = v["segments"].as_array().unwrap();
        assert_eq!(segs.len(), 2, "empty segments are left out");
        assert_eq!(
            segs[1],
            json!({
                "type": "transcript.text.segment",
                "id": "seg_1",
                "start": 61.0,
                "end": 75.5,
                "text": "các bạn",
                "speaker": "B",
            })
        );
    }

    #[test]
    fn srt_and_vtt_timestamps() {
        let srt = render(&sample(), ResponseFormat::Srt).1;
        assert!(srt.starts_with("1\n00:00:00,250 --> 00:00:02,000\nxin chào\n\n2\n00:01:01,000"));
        let vtt = render(&sample(), ResponseFormat::Vtt).1;
        assert!(vtt.starts_with("WEBVTT\n\n00:00:00.250 --> 00:00:02.000\nxin chào"));
    }

    #[test]
    fn empty_transcript() {
        let t = Transcript {
            duration: 0.0,
            language: String::new(),
            segments: vec![],
            voices: None,
        };
        assert_eq!(render(&t, ResponseFormat::Json).1, r#"{"text":""}"#);
        assert_eq!(render(&t, ResponseFormat::Srt).1, "");
    }
}
