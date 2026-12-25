//! HTTP layer: OpenAI-compatible routes, auth, limits and errors.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::extract::{DefaultBodyLimit, Multipart, Path, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use tokio::sync::Semaphore;

use crate::audio::AudioError;
use crate::format::{ResponseFormat, render};
use crate::pipeline::{Backend, Options, TranscribeError};

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub id: String,
    pub aliases: Vec<String>,
    pub license: Option<String>,
}

pub struct Limits {
    pub api_key: Option<String>,
    pub max_upload_bytes: usize,
    pub max_concurrent_requests: usize,
    pub max_queued_requests: usize,
}

pub struct AppState {
    backend: Arc<dyn Backend>,
    models: Vec<ModelInfo>,
    names: HashMap<String, String>,
    default_model: String,
    api_key: Option<String>,
    max_upload_bytes: usize,
    slots: Semaphore,
    max_in_system: usize,
    in_system: AtomicUsize,
}

impl AppState {
    pub fn new(
        backend: Arc<dyn Backend>,
        models: Vec<ModelInfo>,
        default_model: String,
        limits: Limits,
    ) -> Self {
        let names = models
            .iter()
            .flat_map(|m| {
                std::iter::once(&m.id)
                    .chain(&m.aliases)
                    .map(|n| (n.clone(), m.id.clone()))
            })
            .collect();
        Self {
            backend,
            models,
            names,
            default_model,
            api_key: limits.api_key.filter(|k| !k.is_empty()),
            max_upload_bytes: limits.max_upload_bytes,
            slots: Semaphore::new(limits.max_concurrent_requests),
            max_in_system: limits.max_concurrent_requests + limits.max_queued_requests,
            in_system: AtomicUsize::new(0),
        }
    }

    /// Known ids and aliases map to their model; anything else uses the default model,
    /// so clients that hard-code OpenAI model names keep working.
    fn resolve_model(&self, requested: Option<&str>) -> &str {
        requested
            .and_then(|n| self.names.get(n.trim()))
            .map(String::as_str)
            .unwrap_or(&self.default_model)
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    // Multipart framing adds a little to the file size.
    let body_limit = state.max_upload_bytes.saturating_add(1 << 20);
    let v1 = Router::new()
        .route(
            "/v1/audio/transcriptions",
            post(transcribe).layer(DefaultBodyLimit::max(body_limit)),
        )
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(get_model))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            require_api_key,
        ));
    Router::new()
        .merge(v1)
        .route("/health", get(|| async { Json(json!({ "status": "ok" })) }))
        .with_state(state)
}

#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    message: String,
    param: Option<&'static str>,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            param: None,
        }
    }
    fn param(mut self, p: &'static str) -> Self {
        self.param = Some(p);
        self
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.status.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        };
        let body = Json(json!({
            "error": {
                "message": self.message,
                "type": kind,
                "param": self.param,
                "code": null,
            }
        }));
        let mut resp = (self.status, body).into_response();
        if self.status == StatusCode::SERVICE_UNAVAILABLE {
            resp.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
        }
        resp
    }
}

async fn require_api_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    req: Request,
    next: Next,
) -> Response {
    if let Some(expected) = &state.api_key {
        let given = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .unwrap_or("");
        if !constant_time_eq(given.trim().as_bytes(), expected.as_bytes()) {
            return ApiError::new(StatusCode::UNAUTHORIZED, "Incorrect API key provided.")
                .into_response();
        }
    }
    next.run(req).await
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Counts a request as "in the system" (running or waiting) for its whole life.
struct InSystem<'a>(&'a AtomicUsize);
impl Drop for InSystem<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

async fn transcribe(
    State(state): State<Arc<AppState>>,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    // Refuse before reading the upload, so an overload cannot buffer many large bodies.
    if state.in_system.fetch_add(1, Ordering::SeqCst) >= state.max_in_system {
        state.in_system.fetch_sub(1, Ordering::SeqCst);
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "The server is overloaded. Please retry shortly.",
        ));
    }
    let _in_system = InSystem(&state.in_system);
    let form = read_form(multipart, state.max_upload_bytes).await?;
    let format = match form.response_format.as_deref() {
        None => ResponseFormat::Json,
        Some(f) => ResponseFormat::parse(f).ok_or_else(|| {
            ApiError::new(
                StatusCode::BAD_REQUEST,
                format!(
                    "Unsupported response_format {f:?}: use json, text, verbose_json, srt, vtt or diarized_json."
                ),
            )
            .param("response_format")
        })?,
    };
    let diarize = format == ResponseFormat::DiarizedJson;
    if diarize && !state.backend.can_diarize() {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "Speaker diarization is disabled on this server: use another response_format.",
        )
        .param("response_format"));
    }
    let num_speakers = match form.num_speakers.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(n) => Some(
            n.parse::<u32>()
                .ok()
                .filter(|n| (1..=MAX_SPEAKERS).contains(n))
                .ok_or_else(|| {
                    ApiError::new(
                        StatusCode::BAD_REQUEST,
                        format!("num_speakers must be a whole number from 1 to {MAX_SPEAKERS}."),
                    )
                    .param("num_speakers")
                })?,
        ),
    };
    let options = Options {
        diarize,
        num_speakers,
        voices: diarize && form.speaker_embeddings,
        prompt: form.prompt,
    };
    let model = state.resolve_model(form.model.as_deref()).to_string();
    let _slot =
        state.slots.acquire().await.map_err(|_| {
            ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "Server is shutting down.")
        })?;

    let started = std::time::Instant::now();
    let transcript = state
        .backend
        .transcribe(&model, form.file, options)
        .await
        .map_err(|e| match e {
            TranscribeError::Audio(AudioError::Undecodable(m)) => ApiError::new(
                StatusCode::BAD_REQUEST,
                format!("Could not decode the audio file: {m}"),
            )
            .param("file"),
            other => {
                tracing::error!(error = %other, "transcription failed");
                ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "Transcription failed.")
            }
        })?;
    tracing::info!(
        model,
        diarize,
        audio_s = transcript.duration,
        segments = transcript.segments.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "transcribed"
    );
    let (content_type, body) = render(&transcript, format);
    Ok(([(header::CONTENT_TYPE, content_type)], body).into_response())
}

/// Largest `num_speakers` accepted.
const MAX_SPEAKERS: u32 = 32;

struct Form {
    file: Vec<u8>,
    model: Option<String>,
    response_format: Option<String>,
    num_speakers: Option<String>,
    speaker_embeddings: bool,
    prompt: Option<String>,
}

async fn read_form(mut multipart: Multipart, max_bytes: usize) -> Result<Form, ApiError> {
    let too_large = || {
        ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("The file exceeds the {} MB limit.", max_bytes / (1 << 20)),
        )
        .param("file")
    };
    let bad = |e: axum::extract::multipart::MultipartError| {
        if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
            too_large()
        } else {
            ApiError::new(
                StatusCode::BAD_REQUEST,
                format!("Invalid multipart body: {e}"),
            )
        }
    };
    let mut file = None;
    let mut model = None;
    let mut response_format = None;
    let mut num_speakers = None;
    let mut speaker_embeddings = false;
    let mut prompt = None;
    while let Some(mut field) = multipart.next_field().await.map_err(bad)? {
        match field.name().unwrap_or("") {
            "file" => {
                let mut buf = Vec::new();
                while let Some(chunk) = field.chunk().await.map_err(bad)? {
                    if buf.len() + chunk.len() > max_bytes {
                        return Err(too_large());
                    }
                    buf.extend_from_slice(&chunk);
                }
                file = Some(buf);
            }
            "model" => model = Some(field.text().await.map_err(bad)?),
            "response_format" => response_format = Some(field.text().await.map_err(bad)?),
            // Extension: the known number of speakers for diarized_json.
            "num_speakers" => num_speakers = Some(field.text().await.map_err(bad)?),
            // OpenAI's list of extra parts of the answer. Extension: the voice of each speaker
            // label. The parts OpenAI defines ("logprobs") are accepted, unused.
            "include[]" | "include" => {
                speaker_embeddings |=
                    field.text().await.map_err(bad)?.trim() == "speaker_embeddings";
            }
            // Key words to favour, for models that can.
            "prompt" => prompt = Some(field.text().await.map_err(bad)?),
            // language, temperature, timestamp_granularities[], chunking_strategy,
            // known_speaker_names[], known_speaker_references[], ...: accepted, unused.
            _ => while field.chunk().await.map_err(bad)?.is_some() {},
        }
    }
    let file = file.ok_or_else(|| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "Missing required parameter: 'file'.",
        )
        .param("file")
    })?;
    Ok(Form {
        file,
        model,
        response_format: response_format.filter(|f| !f.trim().is_empty()),
        num_speakers,
        speaker_embeddings,
        prompt: prompt.filter(|p| !p.trim().is_empty()),
    })
}

fn model_json(m: &ModelInfo) -> serde_json::Value {
    json!({
        "id": m.id,
        "object": "model",
        "created": 0,
        "owned_by": "neo-sherpa-openai-stt",
        "license": m.license,
    })
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let data: Vec<_> = state.models.iter().map(model_json).collect();
    Json(json!({ "object": "list", "data": data }))
}

async fn get_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state
        .models
        .iter()
        .find(|m| m.id == id)
        .map(|m| Json(model_json(m)))
        .ok_or_else(|| {
            ApiError::new(
                StatusCode::NOT_FOUND,
                format!("The model '{id}' does not exist."),
            )
            .param("model")
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{LabelledVoice, SegmentText, Transcript};
    use crate::pipeline::BoxFuture;
    use crate::pipeline::Options;
    use axum::body::Body;
    use http_body_util::BodyExt;
    use std::sync::Mutex;
    use std::time::Duration;
    use tower::ServiceExt;

    /// Echoes the model id and file size; "BAD" bytes are undecodable.
    #[derive(Default)]
    struct FakeBackend {
        delay: Duration,
        calls: Mutex<Vec<String>>,
        options: Mutex<Vec<Options>>,
        no_diarization: bool,
    }

    impl Backend for FakeBackend {
        fn transcribe<'a>(
            &'a self,
            model: &'a str,
            audio: Vec<u8>,
            options: Options,
        ) -> BoxFuture<'a, Result<Transcript, TranscribeError>> {
            Box::pin(async move {
                tokio::time::sleep(self.delay).await;
                self.calls.lock().unwrap().push(model.to_string());
                self.options.lock().unwrap().push(options.clone());
                if audio == b"BAD" {
                    return Err(AudioError::Undecodable("Invalid data".into()).into());
                }
                Ok(Transcript {
                    duration: 2.0,
                    language: "vi".into(),
                    segments: vec![SegmentText {
                        start: 0.0,
                        end: 2.0,
                        text: format!("{model} {}", audio.len()),
                        speaker: options.diarize.then(|| "A".to_string()),
                    }],
                    voices: options.voices.then(|| {
                        vec![LabelledVoice {
                            label: "A".into(),
                            seconds: 1.5,
                            vector: vec![0.6, -0.8],
                        }]
                    }),
                })
            })
        }

        fn can_diarize(&self) -> bool {
            !self.no_diarization
        }
    }

    fn app_with(backend: Arc<FakeBackend>, limits: Limits) -> Router {
        let models = vec![
            ModelInfo {
                id: "a".into(),
                aliases: vec!["whisper-1".into()],
                license: Some("MIT".into()),
            },
            ModelInfo {
                id: "b".into(),
                aliases: vec![],
                license: None,
            },
        ];
        router(Arc::new(AppState::new(backend, models, "a".into(), limits)))
    }

    fn limits() -> Limits {
        Limits {
            api_key: None,
            max_upload_bytes: 1000,
            max_concurrent_requests: 2,
            max_queued_requests: 1,
        }
    }

    fn multipart(fields: &[(&str, &[u8])]) -> Request<Body> {
        let boundary = "XyZbOuNdArY";
        let mut body = Vec::new();
        for (name, value) in fields {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            if *name == "file" {
                body.extend_from_slice(
                    b"Content-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\nContent-Type: audio/mpeg\r\n\r\n",
                );
            } else {
                body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
                );
            }
            body.extend_from_slice(value);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        Request::post("/v1/audio/transcriptions")
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .unwrap()
    }

    async fn send(app: Router, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
        let resp = app.oneshot(req).await.unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        (status, headers, String::from_utf8(body.to_vec()).unwrap())
    }

    #[tokio::test]
    async fn json_transcription_with_known_model_and_ignored_params() {
        let app = app_with(Arc::default(), limits());
        let req = multipart(&[
            ("file", b"12345"),
            ("model", b"b"),
            ("language", b"vi"),
            ("temperature", b"0.2"),
            ("timestamp_granularities[]", b"segment"),
        ]);
        let (status, _, body) = send(app, req).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, r#"{"text":"b 5"}"#);
    }

    #[tokio::test]
    async fn alias_and_unknown_models_resolve() {
        let backend = Arc::new(FakeBackend::default());
        let app = app_with(backend.clone(), limits());
        for name in ["whisper-1", "gpt-4o-transcribe", ""] {
            let (status, _, _) = send(
                app.clone(),
                multipart(&[("file", b"x"), ("model", name.as_bytes())]),
            )
            .await;
            assert_eq!(status, StatusCode::OK);
        }
        assert_eq!(*backend.calls.lock().unwrap(), vec!["a", "a", "a"]);
    }

    #[tokio::test]
    async fn text_and_srt_formats() {
        let app = app_with(Arc::default(), limits());
        let (_, headers, body) = send(
            app.clone(),
            multipart(&[("file", b"x"), ("response_format", b"text")]),
        )
        .await;
        assert_eq!(body, "a 1");
        assert!(
            headers[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with("text/plain")
        );
        let (_, _, body) = send(
            app,
            multipart(&[("file", b"x"), ("response_format", b"srt")]),
        )
        .await;
        assert!(body.starts_with("1\n00:00:00,000 --> 00:00:02,000\na 1"));
    }

    #[tokio::test]
    async fn diarized_json_passes_options_and_ignores_openai_only_fields() {
        let backend = Arc::new(FakeBackend::default());
        let app = app_with(backend.clone(), limits());
        let (status, _, body) = send(
            app.clone(),
            multipart(&[
                ("file", b"xy"),
                ("model", b"gpt-4o-transcribe-diarize"),
                ("response_format", b"diarized_json"),
                ("chunking_strategy", b"auto"),
                ("known_speaker_names[]", b"agent"),
                ("num_speakers", b" 3 "),
            ]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["segments"][0]["speaker"], "A");
        assert_eq!(v["segments"][0]["type"], "transcript.text.segment");
        // Plain json neither diarizes nor needs a speaker count.
        send(app, multipart(&[("file", b"x")])).await;
        assert_eq!(
            *backend.options.lock().unwrap(),
            vec![
                Options {
                    diarize: true,
                    num_speakers: Some(3),
                    ..Options::default()
                },
                Options::default()
            ]
        );
    }

    #[tokio::test]
    async fn speaker_embeddings_come_only_with_diarized_json_and_on_request() {
        let app = app_with(Arc::new(FakeBackend::default()), limits());
        for (format, include, expected) in [
            ("diarized_json", "speaker_embeddings", true),
            ("diarized_json", "logprobs", false),
            ("json", "speaker_embeddings", false),
        ] {
            let req = multipart(&[
                ("file", b"x"),
                ("response_format", format.as_bytes()),
                ("include[]", include.as_bytes()),
            ]);
            let (status, _, body) = send(app.clone(), req).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let v: serde_json::Value = serde_json::from_str(&body).unwrap();
            let voice = json!({ "A": { "seconds": 1.5, "embedding": [0.6, -0.8] } });
            let got = v.get("speaker_embeddings");
            assert_eq!(got, expected.then_some(&voice), "{format} {include}");
        }
    }

    #[tokio::test]
    async fn prompt_reaches_the_backend_unless_blank() {
        let backend = Arc::new(FakeBackend::default());
        let app = app_with(backend.clone(), limits());
        for prompt in ["RSA, API", "  "] {
            let req = multipart(&[("file", b"x"), ("prompt", prompt.as_bytes())]);
            assert_eq!(send(app.clone(), req).await.0, StatusCode::OK);
        }
        let options = backend.options.lock().unwrap();
        assert_eq!(options[0].prompt.as_deref(), Some("RSA, API"));
        assert_eq!(options[1].prompt, None);
    }

    #[tokio::test]
    async fn bad_num_speakers_and_disabled_diarization_are_400() {
        let app = app_with(Arc::default(), limits());
        for n in [&b"0"[..], b"33", b"two", b"-1", b"2.5"] {
            let (status, _, body) = send(
                app.clone(),
                multipart(&[
                    ("file", b"x"),
                    ("response_format", b"diarized_json"),
                    ("num_speakers", n),
                ]),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            let v: serde_json::Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["error"]["param"], "num_speakers");
        }
        let off = Arc::new(FakeBackend {
            no_diarization: true,
            ..Default::default()
        });
        let app = app_with(off.clone(), limits());
        let (status, _, body) = send(
            app.clone(),
            multipart(&[("file", b"x"), ("response_format", b"diarized_json")]),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["param"], "response_format");
        let (status, _, _) = send(app, multipart(&[("file", b"x")])).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(off.calls.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn bad_requests() {
        let app = app_with(Arc::default(), limits());
        let (status, _, body) = send(app.clone(), multipart(&[("model", b"a")])).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["param"], "file");
        assert_eq!(v["error"]["type"], "invalid_request_error");

        let (status, _, _) = send(
            app.clone(),
            multipart(&[("file", b"x"), ("response_format", b"xml")]),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let (status, _, body) = send(app, multipart(&[("file", b"BAD")])).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body.contains("Could not decode"));
    }

    #[tokio::test]
    async fn large_upload_is_413() {
        let app = app_with(Arc::default(), limits());
        let big = vec![0u8; 1001];
        let (status, _, _) = send(app, multipart(&[("file", &big)])).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn api_key_is_enforced() {
        let mut l = limits();
        l.api_key = Some("s3cret".into());
        let app = app_with(Arc::default(), l);
        let (status, _, _) = send(app.clone(), multipart(&[("file", b"x")])).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        let mut req = multipart(&[("file", b"x")]);
        req.headers_mut().insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer s3cret"),
        );
        let (status, _, _) = send(app.clone(), req).await;
        assert_eq!(status, StatusCode::OK);

        let req = Request::get("/v1/models").body(Body::empty()).unwrap();
        assert_eq!(send(app.clone(), req).await.0, StatusCode::UNAUTHORIZED);
        let req = Request::get("/health").body(Body::empty()).unwrap();
        assert_eq!(send(app, req).await.0, StatusCode::OK);
    }

    #[tokio::test]
    async fn overload_returns_503_with_retry_after() {
        let backend = Arc::new(FakeBackend {
            delay: Duration::from_millis(300),
            ..Default::default()
        });
        // 2 running + 1 queued fit; the 4th and 5th are refused.
        let app = app_with(backend, limits());
        let tasks: Vec<_> = (0..5)
            .map(|_| {
                let app = app.clone();
                tokio::spawn(async move { send(app, multipart(&[("file", b"x")])).await })
            })
            .collect();
        let mut ok = 0;
        let mut busy = 0;
        for t in tasks {
            let (status, headers, _) = t.await.unwrap();
            match status {
                StatusCode::OK => ok += 1,
                StatusCode::SERVICE_UNAVAILABLE => {
                    assert_eq!(headers[header::RETRY_AFTER], "1");
                    busy += 1
                }
                s => panic!("unexpected {s}"),
            }
        }
        assert_eq!((ok, busy), (3, 2));
    }

    #[tokio::test]
    async fn models_endpoints() {
        let app = app_with(Arc::default(), limits());
        let (status, _, body) = send(
            app.clone(),
            Request::get("/v1/models").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["id"], "a");
        assert_eq!(v["data"][0]["license"], "MIT");
        let (status, _, _) = send(
            app.clone(),
            Request::get("/v1/models/b").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _, _) = send(
            app,
            Request::get("/v1/models/zzz").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }
}
