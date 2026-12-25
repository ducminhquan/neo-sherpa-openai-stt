//! Server configuration: a TOML file (or the built-in default) plus environment overrides.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::hotwords::Vocab;

/// Built-in configuration used when no file is given: Gipformer 1.5 int8 (Vietnamese).
pub const DEFAULT_CONFIG: &str = include_str!("../config/default.toml");

/// Where sherpa-onnx publishes the Silero VAD model.
pub const DEFAULT_VAD_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub vad: VadConfig,
    #[serde(default)]
    pub diarization: DiarizationConfig,
    pub models: Vec<ModelConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    /// When set, every request needs `Authorization: Bearer <api_key>`.
    pub api_key: Option<String>,
    /// Directory holding one sub-directory per model id, plus the VAD model.
    pub models_dir: PathBuf,
    /// Download missing model files at start-up.
    pub download: bool,
    /// Model used when a request names no model or an unknown one. Defaults to the first model.
    pub default_model: Option<String>,
    pub max_upload_mb: u64,
    /// Audio longer than this is cut (ffmpeg `-t`). Decoded audio takes 230 MB per hour
    /// while a request runs.
    pub max_audio_seconds: u64,
    /// Requests transcribed at the same time.
    pub max_concurrent_requests: usize,
    /// Requests allowed to wait for a slot; beyond that the server answers 503.
    pub max_queued_requests: usize,
    pub ffmpeg: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".into(),
            port: 8000,
            api_key: None,
            models_dir: PathBuf::from("models"),
            download: true,
            default_model: None,
            max_upload_mb: 100,
            max_audio_seconds: 3600,
            max_concurrent_requests: 8,
            max_queued_requests: 64,
            ffmpeg: "ffmpeg".into(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct VadConfig {
    /// File name inside `models_dir`, or an absolute path.
    pub model: String,
    pub url: Option<String>,
    pub threshold: f32,
    pub min_silence_duration: f32,
    pub min_speech_duration: f32,
    /// Longest piece handed to a model, in seconds. Longer audio is cut at pauses found
    /// by the VAD. Offline models use memory that grows quickly with input length.
    pub max_segment_seconds: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            model: "silero_vad.onnx".into(),
            url: Some(DEFAULT_VAD_URL.into()),
            threshold: 0.5,
            min_silence_duration: 0.5,
            min_speech_duration: 0.1,
            max_segment_seconds: 20.0,
        }
    }
}

/// Where sherpa-onnx publishes pyannote segmentation 3.0 (MIT) as ONNX.
pub const DEFAULT_SEGMENTATION_URL: &str = "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.int8.onnx";
/// Where sherpa-onnx publishes the 3D-Speaker CAM++ speaker embedding (Apache-2.0).
pub const DEFAULT_EMBEDDING_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx";

/// Speaker diarization for `response_format=diarized_json`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct DiarizationConfig {
    pub enabled: bool,
    /// Pyannote segmentation model: file name inside `models_dir`, or an absolute path.
    pub segmentation: String,
    pub segmentation_url: Option<String>,
    /// Speaker embedding model: file name inside `models_dir`, or an absolute path.
    pub embedding: String,
    pub embedding_url: Option<String>,
    /// Clustering threshold when the speaker count is unknown: higher gives fewer speakers.
    pub threshold: f32,
    /// The same for requests that ask for `speaker_embeddings`. Lower, because the caller can
    /// join two labels of one person but cannot split a label that holds two people.
    pub voice_threshold: f32,
    /// Speech shorter than this (seconds) is dropped from a speaker's turns.
    pub min_duration_on: f32,
    /// A speaker's pauses shorter than this (seconds) are bridged.
    pub min_duration_off: f32,
    /// Diarizations running at the same time; 0 = one per CPU core.
    pub threads: usize,
    /// Threads inside one diarization.
    pub num_threads: i32,
}

impl Default for DiarizationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            segmentation: "diarization/pyannote-segmentation-3.0.int8.onnx".into(),
            segmentation_url: Some(DEFAULT_SEGMENTATION_URL.into()),
            embedding: "diarization/3dspeaker-campplus-zh-en-advanced.onnx".into(),
            embedding_url: Some(DEFAULT_EMBEDDING_URL.into()),
            threshold: 0.6,
            voice_threshold: 0.3,
            min_duration_on: 0.3,
            min_duration_off: 0.5,
            threads: 0,
            num_threads: 1,
        }
    }
}

impl DiarizationConfig {
    /// `threads`, with 0 resolved to the number of CPU cores.
    pub fn thread_count(&self) -> usize {
        if self.threads > 0 {
            self.threads
        } else {
            std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
        }
    }
}

/// sherpa-onnx offline model families this server can load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelType {
    Transducer,
    ZipformerCtc,
    NemoCtc,
    Paraformer,
    SenseVoice,
    Whisper,
}

impl ModelType {
    /// Keys that must appear in `files` (besides `tokens`).
    pub fn required_files(self) -> &'static [&'static str] {
        match self {
            ModelType::Transducer => &["encoder", "decoder", "joiner"],
            ModelType::Whisper => &["encoder", "decoder"],
            ModelType::ZipformerCtc
            | ModelType::NemoCtc
            | ModelType::Paraformer
            | ModelType::SenseVoice => &["model"],
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub id: String,
    /// Other names that select this model (e.g. `whisper-1`).
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(rename = "type")]
    pub model_type: ModelType,
    /// Role → file name relative to `models_dir/<id>/` (roles: encoder, decoder, joiner,
    /// model, tokens).
    pub files: BTreeMap<String, String>,
    /// Base URL; a missing file `f` is fetched from `<source>/<f>`.
    pub source: Option<String>,
    /// Reported as `language` in `verbose_json` and passed to Whisper / SenseVoice.
    pub language: Option<String>,
    /// License of the weights, shown in logs and `/v1/models`.
    pub license: Option<String>,
    /// Lower-case the recognised text (for models whose vocabulary is upper-case).
    #[serde(default)]
    pub lowercase: bool,
    /// Threads inside one decode call.
    #[serde(default = "default_num_threads")]
    pub num_threads: i32,
    /// Decode calls running at the same time; 0 = one per CPU core.
    #[serde(default = "default_decoder_threads")]
    pub decoder_threads: usize,
    /// Segments per decode call. Measured on Zipformer (CPU): 1 is fastest and uses the
    /// least memory, because a batch is padded to its longest segment.
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    #[serde(default = "default_batch_wait_ms")]
    pub batch_wait_ms: u64,
    /// `greedy_search` or `modified_beam_search` (transducer only). Key words in a request's
    /// `prompt` need the latter.
    #[serde(default = "default_decoding_method")]
    pub decoding_method: String,
    /// Beam width for `modified_beam_search`.
    #[serde(default = "default_max_active_paths")]
    pub max_active_paths: i32,
    /// How strongly key words are favoured, per token. 0 ignores `prompt`.
    #[serde(default = "default_hotwords_score")]
    pub hotwords_score: f32,
    #[serde(default = "default_provider")]
    pub provider: String,
}

fn default_num_threads() -> i32 {
    1
}
fn default_decoder_threads() -> usize {
    0
}
fn default_batch_size() -> usize {
    1
}
fn default_batch_wait_ms() -> u64 {
    10
}
fn default_decoding_method() -> String {
    "greedy_search".into()
}
fn default_max_active_paths() -> i32 {
    16
}
fn default_hotwords_score() -> f32 {
    3.0
}
fn default_provider() -> String {
    "cpu".into()
}

impl Config {
    pub fn from_toml(text: &str) -> Result<Self> {
        let config: Config = toml::from_str(text).context("invalid configuration")?;
        config.validate()?;
        Ok(config)
    }

    pub fn load(path: Option<&Path>) -> Result<Self> {
        match path {
            Some(path) => {
                let text = std::fs::read_to_string(path)
                    .with_context(|| format!("cannot read config file {}", path.display()))?;
                Self::from_toml(&text)
            }
            None => Self::from_toml(DEFAULT_CONFIG),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.models.is_empty() {
            bail!("configuration lists no models");
        }
        let mut names = std::collections::HashSet::new();
        for m in &self.models {
            if m.id.trim().is_empty() {
                bail!("a model has an empty id");
            }
            for name in std::iter::once(&m.id).chain(&m.aliases) {
                if !names.insert(name.as_str()) {
                    bail!("model name {name:?} is used twice");
                }
            }
            if !m.files.contains_key("tokens") {
                bail!("model {}: files.tokens is required", m.id);
            }
            for role in m.model_type.required_files() {
                if !m.files.contains_key(*role) {
                    bail!("model {}: files.{role} is required for this type", m.id);
                }
            }
            if m.batch_size == 0 || m.num_threads <= 0 || m.max_active_paths <= 0 {
                bail!(
                    "model {}: batch_size, num_threads and max_active_paths must be positive",
                    m.id
                );
            }
            if !(0.0..=10.0).contains(&m.hotwords_score) {
                bail!("model {}: hotwords_score must be between 0 and 10", m.id);
            }
        }
        if let Some(d) = &self.server.default_model {
            if !self.models.iter().any(|m| &m.id == d) {
                bail!("default_model {d:?} is not a configured model id");
            }
        }
        if self.server.max_concurrent_requests == 0 {
            bail!("max_concurrent_requests must be positive");
        }
        if !(1.0..=60.0).contains(&self.vad.max_segment_seconds) {
            bail!("vad.max_segment_seconds must be between 1 and 60");
        }
        let d = &self.diarization;
        if !(d.threshold > 0.0 && d.threshold <= 2.0) {
            bail!("diarization.threshold must be in (0, 2]");
        }
        if d.num_threads <= 0 || d.min_duration_on < 0.0 || d.min_duration_off < 0.0 {
            bail!("diarization.num_threads must be positive and durations not negative");
        }
        Ok(())
    }

    pub fn default_model_id(&self) -> &str {
        self.server
            .default_model
            .as_deref()
            .unwrap_or(&self.models[0].id)
    }

    pub fn vad_path(&self) -> PathBuf {
        resolve(&self.server.models_dir, &self.vad.model)
    }

    /// (local path, download URL) of the diarization models; empty when disabled.
    pub fn diarization_files(&self) -> Vec<(PathBuf, Option<String>)> {
        let d = &self.diarization;
        if !d.enabled {
            return Vec::new();
        }
        let dir = &self.server.models_dir;
        vec![
            (resolve(dir, &d.segmentation), d.segmentation_url.clone()),
            (resolve(dir, &d.embedding), d.embedding_url.clone()),
        ]
    }
}

impl ModelConfig {
    /// `decoder_threads`, with 0 resolved to the number of CPU cores.
    pub fn decoder_thread_count(&self) -> usize {
        if self.decoder_threads > 0 {
            self.decoder_threads
        } else {
            std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
        }
    }

    pub fn dir(&self, models_dir: &Path) -> PathBuf {
        models_dir.join(&self.id)
    }

    /// Absolute or `models_dir/<id>/`-relative path for a file role.
    pub fn path(&self, models_dir: &Path, role: &str) -> Option<PathBuf> {
        self.files
            .get(role)
            .map(|f| resolve(&self.dir(models_dir), f))
    }

    /// (local path, download URL) for every file, URL only when `source` is set.
    pub fn file_list(&self, models_dir: &Path) -> Vec<(PathBuf, Option<String>)> {
        self.files
            .values()
            .map(|f| {
                let url = self
                    .source
                    .as_ref()
                    .map(|base| format!("{}/{}", base.trim_end_matches('/'), f));
                (resolve(&self.dir(models_dir), f), url)
            })
            .collect()
    }

    /// Encodes key words for this model, or `None` when it cannot be biased.
    pub fn hotword_vocab(&self, models_dir: &Path) -> Result<Option<Vocab>> {
        let usable = self.model_type == ModelType::Transducer
            && self.decoding_method == "modified_beam_search"
            && self.hotwords_score > 0.0;
        match self.path(models_dir, "tokens") {
            Some(tokens) if usable => Vocab::load(&tokens, self.lowercase).map(Some),
            _ => Ok(None),
        }
    }

    /// Build the sherpa-onnx recognizer configuration.
    pub fn recognizer_config(&self, models_dir: &Path) -> sherpa_onnx::OfflineRecognizerConfig {
        let p = |role: &str| {
            self.path(models_dir, role)
                .map(|p| p.to_string_lossy().into_owned())
        };
        let mut c = sherpa_onnx::OfflineRecognizerConfig::default();
        let mc = &mut c.model_config;
        mc.tokens = p("tokens");
        mc.num_threads = self.num_threads;
        mc.provider = Some(self.provider.clone());
        match self.model_type {
            ModelType::Transducer => {
                mc.transducer.encoder = p("encoder");
                mc.transducer.decoder = p("decoder");
                mc.transducer.joiner = p("joiner");
            }
            ModelType::ZipformerCtc => mc.zipformer_ctc.model = p("model"),
            ModelType::NemoCtc => mc.nemo_ctc.model = p("model"),
            ModelType::Paraformer => mc.paraformer.model = p("model"),
            ModelType::SenseVoice => {
                mc.sense_voice.model = p("model");
                mc.sense_voice.language = self.language.clone();
                mc.sense_voice.use_itn = true;
            }
            ModelType::Whisper => {
                mc.whisper.encoder = p("encoder");
                mc.whisper.decoder = p("decoder");
                mc.whisper.language = self.language.clone();
                mc.whisper.task = Some("transcribe".into());
                mc.whisper.tail_paddings = -1;
            }
        }
        c.decoding_method = Some(self.decoding_method.clone());
        c.max_active_paths = self.max_active_paths;
        c.hotwords_score = self.hotwords_score;
        c
    }
}

fn resolve(base: &Path, file: &str) -> PathBuf {
    let p = Path::new(file);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base.join(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_default_parses() {
        let c = Config::from_toml(DEFAULT_CONFIG).unwrap();
        assert_eq!(c.default_model_id(), "gipformer-1.5");
        assert_eq!(c.vad.max_segment_seconds, 20.0);
        assert!(c.models[0].lowercase, "Gipformer tokens are upper-case");
        assert!(c.diarization.enabled);
        assert_eq!(c.models[0].decoding_method, "modified_beam_search");
        let files = c.diarization_files();
        assert_eq!(
            files[0],
            (
                PathBuf::from("models/diarization/pyannote-segmentation-3.0.int8.onnx"),
                Some(DEFAULT_SEGMENTATION_URL.to_string())
            )
        );
        assert_eq!(files[1].1.as_deref(), Some(DEFAULT_EMBEDDING_URL));
    }

    #[test]
    fn diarization_can_be_disabled_and_is_validated() {
        let off = format!("[diarization]\nenabled = false\n{}", one_model(""));
        assert!(
            Config::from_toml(&off)
                .unwrap()
                .diarization_files()
                .is_empty()
        );
        let bad = format!("[diarization]\nthreshold = 0.0\n{}", one_model(""));
        assert!(Config::from_toml(&bad).is_err());
        let bad = format!("[diarization]\nnum_threads = 0\n{}", one_model(""));
        assert!(Config::from_toml(&bad).is_err());
    }

    #[test]
    fn example_config_parses() {
        let text = include_str!("../config.example.toml");
        let c = Config::from_toml(text).unwrap();
        assert!(c.models.len() >= 2);
        assert!(c.models.iter().all(|m| m.lowercase));
    }

    fn one_model(extra: &str) -> String {
        format!(
            r#"
            [[models]]
            id = "m"
            type = "transducer"
            files = {{ encoder = "e.onnx", decoder = "d.onnx", joiner = "j.onnx", tokens = "t.txt" }}
            source = "https://example.com/repo/resolve/main/"
            {extra}
            "#
        )
    }

    #[test]
    fn only_a_beam_searched_transducer_takes_key_words() {
        let dir = std::env::temp_dir().join(format!("neo-stt-hotwords-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("m")).unwrap();
        std::fs::write(dir.join("m/t.txt"), "▁a 0\n").unwrap();
        let has_vocab = |extra: &str| {
            let c = Config::from_toml(&one_model(extra)).unwrap();
            c.models[0].hotword_vocab(&dir).unwrap().is_some()
        };
        let beam = "decoding_method = \"modified_beam_search\"\n";
        assert!(has_vocab(beam));
        assert!(!has_vocab(""));
        assert!(!has_vocab(&format!("{beam}hotwords_score = 0.0")));
        std::fs::remove_dir_all(&dir).unwrap();
        for bad in ["hotwords_score = -1.0", "max_active_paths = 0"] {
            assert!(Config::from_toml(&one_model(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn missing_role_is_rejected() {
        let text = r#"
            [[models]]
            id = "m"
            type = "transducer"
            files = { encoder = "e.onnx", tokens = "t.txt" }
        "#;
        let err = Config::from_toml(text).unwrap_err().to_string();
        assert!(err.contains("files.decoder"), "{err}");
    }

    #[test]
    fn duplicate_names_are_rejected() {
        let text = one_model(r#"aliases = ["m"]"#);
        assert!(Config::from_toml(&text).is_err());
    }

    #[test]
    fn unknown_default_model_is_rejected() {
        let text = format!("[server]\ndefault_model = \"x\"\n{}", one_model(""));
        assert!(Config::from_toml(&text).is_err());
    }

    #[test]
    fn unknown_keys_are_rejected() {
        let text = one_model("colour = 1");
        assert!(Config::from_toml(&text).is_err());
    }

    #[test]
    fn file_urls_and_paths() {
        let c = Config::from_toml(&one_model("")).unwrap();
        let m = &c.models[0];
        let files = m.file_list(Path::new("/srv/models"));
        assert!(files.contains(&(
            PathBuf::from("/srv/models/m/e.onnx"),
            Some("https://example.com/repo/resolve/main/e.onnx".into())
        )));
        let rc = m.recognizer_config(Path::new("/srv/models"));
        assert_eq!(
            rc.model_config.transducer.joiner.as_deref(),
            Some("/srv/models/m/j.onnx")
        );
        assert_eq!(rc.model_config.num_threads, 1);
        assert!(m.decoder_thread_count() >= 1);
    }

    #[test]
    fn absolute_file_paths_are_kept() {
        let text = r#"
            [[models]]
            id = "w"
            type = "whisper"
            files = { encoder = "/opt/w/enc.onnx", decoder = "dec.onnx", tokens = "tok.txt" }
        "#;
        let c = Config::from_toml(text).unwrap();
        let rc = c.models[0].recognizer_config(Path::new("models"));
        assert_eq!(
            rc.model_config.whisper.encoder.as_deref(),
            Some("/opt/w/enc.onnx")
        );
        assert_eq!(
            rc.model_config.whisper.decoder.as_deref(),
            Some("models/w/dec.onnx")
        );
    }
}
