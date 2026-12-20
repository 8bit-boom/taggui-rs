//! OpenAI-compatible endpoint client. Port of the Python fork's
//! `auto_captioning/models/openai_compatible.py`: images are sent as
//! base64 JPEG data URIs to `/chat/completions`; the server-side model
//! name is auto-detected from `/models` when unset.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use base64::Engine;
use serde::{Deserialize, Serialize};

/// Reasoning models with thinking enabled can take minutes to answer
/// (the Python client uses the same generous timeout).
const REQUEST_TIMEOUT: Duration = Duration::from_secs(900);

#[derive(Debug, thiserror::Error)]
pub enum CaptionError {
    #[error("no server URL set")]
    NoBaseUrl,
    #[error("invalid server URL: {0}")]
    InvalidBaseUrl(String),
    #[error("could not reach the server at {url}: {source}")]
    Request { url: String, source: reqwest::Error },
    #[error("the server returned an unexpected response: {0}")]
    UnexpectedResponse(String),
    #[error("the server returned HTTP {status}: {body}")]
    Http { status: u16, body: String },
}

/// Shared blocking HTTP client, built once. The per-request timeout is set
/// on each request; only the connect timeout is set here.
fn http_client() -> &'static reqwest::blocking::Client {
    static CLIENT: OnceLock<reqwest::blocking::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| reqwest::blocking::Client::new())
    })
}

/// Trim `text` to at most `max` characters (char-boundary safe), flattening
/// newlines to spaces. A cut snippet ends with "...".
fn snippet(text: &str, max: usize) -> String {
    let flat = text.replace(['\r', '\n'], " ");
    let flat = flat.trim();
    if flat.chars().count() <= max {
        return flat.to_owned();
    }
    let cut: String = flat.chars().take(max).collect();
    format!("{}...", cut.trim_end())
}

/// Whether a failed request is worth retrying: rate limits, server errors,
/// timeouts and connection failures.
pub fn is_retryable(error: &CaptionError) -> bool {
    match error {
        CaptionError::Http { status, .. } => *status == 429 || (500..600).contains(status),
        CaptionError::Request { source, .. } => source.is_timeout() || source.is_connect(),
        _ => false,
    }
}

/// Delay before retry number `attempt` (0-based): 2 s, 4 s, then 8 s.
pub fn backoff_delay(attempt: u32) -> Duration {
    match attempt {
        0 => Duration::from_secs(2),
        1 => Duration::from_secs(4),
        _ => Duration::from_secs(8),
    }
}

/// Caption one image, retrying retryable failures up to `params.max_retries`
/// more times with backoff. Returns early with the last error when `cancel`
/// is set during a wait.
pub fn caption_image_with_retry(
    config: &EndpointConfig,
    image_path: &Path,
    prompt: &str,
    params: &GenerationParams,
    cancel: &AtomicBool,
) -> Result<String, CaptionError> {
    let mut attempt = 0;
    loop {
        match caption_image(config, image_path, prompt, params) {
            Ok(caption) => return Ok(caption),
            Err(error) if attempt < params.max_retries && is_retryable(&error) => {
                let delay = backoff_delay(attempt);
                tracing::warn!(
                    attempt = attempt + 1,
                    max_retries = params.max_retries,
                    delay_secs = delay.as_secs(),
                    %error,
                    "retrying caption request"
                );
                // Sleep in short slices so a cancel takes effect quickly.
                let slice = Duration::from_millis(100);
                let mut waited = Duration::ZERO;
                while waited < delay {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(error);
                    }
                    std::thread::sleep(slice);
                    waited += slice;
                }
                if cancel.load(Ordering::Relaxed) {
                    return Err(error);
                }
                attempt += 1;
            }
            Err(error) => return Err(error),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EndpointConfig {
    /// For example `http://127.0.0.1:8000/v1` for a local vLLM server.
    pub base_url: String,
    pub api_key: Option<String>,
    /// The server-side model name; `None` auto-detects from `/models`.
    pub model_name: Option<String>,
}

impl EndpointConfig {
    pub fn base_url(&self) -> Result<String, CaptionError> {
        let trimmed = self.base_url.trim().trim_end_matches('/').to_owned();
        if trimmed.is_empty() {
            return Err(CaptionError::NoBaseUrl);
        }
        if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
            return Err(CaptionError::InvalidBaseUrl(trimmed));
        }
        Ok(trimmed)
    }

    /// Resolve the server-side model name, detecting it when unset.
    pub fn resolve_model_name(&self) -> Result<String, CaptionError> {
        if let Some(name) = &self.model_name {
            if !name.trim().is_empty() {
                return Ok(name.trim().to_owned());
            }
        }
        let base = self.base_url()?;
        let url = format!("{base}/models");
        let mut request = http_client().get(&url).timeout(REQUEST_TIMEOUT);
        if let Some(key) = &self.api_key {
            if !key.trim().is_empty() {
                request = request.bearer_auth(key.trim());
            }
        }
        let response = request
            .send()
            .map_err(|source| CaptionError::Request { url, source })?;
        let body: ModelsResponse = response
            .json()
            .map_err(|source| CaptionError::UnexpectedResponse(source.to_string()))?;
        body.data
            .first()
            .map(|model| model.id.clone())
            .ok_or_else(|| {
                CaptionError::UnexpectedResponse("the /models list was empty".to_owned())
            })
    }
}

#[derive(Debug, Deserialize)]
struct ModelsResponse {
    data: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    id: String,
}

/// Sampling parameters, mirroring the Python app's generation settings.
/// OpenAI-style greedy decoding corresponds to `do_sample = false`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationParams {
    pub max_tokens: u32,
    #[serde(default = "default_true")]
    pub do_sample: bool,
    pub temperature: f64,
    pub top_k: u32,
    pub top_p: f64,
    pub repetition_penalty: f64,
    /// Python `generation_parameters['min_new_tokens']` (default 1): the
    /// remote client sends it as OpenAI `min_tokens` when > 1; the local
    /// backend enforces it on the visible caption (see local.rs).
    #[serde(default = "default_min_new_tokens")]
    pub min_new_tokens: u32,
    /// Python `disable_thinking`: skip the hidden-reasoning budget in the
    /// local backend.
    #[serde(default)]
    pub disable_thinking: bool,
    /// Keep the model's `<think>...</think>` reasoning in the caption
    /// instead of stripping it.
    #[serde(default)]
    pub keep_thinking: bool,
    /// Remote API only: downscale the longest image side to this many pixels
    /// before encoding (0 = original size).
    #[serde(default)]
    pub image_max_side: u32,
    /// Remote API only: how many times a failed request (timeout, 429, 5xx)
    /// is retried with backoff before the error is reported.
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
}

fn default_true() -> bool {
    true
}

fn default_min_new_tokens() -> u32 {
    1
}

fn default_max_retries() -> u32 {
    2
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            max_tokens: 100,
            do_sample: false,
            temperature: 0.7,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.0,
            min_new_tokens: 1,
            disable_thinking: false,
            keep_thinking: false,
            image_max_side: 0,
            max_retries: 2,
        }
    }
}

/// Strip a reasoning model's `<think>...</think>` block. The opening tag
/// is often forced by the chat template (so the response starts
/// mid-reasoning with only a closing tag) - the pattern matches both
/// cases, like `THINK_BLOCK_PATTERN` in the Python app.
pub fn strip_think_block(text: &str) -> String {
    let text = &normalize_reasoning_tags(text);
    // Find the closing tag first: everything before it (with or without
    // an opening tag) is reasoning.
    match text.find("</think>") {
        Some(end) => text[end + "</think>".len()..].trim_start().to_owned(),
        None => text.trim().to_owned(),
    }
}

/// Gemma 4 wraps its reasoning in `<|channel>thought ... <channel|>` instead
/// of `<think>...</think>`. Rewrite those markers so every other piece of
/// reasoning handling (stripping, `.think.txt`, visible length) is shared.
pub fn normalize_reasoning_tags(text: &str) -> String {
    if !text.contains("<|channel>") && !text.contains("<channel|>") {
        return text.to_owned();
    }
    text.replace("<|channel>thought", "<think>")
        .replace("<|channel>", "")
        .replace("<channel|>", "</think>")
}

/// Shrink `image` so its longest side is at most `max_side` pixels
/// (0 disables; never enlarges).
pub fn downscale(image: image::DynamicImage, max_side: u32) -> image::DynamicImage {
    use image::GenericImageView;
    let (width, height) = image.dimensions();
    if max_side == 0 || width.max(height) <= max_side {
        return image;
    }
    image.resize(max_side, max_side, image::imageops::FilterType::Lanczos3)
}

/// Encode an image file as the data URI the chat API expects (JPEG
/// re-encode, like the Python client).
pub fn image_to_data_uri(image_path: &Path, max_side: u32) -> Result<String, CaptionError> {
    let image = tg_core::imageio::open_image(image_path).map_err(|source| {
        CaptionError::UnexpectedResponse(format!(
            "failed to read {}: {source}",
            image_path.display()
        ))
    })?;
    let image = downscale(image, max_side);
    let mut jpeg = Vec::new();
    let encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 90);
    image
        .write_with_encoder(encoder)
        .map_err(|source| CaptionError::UnexpectedResponse(source.to_string()))?;
    Ok(format!(
        "data:image/jpeg;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(jpeg)
    ))
}

#[derive(Debug, Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: [ChatMessage<'a>; 1],
    max_tokens: u32,
    temperature: f64,
    top_p: f64,
    top_k: u32,
    repetition_penalty: f64,
    /// Python sends `min_tokens` only when `min_new_tokens > 1`.
    #[serde(skip_serializing_if = "Option::is_none")]
    min_tokens: Option<u32>,
    /// `{"enable_thinking": false}` for thinking models (Qwen3.x): honoured
    /// by vLLM and llama-server (`--jinja`); omitted unless thinking is off.
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: [ContentPart<'a>; 2],
}

#[derive(Debug, Serialize)]
struct ContentPart<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    image_url: Option<ImageUrl<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<&'a str>,
}

#[derive(Debug, Serialize)]
struct ImageUrl<'a> {
    url: &'a str,
}

#[derive(Debug, Deserialize, Serialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize, Serialize)]
struct ChatChoice {
    message: ChatAnswer,
}

#[derive(Debug, Deserialize, Serialize)]
struct ChatAnswer {
    content: Option<String>,
    /// Servers that parse reasoning out of the text (vLLM, llama-server
    /// with `--reasoning-format`) return it here.
    #[serde(default, alias = "reasoning")]
    reasoning_content: Option<String>,
}

/// Caption one image. `prompt` is the full user prompt (already combined
/// with any captioner suffix by the caller).
pub fn caption_image(
    config: &EndpointConfig,
    image_path: &Path,
    prompt: &str,
    params: &GenerationParams,
) -> Result<String, CaptionError> {
    let base = config.base_url()?;
    let model = config.resolve_model_name()?;
    let data_uri = image_to_data_uri(image_path, params.image_max_side)?;
    let payload = ChatRequest {
        model: &model,
        messages: [ChatMessage {
            role: "user",
            content: [
                ContentPart {
                    kind: "image_url",
                    image_url: Some(ImageUrl { url: &data_uri }),
                    text: None,
                },
                ContentPart {
                    kind: "text",
                    image_url: None,
                    text: Some(prompt),
                },
            ],
        }],
        // OpenAI-style greedy decoding: a temperature of 0 disables
        // sampling (the Python client maps do_sample the same way).
        temperature: if params.do_sample {
            params.temperature
        } else {
            0.0
        },
        max_tokens: params.max_tokens,
        top_p: params.top_p,
        top_k: params.top_k,
        repetition_penalty: params.repetition_penalty,
        min_tokens: (params.min_new_tokens > 1).then_some(params.min_new_tokens),
        chat_template_kwargs: params
            .disable_thinking
            .then(|| serde_json::json!({ "enable_thinking": false })),
    };
    let url = format!("{base}/chat/completions");
    let mut request = http_client()
        .post(&url)
        .timeout(REQUEST_TIMEOUT)
        .json(&payload);
    if let Some(key) = &config.api_key {
        if !key.trim().is_empty() {
            request = request.bearer_auth(key.trim());
        }
    }
    tracing::debug!(%url, %model, image = %image_path.display(), "sending caption request");
    let response = request.send().map_err(|source| {
        tracing::warn!(%url, error = %source, "caption request failed");
        CaptionError::Request { url, source }
    })?;
    let status = response.status();
    if !status.is_success() {
        let text = response.text().unwrap_or_default();
        return Err(CaptionError::Http {
            status: status.as_u16(),
            body: snippet(&text, 300),
        });
    }
    let body: ChatResponse = response
        .json()
        .map_err(|source| CaptionError::UnexpectedResponse(source.to_string()))?;
    let message = body.choices.first().map(|choice| &choice.message);
    let content = message
        .and_then(|message| message.content.clone())
        .ok_or_else(|| {
            CaptionError::UnexpectedResponse(serde_json::to_string(&body).unwrap_or_default())
        })?;
    if params.keep_thinking {
        let reasoning = message
            .and_then(|message| message.reasoning_content.as_deref())
            .filter(|reasoning| !reasoning.trim().is_empty());
        return Ok(match reasoning {
            Some(reasoning) if !content.contains("</think>") => {
                format!(
                    "<think>\n{}\n</think>\n\n{}",
                    reasoning.trim(),
                    content.trim()
                )
            }
            _ => with_think_open(&content),
        });
    }
    Ok(strip_think_block(&content))
}

/// Split a reply that kept its reasoning into `(reasoning, answer)`. The
/// opening tag is optional (templates often force it into the prompt); with
/// no closing tag there is no reasoning to separate.
pub fn split_reasoning(text: &str) -> (Option<String>, String) {
    let text = &normalize_reasoning_tags(text);
    match text.find("</think>") {
        Some(end) => {
            let reasoning = text[..end].trim();
            let reasoning = reasoning
                .strip_prefix("<think>")
                .unwrap_or(reasoning)
                .trim();
            let answer = text[end + "</think>".len()..].trim().to_owned();
            (
                (!reasoning.is_empty()).then(|| reasoning.to_owned()),
                answer,
            )
        }
        None => (None, text.trim().to_owned()),
    }
}

/// Make a kept reasoning block well-formed: chat templates often force the
/// opening `<think>` into the prompt, so the reply starts mid-reasoning and
/// only contains the closing tag.
pub fn with_think_open(text: &str) -> String {
    let text = &normalize_reasoning_tags(text);
    let text = text.trim();
    if text.contains("</think>") && !text.trim_start().starts_with("<think>") {
        format!("<think>\n{text}")
    } else {
        text.to_owned()
    }
}

/// One text-only chat turn against the endpoint, greedy and capped - the
/// AI-comparison judge call (Python `judge_captions`). Think blocks are
/// left in place for the caller's parser, like Python.
pub fn chat_text(config: &EndpointConfig, prompt: &str) -> Result<String, CaptionError> {
    let base = config.base_url()?;
    let model = config.resolve_model_name()?;
    #[derive(Serialize)]
    struct TextRequest<'a> {
        model: &'a str,
        messages: [TextMessage<'a>; 1],
        temperature: u32,
        max_tokens: u32,
    }
    #[derive(Serialize)]
    struct TextMessage<'a> {
        role: &'a str,
        content: &'a str,
    }
    let payload = TextRequest {
        model: &model,
        messages: [TextMessage {
            role: "user",
            content: prompt,
        }],
        temperature: 0,
        max_tokens: 2000,
    };
    let url = format!("{base}/chat/completions");
    let mut request = reqwest::blocking::Client::new()
        .post(&url)
        .timeout(REQUEST_TIMEOUT)
        .json(&payload);
    if let Some(key) = &config.api_key {
        if !key.trim().is_empty() {
            request = request.bearer_auth(key.trim());
        }
    }
    let response = request
        .send()
        .map_err(|source| CaptionError::Request { url, source })?;
    let body: ChatResponse = response
        .json()
        .map_err(|source| CaptionError::UnexpectedResponse(source.to_string()))?;
    let content = body
        .choices
        .first()
        .and_then(|choice| choice.message.content.clone())
        .ok_or_else(|| {
            CaptionError::UnexpectedResponse(serde_json::to_string(&body).unwrap_or_default())
        })?;
    Ok(content)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_templates;

    #[test]
    fn splits_reasoning_from_the_answer() {
        assert_eq!(
            split_reasoning("<think>\nstep 1\nstep 2\n</think>\n\na cat"),
            (Some("step 1\nstep 2".to_owned()), "a cat".to_owned())
        );
        assert_eq!(
            split_reasoning("no opener</think>a cat"),
            (Some("no opener".to_owned()), "a cat".to_owned())
        );
        assert_eq!(
            split_reasoning("just a cat"),
            (None, "just a cat".to_owned())
        );
        assert_eq!(split_reasoning("<think></think>a cat").0, None);
    }

    #[test]
    fn downscale_shrinks_the_long_side_only_when_needed() {
        use image::GenericImageView;
        let image = image::DynamicImage::new_rgb8(400, 200);
        assert_eq!(downscale(image.clone(), 0).dimensions(), (400, 200));
        assert_eq!(downscale(image.clone(), 800).dimensions(), (400, 200));
        assert_eq!(downscale(image, 100).dimensions(), (100, 50));
    }

    #[test]
    fn gemma_channel_markers_are_treated_as_think_tags() {
        assert_eq!(
            strip_think_block("<|channel>thought\nlet me look<channel|>a cat"),
            "a cat"
        );
        // An empty thought channel, as Gemma emits with thinking off.
        assert_eq!(
            strip_think_block("<|channel>thought\n<channel|>a cat"),
            "a cat"
        );
        assert_eq!(
            split_reasoning("<|channel>thought\nwhy<channel|>a cat"),
            (Some("why".to_owned()), "a cat".to_owned())
        );
        assert_eq!(strip_think_block("plain"), "plain");
    }

    #[test]
    fn kept_reasoning_gets_its_opening_tag() {
        assert_eq!(
            with_think_open("hm</think>\n\na cat"),
            "<think>\nhm</think>\n\na cat"
        );
        assert_eq!(
            with_think_open("<think>hm</think>a cat"),
            "<think>hm</think>a cat"
        );
        assert_eq!(with_think_open("a cat"), "a cat");
    }

    #[test]
    fn think_blocks_are_stripped() {
        // Self-contained block.
        assert_eq!(strip_think_block("<think>hm</think>a cat"), "a cat");
        // Only a closing tag (the chat template forced the opener).
        assert_eq!(strip_think_block("reasoning...</think>a cat"), "a cat");
        // No block at all.
        assert_eq!(strip_think_block("a cat"), "a cat");
    }

    #[test]
    fn base_url_validation() {
        let config = EndpointConfig {
            base_url: String::new(),
            api_key: None,
            model_name: None,
        };
        assert!(matches!(config.base_url(), Err(CaptionError::NoBaseUrl)));
        let config = EndpointConfig {
            base_url: String::from("127.0.0.1:8000"),
            api_key: None,
            model_name: None,
        };
        assert!(matches!(
            config.base_url(),
            Err(CaptionError::InvalidBaseUrl(_))
        ));
        let config = EndpointConfig {
            base_url: String::from("http://127.0.0.1:8000/v1/"),
            api_key: None,
            model_name: None,
        };
        assert_eq!(config.base_url().unwrap(), "http://127.0.0.1:8000/v1");
    }

    #[test]
    fn data_uri_encoding() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("img.png");
        image::save_buffer_with_format(
            &path,
            &[255, 0, 0, 255],
            1,
            1,
            image::ColorType::Rgba8,
            image::ImageFormat::Png,
        )
        .unwrap();
        let data_uri = image_to_data_uri(&path, 0).unwrap();
        assert!(data_uri.starts_with("data:image/jpeg;base64,"));
    }

    #[test]
    fn retryable_errors_are_classified() {
        let http = |status| CaptionError::Http {
            status,
            body: String::new(),
        };
        let cases = [
            (http(404), false),
            (http(429), true),
            (http(500), true),
            (http(503), true),
            (http(400), false),
            (CaptionError::UnexpectedResponse("x".into()), false),
            (CaptionError::NoBaseUrl, false),
        ];
        for (error, expected) in cases {
            assert_eq!(is_retryable(&error), expected, "{error}");
        }
    }

    #[test]
    fn backoff_grows_then_caps() {
        assert_eq!(backoff_delay(0), Duration::from_secs(2));
        assert_eq!(backoff_delay(1), Duration::from_secs(4));
        assert_eq!(backoff_delay(2), Duration::from_secs(8));
        assert_eq!(backoff_delay(7), Duration::from_secs(8));
    }

    #[test]
    fn snippets_are_short_flat_and_char_safe() {
        assert_eq!(snippet("short text", 300), "short text");
        assert_eq!(snippet("line one\nline two\r\n", 300), "line one line two");
        let long = "a".repeat(10);
        assert_eq!(snippet(&long, 4), "aaaa...");
        // Multibyte characters must not be split mid-character.
        let multibyte = "ééééééé";
        assert_eq!(snippet(multibyte, 3), "ééé...");
        assert_eq!(snippet(multibyte, 7), multibyte);
    }

    #[test]
    fn http_error_message_is_readable() {
        let error = CaptionError::Http {
            status: 404,
            body: "model not found".into(),
        };
        assert_eq!(
            error.to_string(),
            "the server returned HTTP 404: model not found"
        );
    }

    #[test]
    fn caption_image_reports_http_status_from_mock_server() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming().take(1) {
                let Ok(mut stream) = stream else { continue };
                let mut buf = [0u8; 8192];
                let _ = stream.read(&mut buf);
                let body = "boom";
                let _ = write!(
                    stream,
                    "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("img.png");
        image::RgbImage::new(2, 2).save(&path).unwrap();
        let config = EndpointConfig {
            base_url: format!("http://127.0.0.1:{port}/v1"),
            api_key: None,
            model_name: Some("test-model".into()),
        };
        let params = GenerationParams::default();
        let error = caption_image(&config, &path, "prompt", &params).unwrap_err();
        assert!(
            matches!(error, CaptionError::Http { status: 500, ref body } if body == "boom"),
            "{error}"
        );
    }

    #[test]
    fn generated_templates_are_present() {
        // The generated module must expose the same shape as Python.
        assert_eq!(prompt_templates::PURPOSES.len(), 17);
        assert!(prompt_templates::prompt_template("SDXL", "Style")
            .unwrap()
            .contains("Do not mention the art style"));
        assert!(prompt_templates::captioner_suffix("JoyCaption").is_some());
        assert!(prompt_templates::captioner_suffix("(none)").is_none());
    }
}
