//! Local GGUF captioning via llama.cpp's multimodal (mtmd) interface.
//!
//! This module is a contained unsafe layer over the C API (mirroring
//! llama.cpp's `llava-cli` flow): load a GGUF model (+ an `mmproj`
//! projector for vision), tokenize prompt + image into chunks, evaluate
//! them with `mtmd_helper_eval_chunks`, then sample tokens.
//!
//! Targets the Qwen-VL chat format (`<|im_start|>` family: Qwen2.5-VL,
//! Qwen3-VL, ...), which is what the Python fork captioned with. The
//! image goes where the mtmd media marker is, and mtmd expands it to the
//! model's own vision tokens.
//!
//! Runs sequentially on one thread (decode is not thread-safe); the GUI
//! calls this on a dedicated worker.

use std::collections::VecDeque;
use std::ffi::{c_int, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use llama_cpp_sys_2 as sys;

use crate::client::strip_think_block;

/// The default mtmd media marker (placeholder in the prompt where the
/// image is inserted).
pub const MEDIA_MARKER: &str = "<__media__>";

/// `LLAMA_DEFAULT_SEED`
const DEFAULT_SEED: u32 = 0xFFFF_FFFF;

static BACKEND_INIT: OnceLock<()> = OnceLock::new();

pub fn init_backend() {
    BACKEND_INIT.get_or_init(|| unsafe {
        // Route llama.cpp / ggml / mtmd's own log output (CUDA errors,
        // out-of-memory, assertion text) into `tracing`; otherwise it only
        // goes to stderr, which a double-clicked Windows app never shows.
        sys::llama_log_set(Some(native_log), std::ptr::null_mut());
        sys::mtmd_log_set(Some(native_log), std::ptr::null_mut());
        sys::llama_backend_init();
        // Which CPU/GPU features are compiled in (e.g. AVX2).
        let info = sys::llama_print_system_info();
        if !info.is_null() {
            let info = std::ffi::CStr::from_ptr(info).to_string_lossy();
            tracing::info!(info = %info.trim(), "llama.cpp system info");
        }
    });
}

/// Threads for CPU work on a machine with `logical` processors: half of them
/// (about one per physical core), but at least 4 where there are that many.
fn auto_threads(logical: usize) -> usize {
    (logical / 2).max(4).min(logical.max(1))
}

/// The thread count to give llama.cpp, or `None` to keep its own default of
/// 4. An explicit request wins; otherwise the automatic count is used only
/// when some of the model stays on the CPU (`gpu_layers` of 99 or more, or a
/// negative value, means everything is offloaded).
fn effective_threads(requested: u32, gpu_layers: i32, logical: usize) -> Option<i32> {
    if requested > 0 {
        Some(requested as i32)
    } else if (0..99).contains(&gpu_layers) {
        Some(auto_threads(logical) as i32)
    } else {
        None
    }
}

/// [`effective_threads`] for this machine and build.
fn thread_count(requested: u32, gpu_layers: i32) -> Option<i32> {
    // A CPU-only build ignores the layer setting: everything runs on the CPU.
    let gpu_layers = if crate::gpu::gpu_supported_build() {
        gpu_layers
    } else {
        0
    };
    let logical = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    effective_threads(requested, gpu_layers, logical)
}

/// `ggml_log_callback`: forward one native log line to `tracing`.
unsafe extern "C" fn native_log(
    level: sys::ggml_log_level,
    text: *const std::os::raw::c_char,
    _user_data: *mut std::os::raw::c_void,
) {
    if text.is_null() {
        return;
    }
    let line = std::ffi::CStr::from_ptr(text).to_string_lossy();
    let line = line.trim_end();
    if line.is_empty() {
        return;
    }
    match level {
        sys::GGML_LOG_LEVEL_ERROR => tracing::error!(target: "llama", "{line}"),
        sys::GGML_LOG_LEVEL_WARN => tracing::warn!(target: "llama", "{line}"),
        sys::GGML_LOG_LEVEL_DEBUG => tracing::trace!(target: "llama", "{line}"),
        _ => tracing::debug!(target: "llama", "{line}"),
    }
}

#[derive(Debug, Clone)]
pub struct LocalModelConfig {
    /// Path to the main GGUF file (or the first shard - llama.cpp finds
    /// sibling `*-00001-of-*` shards automatically when they sit next to
    /// it).
    pub model_path: PathBuf,
    /// Path to the `mmproj` projector GGUF; `None` for text-only models.
    pub mmproj_path: Option<PathBuf>,
    /// Layers to offload to the GPU: `0` = CPU only, large values (e.g.
    /// 999) = everything, for CUDA/Vulkan builds.
    pub n_gpu_layers: i32,
    /// Keep the KV cache in 8 bits (Q8_0) instead of 16.
    pub kv_cache_8bit: bool,
    pub n_ctx: u32,
    pub n_threads: u32,
    /// Image-token budget for dynamic-resolution vision models: each image is
    /// scaled to between these many tokens (fixed-resolution models ignore it).
    pub image_min_tokens: u32,
    pub image_max_tokens: u32,
}

impl Default for LocalModelConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            mmproj_path: None,
            n_gpu_layers: 0,
            kv_cache_8bit: false,
            n_ctx: 4096,
            n_threads: 0, // 0 = hardware default
            image_min_tokens: 2048,
            image_max_tokens: 4096,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LocalError {
    #[error("failed to read {path}: {source}")]
    Image {
        path: PathBuf,
        source: image::ImageError,
    },
    #[error("the image does not contain any data")]
    EmptyImage,
    #[error("failed to load the model: {0}")]
    ModelLoad(String),
    #[error("failed to create the context: {0}")]
    ContextLoad(String),
    #[error("failed to load the mmproj projector: {0}")]
    MmprojLoad(String),
    #[error("tokenization failed (code {0}; 1 = image/marker count mismatch, 2 = image preprocessing error)")]
    Tokenize(i32),
    #[error("evaluation failed (code {0}); usually the image + prompt did not fit the context or GPU memory ran out - see the log")]
    Eval(i32),
    /// The run was stopped mid-image; the text so far is cut off.
    #[error("captioning was canceled")]
    Canceled,
}

/// Progress event streamed back to the GUI per image.
pub struct LocalProgress {
    pub index: usize,
    pub caption: Option<String>,
    pub error: Option<String>,
    pub elapsed_seconds: f64,
}

fn cstring(path: &Path) -> Result<CString, String> {
    CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| format!("path contains an interior NUL: {}", path.display()))
}

/// Wrap a user message with the model's own chat template (read from the
/// GGUF metadata), so Llama-3 / ChatML / Gemma ... models each get their
/// right special tokens. Falls back to ChatML when the model has none or
/// llama.cpp does not recognise it.
///
/// # Safety
/// `model` must be a valid loaded model.
unsafe fn format_chat(model: *const sys::llama_model, user_text: &str) -> String {
    let fallback = || format!("<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n");
    let template = sys::llama_model_chat_template(model, std::ptr::null());
    if template.is_null() {
        return fallback();
    }
    let (Ok(role), Ok(content)) = (CString::new("user"), CString::new(user_text)) else {
        return fallback();
    };
    let message = sys::llama_chat_message {
        role: role.as_ptr(),
        content: content.as_ptr(),
    };
    let mut buffer = vec![0u8; user_text.len() * 2 + 1024];
    let mut written = sys::llama_chat_apply_template(
        template,
        &message,
        1,
        true,
        buffer.as_mut_ptr().cast(),
        buffer.len() as i32,
    );
    if written > buffer.len() as i32 {
        buffer.resize(written as usize, 0);
        written = sys::llama_chat_apply_template(
            template,
            &message,
            1,
            true,
            buffer.as_mut_ptr().cast(),
            buffer.len() as i32,
        );
    }
    if written <= 0 {
        tracing::warn!("chat template not recognised by llama.cpp; using ChatML");
        return fallback();
    }
    buffer.truncate(written as usize);
    String::from_utf8_lossy(&buffer).into_owned()
}

/// Whether the model's chat template knows about thinking (Qwen3.x
/// templates do; they end the generation prompt with an open `<think>`).
///
/// # Safety
/// `model` must be a valid loaded model.
unsafe fn template_supports_thinking(model: *const sys::llama_model) -> bool {
    let template = sys::llama_model_chat_template(model, std::ptr::null());
    !template.is_null()
        && std::ffi::CStr::from_ptr(template)
            .to_string_lossy()
            .contains("<think>")
}

/// Decode one token to its text bytes (byte-level BPE `Ġ`/`Ċ` markers
/// become real spaces/newlines; special tokens render as nothing).
///
/// # Safety
/// `vocab` must be valid.
unsafe fn token_bytes(vocab: *const sys::llama_vocab, token: sys::llama_token) -> Vec<u8> {
    let mut buffer = vec![0u8; 64];
    let mut length =
        sys::llama_token_to_piece(vocab, token, buffer.as_mut_ptr().cast(), 64, 0, true);
    if length < 0 {
        buffer = vec![0u8; (-length) as usize];
        length = sys::llama_token_to_piece(
            vocab,
            token,
            buffer.as_mut_ptr().cast(),
            buffer.len() as i32,
            0,
            true,
        );
    }
    buffer.truncate(length.max(0) as usize);
    buffer
}

/// Accumulates token bytes and releases only complete UTF-8 text, since a
/// multi-byte character can be split across tokens.
#[derive(Default)]
struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(text) => {
                let text = text.to_owned();
                self.pending.clear();
                text
            }
            Err(error) => {
                let valid = error.valid_up_to();
                let mut text = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                if error.error_len().is_some() {
                    // Genuinely invalid bytes, not just a truncated tail.
                    text.push('\u{FFFD}');
                    self.pending.drain(..valid + error.error_len().unwrap_or(1));
                } else {
                    self.pending.drain(..valid);
                }
                text
            }
        }
    }
}

/// Collapse all whitespace/newlines to single spaces: a tag must stay on
/// one line of the sidecar file.
fn flatten_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Tidy a generated caption for use as a tag: drop trailing markdown
/// "notes" sections some models append (`**Tags:** ...`, `[](end)`, `---`)
/// and flatten whitespace.
pub fn tidy_caption(text: &str) -> String {
    let mut kept = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        let is_extra =
            trimmed.starts_with("**") || trimmed.starts_with("[](") || trimmed.starts_with("---");
        if is_extra && !kept.is_empty() {
            break;
        }
        kept.push(line);
    }
    flatten_whitespace(&kept.join(" "))
}

/// Decode an image into opaque-composited RGB8 bytes.
fn load_rgb(image_path: &Path) -> Result<(u32, u32, Vec<u8>), LocalError> {
    let decoded = tg_core::imageio::open_image(image_path).map_err(|source| LocalError::Image {
        path: image_path.to_path_buf(),
        source,
    })?;
    let rgba = decoded.to_rgba8();
    let (width, height) = (rgba.width(), rgba.height());
    let mut rgb = vec![255u8; width as usize * height as usize * 3];
    for (pixel, chunk) in rgba.pixels().zip(rgb.chunks_mut(3)) {
        let alpha = pixel.0[3] as u32;
        for (channel, channel_byte) in chunk.iter_mut().enumerate() {
            *channel_byte = ((pixel.0[channel] as u32 * alpha
                + *channel_byte as u32 * (255 - alpha))
                / 255) as u8;
        }
    }
    if width == 0 || height == 0 {
        return Err(LocalError::EmptyImage);
    }
    Ok((width, height, rgb))
}

/// Python `THINKING_TOKEN_BUDGET`: a generous fixed ceiling on hidden
/// reasoning, independent of the user's min/max token settings.
pub const THINKING_TOKEN_BUDGET: u32 = 1024;
/// Python `THINK_CLOSE_DETECTION_WINDOW`: how many recently generated
/// tokens' text to re-scan for the closing think tag (constant cost).
pub const THINK_CLOSE_DETECTION_WINDOW: usize = 32;
const THINK_CLOSE_TAG: &str = "</think>";

/// Port of `VisibleCaptionLengthState`: counts generated tokens as part of
/// the *visible* caption only after the model's closing think tag, so
/// min/max token settings bound what the user actually sees instead of
/// hidden reasoning. Rust tokenizes nothing for the check - it scans the
/// decoded text window, which is equivalent (and exactly what Python's
/// per-step decode of the last 32 tokens approximates).
#[derive(Debug)]
pub struct VisibleLengthState {
    budget: u32,
    /// Token index at which visible counting started; None while still
    /// thinking.
    visible_start: Option<u32>,
    visible: u32,
    pieces: VecDeque<String>,
}

impl VisibleLengthState {
    /// `disable_thinking` collapses the hidden-reasoning budget: Python's
    /// non-thinking path lets the model end freely at any token count.
    pub fn new(max_tokens: u32, disable_thinking: bool) -> Self {
        Self {
            budget: if disable_thinking {
                max_tokens
            } else {
                max_tokens + THINKING_TOKEN_BUDGET
            },
            // While thinking is on, nothing counts as visible until the
            // closing tag is seen (Python leaves `_visible_start` unset).
            visible_start: disable_thinking.then_some(0),
            visible: 0,
            pieces: VecDeque::new(),
        }
    }

    /// Python `visible_token_count`.
    pub fn visible_token_count(&self) -> u32 {
        self.visible
    }

    /// Total generated tokens that no longer have a budget to keep going.
    pub fn past_budget(&self, generated: u32) -> bool {
        generated >= self.budget
    }

    /// Feed one generated token's decoded text (after `accept`).
    pub fn feed(&mut self, token_text: &str, generated_before_this: u32) {
        if self.visible_start.is_some() {
            self.visible += 1;
            return;
        }
        let mut window: String = self.pieces.make_contiguous().concat();
        window.push_str(token_text);
        if window.contains(THINK_CLOSE_TAG) {
            // Tokens already past the tag within this step start the
            // visible count now (Python undercounts a few by one step;
            // harmless for a length guard).
            self.visible_start = Some(generated_before_this + 1);
            self.visible = 0;
            self.pieces.clear();
            return;
        }
        self.pieces.push_back(token_text.to_string());
        if self.pieces.len() > THINK_CLOSE_DETECTION_WINDOW {
            self.pieces.pop_front();
        }
    }
}

/// Where the time went for one image (logged after each successful one).
#[derive(Debug, Default)]
struct ImageTimings {
    /// Reading and decoding the image file.
    load_ms: u64,
    /// Tokenizing the prompt and preprocessing the image.
    prepare_ms: u64,
    /// Vision encoder plus prompt evaluation.
    prompt_ms: u64,
    /// The sampling loop.
    generate_ms: u64,
    prompt_tokens: usize,
    generated: u32,
}

/// Throughput for the timing log; 0 when no time was measured.
fn tokens_per_second(tokens: u64, ms: u64) -> f64 {
    if ms == 0 {
        0.0
    } else {
        tokens as f64 * 1000.0 / ms as f64
    }
}

fn elapsed_ms(since: std::time::Instant) -> u64 {
    since.elapsed().as_millis() as u64
}

/// Evaluate prompt tokens in batches of up to `n_batch`; only the last
/// token's logits are kept.
///
/// # Safety
/// `lctx` must be a valid context and `n_batch` no larger than its batch size.
unsafe fn decode_prompt(
    lctx: *mut sys::llama_context,
    tokens: &mut [sys::llama_token],
    n_batch: usize,
) -> Result<(), LocalError> {
    for chunk in tokens.chunks_mut(n_batch.max(1)) {
        let batch = sys::llama_batch_get_one(chunk.as_mut_ptr(), chunk.len() as i32);
        if sys::llama_decode(lctx, batch) != 0 {
            return Err(LocalError::Eval(-1));
        }
    }
    Ok(())
}

/// Caption one image with an already-loaded model context (the argument
/// count mirrors the C API surfaces it wraps).
///
/// # Safety
/// All pointers come from the handles created by `run_local_captioning`,
/// which outlives this call and are used from a single thread.
#[allow(clippy::needless_range_loop)]
#[allow(clippy::too_many_arguments)]
unsafe fn caption_single(
    model: *const sys::llama_model,
    vocab: *const sys::llama_vocab,
    lctx: *mut sys::llama_context,
    mtmd: *mut sys::mtmd_context,
    image_path: &Path,
    prompt: &str,
    params: &crate::client::GenerationParams,
    cancel: &AtomicBool,
    n_batch: c_int,
    timings: &mut ImageTimings,
) -> Result<String, LocalError> {
    // Every image is an independent conversation: drop the previous image's
    // KV cache or positions collide and llama_decode fails (code -1).
    sys::llama_memory_clear(sys::llama_get_memory(lctx), true);
    let started = std::time::Instant::now();
    let (width, height, rgb) = load_rgb(image_path)?;
    timings.load_ms = elapsed_ms(started);
    let bitmap = sys::mtmd_bitmap_init(width, height, rgb.as_ptr().cast());
    if bitmap.is_null() {
        return Err(LocalError::EmptyImage);
    }
    let result = (|| {
        let user_text = if mtmd.is_null() {
            prompt.to_owned()
        } else {
            format!("{MEDIA_MARKER}\n{prompt}")
        };
        let mut full_prompt = format_chat(model, &user_text);
        // Thinking models: mirror the template's `enable_thinking` switch. An
        // open `<think>` lets the model reason first; an already-closed empty
        // block makes it answer directly.
        let thinking_models = template_supports_thinking(model);
        let injected_open = thinking_models && !params.disable_thinking;
        if thinking_models {
            full_prompt.push_str(if params.disable_thinking {
                "<think>\n\n</think>\n\n"
            } else {
                "<think>\n"
            });
        }
        let prompt_c = CString::new(full_prompt).map_err(|_| LocalError::Tokenize(0))?;
        let text_len = prompt_c.as_bytes().len();

        let started = std::time::Instant::now();
        if mtmd.is_null() {
            // Text-only GGUF: two-pass tokenize, then decode in batches.
            let needed = sys::llama_tokenize(
                vocab,
                prompt_c.as_ptr(),
                text_len as c_int,
                std::ptr::null_mut(),
                0,
                true,
                true,
            );
            // With a null buffer llama_tokenize returns the NEGATIVE of the
            // token count it needs; that is the size query, not an error.
            let needed = needed.checked_abs().unwrap_or(0);
            let mut tokens = vec![0 as sys::llama_token; needed as usize];
            let written = sys::llama_tokenize(
                vocab,
                prompt_c.as_ptr(),
                text_len as c_int,
                tokens.as_mut_ptr(),
                tokens.len() as c_int,
                true,
                true,
            );
            #[allow(unused_mut)]
            if written < 0 {
                return Err(LocalError::Tokenize(written));
            }
            tokens.truncate(written as usize);
            timings.prepare_ms = elapsed_ms(started);
            timings.prompt_tokens = tokens.len();
            let started = std::time::Instant::now();
            decode_prompt(lctx, &mut tokens, sys::llama_n_batch(lctx) as usize)?;
            sys::llama_synchronize(lctx);
            timings.prompt_ms = elapsed_ms(started);
        } else {
            let input_text = sys::mtmd_input_text {
                text: prompt_c.as_ptr(),
                text_len,
                add_special: true,
                parse_special: true,
            };
            // `mtmd_tokenize` fills a chunk list the caller must allocate
            // first; passing null here was an access violation.
            let chunks = sys::mtmd_input_chunks_init();
            if chunks.is_null() {
                return Err(LocalError::Tokenize(-1));
            }
            let bitmaps = [bitmap as *const sys::mtmd_bitmap];
            let code = sys::mtmd_tokenize(mtmd, chunks, &input_text, bitmaps.as_ptr(), 1);
            if code != 0 {
                sys::mtmd_input_chunks_free(chunks);
                return Err(LocalError::Tokenize(code));
            }
            timings.prepare_ms = elapsed_ms(started);
            timings.prompt_tokens = sys::mtmd_helper_get_n_tokens(chunks);
            let started = std::time::Instant::now();
            let mut new_n_past: sys::llama_pos = 0;
            let code = sys::mtmd_helper_eval_chunks(
                mtmd,
                lctx,
                chunks,
                0,
                0,
                n_batch,
                true,
                &mut new_n_past,
            );
            sys::mtmd_input_chunks_free(chunks);
            if code != 0 {
                return Err(LocalError::Eval(code));
            }
            sys::llama_synchronize(lctx);
            timings.prompt_ms = elapsed_ms(started);
        }

        // Sampling loop.
        let chain_params = sys::llama_sampler_chain_default_params();
        let sampler = sys::llama_sampler_chain_init(chain_params);
        if sampler.is_null() {
            return Err(LocalError::Eval(-2));
        }
        if params.do_sample {
            sys::llama_sampler_chain_add(
                sampler,
                sys::llama_sampler_init_temp_ext(params.temperature as f32, 0.0, 1.0),
            );
            if params.top_k > 0 {
                sys::llama_sampler_chain_add(
                    sampler,
                    sys::llama_sampler_init_top_k(params.top_k as c_int),
                );
            }
            sys::llama_sampler_chain_add(
                sampler,
                sys::llama_sampler_init_top_p(params.top_p as f32, 1),
            );
            sys::llama_sampler_chain_add(sampler, sys::llama_sampler_init_dist(DEFAULT_SEED));
        } else {
            sys::llama_sampler_chain_add(sampler, sys::llama_sampler_init_greedy());
        }

        let mut output = String::new();
        let mut utf8 = Utf8Stream::default();
        let mut generated: u32 = 0;
        // Python VisibleCaptionLengthState + SuppressEosUntilVisibleMinLength
        // + VisibleCaptionMaxLengthCriteria, applied to the decoded token
        // stream: min/max bound the caption after the closing think tag,
        // reasoning gets its own generous budget.
        let mut visible_state = VisibleLengthState::new(params.max_tokens, params.disable_thinking);
        let mut canceled = false;
        let started = std::time::Instant::now();
        loop {
            if cancel.load(Ordering::Relaxed) {
                canceled = true;
                break;
            }
            let mut token = sys::llama_sampler_sample(sampler, lctx, -1);
            if sys::llama_vocab_is_eog(vocab, token) {
                // Suppress EOS until the visible caption reached
                // min_new_tokens: force-accept it as text and keep going
                // (llama.cpp chains have no logit bias by token id here).
                if visible_state.visible_token_count() >= params.min_new_tokens {
                    break;
                }
                if token < 0 {
                    break;
                }
            }
            if visible_state.past_budget(generated) {
                break;
            }
            sys::llama_sampler_accept(sampler, token);
            let text = utf8.push(&token_bytes(vocab, token));
            output.push_str(&text);
            // Gemma's closing reasoning marker is a single token, so it can
            // be mapped per piece for the visible-length budget.
            visible_state.feed(&text.replace("<channel|>", "</think>"), generated);
            generated += 1;
            if visible_state.visible_token_count() >= params.max_tokens {
                break;
            }
            let batch = sys::llama_batch_get_one(&mut token, 1);
            if sys::llama_decode(lctx, batch) != 0 {
                break;
            }
        }
        timings.generate_ms = elapsed_ms(started);
        timings.generated = generated;
        sys::llama_sampler_free(sampler);
        if canceled {
            // Never hand a half-written caption to the caller.
            return Err(LocalError::Canceled);
        }
        if params.keep_thinking && !params.disable_thinking {
            // The opening tag was part of our prompt, not the model's output.
            // Return the raw reply (newlines intact): the caller splits the
            // reasoning off into its own file.
            let full = if injected_open {
                format!("<think>\n{output}")
            } else {
                output
            };
            return Ok(crate::client::with_think_open(&full));
        }
        Ok(tidy_caption(&strip_think_block(&output)))
    })();
    sys::mtmd_bitmap_free(bitmap);
    result
}

/// What identifies a loaded model: a different key means a reload.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ModelKey {
    model_path: PathBuf,
    mmproj_path: Option<PathBuf>,
    n_gpu_layers: i32,
    kv_cache_8bit: bool,
    n_ctx: u32,
    n_threads: u32,
    image_min_tokens: u32,
    image_max_tokens: u32,
}

impl ModelKey {
    fn of(config: &LocalModelConfig) -> Self {
        Self {
            model_path: config.model_path.clone(),
            mmproj_path: config.mmproj_path.clone(),
            n_gpu_layers: config.n_gpu_layers,
            kv_cache_8bit: config.kv_cache_8bit,
            n_ctx: config.n_ctx,
            n_threads: config.n_threads,
            image_min_tokens: config.image_min_tokens,
            image_max_tokens: config.image_max_tokens,
        }
    }
}

/// A model, its context and (for vision models) its projector.
struct LoadedModel {
    key: ModelKey,
    model: *mut sys::llama_model,
    lctx: *mut sys::llama_context,
    mtmd: *mut sys::mtmd_context,
    n_batch: c_int,
}

// The raw pointers are only ever used by one captioning run at a time (the
// cache hands the model out by value), never concurrently.
unsafe impl Send for LoadedModel {}

impl LoadedModel {
    unsafe fn free(self) {
        tracing::info!("local captioning: freeing model");
        if !self.mtmd.is_null() {
            sys::mtmd_free(self.mtmd);
        }
        sys::llama_free(self.lctx);
        sys::llama_model_free(self.model);
        tracing::info!("local captioning: model freed");
    }
}

/// The model kept loaded between the steps of a chain.
static MODEL_CACHE: std::sync::Mutex<Option<LoadedModel>> = std::sync::Mutex::new(None);

/// Free the model kept loaded for chain steps (call when a chain ends or is
/// canceled, and before loading anything else that needs the memory).
pub fn release_cached_model() {
    let cached = MODEL_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take();
    if let Some(loaded) = cached {
        unsafe { loaded.free() };
    }
}

unsafe fn load_model(config: &LocalModelConfig) -> Result<LoadedModel, String> {
    // An image projector chosen as the main model is a common mix-up (the
    // two files sit side by side); say so instead of a cryptic engine error.
    if crate::catalog::gguf_architecture(&config.model_path).as_deref() == Some("clip") {
        return Err(format!(
            "{} is an image projector (mmproj), not a model. Choose the main model .gguf in \
             \"Model GGUF\" and put this file in \"mmproj GGUF\".",
            config.model_path.display()
        ));
    }
    let model_path = cstring(&config.model_path)?;
    let mut model_params = sys::llama_model_default_params();
    model_params.n_gpu_layers = config.n_gpu_layers;
    let model = sys::llama_model_load_from_file(model_path.as_ptr(), model_params);
    if model.is_null() {
        let mut detail = config.model_path.display().to_string();
        if let Some(arch) = crate::catalog::gguf_architecture(&config.model_path) {
            tracing::error!(architecture = %arch, "model failed to load");
            detail.push_str(&format!(
                " (architecture \"{arch}\"). If this is a very new model family, the \
                 llama.cpp bundled in this build may not support it yet - use the Remote \
                 API backend with an up-to-date llama-server, or update the app"
            ));
        }
        return Err(LocalError::ModelLoad(detail).to_string());
    }
    tracing::info!("local captioning: model weights loaded");
    let mut ctx_params = sys::llama_context_default_params();
    // A vision model turns each image into hundreds to thousands of
    // tokens (dynamic-resolution models like Qwen3-VL), so the context
    // must hold the image plus prompt plus caption.
    let n_ctx = if config.mmproj_path.is_some() {
        // Room for the image tokens plus the prompt and the caption.
        config.n_ctx.max(8192).max(config.image_max_tokens + 4096)
    } else {
        config.n_ctx
    };
    ctx_params.n_ctx = n_ctx;
    ctx_params.n_batch = 512;
    ctx_params.n_ubatch = 512;
    // Flash attention: llama.cpp's built-in FA CUDA kernels are the
    // Rust-stack equivalent of the Python app's SageAttention/
    // FlashAttention-2 options. With GPU offload we explicitly request it.
    if config.n_gpu_layers > 0 {
        ctx_params.flash_attn_type = sys::LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    // A quantized V cache needs Flash Attention: it is requested above with
    // GPU layers, and llama.cpp's default "auto" turns it on without them.
    if config.kv_cache_8bit {
        ctx_params.type_k = sys::GGML_TYPE_Q8_0;
        ctx_params.type_v = sys::GGML_TYPE_Q8_0;
    }
    let threads = thread_count(config.n_threads, config.n_gpu_layers);
    if let Some(threads) = threads {
        ctx_params.n_threads = threads;
        ctx_params.n_threads_batch = threads;
    }
    let lctx = sys::llama_init_from_model(model, ctx_params);
    if lctx.is_null() {
        sys::llama_model_free(model);
        return Err(
            LocalError::ContextLoad("llama_init_from_model returned null".to_owned()).to_string(),
        );
    }
    tracing::info!(n_ctx, "local captioning: context created");
    let mut mtmd: *mut sys::mtmd_context = std::ptr::null_mut();
    if let Some(mmproj_path) = &config.mmproj_path {
        tracing::info!(mmproj = %mmproj_path.display(), "local captioning: loading projector");
        if let Ok(mmproj_c) = cstring(mmproj_path) {
            let mut mtmd_params = sys::mtmd_context_params_default();
            mtmd_params.print_timings = false;
            mtmd_params.use_gpu = config.n_gpu_layers > 0;
            if let Some(threads) = threads {
                mtmd_params.n_threads = threads;
            }
            // Bound the image token count (Qwen-VL recommends >= 1024
            // for accuracy) so one big photo cannot overflow the context.
            let image_max = config.image_max_tokens.max(64);
            mtmd_params.image_min_tokens = config.image_min_tokens.clamp(1, image_max) as _;
            mtmd_params.image_max_tokens = image_max as _;
            mtmd = sys::mtmd_init_from_file(mmproj_c.as_ptr(), model, mtmd_params);
        }
        if mtmd.is_null() {
            sys::llama_free(lctx);
            sys::llama_model_free(model);
            return Err(LocalError::MmprojLoad(mmproj_path.display().to_string()).to_string());
        }
    }
    if mtmd.is_null() {
        tracing::warn!(
            "local captioning: no mmproj (image projector) configured - this model will \
             see only the text prompt, not the images"
        );
    }
    Ok(LoadedModel {
        key: ModelKey::of(config),
        model,
        lctx,
        mtmd,
        n_batch: ctx_params.n_batch as c_int,
    })
}

/// Caption a list of images sequentially with one loaded model.
/// Progress events are streamed through `send`.
///
/// With `keep_loaded` the model stays in memory afterwards so the next
/// chain step can reuse it (same model files and settings); a step with a
/// different model frees the old one first. Otherwise it is freed here.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn run_local_captioning(
    jobs: Vec<(usize, PathBuf)>,
    config: &LocalModelConfig,
    prompt: &dyn Fn(usize) -> String,
    params: &crate::client::GenerationParams,
    cancel: &AtomicBool,
    keep_loaded: bool,
    mut send: impl FnMut(LocalProgress),
) {
    init_backend();
    let mut fail = |message: String| {
        tracing::error!(%message, "local captioning failed");
        send(LocalProgress {
            index: 0,
            caption: None,
            error: Some(message),
            elapsed_seconds: 0.0,
        });
    };
    let key = ModelKey::of(config);
    let cached = MODEL_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take();
    let loaded = match cached {
        Some(loaded) if loaded.key == key => {
            tracing::info!("local captioning: reusing the loaded model");
            loaded
        }
        other => {
            if let Some(old) = other {
                unsafe { old.free() };
            }
            tracing::info!(
                model = %config.model_path.display(),
                gpu_layers = config.n_gpu_layers,
                images = jobs.len(),
                "local captioning: loading model"
            );
            match unsafe { load_model(config) } {
                Ok(loaded) => loaded,
                Err(message) => return fail(message),
            }
        }
    };
    unsafe {
        let vocab = sys::llama_model_get_vocab(loaded.model);
        tracing::info!("local captioning: ready, starting images");
        for (index, image_path) in jobs {
            tracing::debug!(image = %image_path.display(), "local captioning: image start");
            let started = std::time::Instant::now();
            let mut timings = ImageTimings::default();
            let (caption, error) = match caption_single(
                loaded.model,
                vocab,
                loaded.lctx,
                loaded.mtmd,
                &image_path,
                &prompt(index),
                params,
                cancel,
                loaded.n_batch,
                &mut timings,
            ) {
                Ok(caption) => {
                    tracing::info!(
                        image = %image_path.display(),
                        load_ms = timings.load_ms,
                        prepare_ms = timings.prepare_ms,
                        prompt_ms = timings.prompt_ms,
                        generate_ms = timings.generate_ms,
                        prompt_tokens = timings.prompt_tokens,
                        generated = timings.generated,
                        prompt_tokens_per_s =
                            tokens_per_second(timings.prompt_tokens as u64, timings.prompt_ms),
                        generate_tokens_per_s =
                            tokens_per_second(timings.generated.into(), timings.generate_ms),
                        "local captioning: image timings"
                    );
                    (Some(caption), None)
                }
                // Not reported: the image stays to be done.
                Err(LocalError::Canceled) => break,
                Err(error) => (None, Some(error.to_string())),
            };
            send(LocalProgress {
                index,
                caption,
                error,
                elapsed_seconds: started.elapsed().as_secs_f64(),
            });
            if cancel.load(Ordering::Relaxed) {
                break;
            }
        }
    }
    if keep_loaded && !cancel.load(Ordering::Relaxed) {
        *MODEL_CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(loaded);
    } else {
        unsafe { loaded.free() };
    }
}

/// Text-only single-turn chat with a local GGUF model - the in-app AI
/// comparison judge (Python `local_llama.judge_captions_local`). Greedy,
/// capped at `max_tokens`, think blocks left in the raw text for the
/// caller's JSON parser.
pub fn chat_local(
    model_path: &Path,
    n_gpu_layers: i32,
    n_ctx: u32,
    prompt: &str,
    max_tokens: u32,
) -> Result<String, LocalError> {
    init_backend();
    // Make room: a model kept loaded for chain steps would otherwise sit in
    // memory next to this one.
    release_cached_model();
    let model_c = cstring(model_path).map_err(|_| LocalError::Tokenize(-1))?;
    unsafe {
        let mut model_params = sys::llama_model_default_params();
        model_params.n_gpu_layers = n_gpu_layers;
        let model = sys::llama_model_load_from_file(model_c.as_ptr(), model_params);
        if model.is_null() {
            return Err(LocalError::ModelLoad(model_path.display().to_string()));
        }
        let vocab = sys::llama_model_get_vocab(model);
        let mut ctx_params = sys::llama_context_default_params();
        ctx_params.n_ctx = n_ctx;
        ctx_params.n_batch = 512;
        ctx_params.n_ubatch = 512;
        if let Some(threads) = thread_count(0, n_gpu_layers) {
            ctx_params.n_threads = threads;
            ctx_params.n_threads_batch = threads;
        }
        if n_gpu_layers > 0 {
            ctx_params.flash_attn_type = sys::LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        let lctx = sys::llama_init_from_model(model, ctx_params);
        if lctx.is_null() {
            sys::llama_model_free(model);
            return Err(LocalError::ContextLoad(
                "llama_init_from_model returned null".to_owned(),
            ));
        }
        let result = (|| {
            let full_prompt = format_chat(model, prompt);
            let prompt_c = CString::new(full_prompt).map_err(|_| LocalError::Tokenize(0))?;
            let text_len = prompt_c.as_bytes().len();
            let needed = sys::llama_tokenize(
                vocab,
                prompt_c.as_ptr(),
                text_len as c_int,
                std::ptr::null_mut(),
                0,
                true,
                true,
            );
            // With a null buffer llama_tokenize returns the NEGATIVE of the
            // token count it needs; that is the size query, not an error.
            let needed = needed.checked_abs().unwrap_or(0);
            let mut tokens = vec![0 as sys::llama_token; needed as usize];
            let written = sys::llama_tokenize(
                vocab,
                prompt_c.as_ptr(),
                text_len as c_int,
                tokens.as_mut_ptr(),
                tokens.len() as c_int,
                true,
                true,
            );
            if written < 0 {
                return Err(LocalError::Tokenize(written));
            }
            tokens.truncate(written as usize);
            decode_prompt(lctx, &mut tokens, sys::llama_n_batch(lctx) as usize)?;
            let chain_params = sys::llama_sampler_chain_default_params();
            let sampler = sys::llama_sampler_chain_init(chain_params);
            sys::llama_sampler_chain_add(sampler, sys::llama_sampler_init_greedy());
            let mut output = String::new();
            let mut utf8 = Utf8Stream::default();
            for _ in 0..max_tokens {
                let mut token = sys::llama_sampler_sample(sampler, lctx, -1);
                if sys::llama_vocab_is_eog(vocab, token) {
                    break;
                }
                sys::llama_sampler_accept(sampler, token);
                output.push_str(&utf8.push(&token_bytes(vocab, token)));
                let batch = sys::llama_batch_get_one(&mut token, 1);
                if sys::llama_decode(lctx, batch) != 0 {
                    break;
                }
            }
            sys::llama_sampler_free(sampler);
            Ok(output)
        })();
        sys::llama_free(lctx);
        sys::llama_model_free(model);
        result
    }
}

/// Python `local_llama.discover_gguf_models`: standalone GGUF files (no
/// mmproj projectors) under the Hugging Face cache and the app models dir,
/// sorted and de-duplicated.
pub fn discover_gguf_models(extra_directories: &[std::path::PathBuf]) -> Vec<std::path::PathBuf> {
    let mut roots: Vec<std::path::PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("USERPROFILE")
        .map(std::path::PathBuf::from)
        .or_else(dirs::home_dir)
    {
        roots.push(home.join(".cache").join("huggingface").join("hub"));
    }
    roots.extend(extra_directories.iter().cloned());
    let mut found: std::collections::BTreeSet<std::path::PathBuf> =
        std::collections::BTreeSet::new();
    fn walk(
        directory: &std::path::Path,
        found: &mut std::collections::BTreeSet<std::path::PathBuf>,
    ) {
        let Ok(entries) = std::fs::read_dir(directory) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let file_type = match entry.file_type() {
                Ok(file_type) => file_type,
                Err(_) => continue,
            };
            if file_type.is_dir() {
                walk(&path, found);
            } else if path.extension().and_then(|e| e.to_str()) == Some("gguf")
                && !path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_lowercase()
                    .contains("mmproj")
            {
                if let Ok(resolved) = path.canonicalize() {
                    found.insert(resolved);
                }
            }
        }
    }
    for root in roots {
        if root.is_dir() {
            walk(&root, &mut found);
        }
    }
    found.into_iter().collect()
}

#[cfg(test)]
mod visible_length_tests {
    use super::*;

    #[test]
    fn visible_count_is_zero_while_still_thinking() {
        let mut state = VisibleLengthState::new(10, false);
        for i in 0..4 {
            state.feed("x", i);
            assert_eq!(state.visible_token_count(), 0);
        }
    }

    #[test]
    fn visible_count_starts_after_closing_tag() {
        // Mirrors tests/test_visible_caption_length.py: the step that
        // reveals the tag counts 0 visible, the steps after it count up.
        let mut state = VisibleLengthState::new(10, false);
        state.feed("thin", 0);
        state.feed("king", 1);
        state.feed("</thi", 2);
        assert_eq!(state.visible_token_count(), 0);
        state.feed("nk> real", 3);
        assert_eq!(state.visible_token_count(), 0);
        state.feed("caption", 4);
        assert_eq!(state.visible_token_count(), 1);
        state.feed(" words", 5);
        assert_eq!(state.visible_token_count(), 2);
    }

    #[test]
    fn tag_split_across_window_still_detected() {
        let mut state = VisibleLengthState::new(100, false);
        for i in 0..31 {
            state.feed("x", i);
        }
        state.feed("<", 31);
        state.feed("/thi", 32);
        state.feed("nk>", 33);
        assert_eq!(state.visible_token_count(), 0);
        state.feed("done", 34);
        assert_eq!(state.visible_token_count(), 1);
    }

    #[test]
    fn budget_covers_thinking_plus_visible() {
        let state = VisibleLengthState::new(300, false);
        assert!(!state.past_budget(300));
        assert!(!state.past_budget(300 + THINKING_TOKEN_BUDGET - 1));
        assert!(state.past_budget(300 + THINKING_TOKEN_BUDGET));
    }

    #[test]
    fn disable_thinking_counts_every_token_as_visible() {
        let mut state = VisibleLengthState::new(3, true);
        state.feed("a", 0);
        assert_eq!(state.visible_token_count(), 1);
        state.feed("b", 1);
        assert_eq!(state.visible_token_count(), 2);
        assert!(!state.past_budget(2));
        assert!(state.past_budget(3));
    }

    #[test]
    fn thinking_never_closing_still_becomes_visible_at_budget() {
        // Python: past the thinking budget without a close tag, everything
        // so far is treated as visible so a caption is produced anyway.
        // The Rust loop reaches the same outcome via `past_budget` +
        // `strip_think_block` on the raw text; the state machine keeps
        // visible at 0 and the loop stops at max_tokens + budget.
        let state = VisibleLengthState::new(2, false);
        assert_eq!(state.budget, 2 + THINKING_TOKEN_BUDGET);
    }
}

#[cfg(test)]
mod clean_tests {
    use super::tidy_caption;

    #[test]
    fn drops_trailing_notes_and_flattens_newlines() {
        let raw = "A rifle on red cloth.\n \n  The light is even.  \n\n**Tags:** a b c\n**Additional Notes:** x\n[](end)";
        assert_eq!(
            tidy_caption(raw),
            "A rifle on red cloth. The light is even."
        );
    }

    #[test]
    fn plain_caption_is_unchanged() {
        assert_eq!(tidy_caption("One sentence."), "One sentence.");
    }

    #[test]
    fn leading_bold_text_is_kept() {
        assert_eq!(
            tidy_caption("**Bold** start\nthen text"),
            "**Bold** start then text"
        );
    }
}

#[cfg(test)]
mod stream_tests {
    use super::Utf8Stream;

    #[test]
    fn multibyte_character_split_across_tokens_is_held_back() {
        let bytes = "é猫".as_bytes(); // 2-byte + 3-byte characters
        let mut stream = Utf8Stream::default();
        assert_eq!(stream.push(&bytes[..1]), ""); // half of é
        assert_eq!(stream.push(&bytes[1..3]), "é"); // rest of é + start of 猫
        assert_eq!(stream.push(&bytes[3..]), "猫");
    }

    #[test]
    fn plain_text_passes_straight_through() {
        let mut stream = Utf8Stream::default();
        assert_eq!(stream.push(b" a girl"), " a girl");
    }
}

#[cfg(test)]
mod speed_tests {
    use super::*;

    #[test]
    fn tokens_per_second_handles_zero_time() {
        assert_eq!(tokens_per_second(10, 0), 0.0);
        assert_eq!(tokens_per_second(50, 2000), 25.0);
    }

    #[test]
    fn auto_threads_is_half_the_processors_but_at_least_four() {
        for (logical, threads) in [(1, 1), (4, 4), (8, 4), (16, 8), (32, 16)] {
            assert_eq!(auto_threads(logical), threads, "{logical} processors");
        }
    }

    #[test]
    fn threads_are_only_chosen_when_the_cpu_does_work() {
        assert_eq!(effective_threads(3, 999, 16), Some(3));
        assert_eq!(effective_threads(0, 20, 16), Some(8));
        assert_eq!(effective_threads(0, 0, 16), Some(8));
        assert_eq!(effective_threads(0, 999, 16), None);
        assert_eq!(effective_threads(0, -1, 16), None);
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn model_key_changes_with_anything_that_needs_a_reload() {
        let base = LocalModelConfig::default();
        assert_eq!(ModelKey::of(&base), ModelKey::of(&base.clone()));
        let mut other = base.clone();
        other.n_gpu_layers += 1;
        assert_ne!(ModelKey::of(&base), ModelKey::of(&other));
        let mut other = base.clone();
        other.mmproj_path = Some(PathBuf::from("mmproj.gguf"));
        assert_ne!(ModelKey::of(&base), ModelKey::of(&other));
    }

    #[test]
    fn releasing_an_empty_cache_is_a_no_op() {
        release_cached_model();
        release_cached_model();
    }
}

#[cfg(test)]
mod smoke_tests {
    use super::*;

    /// Runs a real model on the CPU. Set TAGGUI_SMOKE_MODEL and
    /// TAGGUI_SMOKE_MMPROJ to GGUF paths, then
    /// `cargo test -p tg-caption smoke -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs a GGUF model and projector"]
    fn smoke_captions_and_chats_on_cpu() {
        let path = |name: &str| {
            PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} is not set")))
        };
        let model_path = path("TAGGUI_SMOKE_MODEL");
        let dir = tempfile::tempdir().unwrap();
        let image_path = dir.path().join("smoke.png");
        image::RgbImage::from_fn(96, 64, |x, y| {
            image::Rgb([(x * 2) as u8, (y * 3) as u8, 128])
        })
        .save(&image_path)
        .unwrap();
        let config = LocalModelConfig {
            model_path: model_path.clone(),
            mmproj_path: Some(path("TAGGUI_SMOKE_MMPROJ")),
            ..LocalModelConfig::default()
        };
        let params = crate::client::GenerationParams {
            max_tokens: 24,
            do_sample: false,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            min_new_tokens: 1,
            disable_thinking: true,
            keep_thinking: false,
            image_max_side: 0,
            max_retries: 0,
        };
        let cancel = AtomicBool::new(false);
        let mut captions = Vec::new();
        run_local_captioning(
            vec![(0, image_path.clone()), (1, image_path)],
            &config,
            &|_| "Describe this image.".to_owned(),
            &params,
            &cancel,
            false,
            |progress| {
                assert_eq!(progress.error, None);
                captions.push(progress.caption.expect("a caption"));
            },
        );
        eprintln!("captions: {captions:?}");
        assert_eq!(captions.len(), 2);
        assert_eq!(captions[0], captions[1]);

        // Longer than one 512-token batch.
        let prompt = "the cat sat on the mat. ".repeat(120);
        let reply = chat_local(&model_path, 0, 4096, &prompt, 16).unwrap();
        eprintln!("reply: {reply:?}");
    }
}
