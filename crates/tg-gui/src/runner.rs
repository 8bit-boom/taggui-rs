//! Snapshot-driven captioning runs, shared by the main captioner, the
//! Compare Prompts dialog, model chains, and AI comparison. One entry
//! point per backend dispatch (formerly three private `start_*_captioning`
//! methods on `TagGuiApp`), parameterized by a `CaptionSettings` snapshot
//! instead of live app fields so a run keeps the settings it started with.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use tg_caption::client::{caption_image_with_retry, EndpointConfig, GenerationParams};
use tg_caption::local::{self, LocalModelConfig};
use tg_caption::prefetch::run_prefetched;
use tg_caption::wd_tagger::{preprocess_image, WdTaggerSettings};
use tg_core::postprocess::{validate_caption, PostProcess};
use tg_core::prompt_vars::StepOutput;
use tg_core::settings::CaptionSettings;
use tg_core::vllm::VllmSettings;

use crate::app::CaptionResult;

pub struct RunOptions<'a> {
    /// The full form snapshot for this run.
    pub settings: &'a CaptionSettings,
    /// Overrides the snapshot's prompt (Compare Prompts passes A/B here).
    pub prompt: Option<&'a str>,
    /// Joins WD tagger output, like the main app run.
    pub tag_separator: &'a str,
    pub targets: Vec<(usize, PathBuf)>,
    /// Leave the loaded model in memory afterwards so the next chain step
    /// can reuse it (the caller releases it when the chain ends).
    pub keep_models_loaded: bool,
    /// Earlier model-chain steps' captions per image, for `{step1}`,
    /// `{previous}`, `{captions}` ... in the prompt. `None` outside chains.
    pub step_outputs: Option<Arc<HashMap<PathBuf, Vec<StepOutput>>>>,
    /// Launcher settings for the "vLLM (this PC)" backend.
    pub vllm: &'a VllmSettings,
}

pub struct RunStart {
    pub workers: Vec<JoinHandle<()>>,
    /// Lines the caller should log (resolved model name, ...).
    pub log_lines: Vec<String>,
}

/// A warning for a local-model run that will stay on the CPU although this
/// build could use a GPU.
fn cpu_run_notice(gpu_build: bool, gpu_layers: i32) -> Option<&'static str> {
    (gpu_build && gpu_layers == 0).then_some(
        "GPU layers is 0, so this model runs on the CPU, which is much slower. \
         Set GPU layers to 999 to use the GPU.",
    )
}

/// Spawn the worker threads for one run. Validation failures that Python
/// raises before starting return `Err` with the user-facing message.
/// Expand `{tags}` / `{name}` / `{folder}` for one image. Tags come from
/// the sidecar on disk, so a model-chain step sees the previous step's
/// output.
fn image_prompt(
    template: &str,
    path: &Path,
    separator: &str,
    step_outputs: Option<&HashMap<PathBuf, Vec<StepOutput>>>,
    input_steps: &[u32],
    input_trust: &[(u32, u8)],
) -> String {
    let tags = tg_core::sidecar::read_tags(path, separator).unwrap_or_default();
    let steps = step_outputs
        .and_then(|outputs| outputs.get(path))
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    tg_core::prompt_vars::replace_template_variables_with_trust(
        template,
        &tags,
        path,
        steps,
        input_steps,
        input_trust,
    )
}

/// Post-process a model reply. When reasoning is being kept, split it off,
/// save it next to the image as `<name>.think.txt`, and return only the
/// answer (`tidy` also applies the local engine's caption cleanup). The
/// Output cleanup settings then run on the answer; an answer that cleans up
/// to nothing is a failure for this image. With `validate`, a refusal or
/// too-short caption is a failure too, so it is never saved.
fn finish_caption(
    image: &Path,
    raw: String,
    keep_thinking: bool,
    tidy: bool,
    validate: bool,
    post: &PostProcess,
) -> Result<String, String> {
    let answer = if keep_thinking {
        let (reasoning, answer) = tg_caption::client::split_reasoning(&raw);
        if let Some(reasoning) = reasoning {
            let path = image.with_extension("think.txt");
            if let Err(error) = std::fs::write(&path, format!("{reasoning}\n")) {
                tracing::warn!(path = %path.display(), %error, "could not save the reasoning file");
            }
        }
        if tidy {
            local::tidy_caption(&answer)
        } else {
            answer
        }
    } else {
        raw
    };
    let caption = post.apply(&answer);
    if caption.is_empty() {
        return Err(String::from("empty caption after cleanup"));
    }
    if validate {
        validate_caption(&caption)?;
    }
    Ok(caption)
}

/// Everything the request threads need, so that "vLLM (this PC)" can start
/// them after its server is up.
struct RequestRun {
    targets: Vec<(usize, PathBuf)>,
    cancel: Arc<AtomicBool>,
    sender: Sender<CaptionResult>,
    prompt: String,
    separator: String,
    post: PostProcess,
    step_outputs: Option<Arc<HashMap<PathBuf, Vec<StepOutput>>>>,
    input_steps: Vec<u32>,
    input_trust: Vec<(u32, u8)>,
    validate: bool,
    batch_size: usize,
    params: GenerationParams,
}

impl RequestRun {
    /// One thread per parallel request, all taking images from one queue.
    fn spawn(self, config: EndpointConfig) -> Vec<JoinHandle<()>> {
        let cancel = self.cancel;
        let sender = self.sender;
        let prompt = self.prompt;
        let post = self.post;
        let step_outputs = self.step_outputs;
        let input_steps = self.input_steps;
        let input_trust = self.input_trust;
        let validate = self.validate;
        let separator = self.separator;
        let queue = Arc::new(Mutex::new(VecDeque::from(self.targets)));
        let batch_size = self.batch_size;
        let params = Arc::new(self.params);
        (0..batch_size)
            .map(|_| {
                let queue = queue.clone();
                let cancel = cancel.clone();
                let sender = sender.clone();
                let config = config.clone();
                let params = params.clone();
                let prompt = prompt.clone();
                let separator = separator.clone();
                let post = post.clone();
                let step_outputs = step_outputs.clone();
                let input_steps = input_steps.clone();
                let input_trust = input_trust.clone();
                std::thread::spawn(move || loop {
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    let Some((index, path)) = queue.lock().unwrap().pop_front() else {
                        return;
                    };
                    let started = std::time::Instant::now();
                    let prompt = image_prompt(
                        &prompt,
                        &path,
                        &separator,
                        step_outputs.as_deref(),
                        &input_steps,
                        &input_trust,
                    );
                    let (caption, error) =
                        match caption_image_with_retry(&config, &path, &prompt, &params, &cancel) {
                            Ok(caption) => match finish_caption(
                                &path,
                                caption,
                                params.keep_thinking && !params.disable_thinking,
                                false,
                                validate,
                                &post,
                            ) {
                                Ok(caption) => (Some(caption), None),
                                Err(error) => (None, Some(error)),
                            },
                            Err(error) => (None, Some(error.to_string())),
                        };
                    let _ = sender.send(CaptionResult {
                        index,
                        caption,
                        error,
                        elapsed_seconds: started.elapsed().as_secs_f64(),
                    });
                })
            })
            .collect()
    }
}

pub fn spawn_caption_run(
    options: RunOptions<'_>,
    cancel: Arc<AtomicBool>,
    sender: Sender<CaptionResult>,
) -> Result<RunStart, String> {
    let settings = options.settings;
    // Output cleanup for language-model captions; the WD tagger's tags skip it.
    let post = PostProcess {
        strip_markdown: settings.strip_markdown,
        strip_preamble: settings.strip_preamble,
        collapse_whitespace: settings.collapse_whitespace,
        join_paragraphs: settings.join_paragraphs,
        trigger_word: settings.trigger_word.clone(),
        trigger_prepend: settings.trigger_prepend,
    };
    let validate = settings.validate_captions;
    tracing::info!(
        backend = %settings.backend,
        images = options.targets.len(),
        "caption run starting"
    );
    let prompt = options.prompt.unwrap_or(&settings.prompt).to_string();
    let params = GenerationParams {
        max_tokens: settings.max_tokens,
        do_sample: settings.do_sample,
        temperature: settings.temperature,
        top_k: settings.top_k,
        top_p: settings.top_p,
        repetition_penalty: settings.repetition_penalty,
        min_new_tokens: settings.min_new_tokens,
        disable_thinking: settings.disable_thinking,
        keep_thinking: settings.keep_thinking,
        image_max_side: settings.remote_max_side,
        max_retries: 2,
    };
    let targets = options.targets;
    let step_outputs = options.step_outputs;
    // Which earlier chain outputs this step reads (empty = all of them).
    let input_steps = settings.input_steps.clone();
    let input_trust: Vec<(u32, u8)> = settings
        .input_trust
        .iter()
        .map(|t| (t.step, t.level))
        .collect();
    let separator = options.tag_separator.to_owned();
    let batch_size = settings.batch_size.clamp(1, 64);
    let requests = |targets| RequestRun {
        targets,
        cancel: cancel.clone(),
        sender: sender.clone(),
        prompt: prompt.clone(),
        separator: separator.clone(),
        post: post.clone(),
        step_outputs: step_outputs.clone(),
        input_steps: input_steps.clone(),
        input_trust: input_trust.clone(),
        validate,
        batch_size,
        params: params.clone(),
    };
    let mut log_lines = Vec::new();
    let workers: Vec<JoinHandle<()>> = match settings.backend.as_str() {
        "local" => {
            let model_path = settings.local_model_path.trim().to_owned();
            if model_path.is_empty() || !Path::new(&model_path).is_file() {
                return Err(
                    "Set a valid GGUF model path first (download one via the Model Manager)."
                        .to_string(),
                );
            }
            let mut mmproj = settings.local_mmproj_path.trim().to_owned();
            if mmproj.is_empty() || !Path::new(&mmproj).is_file() {
                // Steps saved before the projector existed (or with a stale
                // path): look next to the model / in its companion repo.
                if let Some(found) = tg_caption::catalog::find_projector(Path::new(&model_path)) {
                    tracing::info!(mmproj = %found.display(), "projector found automatically");
                    mmproj = found.display().to_string();
                }
            }
            // A projector published in another repo (JoyCaption) that is not
            // on disk yet: the worker thread downloads it before starting.
            let mut projector_download: Option<(&'static str, &'static str, PathBuf)> = None;
            if mmproj.is_empty() || !Path::new(&mmproj).is_file() {
                let model = Path::new(&model_path);
                if let (Some((repo, file)), Some(root)) = (
                    tg_caption::catalog::companion_projector(&model_path),
                    model
                        .parent()
                        .and_then(|dir| dir.parent())
                        .and_then(|dir| dir.parent()),
                ) {
                    let dir = tg_caption::catalog::repo_dir(root, repo);
                    mmproj = dir.join(file).display().to_string();
                    projector_download = Some((repo, file, dir));
                }
            }
            if projector_download.is_none() && (mmproj.is_empty() || !Path::new(&mmproj).is_file())
            {
                return Err(format!(
                    "No image projector (mmproj) is set for {} - without it the model cannot \
                     see the images and would invent captions. Select the model again in the model list \
                     (it downloads the projector too) or set the mmproj path.",
                    Path::new(&model_path)
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default()
                ));
            }
            let config = LocalModelConfig {
                model_path: PathBuf::from(&model_path),
                mmproj_path: if mmproj.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(mmproj))
                },
                n_gpu_layers: settings.local_gpu_layers,
                kv_cache_8bit: settings.local_kv_cache_8bit,
                image_min_tokens: settings.image_min_tokens,
                image_max_tokens: settings.image_max_tokens,
                n_ctx: 4096,
                n_threads: 0,
            };
            let paths: std::collections::HashMap<usize, PathBuf> =
                targets.iter().cloned().collect();
            let separator = options.tag_separator.to_owned();
            let keep_thinking = params.keep_thinking && !params.disable_thinking;
            let keep_models_loaded = options.keep_models_loaded;
            tg_caption::wd_tagger::release_cached_tagger();
            crate::vllm_managed::release_idle();
            log_lines.extend(
                cpu_run_notice(
                    tg_caption::gpu::gpu_supported_build(),
                    settings.local_gpu_layers,
                )
                .map(str::to_owned),
            );
            let paths_for_result = paths.clone();
            vec![std::thread::spawn(move || {
                if let Some((repo, file, dir)) = projector_download {
                    tracing::info!(repo, file, "downloading the model's image projector");
                    let result =
                        tg_caption::hf::download_file(repo, file, None, &dir, &mut |_, _| {});
                    if let Err(error) = result {
                        let message = format!(
                            "Could not download the image projector {file} from {repo}: {error}"
                        );
                        for (index, _) in &targets {
                            let _ = sender.send(CaptionResult {
                                index: *index,
                                caption: None,
                                error: Some(message.clone()),
                                elapsed_seconds: 0.0,
                            });
                        }
                        return;
                    }
                }
                local::run_local_captioning(
                    targets,
                    &config,
                    &|index| {
                        paths
                            .get(&index)
                            .map(|path| {
                                image_prompt(
                                    &prompt,
                                    path,
                                    &separator,
                                    step_outputs.as_deref(),
                                    &input_steps,
                                    &input_trust,
                                )
                            })
                            .unwrap_or_else(|| prompt.clone())
                    },
                    &params,
                    &cancel,
                    keep_models_loaded,
                    |progress| {
                        let (caption, error) =
                            match (progress.caption, paths_for_result.get(&progress.index)) {
                                (Some(raw), Some(path)) => {
                                    match finish_caption(
                                        path,
                                        raw,
                                        keep_thinking,
                                        true,
                                        validate,
                                        &post,
                                    ) {
                                        Ok(caption) => (Some(caption), progress.error),
                                        Err(error) => (None, Some(error)),
                                    }
                                }
                                (caption, _) => (caption, progress.error),
                            };
                        let _ = sender.send(CaptionResult {
                            index: progress.index,
                            caption,
                            error,
                            elapsed_seconds: progress.elapsed_seconds,
                        });
                    },
                );
            })]
        }
        "wd_tagger" => {
            let model_path = settings.wd_model_path.trim().to_owned();
            if model_path.is_empty() || !Path::new(&model_path).is_file() {
                return Err("Set a valid WD tagger model.onnx path first \
                     (download one from the Model Manager)."
                    .to_string());
            }
            let wd_settings = WdTaggerSettings {
                min_probability: settings.wd_min_probability,
                max_tags: settings.wd_max_tags,
                tags_to_exclude: settings
                    .wd_tags_to_exclude
                    .split(',')
                    .map(|tag| tag.trim().replace('_', " "))
                    .filter(|tag| !tag.is_empty())
                    .collect(),
            };
            let separator = options.tag_separator.to_owned();
            let keep_models_loaded = options.keep_models_loaded;
            local::release_cached_model();
            crate::vllm_managed::release_idle();
            vec![std::thread::spawn(move || {
                let outcome = tg_caption::wd_tagger::with_cached_tagger(
                    Path::new(&model_path),
                    keep_models_loaded,
                    |tagger| {
                        let input_dimension = tagger.input_dimension();
                        // Time per image is measured between results, since
                        // the images are prepared ahead on a second thread.
                        let mut previous = std::time::Instant::now();
                        run_prefetched(
                            targets,
                            2,
                            &cancel,
                            |(_, path)| preprocess_image(path, input_dimension),
                            |(index, _), input| {
                                let tags = input
                                    .and_then(|input| tagger.tags_from_input(input, &wd_settings));
                                let (caption, error) = match tags {
                                    Ok(tags) => (
                                        Some(
                                            tags.iter()
                                                .map(|(tag, _)| tag.as_str())
                                                .collect::<Vec<&str>>()
                                                .join(&separator),
                                        ),
                                        None,
                                    ),
                                    Err(error) => (None, Some(error.to_string())),
                                };
                                let elapsed_seconds = previous.elapsed().as_secs_f64();
                                previous = std::time::Instant::now();
                                let _ = sender.send(CaptionResult {
                                    index,
                                    caption,
                                    error,
                                    elapsed_seconds,
                                });
                            },
                        );
                    },
                );
                if let Err(error) = outcome {
                    let _ = sender.send(CaptionResult {
                        index: usize::MAX,
                        caption: None,
                        error: Some(error.to_string()),
                        elapsed_seconds: 0.0,
                    });
                }
            })]
        }
        "vllm" => {
            let server = options.vllm.clone();
            let model = settings.vllm_model.trim().to_owned();
            // Report a missing model before anything starts.
            server.managed_command(&model, cfg!(windows))?;
            local::release_cached_model();
            tg_caption::wd_tagger::release_cached_tagger();
            let keep_models_loaded = options.keep_models_loaded;
            log_lines.push(format!(
                "Captioning with vLLM ({model}) on {} images",
                targets.len()
            ));
            let requests = requests(targets);
            let lease = crate::vllm_managed::lease();
            vec![std::thread::spawn(
                move || match crate::vllm_managed::ensure(&server, &model, &requests.cancel) {
                    Ok(config) => {
                        for worker in requests.spawn(config) {
                            let _ = worker.join();
                        }
                        drop(lease);
                        if !keep_models_loaded || cancel.load(Ordering::Relaxed) {
                            crate::vllm_managed::release_idle();
                        }
                    }
                    Err(message) => {
                        let _ = sender.send(CaptionResult {
                            index: usize::MAX,
                            caption: None,
                            error: Some(message),
                            elapsed_seconds: 0.0,
                        });
                    }
                },
            )]
        }
        _ => {
            local::release_cached_model();
            tg_caption::wd_tagger::release_cached_tagger();
            let config = EndpointConfig {
                base_url: settings.api_base_url.clone(),
                api_key: Some(settings.api_key.clone()),
                model_name: Some(settings.api_model_name.clone()),
            };
            // Fail fast like the Python app: resolve the server-side
            // model name before spawning anything.
            let model = config
                .resolve_model_name()
                .map_err(|error| format!("Cannot start captioning: {error}"))?;
            log_lines.push(format!(
                "Captioning with {model} on {} images",
                targets.len()
            ));
            crate::vllm_managed::release_idle();
            requests(targets).spawn(config)
        }
    };
    Ok(RunStart { workers, log_lines })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_notice_only_for_a_gpu_build_with_no_layers() {
        assert!(cpu_run_notice(true, 0).is_some_and(|line| line.contains("999")));
        assert_eq!(cpu_run_notice(true, 999), None);
        assert_eq!(cpu_run_notice(true, 20), None);
        assert_eq!(cpu_run_notice(false, 0), None);
    }

    #[test]
    fn caption_that_cleans_up_to_nothing_is_a_failure() {
        let post = PostProcess {
            strip_markdown: true,
            ..PostProcess::default()
        };
        let image = Path::new("/nonexistent/image.png");
        assert_eq!(
            finish_caption(image, "```\n```".into(), false, false, false, &post),
            Err(String::from("empty caption after cleanup"))
        );
        assert_eq!(
            finish_caption(image, "**Hi**".into(), false, false, false, &post),
            Ok(String::from("Hi"))
        );
    }

    #[test]
    fn refusal_is_a_failure_only_when_validation_is_on() {
        let post = PostProcess::default();
        let image = Path::new("/nonexistent/image.png");
        let refusal = "I'm sorry, I can't see the image.";
        assert_eq!(
            finish_caption(image, refusal.into(), false, false, true, &post),
            Err(format!("model refused: {refusal}"))
        );
        assert_eq!(
            finish_caption(image, refusal.into(), false, false, false, &post),
            Ok(refusal.to_string())
        );
    }

    #[test]
    fn kept_reasoning_is_saved_next_to_the_image() {
        let dir = tempfile::tempdir().unwrap();
        let image = dir.path().join("img.png");
        let post = PostProcess::default();
        assert_eq!(
            finish_caption(
                &image,
                "<think>plan</think>The caption".into(),
                true,
                false,
                false,
                &post
            ),
            Ok(String::from("The caption"))
        );
        let saved = std::fs::read_to_string(dir.path().join("img.think.txt")).unwrap();
        assert_eq!(saved, "plan\n");
    }

    #[test]
    fn no_reasoning_file_when_thinking_is_not_kept_or_absent() {
        let dir = tempfile::tempdir().unwrap();
        let image = dir.path().join("img.png");
        let post = PostProcess::default();
        // Kept-thinking mode but no reasoning in the reply: nothing to save.
        assert_eq!(
            finish_caption(&image, "A cat".into(), true, false, false, &post),
            Ok(String::from("A cat"))
        );
        // Thinking not kept: the reply is used as-is and nothing is written.
        assert_eq!(
            finish_caption(
                &image,
                "<think>plan</think>The caption".into(),
                false,
                false,
                false,
                &post
            ),
            Ok(String::from("<think>plan</think>The caption"))
        );
        assert!(!dir.path().join("img.think.txt").exists());
    }

    #[test]
    fn tidy_drops_trailing_extras_only_when_enabled() {
        let image = Path::new("/nonexistent/image.png");
        let post = PostProcess::default();
        let raw = "<think>plan</think>Line one\n**Notes**\nmore";
        assert_eq!(
            finish_caption(image, raw.into(), true, true, false, &post),
            Ok(String::from("Line one"))
        );
        assert_eq!(
            finish_caption(image, raw.into(), true, false, false, &post),
            Ok(String::from("Line one\n**Notes**\nmore"))
        );
    }

    #[test]
    fn short_caption_is_a_failure_only_when_validation_is_on() {
        let post = PostProcess::default();
        let image = Path::new("/nonexistent/image.png");
        assert_eq!(
            finish_caption(image, "ok".into(), false, false, true, &post),
            Err(String::from("caption is too short"))
        );
        assert_eq!(
            finish_caption(
                image,
                "A sorry-looking dog".into(),
                false,
                false,
                true,
                &post
            ),
            Ok(String::from("A sorry-looking dog"))
        );
    }

    #[test]
    fn image_prompt_expands_earlier_chain_steps_for_that_image() {
        use tg_core::prompt_vars::StepOutput;
        // No sidecar exists for this path, so tags read as empty.
        let dir = tempfile::tempdir().unwrap();
        let image = dir.path().join("img.png");
        let other = dir.path().join("other.png");
        let mut outputs: HashMap<PathBuf, Vec<StepOutput>> = HashMap::new();
        outputs.insert(
            image.clone(),
            vec![
                StepOutput {
                    label: "WD tagger".into(),
                    text: "1girl".into(),
                    is_tags: true,
                },
                StepOutput {
                    label: "Qwen".into(),
                    text: "A girl.".into(),
                    is_tags: false,
                },
            ],
        );
        assert_eq!(
            image_prompt(
                "{step1} | {previous}",
                &image,
                ",",
                Some(&outputs),
                &[],
                &[]
            ),
            "1girl | A girl."
        );
        assert_eq!(
            image_prompt("{captions}", &image, ",", Some(&outputs), &[], &[]),
            "Tags 1 (WD tagger): 1girl\n\nCaption 2 (Qwen): A girl."
        );
        // The step's picked inputs apply: only step 2, and {tags} stays the
        // sidecar's (empty here) because the tag output was not picked.
        assert_eq!(
            image_prompt("{inputs}|{tags}", &image, ",", Some(&outputs), &[2], &[]),
            "Caption 2 (Qwen): A girl.|"
        );
        // Another image has no outputs; normal runs pass no map at all.
        assert_eq!(
            image_prompt("[{step1}]", &other, ",", Some(&outputs), &[], &[]),
            "[]"
        );
        assert_eq!(image_prompt("[{step1}]", &image, ",", None, &[], &[]), "[]");
    }
}
