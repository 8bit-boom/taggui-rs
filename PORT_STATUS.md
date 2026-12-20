# Port status

Feature parity tracker for the Python -> Rust port. Python reference:
`8bit-boom/taggui` (this repo's FORK_NOTES.md documents the Python side).

Legend: **done** | partial | deferred | n/a (not applicable)

## Core data layer (tg-core)

| Python feature | Status | Notes |
|---|---|---|
| Sidecar `.txt` read/write | **done** | Byte-identical; golden-tested |
| Directory scan (formats, sort by path) | **done** | Dimensions via `image` crate |
| Tag separator settings | **done** | `config.toml`, not QSettings (documented divergence) |
| Caption positions (5) | **done** | Golden-tested |
| Find & replace (joined-caption semantics) | **done** | Python replacement templates translated |
| Rename/delete tags (whole-tag, regex) | **done** | |
| Batch sort/reverse keeping first tag | **done** | |
| Image list filter grammar | **done** | Full grammar, 43 golden-evaluated filters |
| `tokens:` filter (CLIP tokenizer) | **done** | Bundled tokenizer via HF `tokenizers` |

## GUI (tg-gui)

| Python feature | Status | Notes |
|---|---|---|
| Open folder | **done** | |
| Image list with thumbnails | **done** | List and grid views; Ctrl/Shift-click multi-selection (tag presets, Compare, chains and captioning act on it) |
| Image viewer (zoom/pan) | **done** | Scroll-zoom, drag-pan |
| Tag editor with save-on-change | **done** | |
| Keyboard navigation (Up/Down) | **done** | Ctrl+Z/Y undo/redo |
| Undo/redo stack | **done** | Snapshot-based, like Python |
| Image filters UI | **done** | |
| All-tags editor (rename/delete across images) | **done** | Extras panel: rename, delete everywhere (whole-tag + regex) |
| Tag autocomplete (Danbooru CSV) | **done** | Dataset tag frequencies merged most-used-first over the CSV (`extras.rs::merge_lists`); counts as hover text |
| Dataset statistics | **done** | Counts, avg tags, unique tags, aspect summary, top tags (click = filter) |
| Saved filters | **done** | Persisted in config.toml, apply/delete |
| Find & replace dialog UI | **done** | Extras panel (substring/whole-tag/regex, visible scope) |
| Batch reorder tags | **done** | Sort A-Z / reverse keeping first tag (visible images) |
| Export dataset | **done** | tags.csv, captions.txt, tag_frequency.csv into the dataset folder |
| EXIF orientation | **done** | Thumbnails and viewer |
| Tag presets dock | **done** | `presets.rs`: pane + edit dialog, Alt+1..9 toggles, add/remove semantics |
| Convert images dialog | **done** | `convert.rs`: format/quality/resize, optional delete-originals, summary window |
| Multi-image caption confirmation | **done** | `panels.rs::caption_confirm_window`; the finish "alert" is a log line (egui has no modal QMessageBox) |
| Model chains dialog | **done** | `chains.rs` over the shared `runner.rs`; TOML `model_chains` map |
| Chain merge step | **done** | `{step1}`..`{stepN}`, `{previous}`/`{last}`, `{captions}`/`{inputs}` expand from earlier steps' outputs per image (`tg-core::prompt_vars`, `chains.rs` records them with padding so numbering stays aligned). Each step picks which earlier outputs it reads (`CaptionSettings.input_steps`, the Selected step editor in Model Chains); WD tagger outputs are tagged as tags and feed `{tags}` when picked; "Do not add" keeps helper outputs out of the caption file; per-input trust (`CaptionSettings.input_trust`: low/medium/high, rendered as `[trust: ...]` marks plus a legend); prompt recipes (`tg-caption::prompt_templates`: merge, tags to prose, tags as hints). Unit-tested in `prompt_vars`, `runner` and `chains`; not a Python feature |
| AI comparison dialog | **done** | `ai_compare.rs` (GUI) + `tg-caption::ai_compare` (pure logic); Unsloth auto-detection n/a |

## Auto-captioning (tg-caption)

| Python feature | Status | Notes |
|---|---|---|
| Remote OpenAI-compatible endpoint (vLLM/SGLang) | **done** | Base64 JPEG, model auto-detect |
| Concurrent requests (batch size) | **done** | Thread pool, mpsc to UI |
| Generation params (tokens, sampling, temp) | **done** | |
| Think-block stripping | **done** | |
| Prompt template library | **done** | Generated from Python source |
| Per-image error isolation + failure summary | **done** | |
| Cancel mid-run | **done** | |
| Test-run mode (first N) | **done** | |
| ETA in progress UI | **done** | |
| **Local models** | **done** | Via llama.cpp GGUF + mtmd (`local.rs`): Qwen-VL-family chat format, mmproj vision, GPU offload via `n_gpu_layers` (CUDA/Vulkan builds), quantization via GGUF quants. Sequential (decode is single-threaded) |
| **WD Tagger (ONNX)** | **done** | `ort` crate; exact port of preprocessing (white composite, square pad, bicubic resize, RGB->BGR), kaomoji handling, category filtering, thresholds, sort, truncate |
| Model manager (downloads) | **done** | Built-in model list (`catalog.rs`: Qwen-VL GGUF + WD taggers) + persistent "Your models" (`user_models`); a model picker per backend shows downloaded/not-downloaded and downloads on click; auto-picks quant + mmproj (or model.onnx + selected_tags.csv) from any repo id; saves into the Settings models directory; `.part` files so interrupted downloads never look complete; delete removes files |
| GPU auto-detection + auto-setup | **done** | App detects GPUs at startup (nvidia-smi + Windows CIM), auto-offloads when the build matches, warns on CPU/GPU mismatch; install.bat auto-installs CUDA (NVIDIA) or the Vulkan SDK (AMD/Intel) and builds with the right feature; flash attention enabled automatically on GPU offload |
| Local transformers checkpoints (safetensors) | n/a | By design: local inference uses GGUF; the transformers architectures stay in the Python app |
| SageAttention / bnb quantization / attn picker | n/a | transformers-specific; GGUF quantization replaces them |
| Caption profiles | **done** | `presets.rs::profiles_row`; TOML map in config.toml (documented divergence from JSON-in-QSettings) |
| Compare prompts dialog | **done** | `compare.rs`: A/B prompts over sample images, no sidecar writes |
| Generation + load presets | **done** | `tg-caption::presets` (generated by `tools/gen_presets.py`); one-click apply of the keys the GGUF stack honors |
| Visible caption length | **done** | Local backend only (`local.rs::VisibleLengthState` in the decode loop): min/max tokens bound the text after the closing think tag, reasoning budget 1024. The remote API cannot bound server-side generation (documented divergence) |

## Documented divergences (intentional)

- Finish/cancel alerts and QMessageBox-style prompts are log lines or
  inline dialog states - egui has no blocking dialogs.
- Chains, comparisons and captioning run over the multi-selection when
  there is one (Ctrl/Shift-click), otherwise the visible (filter-passing)
  image list.
- Autocomplete count ties break alphabetically (deterministic) instead of
  Python's Counter first-seen order.
- `num_beams`, `length_penalty`, `no_repeat_ngram_size`, bitsandbytes
  quantization, megapixel budgets, and attention-implementation knobs in
  presets have no llama.cpp equivalent and are skipped on apply (values
  stay verbatim in the generated tables).
- `min_new_tokens` reaches remote servers as OpenAI `min_tokens` only when
  > 1 (exact Python parity); visible-length enforcement is local-only.

## Additions beyond the Python app / extra GUI work

| Feature | Notes |
|---|---|
| Settings window | Font size, UI scale, file types, separator (`\n`), autocomplete, models dir, Danbooru CSV, Reset Window Layout; applies live |
| Tag list editor | Select / delete / reorder (Up/Down), insertion mode + index, multi-image add, token counter |
| Export Dataset | CSV / JSON / JSONL / tag-frequency CSV / file list with scope picker (`tg-core::export`) |
| Detailed statistics | Token distribution, duplicate captions, aspect buckets, formats, size, copy report |
| Prompt template picker | Target model x purpose x captioner suffix |
| Prompt variables | `{tags}`, `{name}`, `{folder}`/`{directory}` expanded per image in the shared runner (tags read from the sidecar, so chain steps see earlier output); chain-only `{stepN}`, `{previous}`/`{last}`, `{captions}` (earlier steps' captions) |
| Per-backend settings | Switching backend saves/restores that backend's form settings |
| Skip already-tagged images | Also stored in profiles |
| Launch `vllm serve` | Remote API panel; command building in `tg-core::vllm`, process supervision in `vllm_server.rs`; vLLM is not bundled (Linux/WSL2/Docker, e.g. launcher `wsl vllm`) |
| `install.bat` CUDA arch | Builds llama.cpp CUDA kernels only for the installed GPU |
| Logging | **done** | `tracing` -> daily rolling file + stderr, `TAGGUI_LOG`/`RUST_LOG` filter, panic hook with backtrace, console mirrored, Settings "Open folder", synchronous writes, native llama/ggml log capture, `crash.log` from signal/SEH handlers, unclean-exit notice |
| Image reading | **done** | Content-sniffed decoding (`tg_core::imageio`), so a JPEG named `.png` loads (thumbnails, tagger, captioners) |
| Failures panel | Scrollable list, click to select, Copy errors, Retry failed (skips the confirm dialog) |
| Output cleanup | `tg-core::postprocess`: strip markdown / preambles, tidy whitespace, trigger word, refusal and empty-caption validation |
| Resilience | Retry with backoff for remote captioning; atomic settings save with corrupt-file backup; optional caption backup before runs; one undo step per run; interrupted captioning runs recorded in `.taggui-run` and resumable from the Auto-Captioner (**Resume interrupted run**) |
| Downloads | Resumable `.part` files, size verification, cancel button, readable HTTP errors |
| Dataset tools | Health check, near-duplicate finder (dHash), caption review mode, bulk normalize / add / remove tags |
| Performance | Parallel folder scan, per-folder image-dimension cache (`.taggui-cache`, keyed by size and mtime, safe to delete), virtualised image list, capped on-demand thumbnail cache, persistent decode workers |
| Viewer / accessibility | Zoom about cursor, fit/100% keys, status overlay, high-contrast setting, selection not colour-only |
| Prompt templates | 17 purposes (Basic and Detailed groups) x 6 target models x captioner suffixes |
| Responsive layout | Wide, Compact and Tiny layouts by window width; 560x400 minimum; Tools menu below 1250 points; View menu with Reset layout and hidden-panel notes; empty state with recent folders; auto/manual UI scale with a soft cap; `TAGGUI_WINDOW_SIZE` for testing |
