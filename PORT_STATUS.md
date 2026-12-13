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
| Image list with thumbnails | **done** | List and grid views |
| Image viewer (zoom/pan) | **done** | Scroll-zoom, drag-pan |
| Tag editor with save-on-change | **done** | |
| Keyboard navigation (Up/Down) | **done** | Ctrl+Z/Y undo/redo |
| Undo/redo stack | **done** | Snapshot-based, like Python |
| Image filters UI | **done** | |
| All-tags editor (rename/delete across images) | **done** | Extras panel: rename, delete everywhere (whole-tag + regex) |
| Tag autocomplete (Danbooru CSV) | **done** | Suggestion buttons under the tag editor; most-used counts deferred |
| Dataset statistics | **done** | Counts, avg tags, unique tags, aspect summary, top tags (click = filter) |
| Saved filters | **done** | Persisted in config.toml, apply/delete |
| Find & replace dialog UI | **done** | Extras panel (substring/whole-tag/regex, visible scope) |
| Batch reorder tags | **done** | Sort A-Z / reverse keeping first tag (visible images) |
| Export dataset | **done** | tags.csv, captions.txt, tag_frequency.csv into the dataset folder |
| EXIF orientation | **done** | Thumbnails and viewer |
| Tag presets dock | **done** | Apply/remove on selected image, Alt+1..9 toggles, new/edit/delete dialogs |
| Convert images dialog | **done** | Visible images -> PNG/JPEG/WEBP/AVIF/BMP/TIFF/GIF, keeps stem so sidecars match, optional delete originals |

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
| Model manager (downloads) | **done** | HF repo file listing + streamed downloads with progress; quick-pick repos; auto-selects GGUF/mmproj/ONNX files from a repo |
| GPU auto-detection + auto-setup | **done** | App detects GPUs at startup (nvidia-smi + Windows CIM), auto-offloads when the build matches, warns on CPU/GPU mismatch; install.bat auto-installs CUDA (NVIDIA) or the Vulkan SDK (AMD/Intel) and builds with the right feature; flash attention enabled automatically on GPU offload |
| Local transformers checkpoints (safetensors) | n/a | By design: local inference uses GGUF; the transformers architectures stay in the Python app |
| SageAttention / bnb quantization / attn picker | n/a | transformers-specific; GGUF quantization replaces them |
| Caption profiles | **done** | Save/load/delete in the Auto-Captioner panel; stored in `config.toml` (divergence from QSettings JSON) |
| Compare prompts dialog | **done** | A/B prompts on selected images, side-by-side, never modifies captions |

## Image list

- **Grid view** (List/Grid toggle) and **multi-selection** (Ctrl-click toggle,
  Shift-click range) are done. Tag presets and Compare Prompts act on the
  whole selection.

## Added after auditing against the Python fork (FORK_NOTES.md)

| Python feature | Status | Notes |
|---|---|---|
| Autocomplete: dataset tags first, with counts | **done** | `stats::merged_suggestions`, tested; works without a Danbooru CSV too |
| Export Dataset dialog (CSV/JSON/JSONL/tag frequency/file list, scope) | **done** | `tg-core::export`, unit-tested against Python writer output |
| Dataset Statistics details (token distribution, duplicate captions, aspect buckets, formats, size, copy report) | **done** | `stats::compute_detailed` |
| Skip images that already have tags | **done** | Also saved in captioning profiles |
| Settings dialog (font size, UI scale, file types, separator incl. `\n`, autocomplete, models dir, Danbooru CSV) | **done** | Applies live (no restart needed) |
| Generation presets (Qwen / JoyCaption) + top-k/top-p/repetition penalty UI | **done** | Only the params this app exposes |
| Tag list editor: select, delete, reorder, insertion mode + index, multi-image add | **done** | Up/Down buttons instead of drag-and-drop |
| Token counter in the tag editor | **done** | |
| Prompt template variables `{tags}` `{name}` `{folder}`/`{directory}` (escapable) | **done** | `tg-core::prompt_vars`; applied per image in remote, local and compare runs |
| Model Chains (save/load/delete, add/remove/reorder steps, run) | **done** | Steps are full captioning-settings snapshots; runner reuses the normal captioning runs and restores the form afterwards. A step that fails for every image stops the chain (Python asks) |
| Prompt template picker (target model x purpose x captioner suffix) | **done** | Was only a library before; now in the Auto-Captioner panel |
| AI Compare (prompt x preset sweep, judge LLM ranking, Apply Winner, Unsloth detection) | **done** | `tg-caption::ai_compare` (unit-tested) + dialog. Judge = OpenAI-compatible server only; the in-app GGUF judge source is not ported |
| Per-model settings (switching backend saves/restores that backend's settings) | **done** | Keyed by backend (remote / local / WD tagger), since there is no transformers model list |
| Reset Window Layout | **done** | Button in Settings |
| Launch `vllm serve` from the app (model, port, GPU memory, max length, TP size, key, extra args; log view; auto-fills Remote API on ready) | **done** | New feature beyond the Python app. `tg-core::vllm` builds the command; `vllm_server.rs` supervises the process. vLLM itself is not bundled (Linux/WSL2/Docker; launcher can be `wsl vllm`) |
| Captioning acts on the multi-selection | **done** | Falls back to filtered images with a single selection |

## Remaining gaps

- **Load presets**, **Unload Model**, **multi-GPU parallel**, **torch.compile / KV-cache / attention picker / pixel budget** - n/a or transformers-specific
- Autocomplete uses prefix matching; Python's `QCompleter` default is also prefix matching, so no gap
- Drag-and-drop tag reordering (Up/Down buttons instead)
