# TagGUI-rs User Guide

TagGUI-rs is a desktop app for preparing image datasets for training: it lets
you look through a folder of images, edit each image's tags or caption, and
generate captions automatically with a vision model. It reads and writes the
same sidecar `.txt` files as the original Python TagGUI, so the two apps can
work on the same folder.

Contents

1. [Quick start](#1-quick-start)
2. [How captions are stored](#2-how-captions-are-stored)
3. [The window](#3-the-window)
4. [Browsing and selecting images](#4-browsing-and-selecting-images)
5. [Editing tags](#5-editing-tags)
6. [Filtering images](#6-filtering-images)
7. [Tag presets](#7-tag-presets)
8. [Dataset tools](#8-dataset-tools)
9. [Auto-captioning](#9-auto-captioning)
10. [Prompt templates](#10-prompt-templates)
11. [Reasoning ("thinking") models](#11-reasoning-thinking-models)
12. [Model chains](#12-model-chains)
13. [Comparing prompts and models](#13-comparing-prompts-and-models)
14. [Models: downloading and managing](#14-models-downloading-and-managing)
15. [Running your own server](#15-running-your-own-server)
16. [Other tools](#16-other-tools)
17. [Settings](#17-settings)
18. [Keyboard shortcuts](#18-keyboard-shortcuts)
19. [Logs and crashes](#19-logs-and-crashes)
20. [Troubleshooting](#20-troubleshooting)
21. [Recipes](#21-recipes)

---

## 1. Quick start

1. Start the app (`taggui-rs.bat` on Windows after running `install.bat`, or
   `cargo run --release -p tg-gui`).
2. Press **Open Folder...** and choose a folder of images. You can also drag a
   folder onto the window. The app reopens your last folder at startup (this
   can be turned off in Settings).
3. Click an image in the list. Its tags appear in the **Tags** panel.
4. To caption automatically, open the **Auto-Captioner** panel, choose a
   backend and a model, write or pick a prompt, and press **Start**.

Everything you change is written to disk immediately. There is no Save button
for tags; use **Ctrl+Z** to undo.

## 2. How captions are stored

For every image `photo.jpg` the caption lives in `photo.txt` in the same
folder. The file holds the tags separated by the **tag separator** (by default
a comma and a space):

```
1girl, red hair, standing, outdoors
```

Notes:

* The separator is configurable (Settings). Use `\n` to put one tag per line.
* A caption written by a captioning model is stored as one "tag" containing the
  whole sentence, which is how most natural-language training sets work.
* The app only reads image files with the extensions listed in Settings
  (*File types to show in image list*). Formats are recognised by content, so a
  JPEG that is misnamed `.png` still opens.
* Reasoning files described in [section 11](#11-reasoning-thinking-models) are
  stored as `photo.think.txt`. They are not captions and are never loaded as
  tags.

## 3. The window

The window is made of panels that you can show or hide from the **View** menu
and resize by dragging their edges. The layout is remembered between sessions;
**Settings... > Reset Window Layout** restores the default.

| Panel | Where | What it does |
|---|---|---|
| Top bar | top | Open Folder, Recent folders, View menu, Settings, Convert Images, Open logs, Compare Prompts, the filter box, and the List / Grid switch |
| Saved filters | below the top bar | One-click access to filters you saved |
| Tag presets | left | Groups of tags you add to images with a click or `Alt+1`..`Alt+9` |
| Image list | left | All images, as a list with thumbnails or as a grid |
| Viewer | centre | The selected image; zoom and pan |
| Tags | right | Tags of the selected image: add, delete, reorder |
| Auto-Captioner | far right | Everything about automatic captioning |
| Dataset | bottom | Statistics, tag frequency, all-tags editor, find and replace, export |
| Console | bottom | A running log of what the app is doing, errors in red |

Hover over almost any label or button for a tooltip. The Console has **Clear**
and **Copy** buttons; copy its contents when reporting a problem.

### Small windows and scaling

The window has three layouts, chosen by its width:

* **Wide** (1200 points or more): every panel is shown side by side.
* **Compact** (700 to 1199 points): the tag presets panel is hidden, and the
  Tags and Auto-Captioner panels share one right-hand panel with two tabs.
* **Tiny** (under 700 points): a strip of four tabs (Viewer, Images, Tags,
  Caption) sits on top, and one page fills the window at a time.

The window cannot be made smaller than 560 x 400 points. Below 1250 points
wide, the top bar's tool buttons (Convert Images, Open logs, Health, Duplicates,
Review, Compare Prompts) move into one **Tools** menu.

The **View** menu shows or hides panels. A panel that is switched on but hidden
by the window's size is marked "(hidden at this window size)". **Show all
panels** switches every panel on again. **Reset layout** does the same, and also
forgets the remembered panel sizes and window positions.

The UI scale is set in **Settings**. In Auto mode it follows the monitor's
height. In Manual mode you choose the percentage. The scale is capped (soft cap) so
that a window still shows about 640 points of width, which keeps small windows usable.
Use **Ctrl+=** and **Ctrl+-** to change the scale and **Ctrl+0** to go back to
Auto.

To test a window size, start the app with the variable `TAGGUI_WINDOW_SIZE`
set to `WxH`, for example `TAGGUI_WINDOW_SIZE=800x600`. The size is not saved
to your settings.

## 4. Browsing and selecting images

* **List / Grid**: the switch in the top bar. The grid is useful for scanning
  many images quickly.
* **Up / Down** arrow keys move to the previous or next image.
* **Ctrl-click** adds or removes an image from the selection; **Shift-click**
  selects a range.
* In the viewer, scroll to zoom and drag to pan.

The selection matters for batch operations: captioning, chains and comparisons
run on the **multi-selection** when there is one, and otherwise on all images
currently **visible** (that is, the ones passing the filter).

## 5. Editing tags

Select a single image and use the **Tags** panel:

* Type in the add box and press **Enter** to add a tag. Autocomplete suggests
  tags that already occur in your dataset (most common first), and can also use
  a Danbooru tag list (Settings).
* Click the delete button (✕) beside a tag to remove it.
* Use the Up/Down controls to reorder tags.
* The *insertion mode* decides where a new tag goes (before the first tag,
  after the last, and so on) and a counter shows the token count of the
  caption.
* With several images selected, adding a tag adds it to all of them.

Every edit is saved at once. **Ctrl+Z** and **Ctrl+Y** undo and redo (the undo
stack covers tag edits, find and replace, preset use and captioning runs).

## 6. Filtering images

Type in the filter box at the top. The image list updates as you type. Press
**Clear** to reset. A filter you use often can be saved and then appears in
the **Saved filters** bar.

### Grammar

Words are case-insensitive. `NOT` binds tighter than `AND`, which binds tighter
than `OR`; use parentheses to group. Operators must be written explicitly.

| Filter | Matches |
|---|---|
| `tag:cat` | images that have the tag `cat` |
| `tag:"blue eyes"` | tags containing spaces need quotes |
| `caption:forest` | the caption text contains `forest` |
| `name:img_00` | the file name matches |
| `path:portraits` | the path matches |
| `ext:png` | file extension |
| `tags:>3` | number of tags (also `<`, `>=`, `<=`, `=`) |
| `chars:<200` | caption length in characters |
| `tokens:>75` | caption length in tokens |
| `width:>=1024`, `height:<768` | image size in pixels |
| `area:>1000000`, `mp:>2` | area in pixels, or megapixels |
| `ratio:>1.5` | aspect ratio (width / height) |
| `size:<2mb` | file size (`kb`, `mb`, `gb`) |
| `cat` | a bare word matches the caption or the path |

Examples:

```
tags:>3 AND ext:png
NOT tag:1boy
(tag:1girl OR tag:2girl) AND size:<2mb
tags:0                      # images with no tags yet
tokens:>75                  # captions too long for a 77-token text encoder
```

Clicking a tag in the Dataset panel's frequency list fills in
`tag:"<that tag>"` for you.

## 7. Tag presets

A preset is a named group of tags you add repeatedly, such as `quality tags` or
a trigger word.

* **New Preset...** creates one; the pencil (✎) edits it; **Delete preset**
  removes it.
* Click a preset to add its tags to the selected image(s). Presets are also
  bound to `Alt+1` .. `Alt+9`, in the order they appear.
* Use the remove option on a preset to take its tags away again.

## 8. Dataset tools

The **Dataset** panel at the bottom works on the whole folder:

* **Statistics**: image count, tag count, size, aspect ratio groups. **Detailed
  statistics** (press **Refresh**) shows the token distribution, duplicate
  captions, formats, sizes, and can **Copy report**.
* **Tag frequency**: the most common tags. Click one to filter by it.
* **All tags**:
  * **Rename**: change a tag across every image.
  * **Delete everywhere**: remove a tag from every image.
  * **Normalize tags (visible images)**: tick any of Trim, Lowercase,
    Underscores to spaces, Collapse spaces, Remove duplicates, Remove empty,
    then press **Normalize**.
  * **Add / remove a tag (visible images)**: type a tag, then **Add to all**
    (optionally *At start*) or **Remove from all**.
* **Batch reorder (visible images)**: **Sort A-Z (keep first)** or **Reverse
  (keep first)**. The first tag (often a trigger word) stays where it is.
* **Find and replace (visible images)**: enter *Find* and *Replace with*.
  *Whole tags only* limits matches to complete tags; *Use regex* treats the
  text as a regular expression. Only visible images are changed, so filter
  first to limit the scope.
* **Export...**: write the dataset to a file. Choose the scope (all, visible,
  selected) and the format: CSV, JSON, JSONL, tag-frequency CSV, or a file
  list.
* **Export training dataset...**: for fine-tuning a vision model with
  [Unsloth](https://unsloth.ai/docs/basics/vision-fine-tuning). Choose an empty
  folder outside the open one. It gets copies of the captioned images in the
  chosen scope (`images/`), `dataset.jsonl` with one example per image (your
  *Instruction* as the question, the caption as the answer), and
  `load_dataset.py`. In a training script,
  `from load_dataset import load_dataset` then `load_dataset()` gives the rows
  Unsloth's vision trainer takes.

All of these can be undone with **Ctrl+Z**.

Three report-only windows are opened from the top bar. They never change
files:

* **Health...**: lists images with no caption, too few or too many tags,
  duplicate or blank tags, over-long captions, small images, extreme aspect
  ratios or unreadable sizes. Thresholds are adjustable; click a row to
  select that image.
* **Duplicates...**: finds near-duplicate images by appearance. *Max
  difference* 0 means identical, higher is looser (default 4). Click a file
  name to select it. **Move extra copies to 'duplicates' folder...** moves
  every image except the first of each group into a `duplicates` subfolder of
  the dataset folder, together with its caption files, after a confirmation.
  Nothing is ever deleted.
* **Review...**: step through captions. **Approve** and **Flag** mark each
  image and advance to the next unreviewed one; **Retry flagged** re-captions
  the flagged images.

## 9. Auto-captioning

Open the **Auto-Captioner** panel. At the top it shows the detected GPU and
whether this build can use it (for example "build: CUDA (offloaded)").

### Choosing a backend

| Backend | Use it when |
|---|---|
| **Remote API** | you have an OpenAI-compatible server (vLLM, SGLang, llama-server, LM Studio...). Best for the newest or very large models. |
| **Local GGUF** | you want the app to run a model itself, offline, using llama.cpp. Needs a GGUF model file and, for vision models, an `mmproj` projector. |
| **WD Tagger** | you want booru-style tags (not sentences) from a WD / SmilingWolf ONNX tagger. Fast; uses the GPU on Windows. |

Each backend remembers its own settings.

### The common settings

* **Prompt**: the instruction sent with every image. You can use variables:
  `{tags}` (the image's current tags), `{name}` (file name), `{folder}` or
  `{directory}`. They are expanded per image, so a chain step can see the
  tags that an earlier step wrote.
* **Model chain variables** (only inside a [model chain](#12-model-chains)):
  * `{step1}`, `{step2}`, ... - the caption that step 1, step 2, ... produced
    for this image. `{step0}` and numbers past the last step are empty; a
    bare `{step}` is left as text.
  * `{previous}` or `{last}` - the caption of the most recent step (empty if
    that step produced nothing for this image).
  * `{captions}` (same as `{inputs}`) - the chosen earlier outputs, one per
    paragraph, labelled with their step number and model:
    `Caption 2 (Qwen3-VL): A girl smiles.`. A WD tagger output is labelled
    `Tags 1 (WD tagger): 1girl, smile`. Which outputs are chosen is set per
    step in the [Selected step editor](#merging-several-models-into-one-caption).
  * `{tags}` - normally the image's tags from its caption file. If you
    tick a WD tagger step as an input, the ticked tag outputs are used
    instead, so a tagger step set to *Do not add* can still feed a later
    step. With nothing ticked it always reads the caption file.
  * Outside a chain these expand to empty text.
  * Escape a literal brace with a backslash, as with the other variables:
    `\{step1\}`.
* **Prompt template**: ready-made prompts for a target image model; see
  [section 10](#10-prompt-templates).
* **Max tokens**: the longest caption to generate.
* **Thinking**: see [section 11](#11-reasoning-thinking-models).
* **Skip tagged images**: leave images that already have tags alone.
* **Test run (0 = off)**: caption only the first N images, to check your
  settings before a long run.
* **Caption position**: where the new text goes among the existing tags:
  *Insert before first tag*, *Insert after last tag*, *Overwrite first tag*,
  *Overwrite all tags*, or *Do not add to tags*.
* **Generation parameters** (collapsed): sampling, temperature, top-k, top-p,
  repetition penalty and minimum tokens. Leave them alone unless you know what
  you want; the *Load preset* and generation presets give good starting
  points.

**Generation preset** and **Load preset** (drop-downs with an **Apply** button)
fill in recommended values for a model so you do not have to look them up:

| Model | Generation preset sets | Load preset sets |
|---|---|---|
| Qwen3-VL / Qwen3.5 | temperature 0.7, top-p 0.8, top-k 20 | batch size 4, thinking off |
| Qwen3.8 27B | *Qwen3.8 (instruct)*: 0.7 / 0.8 / 20, 512 tokens. *Qwen3.8 (thinking)*: 1.0 / 0.95 / 20, 1024 tokens | batch size 2, thinking off |
| Gemma 4 | temperature 1.0, top-p 0.95, top-k 64 | small models (E2B / E4B / 12B): batch size 2; large (26B-A4B / 31B): batch size 1 |
| Inkling 2 Mini | temperature 1.0, 1024 tokens (its reasoning cannot be switched off completely, so it needs more room) | batch size 1 |
| JoyCaption | its recommended sampling and a 300-token limit | batch size 1 |

These are starting points taken from each model's own documentation. *Batch
size* is the number of simultaneous requests for the Remote API; the local
engine captions one image at a time. The presets that came from the original
Python app also list settings that only apply to that app (quantization,
attention); those are skipped here.

Press **Start**. A progress bar shows the count and an estimate; failures are
listed in red with the file name and reason; **Stop Captioning** cancels. A run
over many images asks for confirmation first. The whole run can be undone with
**Ctrl+Z**. When a run finishes with "Show alert when finished" ticked, the
app logs "Captioning has finished." and, if the window is in the background,
flashes its taskbar button (or bounces the dock icon on macOS) so you notice
it is done.

### Remote API

Fill in:

* **Server URL**: for example `http://127.0.0.1:8000/v1`.
* **API key**: only if the server needs one.
* **Model (blank = detect)**: leave it blank to use the first model the server
  reports.
* **Max image side (px)**: shrink the longest side of each image to this size
  before sending it (never enlarges). `0` sends the original. Useful to cut
  upload size for huge images; the server still applies its own limits.
* **Batch size**: how many requests run at the same time.

Start a server yourself, or let the app start one ([section 15](#15-running-your-own-server)).

### Local GGUF

Fill in:

* **Model GGUF**: the model weights.
* **mmproj GGUF**: the image projector. Without it a vision model cannot see
  the images, so the app refuses to run and tells you. If you picked a model
  from the catalog, the projector is selected for you; JoyCaption's projector
  is downloaded automatically if it is missing.
* **GPU layers**: `0` is CPU only; `999` puts everything that fits on the GPU.
  A build with GPU support warns in the console when a run starts with `0`,
  because the CPU is much slower.
* **Image tokens (min / max)**: how much detail the model gets from each image.
  Dynamic-resolution models (Qwen2.5-VL, Qwen3-VL, Qwen3.8) scale every image
  to between these token counts; about 1000 tokens is roughly one megapixel.
  The default is 2048 - 4096 (about 2 to 4 megapixels; lower it on a small GPU). Raise the maximum (up to 8192) to catch fine
  detail such as small text or thin tendrils, at the cost of speed and memory;
  lower it for faster runs. Fixed-resolution models (JoyCaption, LLaVA style)
  always use their native size and ignore this setting.

The easiest route is the **Model Manager** ([section 14](#14-models-downloading-and-managing)),
which downloads a model and fills these fields.

The model is loaded when a run starts and freed when it ends. In a model
chain, a model that two steps share stays loaded between them.

### WD Tagger

* **model.onnx path**: the tagger model. `selected_tags.csv` must be in the
  same folder (the Model Manager downloads both).
* **Min probability**: keep only tags the model is at least this sure about
  (0.35 is a common choice).
* **Max tags**: the most tags to keep per image.
* **Tags to exclude**: comma-separated tags never to add.

On Windows the tagger runs on the GPU through DirectML, which works with
NVIDIA, AMD and Intel cards and needs no CUDA install. If the GPU cannot run
the model, it uses the CPU instead. The log file in `logs` says which one was
used (search for `WD tagger:`). To force the CPU, set the environment variable
`TAGGUI_WD_CPU=1` before starting the app. Elsewhere the tagger runs on the CPU.

### Settings are remembered per model

The app remembers the Auto-Captioner settings for each model separately:
prompt, max tokens, sampling, thinking options, GPU layers, image token budget
and the like. When you choose a model you have used before (a local GGUF, a WD
tagger, or a remote server plus model name), its own settings come back and the
Console says "Restored the saved settings for this model." A model's settings
are stored when you start a run with it, when you switch to another model, and
when you close the app. A model you have never used keeps the values currently
on screen.

Not part of this memory, because they describe the job and not the model: the
backend, server URL and key, model file paths, *Caption position*, *Skip tagged
images* and *Test run*. When you start the app, the form reopens as you left it.
Profiles and chain steps apply their own full set of values and are not
overridden by this memory.

### Caption profiles

Everything in the Auto-Captioner (backend, paths, prompt, sampling, thinking
options) can be saved as a named **profile** with **Save Profile**, and loaded
or deleted from the profile row. Use profiles for setups such as "WD tags" and
"Qwen3.8 natural language".

### Stopping and continuing a job

While a captioning job is going, the folder holds a small hidden `.taggui-run`
file that records which images are done. If you stop the job, close the app, or
open another folder before every image is done, the file is kept. The
Auto-Captioner then shows **Continue captioning (N of M done, K left)**, also
after a restart. It captions only the images that are left, using the
Auto-Captioner settings as they are now, and the count keeps covering the whole
job if you stop again. An image that was still being captioned when you stopped
is done again, so a cut-off caption is not saved. Pressing the normal run button
starts a new job instead. A job that reports every image removes the file, and
deleting the file only forgets the job.

## 10. Prompt templates

The prompt box has a template picker with three choices and an **Insert prompt
template** button:

1. **Target model** - the image model you are training: SDXL, Flux.1, Flux.2,
   Z-Image, Krea 2 Turbo, or Anima. This sets the length and style (a short
   sentence for SDXL, paragraphs for Flux, Danbooru tags for Anima).
2. **Purpose**:

   | Purpose | For |
   |---|---|
   | General | any image |
   | Character | one recurring character of any kind (also handles non-human ones); leaves out fixed traits so the trigger word learns them |
   | Person | a real or realistic human: age, hair, eyes, skin, build, clothing, pose, setting |
   | Anime character | an anime or illustrated character: hair, eyes, outfit, accessories, pose, background |
   | Creature | non-human beings, described in full (body plan, surface, features) |
   | Detailed character | long-form character description (five to six paragraphs): overview and gender, head and face, body, clothing and gear layer by layer, pose, setting and lighting. Works for humans, anime and non-human characters |
   | Detailed creature | long-form creature description (five to seven paragraphs): body plan and scale, head, surface, limbs and tentacles, condition, pose, environment |
   | Detailed person | long-form description of a real or photographic person: apparent gender and age group, face and head, body, clothing layer by layer, accessories and tattoos, pose and gaze, setting, lighting and camera; does not guess the name |
   | Detailed anime character | long-form description of an anime or illustrated character: gender and age group, hair and eyes, non-human features (ears, tails, horns, wings) named by what they look like, outfit layers, pose, art style cues, background and lighting |
   | Detailed scene | an image with several people or creatures: the situation, each character in turn (with apparent gender), how they relate, the environment in layers, props and text, lighting and camera (five to six paragraphs) |
   | Cosmic horror | eldritch or cosmic-horror scenes: entity, setting, lighting and mood |
   | Style | content only, with no art-style words, so the style is learned implicitly |
   | Detailed style | the same, as a long-form description of the content |
   | Landscape | places |
   | Detailed landscape | places in layers: overview, foreground, middle ground, background and sky, life and structures, lighting |
   | Weapons | weapons and firearms |
   | Detailed weapons | weapons part by part: type, materials and condition, parts and markings, how it is held, setting |

3. **Captioner** - the model that will write the caption: Qwen3-VL, Qwen3.5,
   JoyCaption, Gemma 4, or Inkling 2 Mini. It appends one sentence that
   suits that model, for example "respond with only the final description".

The character templates (General, Character, Person, Anime character, Creature and the detailed ones) ask the model to state the character's apparent gender when it has one, and to leave gender out for monsters, aliens and entities that have none. The detailed templates produce 250-400 words, so choosing one raises **Max tokens** to 1024 if it was lower. For SDXL they are a single dense paragraph, because standard SDXL text encoders truncate long captions.

The templates for non-human subjects tell the model to describe what is
visible literally: name parts by what they look like (tendrils, carapace
plates, extra mouths), count limbs, eyes and mouths, describe the overall
shape and scale when there is no body plan, and not guess a species or a
franchise. Edit the inserted text freely afterwards.

## 11. Reasoning ("thinking") models

Some models (Qwen3.x, Gemma 4, Inkling) think before they answer. The
Auto-Captioner has a **Thinking** row:

* **Disable thinking**: ask the model to skip the reasoning. Faster, and nothing
  to clean up. Use this for plain captioning.
* **Save reasoning to .think.txt**: let the model think, write its reasoning to
  `<image>.think.txt` next to each image, and keep only the final answer as the
  caption. The caption stays clean. This option is unavailable while
  *Disable thinking* is on.

Reasoning in either `<think>...</think>` form or Gemma's
`<|channel>thought ... <channel|>` form is recognised. Without either option,
any reasoning the model produces is removed from the caption.

## 12. Model chains

A chain runs several captioning steps one after another over the same images,
for example **WD tags**, then **a natural-language caption**, then **a second
model's description**. Open it with **Model Chains...** in the Auto-Captioner.

To build a chain:

1. Set up the Auto-Captioner for the first step (backend, model, prompt,
   caption position, and so on).
2. In Model Chains, press **Add Current Settings as Step**.
3. Change the Auto-Captioner for the next step and add it too.
4. Reorder steps with **Move Up** / **Move Down**; **Remove Step** deletes one.
5. Press **Save As...** and give the chain a name. It appears in the drop-down
   next time.

To change a saved chain: choose it in the drop-down, then

* **Load Step** copies the selected step into the Auto-Captioner so you can
  change it, and **Replace Step** writes the Auto-Captioner back over the
  selected step (the step keeps its input picks, see below);
* add, remove and reorder steps as above;
* press **Save** to store your edits over the chain (or **Save As...** to make
  a copy). Edits are not stored until you save.

**Run Chain** runs every step in order over the images it covers: the
multi-selection if there is one, else the single selected image, else every
visible image (a confirmation names the count when more than one). Each step uses its own caption
position, so a first step set to *Overwrite all tags* followed by steps set to
*Insert after last tag* builds up a caption in layers. The window shows
step and image progress and a console. If a step fails for every image, you
are asked whether to continue with the next step. **Stop Chain** stops it, and **Continue Chain** picks it up where it
stopped, also after a restart, with the steps as they were when it started.

Between steps the app keeps the loaded model in memory when the next step uses
the same model, which saves the load time. It frees it when the chain ends or
the next step needs a different model.

### Merging several models into one caption

Every step's output is kept in memory for the images of the run, so a later
step can read it without the output ever being saved. Two things control this,
both set per step in the **Selected step** editor (click a step in the list):

* **Step N inputs** - one checkbox for each earlier step (`1. WD tagger
  (tags)`, `2. Qwen3-VL`, ...). Tick the steps whose outputs this step should
  read. Ticking nothing means **all earlier steps** (the window says so). Only
  earlier steps can be ticked; a pick that names the step itself or a later
  one is reported in the console when the chain starts and then ignored. The
  list shows the picks, for example `3. JoyCaption (Do not add) [uses 1,3]`.
  Moving or removing steps renumbers the picks, so each one keeps pointing at
  the same step.
* **Trust** - the drop-down beside each input: **Low**, **Medium** (default)
  or **High**. It is written into the prompt so the model knows how much to
  rely on that output. In `{captions}` / `{inputs}` a low or high output is
  labelled `[trust: low]` / `[trust: high]` and a one-line legend is added
  (low = only a hint, ignored where it disagrees with the image; high =
  reliable, kept unless the image clearly contradicts it). For a picked tagger
  in `{tags}`, a note is added after the tags when every picked tagger has the
  same low or high level. Medium adds nothing.
* **Keep this step's output out of the caption file (Do not add)** - the step
  still runs and its output is still available to the steps that read it, but
  the image's caption file is not changed. Untick it to write the output to the
  file again (the position goes back to *Insert after last tag*).

**Prompt recipe** fills the step's prompt box with a ready-made prompt. Pick
one from the drop-down:

* **Merge selected captions** - uses `{captions}`: the picked outputs,
  labelled, for the model to merge into one caption while it looks at the
  image.
* **Tags to natural language** - uses `{tags}`: the picked WD tagger output
  (or the file's tags when no tagger output is picked), turned into a
  description.
* **Describe with tags as hints** - uses `{tags}` as hints the model may
  ignore when they do not match the image.

**Checks.** The editor tells you whether a step uses tags and merged captions
properly. A green check says what the step reads ("Merges the captions of
step(s) 1, 2", "Reads the tags of step(s) 1"). An orange warning, also shown as
a warning sign in the step list and logged when the chain starts, points out
setups that will not work: variables used in the first step, `{captions}` with
no earlier step to read, `{tags}` with picks that include no tagger (so it
reads the caption file), inputs ticked but a prompt that never uses
`{captions}` or `{tags}`, a `{stepN}` that is not an earlier step, and a
"Do not add" step that no later step reads.
Warnings that can be repaired have a button beside them: **Add inputs to
prompt** (appends the captions or tags block for the ticked inputs), **Pick the
tagger** (ticks the earlier tagger steps) and **Write to caption file** (stops
keeping a step's output out of the file).
**Fix all** (under the step list) applies every one-click fix in the chain at
once, re-checking after each round. It only appears when a fix is available.

**Prompt template picker.** The editor has the same prompt template library as
the Auto-Captioner (target model, purpose, captioning model). Choose them and
press **Use as prompt** to set the step's prompt, with no need to leave the
window. The choices are shared with the Auto-Captioner's template picker and
remembered between sessions.

**Combining a recipe with a prompt template.** A recipe normally replaces the
step's prompt. Tick **Add to the current prompt instead of replacing it**
before choosing the recipe and the prompt is kept (for example one made with
the Auto-Captioner's prompt templates for a model and purpose, then captured
with *Add Current Settings as Step*), and a short block with the picked
captions (`{captions}`) or tags (`{tags}`) is added after it. Choosing the
same recipe twice does not add the block twice; with an empty prompt the full
recipe is used.

A recipe replaces the prompt text, and you can edit it afterwards. Picking a
recipe adds a line to the console.

Worked example - four steps, three of them only feed the last one:

1. Step 1: **WD Tagger**, caption position *Do not add*.
2. Step 2: **Qwen3-VL**, any prompt you like, caption position *Do not add*.
3. Step 3: **JoyCaption**, any prompt you like, caption position *Do not add*.
4. Step 4: the final model, with the **Merge selected captions** recipe,
   caption position *Overwrite all tags*. In **Step 4 inputs**, tick
   `1. WD tagger (tags)`, `2. Qwen3-VL` and `3. JoyCaption`.

Step 4 sees "Tags 1 (WD tagger): ...", "Caption 2 (Qwen3-VL): ...", "Caption 3
(JoyCaption): ..." for each image, looks at the image itself, and writes one
caption. Only step 4 is saved. Steps 1 to 3 still run and their outputs are
still available, they just leave the caption file untouched.

Notes:

* The recipe only fills the prompt box of the step. Change the step's model and
  position as you like.
* Models are reused between steps when the next step uses the same model (see
  above), so a merge chain that calls one model twice loads it once.
* A variable reads each image's own earlier outputs, so a step that failed for
  one image simply leaves that image's slot empty for later steps.
* **Replace Step** writes the Auto-Captioner's settings over the step, but
  keeps the step's input picks.

**Tags to prose** is a two-step recipe:

1. Step 1: **WD Tagger**, caption position *Do not add*. Its tags are kept for
   the next step, and the file is not touched.
2. Step 2: any language model with the **Tags to natural language** recipe, in
   **Step 2 inputs** tick `1. WD tagger (tags)`, caption position *Overwrite
   all tags*.

Step 2 replaces the tag list with the prose, so the caption file ends up
holding only the description.

## 13. Comparing prompts and models

* **Compare Prompts...** (top bar): captions a few images with prompt A and
  prompt B and shows the outputs side by side. Nothing is written to your
  dataset, so you can experiment freely.
* **AI Compare...** (Auto-Captioner): captions sample images with several
  candidates (prompt x generation preset), asks a judge model (a remote server
  or a local GGUF) to rank them, and lets you apply the winner. Nothing is
  written to the dataset until you apply a candidate.

Use these before a long run to choose a prompt, not after.

## 14. Models: downloading and managing

Open **Model Manager** at the bottom of the Auto-Captioner.

* **Your models** lists models already on disk (in the models directory from
  Settings). Select one to use it.
* **Add from Hugging Face (repository id)**: type a repository such as
  `ggml-org/gemma-4-12B-it-GGUF` and press **Find model files**. The app picks
  a suitable quantization and the image projector, and **Download** fetches
  them with progress.
* A quick-pick list offers ready-made choices: Qwen3-VL, Qwen2.5-VL, Qwen3.8
  27B, Gemma 4 (E2B, E4B, 12B, 26B-A4B, 31B), Inkling 2 Mini, and the WD
  taggers.

Size guide (4-bit): Gemma 4 E2B about 3 GB, E4B about 5 GB, 12B about 7 GB,
26B-A4B about 15 GB, 31B about 18 GB; Qwen3.8 27B about 20 GB. A model has to
fit in GPU memory to be fast; with less memory, lower **GPU layers** and expect
it to be slower.

**Engine support.** Local models run on the llama.cpp version bundled with the
app. A model from a family newer than that build (for example Inkling 2 Mini at
the time of writing) fails to load with a message naming the architecture. In
that case use the **Remote API** backend with an up-to-date `llama-server`
([section 15](#15-running-your-own-server)).

## 15. Running your own server

### vLLM (this PC)

Choose **vLLM (this PC)** as the Auto-Captioner backend to have the app start
vLLM, caption, and stop it again, with no server URL to fill in. It needs an
NVIDIA card and, on Windows, vLLM installed inside WSL.

1. Set **Model** to a Hugging Face model in its normal (not GGUF) format, such
   as `Qwen/Qwen3-VL-4B-Instruct`.
2. Run the Auto-Captioner. Loading the model takes minutes, and longer the first
   time while it downloads. The panel shows the server's latest output.

On Windows the app looks for vLLM in WSL at `~/vllm/bin/vllm`,
`~/.ndforge/vllm/bin/vllm` and on the `PATH`. Under **vLLM setup** you can give
another launcher, the port, how much GPU memory vLLM may take, the maximum
model length and extra arguments. Model chain steps can use this backend too;
consecutive steps with the same model keep it loaded.

### A server you keep running

In the **Remote API** backend, the **Launch local server** section starts a
server for you and fills in the URL when it is ready. Choose the server type:

* **vLLM** - runs `vllm serve <model>`. vLLM is installed separately (typically
  in WSL2 on Windows, using the launcher `wsl vllm`).
* **llama-server** - llama.cpp's server, for GGUF models.
  * Download `llama-server` from the llama.cpp releases and put it on your
    `PATH`, or set the launcher to its full path.
  * *Model* can be a Hugging Face reference such as
    `ggml-org/gemma-4-12B-it-GGUF:Q4_0` (downloaded by the server), or a local
    `.gguf` path with an `mmproj` file.
  * Quick buttons fill in common choices: *Use the selected local model*,
    *Inkling 2 Mini*, *Inkling 2 Mini (Unsloth)*, *Gemma 4 12B*, *Qwen3.8 27B*.
  * Files from Unsloth repositories use Unsloth's own layout and need
    Unsloth's `llama-server` build; `ggml-org` repositories need a mainline
    build (for Inkling 2 Mini, b12611 or newer).

For a server launched with `wsl ...`, **Stop** also ends it inside WSL, so it
does not keep holding GPU memory.

**Parallel requests** (under the server URL) sets how many images are sent at
once. vLLM in particular gets faster with 8 or 16 if the card has the memory.
Model chain steps keep the number they were added with.

Press **Start**, wait for the "ready" message in the Console, then run the
Auto-Captioner as usual. **Stop** ends the server. The app stops a server that
it started when you close it.

## 16. Other tools

* **Convert Images...** (top bar): batch-convert images to PNG, JPEG, WEBP,
  AVIF, BMP, TIFF or GIF, with a quality setting for lossy formats. You can
  delete the original files afterwards. The sidecar caption moves with the
  image.
* **Output cleanup** (Auto-Captioner): strips markdown, "Here is the
  caption:" preambles and extra whitespace, can join a multi-paragraph reply
  into one line ("Join paragraphs into one line", off by default so files
  stay identical to the Python TagGUI; detailed templates answer in several
  paragraphs), can add a trigger word at the start or end, and (on by default)
  skips captions that are empty or look like refusals so they never overwrite
  a good caption.
* **Failures list**: after a run, failed images appear under "N failed" with
  **Retry failed** and **Copy errors**; click a row to select that image.
* **Back up captions before each run** (Settings, on by default): copies
  existing `.txt` files into `.taggui-backup` first. The last 5 backups are
  kept; older ones are deleted after each new backup.
* **Open logs**: opens the folder that holds the log files.
* **Recent**: reopens a recently used folder.

## 17. Settings

Open **Settings...** from the top bar. Changes apply immediately.

* **Theme**: System, Dark or Light, and **High contrast text and outlines**.
* **Font size** (a slider, 8 to 32 pt) and **UI scale**.
* **UI scale: Auto or Manual.** Auto picks a size from your monitor (smaller
  screens get a smaller UI). Manual uses the **Scale (%)** slider (50 to
  250%). Switching from Auto to Manual starts at the scale you see.
* **Soft cap for small windows**: when a window is narrow, the UI is reduced
  so it stays at least 640 points wide. The note under the scale says
  "Reduced to N% to fit this window" when this happens.
* **Reset appearance** sets the font size to 16 pt, the scale to 100% and the
  mode to Auto.
* Settings from before this option keep their scale: a scale other than 100%
  is treated as Manual.
* **Image width in image list** and **Small image below** (thumbnail sizes).
* **File types to show in image list**.
* **Tag separator** and **Insert space after tag separator**.
* **Show tag autocomplete suggestions**, and the **Danbooru tag autocomplete
  CSV** for a larger tag vocabulary.
* **Auto-captioning models directory**: where downloaded models are kept.
* **Startup: Reopen the last folder**.
* **Log files**: shows the log folder with an **Open folder** button.
* **Reset Window Layout**.

Your settings file is `config.toml` in the app's configuration folder
(`%APPDATA%\taggui-rs` on Windows, `~/.config/taggui-rs` on Linux).

The folder gets a small hidden `.taggui-cache` file that speeds up reopening;
it is safe to delete.

## 18. Keyboard shortcuts

| Keys | Action |
|---|---|
| Up / Down | previous / next image |
| Ctrl+Z / Ctrl+Y | undo / redo |
| Ctrl-click, Shift-click | multi-select in the image list |
| Enter | add the typed tag |
| Alt+1 .. Alt+9 | apply tag preset 1 .. 9 |
| Home / End | first / last visible image |
| Page Up / Page Down | back / forward 10 images |
| Ctrl+F | focus the filter box |
| Ctrl+= (or Ctrl++) / Ctrl+- | UI scale up / down 10% (switches to Manual) |
| Ctrl+0 | UI scale back to Auto |
| F or double-click (viewer) | fit image to the window |
| 1 (viewer) | show the image at 100% |
| Scroll wheel (viewer) | zoom about the cursor |

Single-key shortcuts are ignored while you are typing in a text field.

## 19. Logs and crashes

The app writes a log file for each day and keeps the last 7. They are in a
`logs` folder next to the app (the project folder when you built from source).
The Console shows the same information and the path.

If the app crashes (including a crash inside the model engine), it writes
`crash.log` in the same folder. A small supervisor process notes the exit code
and the last log lines if the app is killed without a chance to write.

When you report a problem, attach the newest `taggui.<date>.log` and
`crash.log`. For more detail set the environment variable `TAGGUI_LOG=debug`
before starting.

With the local GGUF engine, the log has one "image timings" line per captioned
image: milliseconds spent loading the file, preparing (tokenizing and image
preprocessing), evaluating the prompt (including the vision encoder) and
generating, with token counts and tokens per second. At startup of the engine
it also lists the CPU and GPU features llama.cpp was built with (look for
`AVX2`). To include llama.cpp's own detailed messages, set
`TAGGUI_LOG=info,llama=debug`.

## 20. Troubleshooting

| Problem | What to do |
|---|---|
| "No image projector (mmproj) is set" | A vision model needs its `mmproj` file. Pick the model from the Model Manager so it is selected for you, or set **mmproj GGUF**. |
| Fine detail is missing from captions | Raise **Image tokens (min / max)** for Qwen-style local models (or lower **Max image side** limits on the server side), and use a larger model. |
| Captions describe things that are not in the image | The model ran without its projector, or the wrong projector is set. Check **mmproj GGUF** matches the model. |
| "model failed to load ... architecture ..." | The model is newer than the bundled engine. Use the Remote API backend with an up-to-date `llama-server`, or update the app. |
| Out of memory while loading or running | Lower **GPU layers**, choose a smaller model or quantization, or lower the **Max tokens**. |
| Captions start with "thought" or contain reasoning | Turn on **Disable thinking**, or **Save reasoning to .think.txt** to move it out of the caption. |
| Captions contain trailing notes or `**Tags:**` | The app already removes these; if one slips through, tighten the prompt ("respond with only the description"). |
| Tags are numbers | An old WD model file without a header. Re-download the tagger with the Model Manager so `selected_tags.csv` matches. |
| "only one environment is allowed per process" | Fixed in current builds; update and rebuild. |
| WD tagger will not load | Check that `selected_tags.csv` is next to `model.onnx`. |
| A model download stops or is cancelled | Start it again: the partial `.part` file is kept and resumes where it stopped. |
| Many images fail with "model refused" | Turn off **Skip captions that look like refusals** if your captions legitimately start that way, or reword the prompt. |
| Remote server not reachable | Check the **Server URL** (include `/v1`), that the server is running, and any firewall or WSL networking. |
| The app crashes | Look in the `logs` folder for `crash.log` and the newest log; attach both when reporting. |
| Build fails on Windows | Re-run `install.bat`; it is safe to repeat, and it falls back to a CPU build if the GPU build fails. |

## 21. Recipes

### A. Natural-language captions for a Flux or Z-Image LoRA

1. Open the folder. Use the filter `tags:0` to see uncaptioned images.
2. Auto-Captioner > backend **Remote API** (or **Local GGUF**) with a vision
   model such as Qwen3-VL or Gemma 4.
3. Pick the template: target *Flux.2*, purpose *General* (or *Character* for a
   person), captioner *Qwen3-VL*, then **Insert prompt template**.
4. Set a **Test run** of 5, press **Start**, and read the results.
5. Adjust the prompt until you like it, set **Test run** to 0, and run the
   whole set.
6. Review a few captions by hand in the Tags panel, then use **Find and
   replace** to correct anything systematic.

### B. Captioning a non-human character or monster dataset

1. Choose purpose **Creature** for a creature that should be described in full,
   or **Character** for one recurring character whose fixed features the
   trigger word should learn.
2. For scenes with eldritch entities choose **Cosmic horror**.
3. Use a captioner suffix that matches your model (for example Gemma 4).
4. Check a few captions for human words applied to non-human anatomy ("hair"
   for tendrils). If they appear, add a line to the prompt such as "refer to
   the tendrils as tendrils".
5. Add your trigger word as a tag preset and apply it to all images with
   `Alt+1`.

### C. A three-stage tag-and-caption chain

1. Step 1: **WD Tagger**, caption position *Overwrite all tags*.
2. Step 2: **Local GGUF** or **Remote API**, prompt
   `Describe this image in two sentences. Known tags: {tags}`, caption position
   *Insert after last tag*.
3. Step 3 (optional): a second model with a different prompt, same position.
4. Save the chain, select the images, and press **Run Chain**.

### D. Booru-style tags for an SDXL/Pony/Anima dataset

1. Backend **WD Tagger**, download a tagger such as a SmilingWolf WD v3 model.
2. Set **Min probability** 0.35 and **Max tags** 40.
3. Put the trigger word first with a tag preset, then **Sort A-Z (keep
   first)** from Batch reorder.

### E. Keep a model's reasoning for later

Turn on **Save reasoning to .think.txt**. Each image gets `name.think.txt` next
to it with the model's reasoning, and `name.txt` holds the clean caption. The
reasoning files are ignored by the app when it loads tags, and you can delete
them with your file manager when you no longer need them.
