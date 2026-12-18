//! Built-in list of downloadable local models, and the logic that picks
//! the right files out of a Hugging Face repository (the Rust analogue of
//! the Python app's `MODELS` list + Model Manager).
//!
//! Local captioning here runs through llama.cpp, so the vision-language
//! entries are GGUF repositories (a quantized model plus its `mmproj`
//! vision projector). Taggers are ONNX repositories.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// GGUF vision-language model (+ mmproj projector), run by llama.cpp.
    Gguf,
    /// WD tagger: `model.onnx` + `selected_tags.csv`.
    WdTagger,
}

#[derive(Debug, Clone, Copy)]
pub struct CatalogEntry {
    pub repo: &'static str,
    pub kind: ModelKind,
    /// Short note shown next to the name (rough download size class).
    pub note: &'static str,
}

/// Vision models whose projector (`mmproj`) is published in a different
/// repository than the weights: `(substring of the model repo name,
/// projector repo, projector file)`. Without the projector a model cannot
/// see images.
pub const COMPANION_PROJECTORS: &[(&str, &str, &str)] = &[(
    "joycaption-beta-one",
    "concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf",
    "llama-joycaption-beta-one-llava-mmproj-model-f16.gguf",
)];

/// The separate projector repo and file for `repo`, if it needs one.
pub fn companion_projector(repo: &str) -> Option<(&'static str, &'static str)> {
    let lower = repo.to_lowercase();
    COMPANION_PROJECTORS
        .iter()
        .find(|(needle, _, _)| lower.contains(needle))
        .map(|(_, projector_repo, file)| (*projector_repo, *file))
}

/// Find the projector for a GGUF vision model given only its file path
/// (models live in `<models_dir>/<owner>/<repo>/<file>`): an `mmproj` file
/// next to it, else the companion projector repo's file if downloaded.
pub fn find_projector(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let sibling = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .filter(|path| {
            path.file_name()
                .is_some_and(|name| name.to_string_lossy().to_lowercase().contains("mmproj"))
        })
        .min_by_key(|path| {
            // Prefer f16 projectors, like `pick_files`.
            let name = path.to_string_lossy().to_lowercase();
            (!name.contains("f16"), name)
        });
    if sibling.is_some() {
        return sibling;
    }
    let (projector_repo, file) = companion_projector(&model_path.to_string_lossy())?;
    // dir = <models_dir>/<owner>/<repo>
    let models_dir = dir.parent()?.parent()?;
    let path = repo_dir(models_dir, projector_repo).join(file);
    path.is_file().then_some(path)
}

/// Read `general.architecture` from a GGUF file's header (None if the
/// file is not a readable GGUF). Used to explain load failures: a brand-new
/// architecture the bundled llama.cpp does not know yet.
pub fn gguf_architecture(path: &Path) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};
    fn read_u32(file: &mut std::fs::File) -> Option<u32> {
        let mut buf = [0u8; 4];
        file.read_exact(&mut buf).ok()?;
        Some(u32::from_le_bytes(buf))
    }
    fn read_u64(file: &mut std::fs::File) -> Option<u64> {
        let mut buf = [0u8; 8];
        file.read_exact(&mut buf).ok()?;
        Some(u64::from_le_bytes(buf))
    }
    fn read_string(file: &mut std::fs::File) -> Option<String> {
        let length = read_u64(file)?;
        if length > 1 << 20 {
            return None;
        }
        let mut buf = vec![0u8; length as usize];
        file.read_exact(&mut buf).ok()?;
        String::from_utf8(buf).ok()
    }
    /// Skip one value of GGUF type `kind`.
    fn skip_value(file: &mut std::fs::File, kind: u32) -> Option<()> {
        let fixed = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                let length = read_u64(file)?;
                file.seek(SeekFrom::Current(i64::try_from(length).ok()?))
                    .ok()?;
                return Some(());
            }
            9 => {
                let item_kind = read_u32(file)?;
                let count = read_u64(file)?;
                for _ in 0..count.min(10_000_000) {
                    skip_value(file, item_kind)?;
                }
                return Some(());
            }
            _ => return None,
        };
        file.seek(SeekFrom::Current(fixed)).ok()?;
        Some(())
    }
    let mut file = std::fs::File::open(path).ok()?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let _version = read_u32(&mut file)?;
    let _tensors = read_u64(&mut file)?;
    let entries = read_u64(&mut file)?;
    for _ in 0..entries.min(4096) {
        let key = read_string(&mut file)?;
        let kind = read_u32(&mut file)?;
        if key == "general.architecture" && kind == 8 {
            return read_string(&mut file);
        }
        skip_value(&mut file, kind)?;
    }
    None
}

/// Built-in models, in display order.
pub const CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        repo: "Qwen/Qwen3-VL-2B-Instruct-GGUF",
        kind: ModelKind::Gguf,
        note: "small",
    },
    CatalogEntry {
        repo: "Qwen/Qwen3-VL-4B-Instruct-GGUF",
        kind: ModelKind::Gguf,
        note: "medium",
    },
    CatalogEntry {
        repo: "Qwen/Qwen3-VL-8B-Instruct-GGUF",
        kind: ModelKind::Gguf,
        note: "large",
    },
    CatalogEntry {
        repo: "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF",
        kind: ModelKind::Gguf,
        note: "small",
    },
    CatalogEntry {
        repo: "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
        kind: ModelKind::Gguf,
        note: "large",
    },
    CatalogEntry {
        repo: "ggml-org/Qwen2.5-VL-32B-Instruct-GGUF",
        kind: ModelKind::Gguf,
        note: "very large",
    },
    CatalogEntry {
        repo: "ggml-org/gemma-4-E2B-it-GGUF",
        kind: ModelKind::Gguf,
        note: "Gemma 4, tiny, ~3 GB",
    },
    CatalogEntry {
        repo: "ggml-org/gemma-4-E4B-it-GGUF",
        kind: ModelKind::Gguf,
        note: "Gemma 4, small, ~5 GB",
    },
    CatalogEntry {
        repo: "ggml-org/gemma-4-12B-it-GGUF",
        kind: ModelKind::Gguf,
        note: "Gemma 4, medium, ~7 GB",
    },
    CatalogEntry {
        repo: "ggml-org/gemma-4-26B-A4B-it-GGUF",
        kind: ModelKind::Gguf,
        note: "Gemma 4 MoE, large, ~15 GB",
    },
    CatalogEntry {
        repo: "ggml-org/gemma-4-31B-it-GGUF",
        kind: ModelKind::Gguf,
        note: "Gemma 4, very large, ~18 GB",
    },
    CatalogEntry {
        repo: "ggml-org/Qwen3.8-27B-GGUF",
        kind: ModelKind::Gguf,
        note: "very large, ~20 GB",
    },
    CatalogEntry {
        repo: "ggml-org/Inkling-2-Mini-GGUF",
        kind: ModelKind::Gguf,
        note: "very large MoE, ~18 GB; needs llama.cpp b12611+ (newer than this build)",
    },
    CatalogEntry {
        repo: "SmilingWolf/wd-eva02-large-tagger-v3",
        kind: ModelKind::WdTagger,
        note: "best quality",
    },
    CatalogEntry {
        repo: "SmilingWolf/wd-vit-large-tagger-v3",
        kind: ModelKind::WdTagger,
        note: "",
    },
    CatalogEntry {
        repo: "SmilingWolf/wd-swinv2-tagger-v3",
        kind: ModelKind::WdTagger,
        note: "",
    },
    CatalogEntry {
        repo: "SmilingWolf/wd-convnext-tagger-v3",
        kind: ModelKind::WdTagger,
        note: "",
    },
    CatalogEntry {
        repo: "SmilingWolf/wd-vit-tagger-v3",
        kind: ModelKind::WdTagger,
        note: "fast",
    },
    CatalogEntry {
        repo: "SmilingWolf/wd-v1-4-moat-tagger-v2",
        kind: ModelKind::WdTagger,
        note: "v2",
    },
    CatalogEntry {
        repo: "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
        kind: ModelKind::WdTagger,
        note: "v2",
    },
    CatalogEntry {
        repo: "SmilingWolf/wd-v1-4-convnext-tagger-v2",
        kind: ModelKind::WdTagger,
        note: "v2",
    },
    CatalogEntry {
        repo: "SmilingWolf/wd-v1-4-convnextv2-tagger-v2",
        kind: ModelKind::WdTagger,
        note: "v2",
    },
    CatalogEntry {
        repo: "SmilingWolf/wd-v1-4-vit-tagger-v2",
        kind: ModelKind::WdTagger,
        note: "v2",
    },
];

/// Guess the kind of a repository from its file list (user-added repos).
pub fn detect_kind(files: &[String]) -> Option<ModelKind> {
    let has = |suffix: &str| files.iter().any(|f| f.to_lowercase().ends_with(suffix));
    if has("selected_tags.csv") && has(".onnx") {
        Some(ModelKind::WdTagger)
    } else if has(".gguf") {
        Some(ModelKind::Gguf)
    } else {
        None
    }
}

/// The kind of `repo`: the catalog's, else a guess from the repo name.
pub fn kind_of_repo(repo: &str) -> ModelKind {
    if let Some(entry) = CATALOG.iter().find(|entry| entry.repo == repo) {
        return entry.kind;
    }
    let lower = repo.to_lowercase();
    if lower.contains("tagger") || lower.contains("wd-") {
        ModelKind::WdTagger
    } else {
        ModelKind::Gguf
    }
}

/// Position of `needle` in `order` (earlier = preferred); unknown = last.
fn rank(name: &str, order: &[&str]) -> usize {
    let lower = name.to_lowercase();
    order
        .iter()
        .position(|key| lower.contains(key))
        .unwrap_or(order.len())
}

/// Split a shard name `stem-00001-of-00003.gguf` into `(stem, index)`.
fn shard_info(name: &str) -> Option<(String, u32)> {
    let stem = name.strip_suffix(".gguf")?;
    let (head, total) = stem.rsplit_once("-of-")?;
    if total.len() != 5 || !total.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, index) = head.rsplit_once('-')?;
    if index.len() != 5 || !index.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((format!("{prefix}-of-{total}"), index.parse().ok()?))
}

/// Pick the files to download from a repo's file list. For GGUF repos:
/// one quantization (all shards if split) plus one mmproj projector. For
/// taggers: the ONNX model and `selected_tags.csv`. The first returned
/// file is the model itself (the first shard when split).
pub fn pick_files(kind: ModelKind, files: &[String]) -> Vec<String> {
    match kind {
        ModelKind::WdTagger => {
            let mut picked = Vec::new();
            if let Some(model) = files
                .iter()
                .find(|f| f.as_str() == "model.onnx")
                .or_else(|| files.iter().find(|f| f.to_lowercase().ends_with(".onnx")))
            {
                picked.push(model.clone());
            }
            if let Some(tags) = files
                .iter()
                .find(|f| f.to_lowercase().ends_with("selected_tags.csv"))
            {
                picked.push(tags.clone());
            }
            picked
        }
        ModelKind::Gguf => {
            let ggufs: Vec<&String> = files
                .iter()
                .filter(|f| f.to_lowercase().ends_with(".gguf"))
                .collect();
            let is_mmproj = |f: &str| f.to_lowercase().contains("mmproj");
            // Not standalone models: importance matrices and the speculative
            // decoding drafters published next to some repos' weights.
            let is_auxiliary = |f: &str| {
                let lower = f.to_lowercase();
                let mut parts: Vec<&str> = lower.split('/').collect();
                let file_name = parts.pop().unwrap_or_default();
                // A drafter is marked by a leading "mtp-" style prefix on the
                // file, or by living in a folder of that name - not by the
                // word appearing inside a model's own name (e.g. a repo
                // called "...-MAX-MTP-GGUF" whose weights are real models).
                ["imatrix", "mtp", "dflash", "dspark", "draft"]
                    .iter()
                    .any(|marker| {
                        let prefixed = file_name.strip_prefix(marker).is_some_and(|rest| {
                            rest.is_empty() || rest.starts_with(['-', '_', '.'])
                        });
                        prefixed || parts.iter().any(|dir| dir == marker)
                    })
            };
            let mut models: Vec<&String> = ggufs
                .iter()
                .copied()
                .filter(|f| !is_mmproj(f.as_str()) && !is_auxiliary(f.as_str()))
                .collect();
            models.sort_by_key(|f| {
                rank(
                    f,
                    &[
                        "q4_k_m", "q4_k_s", "iq4_nl", "iq4_xs", "q5_k_m", "q5_k_s", "q6_k", "q4_0",
                        "q8_0",
                    ],
                )
            });
            let mut picked: Vec<String> = Vec::new();
            if let Some(first) = models.first() {
                if let Some((group, _)) = shard_info(first) {
                    let mut shards: Vec<(u32, &String)> = models
                        .iter()
                        .filter_map(|f| {
                            shard_info(f)
                                .filter(|(g, _)| *g == group)
                                .map(|(_, i)| (i, *f))
                        })
                        .collect();
                    shards.sort();
                    picked.extend(shards.into_iter().map(|(_, f)| f.clone()));
                } else {
                    picked.push((*first).clone());
                }
            }
            if picked.is_empty() {
                // Only projectors / drafters here: nothing usable as the model.
                return picked;
            }
            let mut projectors: Vec<&String> = ggufs
                .iter()
                .copied()
                .filter(|f| is_mmproj(f.as_str()))
                .collect();
            projectors.sort_by_key(|f| rank(f, &["f16", "bf16", "q8_0", "f32"]));
            if let Some(projector) = projectors.first() {
                picked.push((*projector).clone());
            }
            picked
        }
    }
}

/// Where a repo's files live inside the models directory.
pub fn repo_dir(models_dir: &Path, repo: &str) -> PathBuf {
    models_dir.join(repo)
}

fn list_relative(dir: &Path, base: &Path, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            list_relative(&path, base, out);
        } else if let Ok(relative) = path.strip_prefix(base) {
            let name = relative.to_string_lossy().replace('\\', "/");
            if !name.ends_with(".part") {
                out.push(name);
            }
        }
    }
}

/// Paths of a downloaded model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalModel {
    /// The GGUF (first shard) or `model.onnx`.
    pub model: PathBuf,
    /// The mmproj projector (GGUF only).
    pub mmproj: Option<PathBuf>,
}

/// Find the downloaded files of `repo` under `models_dir`, if complete.
pub fn resolve_local(models_dir: &Path, repo: &str, kind: ModelKind) -> Option<LocalModel> {
    let dir = repo_dir(models_dir, repo);
    if !dir.is_dir() {
        return None;
    }
    let mut files = Vec::new();
    list_relative(&dir, &dir, &mut files);
    let picked = pick_files(kind, &files);
    let model = dir.join(picked.first()?);
    match kind {
        ModelKind::WdTagger => {
            // The tagger needs its tag list next to the model.
            picked.get(1)?;
            Some(LocalModel {
                model,
                mmproj: None,
            })
        }
        ModelKind::Gguf => {
            let projector = picked
                .iter()
                .find(|f| f.to_lowercase().contains("mmproj"))
                .map(|f| dir.join(f))
                .or_else(|| {
                    let (projector_repo, file) = companion_projector(repo)?;
                    let path = repo_dir(models_dir, projector_repo).join(file);
                    path.is_file().then_some(path)
                });
            Some(LocalModel {
                model,
                mmproj: projector,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn find_projector_sibling_and_companion() {
        let root = tempfile::tempdir().unwrap();
        let repo = "mradermacher/llama-joycaption-beta-one-hf-llava-GGUF";
        let model_dir = repo_dir(root.path(), repo);
        std::fs::create_dir_all(&model_dir).unwrap();
        let model = model_dir.join("m.Q4_K_M.gguf");
        std::fs::write(&model, b"x").unwrap();
        assert!(find_projector(&model).is_none());
        // Companion repo file on disk is found.
        let (projector_repo, file) = companion_projector(repo).unwrap();
        let projector_dir = repo_dir(root.path(), projector_repo);
        std::fs::create_dir_all(&projector_dir).unwrap();
        std::fs::write(projector_dir.join(file), b"x").unwrap();
        assert_eq!(find_projector(&model).unwrap(), projector_dir.join(file));
        // A sibling mmproj wins.
        std::fs::write(model_dir.join("m.mmproj-f16.gguf"), b"x").unwrap();
        assert_eq!(
            find_projector(&model).unwrap(),
            model_dir.join("m.mmproj-f16.gguf")
        );
    }

    #[test]
    fn model_names_containing_mtp_are_not_mistaken_for_drafters() {
        let files = names(&[
            "Qwen3.8-27B-MAX-MTP-Q4_K_M.gguf",
            "Qwen3.8-27B-MAX-MTP-Q8_0.gguf",
            "mmproj-BF16.gguf",
            "mtp-Qwen3.8-27B-Q4_0.gguf",
            "MTP/other-Q4_K_M.gguf",
        ]);
        assert_eq!(
            pick_files(ModelKind::Gguf, &files),
            ["Qwen3.8-27B-MAX-MTP-Q4_K_M.gguf", "mmproj-BF16.gguf"]
        );
    }

    #[test]
    fn a_projector_alone_is_never_picked_as_the_model() {
        let files = names(&["mmproj-BF16.gguf", "mtp-x-Q4_0.gguf"]);
        assert!(pick_files(ModelKind::Gguf, &files).is_empty());
    }

    #[test]
    fn picks_gemma4_q4_0_with_projector_and_skips_mtp_drafters() {
        let gemma = names(&[
            "gemma-4-E4B-it-BF16.gguf",
            "gemma-4-E4B-it-Q4_0.gguf",
            "gemma-4-E4B-it-Q8_0.gguf",
            "mmproj-gemma-4-E4B-it-BF16.gguf",
            "mmproj-gemma-4-E4B-it-Q8_0.gguf",
            "mtp-gemma-4-E4B-it-Q4_0.gguf",
        ]);
        assert_eq!(
            pick_files(ModelKind::Gguf, &gemma),
            [
                "gemma-4-E4B-it-Q4_0.gguf",
                "mmproj-gemma-4-E4B-it-BF16.gguf"
            ]
        );
    }

    #[test]
    fn picks_ggml_org_qwen38_and_inkling_without_drafters() {
        let qwen = names(&[
            "Qwen3.8-27B-BF16.gguf",
            "Qwen3.8-27B-NVFP4.gguf",
            "Qwen3.8-27B-Q4_K_M.gguf",
            "Qwen3.8-27B-Q8_0.gguf",
            "dflash-Qwen3.8-27B-Q8_0.gguf",
            "mmproj-Qwen3.8-27B-BF16.gguf",
            "mmproj-Qwen3.8-27B-Q8_0.gguf",
            "mtp-Qwen3.8-27B-Q4_0.gguf",
        ]);
        assert_eq!(
            pick_files(ModelKind::Gguf, &qwen),
            ["Qwen3.8-27B-Q4_K_M.gguf", "mmproj-Qwen3.8-27B-BF16.gguf"]
        );
        let inkling = names(&[
            "Inkling-2-Mini-BF16.gguf",
            "Inkling-2-Mini-IQ4_NL.gguf",
            "Inkling-2-Mini-NVFP4.gguf",
            "Inkling-2-Mini-Q8_0.gguf",
            "imatrix.gguf",
            "mmproj-Inkling-2-Mini-BF16.gguf",
            "mmproj-Inkling-2-Mini-Q8_0.gguf",
        ]);
        assert_eq!(
            pick_files(ModelKind::Gguf, &inkling),
            [
                "Inkling-2-Mini-IQ4_NL.gguf",
                "mmproj-Inkling-2-Mini-BF16.gguf"
            ]
        );
        // Unsloth layout: drafters and notes must not be chosen as the model.
        let unsloth = names(&[
            "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
            "imatrix_unsloth.gguf",
            "Qwen3.8-27B-UD-Q4_K_M.gguf",
            "mmproj-F16.gguf",
        ]);
        assert_eq!(
            pick_files(ModelKind::Gguf, &unsloth),
            ["Qwen3.8-27B-UD-Q4_K_M.gguf", "mmproj-F16.gguf"]
        );
    }

    #[test]
    fn reads_the_architecture_from_a_gguf_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes()); // version
        bytes.extend(0u64.to_le_bytes()); // tensors
        bytes.extend(2u64.to_le_bytes()); // kv count
                                          // kv 1: a u32 we must skip
        bytes.extend(("general.alignment".len() as u64).to_le_bytes());
        bytes.extend(b"general.alignment");
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(32u32.to_le_bytes());
        // kv 2: the architecture string
        bytes.extend(("general.architecture".len() as u64).to_le_bytes());
        bytes.extend(b"general.architecture");
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(("inkling2_loop".len() as u64).to_le_bytes());
        bytes.extend(b"inkling2_loop");
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(gguf_architecture(&path).as_deref(), Some("inkling2_loop"));
        std::fs::write(&path, b"not a gguf").unwrap();
        assert_eq!(gguf_architecture(&path), None);
    }

    #[test]
    fn joycaption_has_a_companion_projector() {
        let (repo, file) =
            companion_projector("mradermacher/llama-joycaption-beta-one-hf-llava-GGUF").unwrap();
        assert!(repo.contains("mmproj") && file.contains("mmproj"));
        assert!(companion_projector("Qwen/Qwen3-VL-8B-Instruct-GGUF").is_none());
    }

    #[test]
    fn gguf_prefers_q4_k_m_and_f16_projector() {
        let files = names(&[
            "README.md",
            "Model-Q8_0.gguf",
            "Model-Q4_K_M.gguf",
            "mmproj-Model-Q8_0.gguf",
            "mmproj-Model-f16.gguf",
        ]);
        assert_eq!(
            pick_files(ModelKind::Gguf, &files),
            names(&["Model-Q4_K_M.gguf", "mmproj-Model-f16.gguf"])
        );
    }

    #[test]
    fn gguf_falls_back_to_q8_when_no_q4() {
        let files = names(&["m-Q8_0.gguf", "mmproj-m-Q8_0.gguf"]);
        assert_eq!(
            pick_files(ModelKind::Gguf, &files),
            names(&["m-Q8_0.gguf", "mmproj-m-Q8_0.gguf"])
        );
    }

    #[test]
    fn split_gguf_picks_all_shards_in_order() {
        let files = names(&[
            "m-Q4_K_M-00002-of-00002.gguf",
            "m-Q4_K_M-00001-of-00002.gguf",
            "m-Q8_0-00001-of-00003.gguf",
            "mmproj-m-f16.gguf",
        ]);
        assert_eq!(
            pick_files(ModelKind::Gguf, &files),
            names(&[
                "m-Q4_K_M-00001-of-00002.gguf",
                "m-Q4_K_M-00002-of-00002.gguf",
                "mmproj-m-f16.gguf",
            ])
        );
    }

    #[test]
    fn wd_picks_model_and_tags() {
        let files = names(&[
            "config.json",
            "model.onnx",
            "selected_tags.csv",
            "x.safetensors",
        ]);
        assert_eq!(
            pick_files(ModelKind::WdTagger, &files),
            names(&["model.onnx", "selected_tags.csv"])
        );
    }

    #[test]
    fn detects_kind_from_files() {
        assert_eq!(
            detect_kind(&names(&["model.onnx", "selected_tags.csv"])),
            Some(ModelKind::WdTagger)
        );
        assert_eq!(detect_kind(&names(&["a.gguf"])), Some(ModelKind::Gguf));
        assert_eq!(detect_kind(&names(&["config.json"])), None);
    }

    #[test]
    fn catalog_repos_are_unique_and_valid() {
        let mut seen = std::collections::HashSet::new();
        for entry in CATALOG {
            assert!(entry.repo.split('/').count() == 2, "{}", entry.repo);
            assert!(seen.insert(entry.repo), "duplicate {}", entry.repo);
        }
    }

    #[test]
    fn resolve_local_finds_downloaded_files() {
        let dir = tempfile::tempdir().unwrap();
        let repo_path = dir.path().join("o/r");
        std::fs::create_dir_all(&repo_path).unwrap();
        assert_eq!(resolve_local(dir.path(), "o/r", ModelKind::Gguf), None);
        std::fs::write(repo_path.join("m-Q4_K_M.gguf"), b"x").unwrap();
        std::fs::write(repo_path.join("mmproj-m-f16.gguf"), b"x").unwrap();
        std::fs::write(repo_path.join("m-Q8_0.gguf.part"), b"x").unwrap();
        let local = resolve_local(dir.path(), "o/r", ModelKind::Gguf).unwrap();
        assert_eq!(local.model, repo_path.join("m-Q4_K_M.gguf"));
        assert_eq!(local.mmproj, Some(repo_path.join("mmproj-m-f16.gguf")));
    }
}
