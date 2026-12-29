//! WD Tagger via ONNX Runtime. Port of
//! `taggui/auto_captioning/models/wd_tagger.py`: preprocessing (white
//! composite -> square pad -> bicubic resize -> RGB -> BGR), tag CSV
//! parsing (kaomojis kept verbatim), rating-tag exclusion, thresholding,
//! sorting, and truncation.

use std::path::Path;

use ndarray::Array4;

/// Kaomojis are not underscore-replaced (from `wd_tagger.py::KAOMOJIS`).
pub const KAOMOJIS: [&str; 19] = [
    "0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<", "3_3", "6_9", ">_o",
    "@_@", "^_^", "o_o", "u_u", "x_x", "|_|", "||_||",
];

#[derive(Debug, thiserror::Error)]
pub enum WdTaggerError {
    #[error("failed to read the image {path}: {source}")]
    Image {
        path: PathBuf,
        source: image::ImageError,
    },
    #[error("failed to load the ONNX model: {0}")]
    Model(String),
    #[error("inference failed: {0}")]
    Inference(String),
    #[error("failed to read the tag list {path}: {source}")]
    Tags {
        path: PathBuf,
        source: std::io::Error,
    },
}

use std::path::PathBuf;

/// One entry of `selected_tags.csv`.
#[derive(Debug, Clone)]
pub struct TagEntry {
    pub name: String,
    pub category: i32, // 9 = rating, 0 = general, 4 = character
}

/// Per-category tag indices from `selected_tags.csv` (rating, general,
/// character).
pub type CategoryIndices = (Vec<String>, Vec<usize>, Vec<usize>, Vec<usize>);

/// Parse `selected_tags.csv` exactly like the Python model wrapper: the
/// tag name is underscore-replaced unless it is a kaomoji; category
/// indices are recorded per category.
pub fn parse_tags_csv(csv_path: &Path) -> Result<CategoryIndices, WdTaggerError> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_path(csv_path)
        .map_err(|source| WdTaggerError::Tags {
            path: csv_path.to_path_buf(),
            source: std::io::Error::other(source.to_string()),
        })?;
    // Real SmilingWolf files are `tag_id,name,category,count`; older/minimal
    // ones are `name,category,count`. Find the columns by header name.
    let headers = reader.headers().cloned().unwrap_or_default();
    let find = |wanted: &str| {
        headers
            .iter()
            .position(|h| h.trim().eq_ignore_ascii_case(wanted))
    };
    let name_col = find("name").unwrap_or(0);
    let category_col = find("category").unwrap_or(name_col + 1);
    let mut tags = Vec::new();
    let mut rating = Vec::new();
    let mut general = Vec::new();
    let mut character = Vec::new();
    for (index, record) in reader.records().enumerate() {
        let record = record.map_err(|source| WdTaggerError::Tags {
            path: csv_path.to_path_buf(),
            source: std::io::Error::other(source.to_string()),
        })?;
        let tag = record.get(name_col).unwrap_or_default().to_string();
        let tag = if KAOMOJIS.contains(&tag.as_str()) {
            tag
        } else {
            tag.replace('_', " ")
        };
        let category: i32 = record
            .get(category_col)
            .unwrap_or_default()
            .trim()
            .parse()
            .unwrap_or(-1);
        match category {
            9 => rating.push(index),
            0 => general.push(index),
            4 => character.push(index),
            _ => {}
        }
        tags.push(tag);
    }
    Ok((tags, rating, general, character))
}

/// Preprocess an image into the model's NHWC BGR float input, port of
/// `WdTagger.get_model_inputs`: white-composite alpha, square-pad onto
/// white, bicubic resize to the model's input dimension, RGB -> BGR.
pub fn preprocess_image(
    image_path: &Path,
    input_dimension: u32,
) -> Result<Array4<f32>, WdTaggerError> {
    use image::imageops::FilterType;
    use image::RgbaImage;

    let decoded =
        tg_core::imageio::open_image(image_path).map_err(|source| WdTaggerError::Image {
            path: image_path.to_path_buf(),
            source,
        })?;
    // White-composite the alpha channel.
    let mut canvas = RgbaImage::from_pixel(
        decoded.width(),
        decoded.height(),
        image::Rgba([255, 255, 255, 255]),
    );
    image::imageops::overlay(&mut canvas, &decoded.to_rgba8(), 0, 0);
    // Square-pad onto white (the composited canvas is already RGBA).
    let max_dimension = canvas.width().max(canvas.height());
    let mut padded = RgbaImage::from_pixel(
        max_dimension,
        max_dimension,
        image::Rgba([255, 255, 255, 255]),
    );
    let horizontal_padding = (max_dimension - canvas.width()) / 2;
    let vertical_padding = (max_dimension - canvas.height()) / 2;
    image::imageops::overlay(
        &mut padded,
        &canvas,
        horizontal_padding as i64,
        vertical_padding as i64,
    );
    // Resize (bicubic) to the model input.
    let resized = if max_dimension != input_dimension {
        image::imageops::resize(
            &padded,
            input_dimension,
            input_dimension,
            FilterType::CatmullRom,
        )
    } else {
        padded
    };
    // NHWC float32, RGB -> BGR.
    let mut array =
        Array4::<f32>::zeros((1, input_dimension as usize, input_dimension as usize, 3));
    for y in 0..input_dimension as usize {
        for x in 0..input_dimension as usize {
            let pixel = resized.get_pixel(x as u32, y as u32);
            array[[0, y, x, 0]] = pixel[2] as f32; // B
            array[[0, y, x, 1]] = pixel[1] as f32; // G
            array[[0, y, x, 2]] = pixel[0] as f32; // R
        }
    }
    Ok(array)
}

/// Settings mirroring the Python app's WD tagger panel.
#[derive(Debug, Clone)]
pub struct WdTaggerSettings {
    pub min_probability: f32,
    pub max_tags: usize,
    pub tags_to_exclude: Vec<String>,
}

impl Default for WdTaggerSettings {
    fn default() -> Self {
        Self {
            min_probability: 0.35,
            max_tags: 30,
            tags_to_exclude: Vec::new(),
        }
    }
}

/// Set this environment variable to run the tagger on the CPU on Windows.
#[cfg(windows)]
const CPU_ONLY_VARIABLE: &str = "TAGGUI_WD_CPU";

/// Whether to try the GPU: yes unless `TAGGUI_WD_CPU` is set to something
/// other than `0`.
#[cfg(any(windows, test))]
fn gpu_wanted(cpu_only: Option<std::ffi::OsString>) -> bool {
    cpu_only.is_none_or(|value| value.is_empty() || value == "0")
}

fn cpu_session(
    environment: &ort::environment::Environment,
    model_path: &Path,
) -> Result<ort::session::Session, WdTaggerError> {
    ort::session::Session::builder(environment)
        .and_then(|mut builder| builder.commit_from_file(model_path))
        .map_err(|source| WdTaggerError::Model(source.to_string()))
}

/// A session on the GPU through DirectML, which works with any DirectX 12
/// card (NVIDIA, AMD or Intel) and needs no CUDA install.
#[cfg(windows)]
fn gpu_session(
    environment: &ort::environment::Environment,
    model_path: &Path,
) -> Result<ort::session::Session, String> {
    use ort::ep::directml::PerformancePreference;

    let provider = ort::ep::DirectML::default()
        .with_performance_preference(PerformancePreference::HighPerformance)
        .build()
        .error_on_failure();
    let builder = ort::session::Session::builder(environment).map_err(|e| e.to_string())?;
    let builder = builder
        .with_execution_providers([provider])
        .map_err(|e| e.to_string())?;
    // DirectML does not support memory patterns.
    let mut builder = builder
        .with_memory_pattern(false)
        .map_err(|e| e.to_string())?;
    builder
        .commit_from_file(model_path)
        .map_err(|e| e.to_string())
}

/// ONNX Runtime allows exactly one environment per process, so it is created
/// once and shared by every tagger load (chains and re-runs load several).
fn shared_environment() -> Result<&'static ort::environment::Environment, WdTaggerError> {
    static ENVIRONMENT: std::sync::OnceLock<Result<ort::environment::Environment, String>> =
        std::sync::OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| ort::init().build().map_err(|source| source.to_string()))
        .as_ref()
        .map_err(|message| WdTaggerError::Model(message.clone()))
}

/// The tagger kept loaded between chain steps.
static TAGGER_CACHE: std::sync::Mutex<Option<(std::path::PathBuf, WdTagger)>> =
    std::sync::Mutex::new(None);

/// Free the tagger kept loaded for chain steps.
pub fn release_cached_tagger() {
    *TAGGER_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
}

/// Run `work` with the tagger for `model_path`, reusing the one left loaded
/// by a previous chain step when the path matches. With `keep_loaded` it
/// stays loaded afterwards; otherwise it is dropped.
pub fn with_cached_tagger<R>(
    model_path: &Path,
    keep_loaded: bool,
    work: impl FnOnce(&mut WdTagger) -> R,
) -> Result<R, WdTaggerError> {
    let mut slot = TAGGER_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut tagger = match slot.take() {
        Some((path, tagger)) if path == model_path => {
            tracing::info!("reusing the loaded WD tagger");
            tagger
        }
        _ => WdTagger::load(model_path)?,
    };
    let result = work(&mut tagger);
    if keep_loaded {
        *slot = Some((model_path.to_path_buf(), tagger));
    }
    Ok(result)
}

/// A ready-to-run WD tagger: ONNX session + parsed tag list.
pub struct WdTagger {
    session: ort::session::Session,
    input_name: String,
    output_name: String,
    input_dimension: u32,
    pub tags: Vec<String>,
    pub rating_indices: Vec<usize>,
}

impl WdTagger {
    /// Load the ONNX model and its `selected_tags.csv` (sidecar in the
    /// same directory, like the Python `WdTaggerModel`).
    pub fn load(model_path: &Path) -> Result<Self, WdTaggerError> {
        tracing::info!(model = %model_path.display(), "loading WD tagger");
        let environment = shared_environment()?;
        #[cfg(windows)]
        let (session, on_gpu) = match gpu_wanted(std::env::var_os(CPU_ONLY_VARIABLE))
            .then(|| gpu_session(environment, model_path))
        {
            Some(Ok(session)) => (session, true),
            Some(Err(error)) => {
                tracing::warn!(%error, "WD tagger: no GPU session, using the CPU");
                (cpu_session(environment, model_path)?, false)
            }
            None => (cpu_session(environment, model_path)?, false),
        };
        #[cfg(not(windows))]
        let session = cpu_session(environment, model_path)?;
        // Input shape: [batch?, H, W, 3]; dimension 1 is the side length.
        let input_dimension = session
            .inputs()
            .first()
            .and_then(|input| match input.dtype() {
                ort::value::ValueType::Tensor { shape, .. } => shape.to_ixdyn()[1].try_into().ok(),
                _ => None,
            })
            .unwrap_or(448) as u32;
        let input_name = session
            .inputs()
            .first()
            .map(|input| input.name().to_owned())
            .unwrap_or_default();
        let output_name = session
            .outputs()
            .first()
            .map(|output| output.name().to_owned())
            .unwrap_or_default();
        let tags_path = model_path
            .parent()
            .unwrap_or(Path::new("."))
            .join("selected_tags.csv");
        let (tags, rating_indices, _general, _character) = parse_tags_csv(&tags_path)?;
        #[allow(unused_mut)]
        let mut tagger = Self {
            session,
            input_name,
            output_name,
            input_dimension,
            tags,
            rating_indices,
        };
        #[cfg(windows)]
        if on_gpu {
            // Some GPUs or drivers only fail at the first run, so try one.
            match tagger.warm_up() {
                Ok(()) => tracing::info!("WD tagger: running on the GPU (DirectML)"),
                Err(error) => {
                    tracing::warn!(%error, "WD tagger: the GPU failed, using the CPU");
                    tagger.session = cpu_session(environment, model_path)?;
                }
            }
        }
        Ok(tagger)
    }

    /// One inference on a blank image.
    #[cfg(windows)]
    fn warm_up(&mut self) -> Result<(), WdTaggerError> {
        let side = self.input_dimension as usize;
        let settings = WdTaggerSettings {
            min_probability: 1.0,
            max_tags: 0,
            tags_to_exclude: Default::default(),
        };
        self.tags_from_input(Array4::zeros((1, side, side, 3)), &settings)
            .map(drop)
    }

    pub fn input_dimension(&self) -> u32 {
        self.input_dimension
    }

    /// Run inference and produce (tag, probability) pairs, port of
    /// `WdTaggerModel.generate_tags`: rating tags are excluded, tags
    /// below `min_probability` or in `tags_to_exclude` are dropped, the
    /// rest sorted by probability descending and truncated.
    pub fn generate_tags(
        &mut self,
        image_path: &Path,
        settings: &WdTaggerSettings,
    ) -> Result<Vec<(String, f32)>, WdTaggerError> {
        let input = preprocess_image(image_path, self.input_dimension)?;
        self.tags_from_input(input, settings)
    }

    /// The inference half of [`Self::generate_tags`], for an image already
    /// prepared with [`preprocess_image`] at [`Self::input_dimension`].
    pub fn tags_from_input(
        &mut self,
        input: Array4<f32>,
        settings: &WdTaggerSettings,
    ) -> Result<Vec<(String, f32)>, WdTaggerError> {
        let array = ort::value::Tensor::from_array(input)
            .map_err(|source| WdTaggerError::Inference(source.to_string()))?;
        let outputs = self
            .session
            .run(ort::inputs![
                self.input_name.as_str() => array
            ])
            .map_err(|source| WdTaggerError::Inference(source.to_string()))?;
        let output_tensor = outputs
            .get(self.output_name.as_str())
            .ok_or_else(|| WdTaggerError::Inference("missing output".to_owned()))?;
        let probabilities = output_tensor
            .try_extract_array::<f32>()
            .map_err(|source| WdTaggerError::Inference(source.to_string()))?;
        let view = probabilities.view();
        // [1, n_tags] -> first row.
        let n_tags = self.tags.len();
        let mut tags_and_probabilities = Vec::new();
        for (index, tag) in self.tags.iter().enumerate() {
            if self.rating_indices.contains(&index) || index >= n_tags {
                continue;
            }
            let probability = view[[0, index]];
            if probability < settings.min_probability || settings.tags_to_exclude.contains(tag) {
                continue;
            }
            tags_and_probabilities.push((tag.clone(), probability));
        }
        tags_and_probabilities
            .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        tags_and_probabilities.truncate(settings.max_tags);
        Ok(tags_and_probabilities)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_parsing_with_tag_id_column() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("selected_tags.csv");
        std::fs::write(
            &path,
            "tag_id,name,category,count\n9999999,general,9,1\n470575,1girl,0,9\n4,hatsune_miku,4,5\n",
        )
        .unwrap();
        let (tags, rating, general, character) = parse_tags_csv(&path).unwrap();
        assert_eq!(tags, ["general", "1girl", "hatsune miku"]);
        assert_eq!((rating, general, character), (vec![0], vec![1], vec![2]));
    }

    #[test]
    fn csv_parsing_underscore_replacement_and_categories() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("selected_tags.csv");
        std::fs::write(
            &path,
            "name,category,count\n1girl,0,9999\nlong_hair,0,8000\
             \n0_0,9,10\nhatsune_miku,4,500\nrating:general,9,9000\n",
        )
        .unwrap();
        let (tags, rating, general, character) = parse_tags_csv(&path).unwrap();
        assert_eq!(
            tags,
            [
                "1girl",
                "long hair",
                "0_0",
                "hatsune miku",
                "rating:general"
            ]
        );
        assert_eq!(rating, [2, 4]);
        assert_eq!(general, [0, 1]);
        assert_eq!(character, [3]);
    }

    #[test]
    fn preprocessing_produces_square_bgr_floats() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("img.png");
        // 10x20 red image with a transparent left half -> white.
        let mut image = image::RgbaImage::new(10, 20);
        for (x, _y, pixel) in image.enumerate_pixels_mut() {
            *pixel = if x < 5 {
                image::Rgba([255, 0, 0, 128])
            } else {
                image::Rgba([255, 0, 0, 255])
            };
        }
        image.save(&path).unwrap();
        let array = preprocess_image(&path, 64).unwrap();
        assert_eq!(array.shape(), &[1, 64, 64, 3]);
        // Deep inside the opaque half (x >= 5 of the original maps past
        // the pad offset): pure red -> BGR ~[0, 0, 255].
        let opaque_r = array[[0, 32, 40, 2]];
        assert!((opaque_r - 255.0).abs() < 12.0, "opaque R {opaque_r}");
        let opaque_b = array[[0, 32, 40, 0]];
        assert!(opaque_b < 60.0, "opaque B {opaque_b}");
        // Corner pixel: white pad -> BGR [255, 255, 255].
        let corner = array[[0, 0, 0, 0]];
        assert!((corner - 255.0).abs() < 1.0);
    }

    #[test]
    fn tag_filtering_matches_python_semantics() {
        // Simulate generate_tags' filtering with a fake probability row:
        // ratings excluded, below-threshold dropped, sorted desc,
        // truncated.
        let tags: Vec<String> = vec![
            "a".into(),
            "b".into(),
            "rating:q".into(),
            "c".into(),
            "d".into(),
        ];
        let rating = [2usize];
        let probabilities = [0.9f32, 0.3, 0.99, 0.8, 0.7];
        let settings = WdTaggerSettings {
            min_probability: 0.35,
            max_tags: 2,
            tags_to_exclude: vec!["d".into()],
        };
        let mut kept: Vec<(String, f32)> = tags
            .iter()
            .enumerate()
            .filter(|(index, _)| !rating.contains(index))
            .map(|(index, tag)| (tag.clone(), probabilities[index]))
            .filter(|(tag, p)| {
                *p >= settings.min_probability && !settings.tags_to_exclude.contains(tag)
            })
            .collect();
        kept.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        kept.truncate(settings.max_tags);
        // Sorted descending, thresholded, rating excluded, 'd' excluded,
        // truncated to 2.
        assert_eq!(kept, vec![("a".to_string(), 0.9), ("c".to_string(), 0.8)]);
    }
}

#[cfg(test)]
mod gpu_choice_tests {
    use super::gpu_wanted;

    #[test]
    fn the_variable_forces_the_cpu() {
        assert!(gpu_wanted(None));
        assert!(gpu_wanted(Some("".into())));
        assert!(gpu_wanted(Some("0".into())));
        assert!(!gpu_wanted(Some("1".into())));
    }
}
