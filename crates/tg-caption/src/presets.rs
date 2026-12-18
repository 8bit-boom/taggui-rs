//! Generation and load presets. The first entries were generated from the
//! Python app's `generation_presets.py` + `load_presets.py`; this file is now
//! maintained by hand (do not run `tools/gen_presets.py` over it, it would
//! drop the newer models). Added here:
//!
//! * "Qwen3.8 (instruct)" / "Qwen3.8 (thinking)": the sampling values from the
//!   Qwen3.8 model card for non-thinking and thinking mode;
//! * "Gemma 4": temperature 1.0, top-p 0.95, top-k 64 (Google's values);
//! * "Inkling 2 Mini": temperature 1.0 from its generation config; a larger
//!   token budget because its reasoning cannot be switched off completely.

/// One entry of Python `GENERATION_PRESETS`: a full
/// generation-parameters snapshot applied with one click.
/// `num_beams`, `length_penalty`, and `no_repeat_ngram_size` are
/// carried verbatim but have no llama.cpp sampler equivalent, so
/// the apply function skips them.
#[derive(Debug, Clone, Copy)]
pub struct GenerationPreset {
    pub name: &'static str,
    pub min_new_tokens: u32,
    pub max_new_tokens: u32,
    pub do_sample: bool,
    pub temperature: f64,
    pub top_k: u32,
    pub top_p: f64,
    pub repetition_penalty: f64,
    pub num_beams: u32,
    pub length_penalty: f64,
    pub no_repeat_ngram_size: u32,
}

pub const GENERATION_PRESETS: [GenerationPreset; 7] = [
    GenerationPreset {
        name: "Qwen3-VL",
        min_new_tokens: 1,
        max_new_tokens: 512,
        do_sample: true,
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
        repetition_penalty: 1.0,
        num_beams: 1,
        length_penalty: 1.0,
        no_repeat_ngram_size: 0,
    },
    GenerationPreset {
        name: "Qwen3.5",
        min_new_tokens: 1,
        max_new_tokens: 512,
        do_sample: true,
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
        repetition_penalty: 1.0,
        num_beams: 1,
        length_penalty: 1.0,
        no_repeat_ngram_size: 0,
    },
    GenerationPreset {
        name: "JoyCaption",
        min_new_tokens: 1,
        max_new_tokens: 300,
        do_sample: true,
        temperature: 0.6,
        top_k: 50,
        top_p: 0.9,
        repetition_penalty: 1.1,
        num_beams: 1,
        length_penalty: 1.0,
        no_repeat_ngram_size: 3,
    },
    GenerationPreset {
        name: "Qwen3.8 (instruct)",
        min_new_tokens: 1,
        max_new_tokens: 512,
        do_sample: true,
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
        repetition_penalty: 1.0,
        num_beams: 1,
        length_penalty: 1.0,
        no_repeat_ngram_size: 0,
    },
    GenerationPreset {
        name: "Qwen3.8 (thinking)",
        min_new_tokens: 1,
        max_new_tokens: 1024,
        do_sample: true,
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
        repetition_penalty: 1.0,
        num_beams: 1,
        length_penalty: 1.0,
        no_repeat_ngram_size: 0,
    },
    GenerationPreset {
        name: "Gemma 4",
        min_new_tokens: 1,
        max_new_tokens: 512,
        do_sample: true,
        temperature: 1.0,
        top_k: 64,
        top_p: 0.95,
        repetition_penalty: 1.0,
        num_beams: 1,
        length_penalty: 1.0,
        no_repeat_ngram_size: 0,
    },
    GenerationPreset {
        name: "Inkling 2 Mini",
        min_new_tokens: 1,
        max_new_tokens: 1024,
        do_sample: true,
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        num_beams: 1,
        length_penalty: 1.0,
        no_repeat_ngram_size: 0,
    },
];

/// One entry of Python `LOAD_PRESETS`. Keys are `Option`s because
/// Python only applies the keys a preset actually contains; keys
/// with no GGUF equivalent are documented at the top of the file
/// and skipped by the apply function.
#[derive(Debug, Clone, Copy)]
pub struct LoadPreset {
    pub name: &'static str,
    pub batch_size: Option<usize>,
    pub cpu_offload: Option<bool>,
    pub disable_thinking: Option<bool>,
    pub load_in_4_bit: Option<bool>,
    pub load_in_8_bit: Option<bool>,
    pub wd_tagger_load_in_8_bit: Option<bool>,
    pub sage_attention: Option<bool>,
    pub torch_compile: Option<bool>,
    pub quantize_kv_cache: Option<bool>,
    pub attention_implementation: Option<&'static str>,
    pub min_image_megapixels: Option<f64>,
    pub max_image_megapixels: Option<f64>,
}

pub const LOAD_PRESETS: [LoadPreset; 11] = [
    LoadPreset {
        name: "Qwen3-VL / Qwen3.5 dense (8B-class)",
        batch_size: Some(4),
        cpu_offload: Some(false),
        disable_thinking: Some(true),
        load_in_4_bit: Some(false),
        load_in_8_bit: Some(false),
        wd_tagger_load_in_8_bit: None,
        sage_attention: Some(false),
        torch_compile: Some(false),
        quantize_kv_cache: Some(false),
        attention_implementation: Some("Default"),
        min_image_megapixels: Some(0.2),
        max_image_megapixels: Some(1.0),
    },
    LoadPreset {
        name: "Qwen3.5 MoE (A3B)",
        batch_size: Some(4),
        cpu_offload: Some(false),
        disable_thinking: Some(true),
        load_in_4_bit: Some(true),
        load_in_8_bit: Some(false),
        wd_tagger_load_in_8_bit: None,
        sage_attention: Some(false),
        torch_compile: Some(false),
        quantize_kv_cache: Some(true),
        attention_implementation: Some("Default"),
        min_image_megapixels: Some(0.2),
        max_image_megapixels: Some(1.0),
    },
    LoadPreset {
        name: "JoyCaption",
        batch_size: Some(1),
        cpu_offload: Some(false),
        disable_thinking: None,
        load_in_4_bit: Some(true),
        load_in_8_bit: Some(false),
        wd_tagger_load_in_8_bit: None,
        sage_attention: Some(false),
        torch_compile: Some(false),
        quantize_kv_cache: Some(false),
        attention_implementation: Some("Default"),
        min_image_megapixels: None,
        max_image_megapixels: None,
    },
    LoadPreset {
        name: "Florence-2",
        batch_size: Some(8),
        cpu_offload: Some(false),
        disable_thinking: None,
        load_in_4_bit: Some(false),
        load_in_8_bit: Some(false),
        wd_tagger_load_in_8_bit: None,
        sage_attention: Some(false),
        torch_compile: Some(false),
        quantize_kv_cache: Some(false),
        attention_implementation: Some("Default"),
        min_image_megapixels: None,
        max_image_megapixels: None,
    },
    LoadPreset {
        name: "LLaVA / Moondream",
        batch_size: Some(1),
        cpu_offload: Some(false),
        disable_thinking: None,
        load_in_4_bit: Some(true),
        load_in_8_bit: Some(false),
        wd_tagger_load_in_8_bit: None,
        sage_attention: Some(false),
        torch_compile: Some(false),
        quantize_kv_cache: Some(false),
        attention_implementation: Some("Default"),
        min_image_megapixels: None,
        max_image_megapixels: None,
    },
    LoadPreset {
        name: "WD Tagger",
        batch_size: Some(1),
        cpu_offload: None,
        disable_thinking: None,
        load_in_4_bit: None,
        load_in_8_bit: None,
        wd_tagger_load_in_8_bit: Some(true),
        sage_attention: None,
        torch_compile: None,
        quantize_kv_cache: None,
        attention_implementation: None,
        min_image_megapixels: None,
        max_image_megapixels: None,
    },
    LoadPreset {
        name: "Remote API (vLLM / SGLang)",
        batch_size: Some(8),
        cpu_offload: None,
        disable_thinking: None,
        load_in_4_bit: None,
        load_in_8_bit: None,
        wd_tagger_load_in_8_bit: None,
        sage_attention: None,
        torch_compile: None,
        quantize_kv_cache: None,
        attention_implementation: None,
        min_image_megapixels: None,
        max_image_megapixels: None,
    },
    LoadPreset {
        name: "Qwen3.8 27B",
        batch_size: Some(2),
        cpu_offload: Some(false),
        disable_thinking: Some(true),
        load_in_4_bit: None,
        load_in_8_bit: None,
        wd_tagger_load_in_8_bit: None,
        sage_attention: None,
        torch_compile: None,
        quantize_kv_cache: None,
        attention_implementation: None,
        min_image_megapixels: None,
        max_image_megapixels: None,
    },
    LoadPreset {
        name: "Gemma 4 (E2B / E4B / 12B)",
        batch_size: Some(2),
        cpu_offload: Some(false),
        disable_thinking: None,
        load_in_4_bit: None,
        load_in_8_bit: None,
        wd_tagger_load_in_8_bit: None,
        sage_attention: None,
        torch_compile: None,
        quantize_kv_cache: None,
        attention_implementation: None,
        min_image_megapixels: None,
        max_image_megapixels: None,
    },
    LoadPreset {
        name: "Gemma 4 (26B-A4B / 31B)",
        batch_size: Some(1),
        cpu_offload: Some(false),
        disable_thinking: None,
        load_in_4_bit: None,
        load_in_8_bit: None,
        wd_tagger_load_in_8_bit: None,
        sage_attention: None,
        torch_compile: None,
        quantize_kv_cache: None,
        attention_implementation: None,
        min_image_megapixels: None,
        max_image_megapixels: None,
    },
    LoadPreset {
        name: "Inkling 2 Mini",
        batch_size: Some(1),
        cpu_offload: Some(false),
        disable_thinking: None,
        load_in_4_bit: None,
        load_in_8_bit: None,
        wd_tagger_load_in_8_bit: None,
        sage_attention: None,
        torch_compile: None,
        quantize_kv_cache: None,
        attention_implementation: None,
        min_image_megapixels: None,
        max_image_megapixels: None,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_have_python_presets_plus_new_models() {
        assert_eq!(GENERATION_PRESETS.len(), 7);
        assert_eq!(LOAD_PRESETS.len(), 11);
        // Qwen3-VL and Qwen3.5 share one preset object in Python.
        let qwen_a = GENERATION_PRESETS
            .iter()
            .find(|p| p.name == "Qwen3-VL")
            .unwrap();
        let qwen_b = GENERATION_PRESETS
            .iter()
            .find(|p| p.name == "Qwen3.5")
            .unwrap();
        assert_eq!(qwen_a.max_new_tokens, qwen_b.max_new_tokens);
        assert_eq!(qwen_a.temperature, qwen_b.temperature);
        assert_eq!(qwen_a.top_k, qwen_b.top_k);
        assert_eq!(qwen_a.top_p, qwen_b.top_p);
    }
}

#[cfg(test)]
mod new_model_tests {
    use super::*;

    #[test]
    fn new_models_have_both_kinds_of_preset() {
        for name in ["Qwen3.8", "Gemma 4", "Inkling 2 Mini"] {
            assert!(
                GENERATION_PRESETS.iter().any(|p| p.name.starts_with(name)),
                "{name}"
            );
            assert!(
                LOAD_PRESETS.iter().any(|p| p.name.starts_with(name)),
                "{name}"
            );
        }
        let gemma = GENERATION_PRESETS
            .iter()
            .find(|p| p.name == "Gemma 4")
            .unwrap();
        assert_eq!(
            (gemma.top_k, gemma.top_p, gemma.temperature),
            (64, 0.95, 1.0)
        );
    }
}
