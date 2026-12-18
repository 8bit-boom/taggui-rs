//! Prompt template library: target image model -> purpose -> prompt.
//!
//! Originally generated from the Python app's `prompt_templates.py`; this
//! file is now maintained by hand and is the source of truth (do not run
//! `tools/gen_prompts.py` over it, it would drop the changes below):
//!
//! * wording rewritten so non-human subjects (aliens, monsters, eldritch
//!   beings) are described literally instead of through human anatomy;
//! * a "Creature" purpose;
//! * the "Gemma 4" and "Inkling 2 Mini" captioners.

use std::collections::HashMap;

/// `PROMPT_TEMPLATE_PURPOSES`
pub const PURPOSES: [&str; 11] = [
    "General",
    "Character",
    "Person",
    "Anime character",
    "Creature",
    "Detailed character",
    "Detailed creature",
    "Cosmic horror",
    "Style",
    "Landscape",
    "Weapons",
];

/// Target image-generation models (keys of `PROMPT_TEMPLATES`).
pub const MODELS: [&str; 6] = [
    "SDXL",
    "Flux.1",
    "Flux.2",
    "Z-Image",
    "Krea 2 Turbo",
    "Anima",
];

/// `PROMPT_TEMPLATE_CAPTIONERS`
pub const CAPTIONERS: [&str; 6] = [
    "(none)",
    "Qwen3-VL",
    "Qwen3.5",
    "JoyCaption",
    "Gemma 4",
    "Inkling 2 Mini",
];

/// `CAPTIONER_PROMPT_SUFFIXES`, keyed by captioner name
/// (empty string for "(none)").
pub fn captioner_suffix(captioner: &str) -> Option<&'static str> {
    match captioner {
        "Qwen3-VL" => Some("Respond with only the final description - no reasoning, <think> block, preamble, or meta-commentary. Describe unusual, monstrous, or non-human subjects plainly and literally, without softening or guessing what they are meant to be."),
        "Qwen3.5" => Some("Respond with only the final description - no reasoning, <think> block, preamble, or meta-commentary. Describe unusual, monstrous, or non-human subjects plainly and literally, without softening or guessing what they are meant to be."),
        "JoyCaption" => Some("Respond with only the caption text, in a direct, literal tone - do not moralize, refuse, or add disclaimers."),
        "Gemma 4" => Some("Respond with only the final description - no preamble, no markdown, no bullet points, and no closing remarks. Describe unusual, monstrous, or non-human subjects plainly and literally, without softening or guessing what they are meant to be."),
        "Inkling 2 Mini" => Some("Respond with only the final description - no reasoning, <think> block, preamble, or meta-commentary. Describe unusual, monstrous, or non-human subjects plainly and literally, without softening or guessing what they are meant to be."),
        _ => None,
    }
}

/// `PROMPT_TEMPLATES`: target image-generation model ->
/// purpose -> prompt text.
pub fn prompt_template(model: &str, purpose: &str) -> Option<&'static str> {
    static TEMPLATES: std::sync::OnceLock<
        HashMap<&'static str, HashMap<&'static str, &'static str>>,
    > = std::sync::OnceLock::new();
    let templates = TEMPLATES.get_or_init(|| {
        let mut templates = HashMap::new();
        let mut sdxl = HashMap::new();
        sdxl.insert("General", "Describe this image in a single, clear sentence (no more than about 60 words, since SDXL's text encoders truncate long captions), covering the main subject, setting, and action. If the subject is not human (an alien, monster, or eldritch entity, even a shapeless mass), name its distinctive features literally, such as extra arms, horns, tendrils, many eyes, several mouths, or a tail, instead of using human terms. Include the apparent gender (such as woman or man) if the subject has one.");
        sdxl.insert("Character", "Describe the character in this image in one concise sentence. Focus on things that vary between images of them, such as clothing, pose, expression, held objects, and setting. Do not describe fixed physical traits like hair color, eye color, face shape, or, for a non-human being, its body anatomy (extra limbs, horns, tail, skin or carapace texture), since those should be learned as part of the character rather than treated as variable. Include the apparent gender (such as woman or man) if the subject has one.");
        sdxl.insert("Person", "Describe the person in this image in one concise sentence (about 60 words at most): their apparent age and gender, clothing, pose, expression, and the setting. Do not describe fixed traits like hair color, eye color, face shape, or skin tone, since those should be learned as part of the person rather than treated as variable. Do not guess the person's name.");
        sdxl.insert("Anime character", "Describe the character in this image in one concise sentence (about 60 words at most): their outfit, pose, expression, any held objects, and the background. Do not describe fixed traits like hair color or eye color, since those should be learned as part of the character rather than treated as variable. Include the apparent gender (such as woman or man) if the subject has one.");
        sdxl.insert("Creature", "Describe the creature or non-human character in this image in one concise sentence (about 60 words at most): its body plan or overall shape and distinctive features named literally (such as four arms, curved horns, a segmented tail, tendrils, several toothed mouths, or many eyes), its color and texture, and the setting. Do not use human terms for body parts that do not look human. Include the apparent gender (such as woman or man) if the subject has one.");
        sdxl.insert("Detailed character", "Describe the character in this image in one dense paragraph of about 100-150 words (note: long captions are truncated by standard SDXL text encoders, so use this only for models trained on long captions): apparent gender if any, age group, build, hair, eyes, skin tone, expression, each visible garment with its color and material, accessories, held objects, pose, background, and lighting. Do not guess names. If the character is not an ordinary human (an alien, monster, or demon), name its parts by what they look like instead of using human terms.");
        sdxl.insert("Detailed creature", "Describe the creature (a monster, alien, or eldritch being) in this image in one dense paragraph of about 100-150 words (note: long captions are truncated by standard SDXL text encoders, so use this only for models trained on long captions): its overall body plan or shape, scale, number of eyes, mouths, limbs, horns and tentacles, surface color and texture, teeth and claws, any blood or slime, pose, setting, and lighting. Name each part by what it looks like and do not guess a species.");
        sdxl.insert("Cosmic horror", "Describe this cosmic horror image in one concise sentence (about 60 words at most): the entity or entities and their distinctive features named literally (such as tentacles, many eyes, several toothed mouths, or a shapeless mass), the setting, and the overall mood and scale. Describe what is visible literally, do not name a specific mythos or franchise, and do not soften or moralize.");
        sdxl.insert("Style", "Describe only the content of this image in one concise sentence: the subject, setting, and composition. Do not mention the art style, medium, or rendering technique, so that the visual style is learned implicitly from the images instead of tied to specific caption words.");
        sdxl.insert("Landscape", "Describe this landscape image in one concise sentence, covering the setting, time of day, weather, and key environmental features. If the scene is alien or otherworldly, name its strange features plainly (such as a red sky, bone-like rock, or floating debris).");
        sdxl.insert("Weapons", "Describe the weapon or firearm in this image in one concise sentence, covering its type, how it is being held or positioned, and its condition or finish. If it is organic, bone, or biomechanical, say so.");
        templates.insert("SDXL", sdxl);
        let mut flux_1 = HashMap::new();
        flux_1.insert("General", "Describe this image the way you would prompt Flux to generate it: one or two natural-language sentences (under about 75 tokens) covering the subject, setting, composition, and lighting. If the subject is not human (an alien, monster, or eldritch entity, even a shapeless mass), name its distinctive features literally, such as extra arms, horns, tendrils, many eyes, several mouths, or a tail, instead of using human terms. Include the apparent gender (such as woman or man) if the subject has one.");
        flux_1.insert("Character", "Describe the character in this image in two short paragraphs: the first covering the face and head in detail (eyes or their absence, mouth, horns, crests, antennae, hair or hair-like tendrils), the second covering what it wears or carries, saying whether clothing and armor are separate garments or grown from the body (bone plating, chitin, exposed flesh, wrappings), plus the pose and the setting around them. Describe visible text or UI elements and any glowing, translucent, or floating objects. If the character is not an ordinary human, name its anatomy literally (tendrils, carapace, extra arms, a tail) and count extra limbs, eyes, or horns. Include the apparent gender (such as woman or man) if the subject has one.");
        flux_1.insert("Person", "Describe the person in this image in two short paragraphs: the first covering their face and head (apparent age, hair color, length and style, eye color, skin tone, facial hair, makeup, and expression), the second covering their body build, clothing and accessories, pose, and the setting, lighting, and camera framing. Do not guess the person's name. Include the apparent gender (such as woman or man) if the subject has one.");
        flux_1.insert("Anime character", "Describe the character in this image in two short paragraphs: the first covering their face and head (hair color, length and style, eye color, and expression), the second covering their outfit and accessories (colors and details), pose, and the background. Name the character or series only if it is unmistakable or labeled in the image. Include the apparent gender (such as woman or man) if the subject has one.");
        flux_1.insert("Creature", "Describe the creature or non-human character in this image in two short paragraphs: the first covering its overall body plan or, if it has none, its overall shape and scale (how many limbs, eyes, mouths, horns, tentacles, and tails, and its silhouette), the second covering skin, carapace, flesh, or slime color and texture, teeth, growths such as spines, claws, or tendrils, any blood or drool, its pose or movement, and the setting. Name every part by what it looks like rather than by a human equivalent, and do not guess a species or franchise. Include the apparent gender (such as woman or man) if the subject has one.");
        flux_1.insert("Detailed character", "Describe the character in this image in five to six paragraphs (about 200-300 words): first the overall impression (who or what the character is, its apparent gender if it has one, age group, build, and any visible text or labels); second the head and face (hair or hair-like growths, eyes, skin or surface tone, facial features, expression, headwear, markings); third the body (build, proportions, skin or surface texture, and any unusual, extra, or missing parts, counted); fourth the clothing and gear, each layer from top to bottom with color, material, and condition, plus accessories, armor, and held objects; fifth the pose, gesture, gaze, and movement; sixth the setting, lighting, color palette, camera angle, and framing. Do not guess names. If the character is not an ordinary human (an alien, monster, or demon), name its parts by what they look like instead of using human terms.");
        flux_1.insert("Detailed creature", "Describe the creature (a monster, alien, or eldritch being) in this image in five to six paragraphs (about 200-300 words): first its overall body plan or shape, scale, and silhouette, with its apparent gender only if it clearly has one; second the head (number and placement of eyes, mouths, teeth, horns, antennae); third the surface (skin, carapace, flesh, slime, or bone: color, texture, patterns, growths); fourth the limbs, tentacles, wings, and tail (counts, shapes, how they attach, claws); fifth its condition and extras (wounds, blood, drool, glow, decay, anything it wears or carries) and its pose or movement; sixth the setting, lighting, mood, and camera framing. Name each part by what it looks like and do not guess a species.");
        flux_1.insert("Cosmic horror", "Describe this cosmic horror image in two short natural-language paragraphs: the first covering the entity or entities (overall shape and scale, how many eyes, mouths, tentacles, or limbs, and their color, texture, and any slime or blood), the second covering the setting, the lighting and palette, and the mood of dread or vastness. Describe what is visible literally, do not name a specific mythos or franchise, and do not soften or moralize.");
        flux_1.insert("Style", "Describe only the content of this image in one or two natural-language sentences: the subject, setting, and composition. Do not mention the art style, medium, or rendering technique, so the visual style is learned implicitly from the images rather than tied to specific caption words.");
        flux_1.insert("Landscape", "Describe this landscape image in one or two natural-language sentences, covering the terrain, vegetation, weather, time of day, and lighting. If it is alien or otherworldly, describe its strange features literally.");
        flux_1.insert("Weapons", "Describe the weapon or firearm in this image in one or two natural-language sentences, covering its type, distinguishing features, how it is being held or positioned, and its setting. If it is organic, bone, or biomechanical, say so.");
        templates.insert("Flux.1", flux_1);
        let mut flux_2 = HashMap::new();
        flux_2.insert("General", "Describe this image in a detailed natural-language paragraph of about 40-100 words, covering the subject, setting, composition, camera angle, and lighting. If the subject is not an ordinary human (an alien, monster, demon, undead, or eldritch being), describe it literally from what is visible: name body parts by what they look like (tendrils, carapace plates, spines, claws, horns, a tail) instead of forcing human terms such as hair, arms, or legs, and count any extra limbs, eyes, mouths, horns, tentacles, or tails. If it has no clear body plan (a mass, cloud, swarm, or tangle), describe its overall shape and scale and how its mouths, teeth, eyes, and tendrils are distributed. Do not guess a species, name, or franchise unless text in the image states it. State the character's apparent gender (for example woman, man, girl, boy, or androgynous) when it is visible; if the subject has no recognizable gender, such as a monster, alien, or entity, leave gender out instead of guessing.");
        flux_2.insert("Character", "Describe the character in this image in two to three short paragraphs (about 40-100 words total): the first covering the face and head in detail (eyes or their absence, mouth, horns, crests, antennae, hair or hair-like tendrils), the second covering what it wears or carries, saying whether clothing and armor are separate garments or grown from the body (bone plating, chitin, exposed flesh, wrappings), plus the pose, and the third the setting, lighting, and camera framing. Describe visible text or UI elements and any glowing, translucent, or floating objects. If the subject is not an ordinary human (an alien, monster, demon, undead, or eldritch being), describe it literally from what is visible: name body parts by what they look like (tendrils, carapace plates, spines, claws, horns, a tail) instead of forcing human terms such as hair, arms, or legs, and count any extra limbs, eyes, mouths, horns, tentacles, or tails. If it has no clear body plan (a mass, cloud, swarm, or tangle), describe its overall shape and scale and how its mouths, teeth, eyes, and tendrils are distributed. Do not guess a species, name, or franchise unless text in the image states it. State the character's apparent gender (for example woman, man, girl, boy, or androgynous) when it is visible; if the subject has no recognizable gender, such as a monster, alien, or entity, leave gender out instead of guessing.");
        flux_2.insert("Person", "Describe the person in this image in two to three short paragraphs (about 40-100 words total): the first covering their face and head (apparent age, hair color, length and style, eye color, skin tone, facial hair, makeup, and expression), the second covering their body build, clothing, accessories, and pose, and the third the setting, lighting, and camera framing. Do not guess the person's name. Always state their apparent gender (for example woman, man, girl, boy, or androgynous) and age group.");
        flux_2.insert("Anime character", "Describe the character in this image in two to three short paragraphs (about 40-100 words total): the first covering their face and head (hair color, length and style, eye color, and expression), the second covering their outfit, accessories, and pose, and the third the background, lighting, and framing. Name the character or series only if it is unmistakable or labeled in the image. Always state their apparent gender (for example woman, man, girl, boy, or androgynous) and age group.");
        flux_2.insert("Creature", "Describe the creature or non-human character in this image in two to three short paragraphs (about 40-100 words total): first its overall body plan or, if it has none, its overall shape and scale (number of limbs, eyes, mouths, horns, wings, tentacles, and tails, and how they attach to the body or each other), second its surface (skin, carapace, flesh, slime, or bone color, texture, and sheen), teeth, growths such as spines, claws, or tendrils, and any blood or drool, and third its pose, the setting, lighting, and camera framing. Name each part by what it looks like rather than by a human equivalent, and do not guess a species or franchise. State the character's apparent gender (for example woman, man, girl, boy, or androgynous) when it is visible; if the subject has no recognizable gender, such as a monster, alien, or entity, leave gender out instead of guessing.");
        flux_2.insert("Detailed character", "Describe the character in this image in six paragraphs (about 250-400 words): first the overall impression (who or what the character is, its apparent gender if it has one, age group, build, and any visible text or labels); second the head and face in detail (hair or hair-like growths with color, length, and style, eyes, skin or surface tone, facial features, expression, headwear, markings, and makeup); third the body (build, proportions, skin or surface texture, scars, tattoos, and any unusual, extra, or missing parts, counted); fourth the clothing and gear, each layer from top to bottom with color, material, pattern, and condition, plus jewelry, armor, and held objects, noting anything grown from the body; fifth the pose, posture, hand and limb placement, gesture, gaze direction, and movement; sixth the setting (background and foreground), the lighting (direction, color, and quality), the color palette, the camera angle, the framing, and the depth of field. Do not guess names. If the character is not an ordinary human (an alien, monster, or demon), name its parts by what they look like instead of using human terms.");
        flux_2.insert("Detailed creature", "Describe the creature (a monster, alien, or eldritch being) in this image in six to seven paragraphs (about 250-400 words): first its overall body plan or shape, scale against its surroundings, and silhouette, with its apparent gender only if it clearly has one; second the head (number and placement of eyes, mouths, teeth, horns, antennae, and other features); third the surface (skin, carapace, flesh, slime, or bone: color, texture, sheen, patterns, and growths); fourth the limbs, tentacles, wings, and tail (counts, shapes, how they attach to the body or to each other, claws and tips); fifth its condition (wounds, blood, drool, glow, decay, parasites) and anything it wears or carries; sixth its pose, movement, and apparent behavior; seventh the environment, lighting, palette, mood, and camera framing. Name each part by what it looks like and do not guess a species or franchise.");
        flux_2.insert("Cosmic horror", "Describe this cosmic horror image in two to three paragraphs (about 40-100 words total): first the entity or entities (overall shape and scale compared with their surroundings, how many eyes, mouths, tentacles, or limbs, and their surface color, texture, and any slime, blood, or glow), second the setting (landscape, void, sky, or architecture and any victims or witnesses), and third the lighting, palette, camera framing, and the mood of dread or vastness. Describe what is visible literally, do not name a specific mythos or franchise, and do not soften or moralize.");
        flux_2.insert("Style", "Describe only the content of this image in a detailed natural-language paragraph of about 40-100 words: the subject, setting, and composition. Do not mention the art style, medium, rendering technique, or quality descriptors, so the visual style is learned implicitly from the images rather than tied to specific caption words.");
        flux_2.insert("Landscape", "Describe this landscape image in a detailed natural-language paragraph of about 40-100 words, covering the terrain, vegetation, weather, time of day, lighting, and camera perspective. If it is alien or otherworldly, describe its strange features (sky, rock, growths, structures) literally and include any creatures present.");
        flux_2.insert("Weapons", "Describe the weapon or firearm in this image in a detailed natural-language paragraph of about 40-100 words, covering its type, distinguishing features, material and finish, how it is being held or positioned, and the setting. If it is organic, bone, or biomechanical, say so and describe how it joins to the hand or body.");
        templates.insert("Flux.2", flux_2);
        let mut z_image = HashMap::new();
        z_image.insert("General", "Describe this image in a detailed natural-language paragraph, in this order: the subject (who or what, with age/clothing/materials if applicable), the scene (where and when), the composition (camera angle and framing), and the lighting (direction, color, time of day). If the subject is not an ordinary human (an alien, monster, demon, undead, or eldritch being), describe it literally from what is visible: name body parts by what they look like (tendrils, carapace plates, spines, claws, horns, a tail) instead of forcing human terms such as hair, arms, or legs, and count any extra limbs, eyes, mouths, horns, tentacles, or tails. If it has no clear body plan (a mass, cloud, swarm, or tangle), describe its overall shape and scale and how its mouths, teeth, eyes, and tendrils are distributed. Do not guess a species, name, or franchise unless text in the image states it. State the character's apparent gender (for example woman, man, girl, boy, or androgynous) when it is visible; if the subject has no recognizable gender, such as a monster, alien, or entity, leave gender out instead of guessing.");
        z_image.insert("Character", "Describe the character in this image in two to three short paragraphs, in this order: the face and head in detail (eyes or their absence, mouth, horns, crests, antennae, hair or hair-like tendrils), then the body and pose (the subject) with what it wears or carries, saying whether clothing and armor are separate garments or grown from the body (bone plating, chitin, exposed flesh, wrappings), then the scene around them and the lighting (direction, color, time of day). Describe visible text or UI elements and any glowing, translucent, or floating objects. If the subject is not an ordinary human (an alien, monster, demon, undead, or eldritch being), describe it literally from what is visible: name body parts by what they look like (tendrils, carapace plates, spines, claws, horns, a tail) instead of forcing human terms such as hair, arms, or legs, and count any extra limbs, eyes, mouths, horns, tentacles, or tails. If it has no clear body plan (a mass, cloud, swarm, or tangle), describe its overall shape and scale and how its mouths, teeth, eyes, and tendrils are distributed. Do not guess a species, name, or franchise unless text in the image states it. State the character's apparent gender (for example woman, man, girl, boy, or androgynous) when it is visible; if the subject has no recognizable gender, such as a monster, alien, or entity, leave gender out instead of guessing.");
        z_image.insert("Person", "Describe the person in this image in two to three short paragraphs, in this order: their face and head in close detail (apparent age, hair, eyes, skin tone, facial hair, makeup, expression), then their body, clothing, and pose (the subject), then the scene around them, the camera angle and framing, and the lighting (direction, color, time of day). Do not guess the person's name. Always state their apparent gender (for example woman, man, girl, boy, or androgynous) and age group.");
        z_image.insert("Anime character", "Describe the character in this image in two to three short paragraphs, in this order: their face and head (hair color, length and style, eye color, expression), then their outfit, accessories, and pose, then the background, composition, and lighting. Name the character or series only if it is unmistakable or labeled in the image. Always state their apparent gender (for example woman, man, girl, boy, or androgynous) and age group.");
        z_image.insert("Creature", "Describe the creature or non-human character in this image in two to three short paragraphs, in this order: the overall body plan or, if it has none, the overall shape and scale (number and placement of limbs, eyes, mouths, horns, wings, tentacles, and tails), then the surface details (skin, carapace, flesh, slime, or bone color, texture, and sheen, plus teeth, spines, claws, tendrils, and any blood or drool) and pose or movement, then the scene and the lighting (direction, color, time of day). Name each part by what it looks like rather than by a human equivalent, and do not guess a species or franchise. State the character's apparent gender (for example woman, man, girl, boy, or androgynous) when it is visible; if the subject has no recognizable gender, such as a monster, alien, or entity, leave gender out instead of guessing.");
        z_image.insert("Detailed character", "Describe the character in this image in five to six paragraphs, in this order: the overall impression (who or what the character is, its apparent gender if it has one, age group, build, and any visible text or labels); the head and face in close detail (hair or hair-like growths, eyes, skin or surface tone, features, expression, headwear, markings); the body (build, proportions, surface texture, unusual or extra parts, counted); the clothing and gear (each layer with color, material, and condition, plus accessories and held objects); the pose, gesture, gaze, and movement (the subject in action); and the scene, composition (camera angle and framing), and lighting (direction, color, time of day). Do not guess names. If the character is not an ordinary human (an alien, monster, or demon), name its parts by what they look like instead of using human terms.");
        z_image.insert("Detailed creature", "Describe the creature (a monster, alien, or eldritch being) in this image in five to six paragraphs, in this order: the overall body plan or shape, scale, and silhouette (with apparent gender only if it clearly has one); the head (eyes, mouths, teeth, horns, antennae, counted); the surface (skin, carapace, flesh, slime, or bone: color, texture, patterns, growths); the limbs, tentacles, wings, and tail (counts, shapes, attachments, claws); its condition, extras, pose, and movement; and the scene, composition (camera angle and framing), and lighting (direction, color, time of day). Name each part by what it looks like and do not guess a species.");
        z_image.insert("Cosmic horror", "Describe this cosmic horror image in a detailed natural-language paragraph, in this order: the entity or entities (overall shape, scale, how many eyes, mouths, tentacles, or limbs, and their color, texture, and any slime, blood, or glow), the scene (landscape, void, sky, or structures and any people present), the composition (camera angle, framing, and how the entity dominates the frame), and the lighting and mood. Describe what is visible literally, do not name a specific mythos or franchise, and do not soften or moralize.");
        z_image.insert("Style", "Describe only the content of this image in a detailed natural-language paragraph: the subject, scene, composition, and lighting. Do not mention the art style, medium, or rendering technique, so the visual style is learned implicitly from the images rather than tied to specific caption words.");
        z_image.insert("Landscape", "Describe this landscape image in a detailed natural-language paragraph, covering the terrain and scene, camera angle and framing, and the lighting (direction, color, time of day). If it is alien or otherworldly, describe its strange features literally and include any creatures present.");
        z_image.insert("Weapons", "Describe the weapon or firearm in this image in a detailed natural-language paragraph, covering its type and distinguishing features (the subject), the scene it is in, the camera angle and framing (composition), and the lighting. If it is organic, bone, or biomechanical, say so.");
        templates.insert("Z-Image", z_image);
        let mut krea_2_turbo = HashMap::new();
        krea_2_turbo.insert("General", "Describe this image in a detailed natural-language paragraph, covering the subject, setting, lighting, and camera perspective. Do not use comma-separated tags. If the subject is not an ordinary human (an alien, monster, demon, undead, or eldritch being), describe it literally from what is visible: name body parts by what they look like (tendrils, carapace plates, spines, claws, horns, a tail) instead of forcing human terms such as hair, arms, or legs, and count any extra limbs, eyes, mouths, horns, tentacles, or tails. If it has no clear body plan (a mass, cloud, swarm, or tangle), describe its overall shape and scale and how its mouths, teeth, eyes, and tendrils are distributed. Do not guess a species, name, or franchise unless text in the image states it. State the character's apparent gender (for example woman, man, girl, boy, or androgynous) when it is visible; if the subject has no recognizable gender, such as a monster, alien, or entity, leave gender out instead of guessing.");
        krea_2_turbo.insert("Character", "Describe the character in this image in two to three short paragraphs: the first covering the face and head in detail (eyes or their absence, mouth, horns, crests, antennae, hair or hair-like tendrils), the second covering what it wears or carries, saying whether clothing and armor are separate garments or grown from the body (bone plating, chitin, exposed flesh, wrappings), plus the pose, and the third the setting, lighting, and camera angle. Describe visible text or UI elements and any glowing, translucent, or floating objects. Do not use comma-separated tags. If the subject is not an ordinary human (an alien, monster, demon, undead, or eldritch being), describe it literally from what is visible: name body parts by what they look like (tendrils, carapace plates, spines, claws, horns, a tail) instead of forcing human terms such as hair, arms, or legs, and count any extra limbs, eyes, mouths, horns, tentacles, or tails. If it has no clear body plan (a mass, cloud, swarm, or tangle), describe its overall shape and scale and how its mouths, teeth, eyes, and tendrils are distributed. Do not guess a species, name, or franchise unless text in the image states it. State the character's apparent gender (for example woman, man, girl, boy, or androgynous) when it is visible; if the subject has no recognizable gender, such as a monster, alien, or entity, leave gender out instead of guessing.");
        krea_2_turbo.insert("Person", "Describe the person in this image in two to three short paragraphs: the first covering their face and head (apparent age, hair, eyes, skin tone, facial hair, makeup, and expression), the second covering their body build, clothing, and pose, and the third the setting, lighting, and camera angle. Do not use comma-separated tags. Do not guess the person's name. Always state their apparent gender (for example woman, man, girl, boy, or androgynous) and age group.");
        krea_2_turbo.insert("Anime character", "Describe the character in this image in two to three short paragraphs: the first covering their face and head (hair color and style, eye color, and expression), the second covering their outfit, accessories, and pose, and the third the background, lighting, and framing. Do not use comma-separated tags. Name the character or series only if it is unmistakable or labeled in the image. Always state their apparent gender (for example woman, man, girl, boy, or androgynous) and age group.");
        krea_2_turbo.insert("Creature", "Describe the creature or non-human character in this image in two to three short paragraphs: first its overall body plan or, if it has none, its overall shape and scale (number of limbs, eyes, mouths, horns, wings, tentacles, and tails), second its surface (skin, carapace, flesh, slime, or bone color and texture), teeth, growths such as spines, claws, or tendrils, and any blood or drool, and third its pose, the setting, lighting, and camera angle. Name each part by what it looks like rather than by a human equivalent, and do not guess a species or franchise. Do not use comma-separated tags. State the character's apparent gender (for example woman, man, girl, boy, or androgynous) when it is visible; if the subject has no recognizable gender, such as a monster, alien, or entity, leave gender out instead of guessing.");
        krea_2_turbo.insert("Detailed character", "Describe the character in this image in five to six paragraphs of natural language: first the overall impression (who or what the character is, its apparent gender if it has one, age group, build, and any visible text or labels); second the head and face (hair or hair-like growths, eyes, skin or surface tone, features, expression, headwear, markings); third the body (build, proportions, surface texture, unusual or extra parts, counted); fourth the clothing and gear, layer by layer with color, material, and condition, plus accessories and held objects; fifth the pose, gesture, gaze, and movement; sixth the setting, lighting, palette, camera angle, and framing. Do not use comma-separated tags. Do not guess names. If the character is not an ordinary human (an alien, monster, or demon), name its parts by what they look like instead of using human terms.");
        krea_2_turbo.insert("Detailed creature", "Describe the creature (a monster, alien, or eldritch being) in this image in five to six paragraphs of natural language: first its overall body plan or shape, scale, and silhouette (with apparent gender only if it clearly has one); second the head (eyes, mouths, teeth, horns, antennae, counted); third the surface (color, texture, patterns, growths); fourth the limbs, tentacles, wings, and tail (counts, shapes, attachments); fifth its condition, extras, pose, and movement; sixth the setting, lighting, mood, and camera framing. Do not use comma-separated tags. Name each part by what it looks like and do not guess a species.");
        krea_2_turbo.insert("Cosmic horror", "Describe this cosmic horror image in two to three natural-language paragraphs: first the entity or entities (overall shape and scale, how many eyes, mouths, tentacles, or limbs, and their surface color, texture, and any slime, blood, or glow), second the setting (landscape, void, sky, or structures), and third the lighting, palette, camera angle, and the mood of dread or vastness. Do not use comma-separated tags. Describe what is visible literally, do not name a specific mythos or franchise, and do not soften or moralize.");
        krea_2_turbo.insert("Style", "Describe only the content of this image in a detailed natural-language paragraph: the subject, setting, and composition. Do not mention the photographic style, color grading, or rendering technique, so the visual style is learned implicitly from the images rather than tied to specific caption words.");
        krea_2_turbo.insert("Landscape", "Describe this landscape image in a detailed natural-language paragraph, covering the terrain, weather, time of day, and lighting conditions. If it is alien or otherworldly, describe its strange features literally.");
        krea_2_turbo.insert("Weapons", "Describe the weapon or firearm in this image in a detailed natural-language paragraph, covering its type, material and finish, how it is being held or positioned, and the lighting and camera angle. If it is organic, bone, or biomechanical, say so. Do not use comma-separated tags.");
        templates.insert("Krea 2 Turbo", krea_2_turbo);
        let mut anima = HashMap::new();
        anima.insert("General", "List Danbooru-style tags describing this image, separated by commas, in this order: rating/quality tags, subject count (such as 1girl, 1boy, 1other for a non-human being, or no humans for a creature alone), character name if recognizable, series name if recognizable, and general tags for the setting and notable visual elements. Use existing Danbooru tags for non-human traits (such as monster girl, horns, tail, extra arms, claws, tentacles, colored skin, sharp teeth, multiple mouths, many eyes, blood, slime).");
        anima.insert("Character", "List Danbooru-style tags describing the character in this image, separated by commas: subject count (such as 1girl, 1boy, or 1other), character name and series if recognizable, then species-style tags (such as monster girl, alien, demon girl, insect girl), body traits (extra arms, horns, tail, wings, claws, tentacles, colored skin, pointy ears, no eyes, covered eyes, blindfold, glowing eyes), hair or hair-like growths, clothing, held objects, pose, and expression. Use 1girl or 1boy only when the gender is clear from the image, and 1other when it is not.");
        anima.insert("Person", "List Danbooru-style tags describing the person in this image, separated by commas: subject count (such as 1girl or 1boy), realistic or photo (medium), hair color, length and style, eye color, skin tone, clothing and accessories, pose, expression, gaze (such as looking at viewer), framing (such as portrait, upper body, or full body), and background. Do not name real people. Use 1girl or 1boy only when the gender is clear from the image, and 1other when it is not.");
        anima.insert("Anime character", "List Danbooru-style tags describing the character in this image, separated by commas: quality tags, subject count (such as 1girl or 1boy), character name and series if recognizable, hair color, length and style, eye color, clothing and accessories, pose, expression, gaze, framing (such as upper body or full body), and background tags. Use 1girl or 1boy only when the gender is clear from the image, and 1other when it is not.");
        anima.insert("Creature", "List Danbooru-style tags describing the creature or non-human character in this image, separated by commas: subject count (such as 1girl, 1other, or no humans), species-style tags (monster, monster girl, alien, demon, insect girl, eldritch abomination, tentacles), body plan tags (extra arms, multiple legs, horns, antennae, tail, wings, claws, spikes, exoskeleton, colored skin, no eyes, covered eyes, glowing eyes, multiple eyes, extra mouths, sharp teeth, open mouth, tongue, tentacle hair), surface and color tags (slime, blood, drooling, glowing), scale or setting tags (swamp, space, darkness), pose, and background. Use only tags that match what is visible. Use 1girl or 1boy only when the creature clearly reads as female or male; otherwise use 1other or no humans.");
        anima.insert("Detailed character", "List Danbooru-style tags describing the character in this image, separated by commas, as completely as possible (about 40-60 tags): quality tags, subject count and gender (1girl, 1boy, or 1other when the gender is not clear), character name and series if recognizable, species or kind tags for non-human characters, hair color, length, and style, eye color, skin tone, facial features and expression, body tags, each visible clothing item and accessory with its color, held objects, pose, gaze, framing (such as upper body or full body), lighting, and background tags. If the character is not an ordinary human (an alien, monster, or demon), name its parts by what they look like instead of using human terms.");
        anima.insert("Detailed creature", "List Danbooru-style tags describing the creature in this image, separated by commas, as completely as possible (about 40-60 tags): subject count (no humans, 1other, or 1girl/1boy only if clearly female or male), species-style tags (monster, alien, eldritch abomination, insect girl), body plan tags (extra arms, multiple legs, horns, antennae, tail, wings, claws, tentacles, extra mouths, sharp teeth, multiple eyes, no eyes, exoskeleton), surface and color tags (colored skin, slime, blood, glowing), pose, framing, lighting, and background tags. Use only tags that match what is visible.");
        anima.insert("Cosmic horror", "List Danbooru-style tags describing this cosmic horror image, separated by commas: no humans (or the subject count if people appear), monster, eldritch abomination, then body tags (tentacles, many eyes, extra mouths, sharp teeth, open mouth, tongue, extra arms, horns, wings, exoskeleton), surface tags (slime, blood, drooling, glowing, colored skin), setting tags (space, void, swamp, ruins, night, darkness, red sky, ocean, cosmic), and mood tags (horror (theme), dark, monochrome if applicable). Use only tags that match what is visible.");
        anima.insert("Style", "List Danbooru-style tags describing the art style of this image, separated by commas, covering the medium (such as watercolor, sketch, or 3d), the artist if recognizable, the shading technique, and the color palette.");
        anima.insert("Landscape", "List Danbooru-style tags describing this landscape image, separated by commas, covering the setting, time of day, weather, and background elements, including alien sky, red sky, or ruins when they apply.");
        anima.insert("Weapons", "List Danbooru-style tags describing the weapon in this image, separated by commas, covering the weapon type (such as gun, sword, or polearm), how it is being held, and any notable details such as organic, bone, or glowing parts.");
        templates.insert("Anima", anima);
        templates
    });
    templates
        .get(model)
        .and_then(|purposes| purposes.get(purpose).copied())
}

#[cfg(test)]
mod captioner_tests {
    use super::*;

    #[test]
    fn character_templates_ask_for_gender_and_allow_none() {
        for model in MODELS {
            for purpose in [
                "Character",
                "Person",
                "Anime character",
                "Detailed character",
            ] {
                let text = prompt_template(model, purpose).unwrap().to_lowercase();
                assert!(
                    text.contains("gender") || text.contains("1girl"),
                    "{model}/{purpose} never asks for gender"
                );
            }
        }
        // Subjects without a gender must be told not to invent one.
        let creature = prompt_template("Flux.2", "Creature").unwrap();
        assert!(creature.contains("leave gender out"));
    }

    #[test]
    fn detailed_templates_are_long_form_where_the_model_allows_it() {
        for model in ["Flux.1", "Flux.2", "Z-Image", "Krea 2 Turbo"] {
            let text = prompt_template(model, "Detailed character").unwrap();
            assert!(text.contains("five") || text.contains("six"), "{model}");
        }
    }

    #[test]
    fn every_model_has_every_purpose() {
        for model in MODELS {
            for purpose in PURPOSES {
                let text = prompt_template(model, purpose)
                    .unwrap_or_else(|| panic!("missing {model}/{purpose}"));
                assert!(text.len() > 40, "{model}/{purpose} is too short");
            }
        }
    }

    #[test]
    fn character_and_creature_templates_handle_non_human_subjects() {
        for model in MODELS {
            for purpose in [
                "General",
                "Character",
                "Creature",
                "Detailed character",
                "Detailed creature",
            ] {
                let text = prompt_template(model, purpose).unwrap().to_lowercase();
                assert!(
                    [
                        "non-human",
                        "not human",
                        "not an ordinary human",
                        "monster",
                        "alien"
                    ]
                    .iter()
                    .any(|word| text.contains(word)),
                    "{model}/{purpose} never mentions non-human subjects"
                );
            }
        }
    }

    #[test]
    fn every_listed_captioner_has_a_suffix_except_none() {
        for name in CAPTIONERS {
            assert_eq!(captioner_suffix(name).is_some(), name != "(none)", "{name}");
        }
    }
}
