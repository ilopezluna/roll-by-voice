use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::Speaker;

const SUPPORTED_AMBIENCE_PRESETS: &[&str] = &[
    "storm_coast",
    "storm_squall",
    "bunker_hum",
    "shelter_calm",
    "alarm_tension",
    "radio_booth",
    "phone_line",
    "tape_hiss",
    "on_air_static",
    "quiet_signoff",
];

fn validate_ambience_preset(preset: &str) -> Result<(), SceneError> {
    if SUPPORTED_AMBIENCE_PRESETS.contains(&preset) {
        Ok(())
    } else {
        Err(SceneError::Invalid(format!(
            "unsupported ambience preset: {preset}"
        )))
    }
}

const DEFAULT_EN_SCENE_JSON: &str = include_str!("../scenes/en/relay-nine.json");
const DEFAULT_ES_SCENE_JSON: &str = include_str!("../scenes/es/repetidor-nueve.json");
const LAST_BROADCAST_EN_JSON: &str = include_str!("../scenes/en/last-broadcast.json");
const LAST_BROADCAST_ES_JSON: &str = include_str!("../scenes/es/ultima-emision.json");

#[derive(Debug, Clone, Serialize)]
pub struct StorySummary {
    pub id: String,
    pub title: HashMap<String, String>,
    pub synopsis: HashMap<String, String>,
    pub duration: HashMap<String, String>,
    pub languages: Vec<String>,
}

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("failed to read scene file: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to parse scene JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid scene definition: {0}")]
    Invalid(String),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Scene {
    pub id: String,
    pub language: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambience: Option<String>,
    pub voices: SceneVoices,
    pub intro: Vec<ScriptSegment>,
    pub topics: Vec<TopicRule>,
    pub choices: Vec<ChoiceRule>,
    pub redirects: Vec<Vec<ScriptSegment>>,
    pub already_ended: Vec<ScriptSegment>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CharacterVoice {
    pub id: String,
    #[serde(flatten)]
    pub profile: VoiceProfile,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SceneVoices {
    pub narrator: VoiceProfile,
    #[serde(default)]
    pub character: Option<VoiceProfile>,
    #[serde(default)]
    pub characters: Vec<CharacterVoice>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceProfile {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub mlx_voice: Option<String>,
    pub mlx_instruct: String,
    #[serde(default)]
    pub mlx_ref_audio: Option<String>,
    #[serde(default)]
    pub mlx_ref_text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct ScriptSegment {
    pub speaker: Speaker,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_id: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TopicRule {
    pub id: String,
    pub keywords: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambience: Option<String>,
    pub segments: Vec<ScriptSegment>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChoiceRule {
    pub id: String,
    pub ending_id: String,
    pub keywords: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambience: Option<String>,
    pub segments: Vec<ScriptSegment>,
}

impl Scene {
    /// Return metadata for all bundled playable stories.
    pub fn list_stories() -> Vec<StorySummary> {
        vec![
            StorySummary {
                id: "relay-nine".to_string(),
                title: HashMap::from([
                    ("en".to_string(), "Relay Nine".to_string()),
                    ("es".to_string(), "Repetidor Nueve".to_string()),
                ]),
                synopsis: HashMap::from([
                    (
                        "en".to_string(),
                        "An acid squall is minutes away and a locked breakwater gate stands between you and shelter.".to_string(),
                    ),
                    (
                        "es".to_string(),
                        "Una borrasca ácida se acerca y una esclusa cerrada te separa del único refugio en la costa.".to_string(),
                    ),
                ]),
                duration: HashMap::from([
                    ("en".to_string(), "~5 min".to_string()),
                    ("es".to_string(), "~5 min".to_string()),
                ]),
                languages: vec!["en".to_string(), "es".to_string()],
            },
            StorySummary {
                id: "last-broadcast".to_string(),
                title: HashMap::from([
                    ("en".to_string(), "The Last Broadcast".to_string()),
                    ("es".to_string(), "La última emisión".to_string()),
                ]),
                synopsis: HashMap::from([
                    (
                        "en".to_string(),
                        "Ten minutes before a town radio station shuts down, a caller asks you to find a hidden tape from twenty years ago.".to_string(),
                    ),
                    (
                        "es".to_string(),
                        "A diez minutos de cerrar una radio de pueblo, una oyente te pide buscar una cinta oculta de hace veinte años.".to_string(),
                    ),
                ]),
                duration: HashMap::from([
                    ("en".to_string(), "~8 min".to_string()),
                    ("es".to_string(), "~8 min".to_string()),
                ]),
                languages: vec!["en".to_string(), "es".to_string()],
            },
        ]
    }

    /// Load the bundled default English scene (`scenes/en/relay-nine.json`).
    pub fn load_default() -> Result<Self, SceneError> {
        Self::load_for_language("en")
    }

    /// Load the default bundled story (`relay-nine`) for the requested language (`"en"` or `"es"`).
    pub fn load_for_language(language: &str) -> Result<Self, SceneError> {
        Self::load_story("relay-nine", language)
    }

    /// Load a bundled story by ID (`"relay-nine"` or `"last-broadcast"`) and language (`"en"` or `"es"`).
    pub fn load_story(story_id: &str, language: &str) -> Result<Self, SceneError> {
        let normalized_story = story_id.trim().to_ascii_lowercase();
        let is_es = matches!(
            language.trim().to_ascii_lowercase().as_str(),
            "es" | "spanish" | "español"
        );
        let raw = match normalized_story.as_str() {
            "last-broadcast" | "ultima-emision" => {
                if is_es {
                    LAST_BROADCAST_ES_JSON
                } else {
                    LAST_BROADCAST_EN_JSON
                }
            }
            "relay-nine" | "repetidor-nueve" => {
                if is_es {
                    DEFAULT_ES_SCENE_JSON
                } else {
                    DEFAULT_EN_SCENE_JSON
                }
            }
            other => {
                return Err(SceneError::Invalid(format!("unknown story id: {other}")));
            }
        };
        let scene: Self = serde_json::from_str(raw)?;
        scene.validate()?;
        Ok(scene)
    }

    /// Load a scene JSON file from disk (allows adding `scenes/en/...` without code changes).
    pub fn load_from_path(path: &Path) -> Result<Self, SceneError> {
        let raw = fs::read_to_string(path)?;
        let scene: Self = serde_json::from_str(&raw)?;
        scene.validate()?;
        Ok(scene)
    }

    pub fn validate(&self) -> Result<(), SceneError> {
        if self.intro.is_empty() {
            return Err(SceneError::Invalid("scene intro cannot be empty".into()));
        }
        if self.choices.len() < 2 {
            return Err(SceneError::Invalid(
                "scene must define at least two choices/endings".into(),
            ));
        }
        if self.redirects.is_empty() {
            return Err(SceneError::Invalid(
                "scene must define at least one off-topic redirect".into(),
            ));
        }
        if self.character_profiles().is_empty() {
            return Err(SceneError::Invalid(
                "scene must define at least one character voice".into(),
            ));
        }
        if let Some(ref preset) = self.ambience {
            validate_ambience_preset(preset)?;
        }
        for topic in &self.topics {
            if let Some(ref preset) = topic.ambience {
                validate_ambience_preset(preset)?;
            }
        }
        for choice in &self.choices {
            if let Some(ref preset) = choice.ambience {
                validate_ambience_preset(preset)?;
            }
        }
        Ok(())
    }

    pub fn character_profiles(&self) -> Vec<(&str, &VoiceProfile)> {
        if !self.voices.characters.is_empty() {
            self.voices
                .characters
                .iter()
                .map(|c| (c.id.as_str(), &c.profile))
                .collect()
        } else if let Some(ref profile) = self.voices.character {
            vec![("character", profile)]
        } else {
            Vec::new()
        }
    }

    pub fn default_character_id(&self) -> Option<&str> {
        self.character_profiles().first().map(|(id, _)| *id)
    }

    pub fn profile_for(
        &self,
        speaker: Speaker,
        character_id: Option<&str>,
    ) -> Option<&VoiceProfile> {
        match speaker {
            Speaker::Narrator => Some(&self.voices.narrator),
            Speaker::Character => {
                let profiles = self.character_profiles();
                if let Some(cid) = character_id {
                    profiles
                        .into_iter()
                        .find(|(id, _)| *id == cid)
                        .map(|(_, p)| p)
                } else {
                    profiles.into_iter().next().map(|(_, p)| p)
                }
            }
        }
    }

    pub fn voice_for(&self, speaker: Speaker) -> Option<&str> {
        self.voice_for_target(speaker, None)
    }

    pub fn voice_for_target(&self, speaker: Speaker, character_id: Option<&str>) -> Option<&str> {
        self.profile_for(speaker, character_id)
            .and_then(|p| p.mlx_voice.as_deref())
    }

    pub fn instruct_for(&self, speaker: Speaker) -> &str {
        self.instruct_for_target(speaker, None)
    }

    pub fn instruct_for_target(&self, speaker: Speaker, character_id: Option<&str>) -> &str {
        self.profile_for(speaker, character_id)
            .map(|p| p.mlx_instruct.as_str())
            .unwrap_or("")
    }

    pub fn ref_audio_for(&self, speaker: Speaker) -> Option<&str> {
        self.ref_audio_for_target(speaker, None)
    }

    pub fn ref_audio_for_target(
        &self,
        speaker: Speaker,
        character_id: Option<&str>,
    ) -> Option<&str> {
        self.profile_for(speaker, character_id)
            .and_then(|p| p.mlx_ref_audio.as_deref())
    }

    pub fn ref_text_for(&self, speaker: Speaker) -> Option<&str> {
        self.ref_text_for_target(speaker, None)
    }

    pub fn ref_text_for_target(
        &self,
        speaker: Speaker,
        character_id: Option<&str>,
    ) -> Option<&str> {
        self.profile_for(speaker, character_id)
            .and_then(|p| p.mlx_ref_text.as_deref())
    }

    pub fn speaker_label(&self, speaker: Speaker) -> &str {
        self.speaker_label_for(speaker, None)
    }

    pub fn speaker_label_for(&self, speaker: Speaker, character_id: Option<&str>) -> &str {
        match speaker {
            Speaker::Narrator => self.voices.narrator.name.as_deref().unwrap_or("Narrator"),
            Speaker::Character => self
                .profile_for(Speaker::Character, character_id)
                .and_then(|p| p.name.as_deref())
                .unwrap_or("Character"),
        }
    }
}

/// Normalize Spanish/Latin text for accent- and punctuation-insensitive matching.
pub fn normalize_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;

    for ch in input.chars().flat_map(char::to_lowercase) {
        let mapped = match ch {
            'á' | 'à' | 'ä' | 'â' => 'a',
            'é' | 'è' | 'ë' | 'ê' => 'e',
            'í' | 'ì' | 'ï' | 'î' => 'i',
            'ó' | 'ò' | 'ö' | 'ô' => 'o',
            'ú' | 'ù' | 'ü' | 'û' => 'u',
            'ñ' => 'n',
            c if c.is_alphanumeric() => c,
            _ => ' ',
        };

        if mapped == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(mapped);
            prev_space = false;
        }
    }

    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_and_validates_default_scene() {
        let scene = Scene::load_default().expect("default scene should parse");
        assert_eq!(scene.id, "relay-nine");
        assert_eq!(scene.language, "en");
        assert_eq!(scene.choices.len(), 2);

        let es_scene = Scene::load_for_language("es").expect("spanish scene should parse");
        assert_eq!(es_scene.id, "repetidor-nueve");
        assert_eq!(es_scene.language, "es");
        assert_eq!(es_scene.choices.len(), 2);
    }

    #[test]
    fn lists_and_loads_last_broadcast_in_en_and_es() {
        let stories = Scene::list_stories();
        assert_eq!(stories.len(), 2);
        assert_eq!(stories[0].id, "relay-nine");
        assert_eq!(stories[1].id, "last-broadcast");

        let en = Scene::load_story("last-broadcast", "en").expect("en last-broadcast");
        assert_eq!(en.id, "last-broadcast");
        assert_eq!(en.language, "en");
        assert_eq!(en.character_profiles().len(), 2);
        assert_eq!(en.choices.len(), 3);

        let es = Scene::load_story("last-broadcast", "es").expect("es last-broadcast");
        assert_eq!(es.id, "last-broadcast");
        assert_eq!(es.language, "es");
        assert_eq!(es.character_profiles().len(), 2);
        assert_eq!(es.choices.len(), 3);
    }

    #[test]
    fn normalizes_accents_and_punctuation() {
        assert_eq!(
            normalize_text("¿Qué hay detrás de la esclusa, Maren?"),
            "que hay detras de la esclusa maren"
        );
        assert_eq!(
            normalize_text("¡Le enseño la llave: Cuatro-Siete!"),
            "le enseno la llave cuatro siete"
        );
    }
}
