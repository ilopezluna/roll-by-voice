use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::config::{LocalLlmConfig, Speaker};
use crate::scene::{Scene, ScriptSegment};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlmAction {
    /// Player asked/spoke in-world; play the LLM's grounded short response.
    InWorld(Vec<ScriptSegment>),
    /// Player asked an off-topic question; play an in-world redirect.
    OffTopic(Vec<ScriptSegment>),
    /// Player committed to one of the authored scene choices (by choice `id`).
    Choose(String),
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    temperature: f32,
    response_format: ResponseFormat<'a>,
    messages: Vec<ChatMessage>,
}

#[derive(Debug, Serialize)]
struct ResponseFormat<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatReplyMessage,
}

#[derive(Debug, Deserialize)]
struct ChatReplyMessage {
    content: String,
}

#[derive(Debug, Deserialize)]
struct StructuredTurn {
    action: String,
    #[serde(default)]
    choice_id: Option<String>,
    #[serde(default)]
    segments: Vec<ScriptSegment>,
}

/// Quick reachability check against the local OpenAI-compatible LLM server.
pub async fn check_llm_reachable(http: &reqwest::Client, cfg: &LocalLlmConfig) -> bool {
    if !cfg.enabled {
        return false;
    }
    let url = format!("{}/models", cfg.base_url.trim_end_matches('/'));
    match http
        .get(url)
        .timeout(Duration::from_millis(350))
        .send()
        .await
    {
        Ok(resp) => resp.status().is_success(),
        Err(_) => false,
    }
}

/// Ask the local LLM to interpret a player utterance within the authored scene canon.
#[allow(clippy::too_many_arguments)]
pub async fn evaluate_turn_with_llm(
    http: &reqwest::Client,
    cfg: &LocalLlmConfig,
    scene: &Scene,
    history: &[ChatMessage],
    player_input: &str,
    target: Speaker,
    target_character_id: Option<&str>,
    present_characters: &[String],
) -> Result<LlmAction, String> {
    if !cfg.enabled {
        return Err("local LLM disabled".to_string());
    }

    let url = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
    let target_label = scene.speaker_label_for(target, target_character_id);
    let target_role = match target {
        Speaker::Narrator => "narrator",
        Speaker::Character => target_character_id.unwrap_or("character"),
    };

    let mut messages = Vec::with_capacity(history.len() + 2);
    messages.push(ChatMessage {
        role: "system".to_string(),
        content: build_system_prompt(scene, target, target_character_id, present_characters),
    });
    messages.extend(history.iter().cloned());
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: format!("[Addressing {target_label} ({target_role})]: {player_input}"),
    });

    let req = ChatCompletionRequest {
        model: &cfg.model,
        temperature: 0.4,
        response_format: ResponseFormat {
            kind: "json_object",
        },
        messages,
    };

    let resp = http
        .post(&url)
        .json(&req)
        .timeout(Duration::from_secs(20))
        .send()
        .await
        .map_err(|err| format!("local LLM unreachable at {url}: {err}"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("local LLM returned {status}: {}", body.trim()));
    }

    let parsed: ChatCompletionResponse = resp
        .json()
        .await
        .map_err(|err| format!("failed to decode LLM response: {err}"))?;

    let raw_content = parsed
        .choices
        .first()
        .map(|c| c.message.content.as_str())
        .ok_or_else(|| "LLM returned no choices".to_string())?;

    parse_structured_turn(raw_content, scene, target_character_id, present_characters)
}

fn language_name(code: &str) -> &'static str {
    match code.trim().to_ascii_lowercase().as_str() {
        "en" | "english" => "English",
        "es" | "spanish" => "Spanish",
        "ca" | "catalan" => "Catalan",
        "fr" | "french" => "French",
        "de" | "german" => "German",
        "it" | "italian" => "Italian",
        "pt" | "portuguese" => "Portuguese",
        _ => "the scene language",
    }
}

fn build_system_prompt(
    scene: &Scene,
    target: Speaker,
    target_character_id: Option<&str>,
    present_characters: &[String],
) -> String {
    let narrator_name = scene.speaker_label(Speaker::Narrator);
    let lang_name = language_name(&scene.language);
    let target_label = scene.speaker_label_for(target, target_character_id);
    let target_role = match target {
        Speaker::Narrator => "narrator",
        Speaker::Character => target_character_id.unwrap_or("character"),
    };
    let char_profiles = scene.character_profiles();
    let multi_char = char_profiles.len() > 1;
    let characters_summary = char_profiles
        .iter()
        .map(|(id, p)| {
            let name = p.name.as_deref().unwrap_or("Character");
            let present = if present_characters.iter().any(|c| c == id) {
                "yes"
            } else {
                "no"
            };
            format!("- character_id=\"{id}\", name=\"{name}\", present={present}")
        })
        .collect::<Vec<_>>()
        .join("\n");

    let intro_summary = scene
        .intro
        .iter()
        .map(|s| {
            format!(
                "- [{}]: {}",
                scene.speaker_label_for(s.speaker, s.character_id.as_deref()),
                s.text
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let facts = scene
        .topics
        .iter()
        .map(|t| {
            let text = t
                .segments
                .iter()
                .map(|s| {
                    format!(
                        "{}: {}",
                        scene.speaker_label_for(s.speaker, s.character_id.as_deref()),
                        s.text
                    )
                })
                .collect::<Vec<_>>()
                .join(" ");
            format!("- ({}) {}", t.id, text)
        })
        .collect::<Vec<_>>()
        .join("\n");

    let choices = scene
        .choices
        .iter()
        .map(|c| {
            format!(
                "- choice_id=\"{}\" (ending=\"{}\"): triggers when player explicitly commits to: {}",
                c.id,
                c.ending_id,
                c.keywords.join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let char_id_rule = if multi_char {
        "Whenever speaker=\"character\", you MUST include \"character_id\" set to that character's exact character_id."
    } else {
        "You may omit \"character_id\" or set it to null for single-character scenes."
    };

    format!(
        r#"You are the turn interpreter, narrator, and character engine for a voice-driven audio RPG.
All spoken dialogue MUST be in {lang_name} ("{lang}"). Never switch languages.
Stay 100% faithful to the authored scene canon below. NEVER invent new exits, items, or characters.

SCENE TITLE: {title}
NARRATOR NAME: {narrator_name}
CHARACTERS IN SCENE:
{characters_summary}
CURRENT TURN ADDRESSED TO: {target_label} ({target_role})

OPENING CONTEXT:
{intro_summary}

AUTHORED WORLD FACTS:
{facts}

VALID DECISIVE CHOICES (only trigger when the player clearly commits to the action, NOT when merely asking about it):
{choices}

RULES:
1. Keep every spoken reply SHORT (1 to 2 concise sentences per segment, max 2 segments) so TTS feels fast and natural. Put ONLY pure spoken words in "text" (NEVER include speaker labels, prefixes, or brackets like [Maren], [character], or [Narrator]). {char_id_rule}
2. Respect who the player is addressing on this turn and their knowledge boundary:
   - If addressing "{narrator_name}" (narrator): answer directly as speaker="narrator", describing what is physically in front of the player, sensory details, the environment, clues, or the player's own gear/actions.
   - If addressing a character: answer directly in-character as speaker="character" strictly from what that specific character personally knows, sees, or hears. NEVER leak private details only the narrator or another character knows.
   - NEVER emit a character segment if that character's present status is "no".
3. If the player asks or speaks about anything inside the scene, respond naturally using ONLY the authored facts, with action="in_world".
4. If the player asks anything unrelated to the game world (real-world trivia, math, sports, recipes, breaking the fourth wall), NEVER answer it. Return action="off_topic" with 1 short in-world redirect from the addressed speaker back to the scene.
5. If the player clearly commits to one of the valid decisive choices above, return action="choose" with choice_id set to that exact choice_id (segments can be empty; the engine will play the scripted ending).

Return ONLY valid JSON with this exact schema:
{{
  "action": "in_world" | "off_topic" | "choose",
  "choice_id": null | "<choice_id>",
  "segments": [
    {{ "speaker": "narrator" | "character", "character_id": null | "<character_id>", "text": "..." }}
  ]
}}"#,
        lang = scene.language,
        title = scene.title,
    )
}

fn parse_structured_turn(
    raw: &str,
    scene: &Scene,
    target_character_id: Option<&str>,
    present_characters: &[String],
) -> Result<LlmAction, String> {
    let cleaned = strip_code_fences(raw);
    let turn: StructuredTurn = serde_json::from_str(cleaned)
        .map_err(|err| format!("invalid JSON from LLM ({err}): {cleaned}"))?;

    match turn.action.trim().to_ascii_lowercase().as_str() {
        "choose" => {
            let cid = turn
                .choice_id
                .as_deref()
                .map(str::trim)
                .filter(|id| scene.choices.iter().any(|c| c.id == *id))
                .ok_or_else(|| "LLM returned choose without a valid choice_id".to_string())?;
            Ok(LlmAction::Choose(cid.to_string()))
        }
        "off_topic" => {
            let segs = sanitize_segments(
                turn.segments,
                scene,
                target_character_id,
                present_characters,
            );
            if segs.is_empty() {
                Err("LLM returned off_topic with empty segments".to_string())
            } else {
                Ok(LlmAction::OffTopic(segs))
            }
        }
        "in_world" => {
            let segs = sanitize_segments(
                turn.segments,
                scene,
                target_character_id,
                present_characters,
            );
            if segs.is_empty() {
                Err("LLM returned in_world with empty segments".to_string())
            } else {
                Ok(LlmAction::InWorld(segs))
            }
        }
        other => Err(format!("unknown LLM action: {other}")),
    }
}

fn sanitize_segments(
    segments: Vec<ScriptSegment>,
    scene: &Scene,
    target_character_id: Option<&str>,
    present_characters: &[String],
) -> Vec<ScriptSegment> {
    let narrator_name = scene.speaker_label(Speaker::Narrator);
    let char_profiles = scene.character_profiles();
    let char_names: Vec<&str> = char_profiles
        .iter()
        .filter_map(|(_, p)| p.name.as_deref())
        .collect();

    segments
        .into_iter()
        .filter_map(|mut seg| {
            let cleaned = clean_spoken_text(&seg.text, narrator_name, &char_names);
            if cleaned.is_empty() {
                None
            } else {
                seg.text = cleaned;
                if seg.speaker == Speaker::Narrator {
                    seg.character_id = None;
                } else if present_characters.is_empty() {
                    seg.speaker = Speaker::Narrator;
                    seg.character_id = None;
                } else {
                    let valid_cid = seg
                        .character_id
                        .as_deref()
                        .filter(|id| present_characters.iter().any(|p| p == id))
                        .map(str::to_string)
                        .or_else(|| {
                            target_character_id
                                .filter(|id| present_characters.iter().any(|p| p == id))
                                .map(str::to_string)
                        })
                        .or_else(|| present_characters.first().cloned());
                    seg.character_id = valid_cid;
                }
                Some(seg)
            }
        })
        .take(3)
        .collect()
}

/// Remove known speaker tags/prefixes (e.g. `[character]`, `[maren]`, `[narrator]`, `Maren:`)
/// without stripping arbitrary bracketed content.
fn clean_spoken_text(raw: &str, narrator_name: &str, character_names: &[&str]) -> String {
    let mut current = raw.trim();
    loop {
        let trimmed = current.trim_start();
        if let Some(after) = strip_known_speaker_marker(trimmed, narrator_name, character_names) {
            current = after;
        } else {
            break;
        }
    }
    current.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_known_speaker_marker<'a>(
    text: &'a str,
    narrator_name: &str,
    character_names: &[&str],
) -> Option<&'a str> {
    let mut known_names: Vec<&str> = vec![
        "character",
        "narrator",
        "narrador",
        "personaje",
        narrator_name,
    ];
    known_names.extend_from_slice(character_names);

    if let Some(rest) = text.strip_prefix('[')
        && let Some(end_idx) = rest.find(']')
    {
        let inner = rest[..end_idx].trim();
        if known_names
            .iter()
            .any(|name| !name.is_empty() && inner.eq_ignore_ascii_case(name))
        {
            let after = rest[end_idx + 1..].trim_start();
            return Some(after.strip_prefix(':').unwrap_or(after).trim_start());
        }
    }

    for name in known_names {
        if name.is_empty() {
            continue;
        }
        if let Some(prefix) = text.get(..name.len())
            && prefix.eq_ignore_ascii_case(name)
            && let Some(after) = text[name.len()..].strip_prefix(':')
        {
            return Some(after.trim_start());
        }
    }

    None
}

fn strip_code_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let rest = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        if let Some(inner) = rest.strip_suffix("```") {
            return inner.trim();
        }
    }
    trimmed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_in_world_and_choose_json_including_code_fences() {
        let scene = Scene::load_default().unwrap();
        let present = vec!["character".to_string()];

        let in_world = r#"```json
        {"action":"in_world","choice_id":null,"segments":[{"speaker":"character","text":"Keep your hands where I can see them."}]}
        ```"#;
        match parse_structured_turn(in_world, &scene, None, &present).unwrap() {
            LlmAction::InWorld(segs) => {
                assert_eq!(segs.len(), 1);
                assert_eq!(segs[0].speaker, Speaker::Character);
                assert_eq!(segs[0].character_id.as_deref(), Some("character"));
            }
            other => panic!("unexpected action: {other:?}"),
        }

        let choose = r#"{"action":"choose","choice_id":"negotiate_key","segments":[]}"#;
        assert_eq!(
            parse_structured_turn(choose, &scene, None, &present).unwrap(),
            LlmAction::Choose("negotiate_key".to_string())
        );
    }

    #[test]
    fn coerces_character_to_narrator_when_character_not_present() {
        let scene = Scene::load_default().unwrap();
        let raw = r#"{"action":"in_world","choice_id":null,"segments":[{"speaker":"character","text":"Only wind answers."}]}"#;
        match parse_structured_turn(raw, &scene, None, &[]).unwrap() {
            LlmAction::InWorld(segs) => {
                assert_eq!(segs.len(), 1);
                assert_eq!(segs[0].speaker, Speaker::Narrator);
            }
            other => panic!("unexpected action: {other:?}"),
        }
    }

    #[test]
    fn system_prompt_uses_scene_language_and_target() {
        let scene = Scene::load_default().unwrap();
        let prompt =
            build_system_prompt(&scene, Speaker::Narrator, None, &["character".to_string()]);
        assert!(prompt.contains("All spoken dialogue MUST be in English (\"en\")."));
        assert!(prompt.contains("CURRENT TURN ADDRESSED TO: Narrator (narrator)"));
    }

    #[test]
    fn strips_bracketed_speaker_tags_from_llm_text() {
        let scene = Scene::load_default().unwrap();
        let present = vec!["character".to_string()];
        let raw = r#"{"action":"in_world","choice_id":null,"segments":[{"speaker":"character","text":"[character] [Maren]: Keep your hands visible."},{"speaker":"narrator","text":"Narrator: Salt spray blows past [unit 09] the gate."}]}"#;
        match parse_structured_turn(raw, &scene, None, &present).unwrap() {
            LlmAction::InWorld(segs) => {
                assert_eq!(segs[0].text, "Keep your hands visible.");
                assert_eq!(segs[1].text, "Salt spray blows past [unit 09] the gate.");
            }
            other => panic!("unexpected action: {other:?}"),
        }
    }

    #[test]
    fn rejects_hallucinated_choice_id() {
        let scene = Scene::load_default().unwrap();
        let bad = r#"{"action":"choose","choice_id":"invented_third_ending","segments":[]}"#;
        assert!(parse_structured_turn(bad, &scene, None, &["character".to_string()]).is_err());
    }
}
