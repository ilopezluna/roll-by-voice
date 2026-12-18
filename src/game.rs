use serde::Serialize;

use crate::config::Speaker;
use crate::llm::{ChatMessage, LlmAction};
use crate::scene::{Scene, ScriptSegment, normalize_text};

const MAX_HISTORY_MESSAGES: usize = 12;

/// Minimum deterministic match score required to treat an utterance as an
/// explicit decisive choice (ending the scene) *before* consulting the LLM:
/// one multi-word authored phrase or two distinct keyword hits. Weak single-word
/// matches (e.g. "convencer" in a question) stay with the LLM interpreter.
pub(crate) const DECISIVE_COMMIT_MIN_SCORE: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GameStatus {
    Active,
    Ended,
}

#[derive(Debug, Clone, Serialize)]
pub struct SpeechSegment {
    pub speaker: Speaker,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub character_id: Option<String>,
    pub speaker_name: String,
    pub text: String,
    pub voice: Option<String>,
    pub instruct: String,
    pub ref_audio: Option<String>,
    pub ref_text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TargetOption {
    pub speaker: Speaker,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub character_id: Option<String>,
    pub name: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TurnResponse {
    pub scene_id: String,
    pub language: String,
    pub scene_title: String,
    pub status: GameStatus,
    pub ending_id: Option<String>,
    pub matched_intent: String,
    pub interpreter: &'static str,
    pub turn_count: u32,
    pub addressed_to: Option<Speaker>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub addressed_character_id: Option<String>,
    pub available_targets: Vec<TargetOption>,
    pub default_target: Speaker,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ambience: Option<String>,
    pub segments: Vec<SpeechSegment>,
}

/// Deterministic + optional LLM-backed game session for a single playable scene.
#[derive(Debug, Clone)]
pub struct GameSession {
    scene: Scene,
    status: GameStatus,
    ending_id: Option<String>,
    current_ambience: Option<String>,
    turn_count: u32,
    redirect_idx: usize,
    present_characters: Vec<String>,
    history: Vec<ChatMessage>,
}

impl GameSession {
    pub fn new(scene: Scene) -> Self {
        let current_ambience = scene.ambience.clone();
        Self {
            scene,
            status: GameStatus::Active,
            ending_id: None,
            current_ambience,
            turn_count: 0,
            redirect_idx: 0,
            present_characters: Vec::new(),
            history: Vec::new(),
        }
    }

    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    pub fn status(&self) -> GameStatus {
        self.status
    }

    pub fn history(&self) -> &[ChatMessage] {
        &self.history
    }

    pub fn character_present(&self) -> bool {
        !self.present_characters.is_empty()
    }

    pub fn present_characters(&self) -> &[String] {
        &self.present_characters
    }

    pub fn is_character_present(&self, character_id: &str) -> bool {
        self.present_characters.iter().any(|c| c == character_id)
    }

    /// Resolve the requested addressee against whoever is actually present in the scene.
    /// Defaults to the Narrator; if no character has spoken yet, Character requests clamp to Narrator.
    pub fn resolve_target(&self, requested: Option<Speaker>) -> Speaker {
        self.resolve_target_ref(requested, None).0
    }

    pub fn resolve_target_ref(
        &self,
        requested: Option<Speaker>,
        requested_character_id: Option<&str>,
    ) -> (Speaker, Option<String>) {
        match requested {
            Some(Speaker::Character) => {
                if let Some(cid) = requested_character_id {
                    if self.is_character_present(cid) {
                        return (Speaker::Character, Some(cid.to_string()));
                    }
                } else if let Some(first) = self.present_characters.first() {
                    return (Speaker::Character, Some(first.clone()));
                }
                (Speaker::Narrator, None)
            }
            Some(Speaker::Narrator) | None => (Speaker::Narrator, None),
        }
    }

    pub fn available_targets(&self) -> Vec<TargetOption> {
        let mut targets = vec![TargetOption {
            speaker: Speaker::Narrator,
            character_id: None,
            name: self.scene.speaker_label(Speaker::Narrator).to_string(),
        }];
        for (id, profile) in self.scene.character_profiles() {
            if self.is_character_present(id) {
                targets.push(TargetOption {
                    speaker: Speaker::Character,
                    character_id: Some(id.to_string()),
                    name: profile.name.as_deref().unwrap_or("Character").to_string(),
                });
            }
        }
        targets
    }

    fn update_presence(&mut self, segments: &[ScriptSegment]) {
        for seg in segments {
            if seg.speaker == Speaker::Character {
                let cid = seg
                    .character_id
                    .as_deref()
                    .or_else(|| self.scene.default_character_id());
                if let Some(id) = cid
                    && !self.is_character_present(id)
                {
                    self.present_characters.push(id.to_string());
                }
            }
        }
    }

    /// Reset the scene to its initial state and return the opening narration + handoff.
    pub fn start(&mut self) -> TurnResponse {
        self.status = GameStatus::Active;
        self.ending_id = None;
        self.current_ambience = self.scene.ambience.clone();
        self.turn_count = 0;
        self.redirect_idx = 0;
        self.present_characters.clear();
        self.history.clear();
        let intro = self.scene.intro.clone();
        self.update_presence(&intro);
        self.build_response("intro", "scripted", None, None, &intro)
    }

    /// Apply a validated `LlmAction` produced by the local LLM interpreter.
    pub fn apply_llm_action(
        &mut self,
        player_input: &str,
        target: Option<Speaker>,
        action: LlmAction,
    ) -> TurnResponse {
        self.apply_llm_action_addressed(player_input, target, None, action)
    }

    pub fn apply_llm_action_addressed(
        &mut self,
        player_input: &str,
        target: Option<Speaker>,
        target_character_id: Option<&str>,
        action: LlmAction,
    ) -> TurnResponse {
        if self.status == GameStatus::Ended {
            return self.build_response(
                "already_ended",
                "scripted",
                None,
                None,
                &self.scene.already_ended,
            );
        }

        let (resolved_target, resolved_char_id) =
            self.resolve_target_ref(target, target_character_id);
        self.turn_count += 1;
        let response = match action {
            LlmAction::Choose(choice_id) => {
                if let Some(choice) = self
                    .scene
                    .choices
                    .iter()
                    .find(|c| c.id == choice_id)
                    .cloned()
                {
                    self.status = GameStatus::Ended;
                    self.ending_id = Some(choice.ending_id);
                    if let Some(ambience) = choice.ambience {
                        self.current_ambience = Some(ambience);
                    }
                    self.update_presence(&choice.segments);
                    self.build_response(
                        &choice.id,
                        "local_llm",
                        Some(resolved_target),
                        resolved_char_id.clone(),
                        &choice.segments,
                    )
                } else {
                    self.next_redirect_for(
                        resolved_target,
                        resolved_char_id.as_deref(),
                        "keyword_fallback",
                    )
                }
            }
            LlmAction::OffTopic(segments) => {
                self.update_presence(&segments);
                self.build_response(
                    "off_topic_redirect",
                    "local_llm",
                    Some(resolved_target),
                    resolved_char_id.clone(),
                    &segments,
                )
            }
            LlmAction::InWorld(segments) => {
                let normalized = normalize_text(player_input);
                if let Some(topic_idx) = self.matching_topic_idx(
                    &normalized,
                    resolved_target,
                    resolved_char_id.as_deref(),
                ) && let Some(ambience) = self.scene.topics[topic_idx].ambience.clone()
                {
                    self.current_ambience = Some(ambience);
                }
                self.update_presence(&segments);
                self.build_response(
                    "in_world_llm",
                    "local_llm",
                    Some(resolved_target),
                    resolved_char_id.clone(),
                    &segments,
                )
            }
        };

        self.record_history(
            player_input,
            resolved_target,
            resolved_char_id.as_deref(),
            &response.segments,
        );
        response
    }

    /// Deterministically commit to a scripted ending when the utterance strongly
    /// matches an authored decisive choice. Runs *before* the LLM so small local
    /// models cannot miss an explicit commit. Returns None when the utterance
    /// has no strong commit (the turn flows to the interpreter instead).
    pub fn try_decisive_commit(
        &mut self,
        player_input: &str,
        target: Option<Speaker>,
        target_character_id: Option<&str>,
    ) -> Option<TurnResponse> {
        if self.status == GameStatus::Ended {
            return None;
        }
        // An utterance that *asks* about a choice may mention its keywords without
        // committing (e.g. "¿Qué significa el código Cuatro-Siete?"); leave those to
        // the interpreter instead of ending the scene on keyword overlap alone.
        if player_input.contains('?') {
            return None;
        }
        let normalized = normalize_text(player_input);
        let (choice_idx, score) = self.matching_choice_idx(&normalized)?;
        if score < DECISIVE_COMMIT_MIN_SCORE {
            return None;
        }
        // Tied top scores mean the utterance weighs two endings; that is ambiguous,
        // so the interpreter decides rather than an arbitrary max_by_key pick.
        if self.scene.choices.iter().enumerate().any(|(idx, rule)| {
            idx != choice_idx && match_score(&normalized, &rule.keywords) == score
        }) {
            return None;
        }
        let (resolved_target, resolved_char_id) =
            self.resolve_target_ref(target, target_character_id);
        self.turn_count += 1;
        Some(self.apply_choice(
            choice_idx,
            player_input,
            resolved_target,
            resolved_char_id,
            "keyword_commit",
        ))
    }

    /// Process one player utterance using the deterministic keyword engine.
    pub fn handle_turn(&mut self, player_input: &str) -> TurnResponse {
        self.handle_turn_with_target(player_input, None)
    }

    /// Process one player utterance addressed to a specific speaker (Narrator or Character).
    pub fn handle_turn_with_target(
        &mut self,
        player_input: &str,
        target: Option<Speaker>,
    ) -> TurnResponse {
        self.handle_turn_addressed(player_input, target, None)
    }

    pub fn handle_turn_addressed(
        &mut self,
        player_input: &str,
        target: Option<Speaker>,
        target_character_id: Option<&str>,
    ) -> TurnResponse {
        if self.status == GameStatus::Ended {
            return self.build_response(
                "already_ended",
                "scripted",
                None,
                None,
                &self.scene.already_ended,
            );
        }

        let (resolved_target, resolved_char_id) =
            self.resolve_target_ref(target, target_character_id);
        self.turn_count += 1;
        let normalized = normalize_text(player_input);

        if normalized.is_empty() {
            return self.next_redirect_for(
                resolved_target,
                resolved_char_id.as_deref(),
                "keyword_fallback",
            );
        }

        // 1. Check decisive scene choices first (actions that resolve the scene).
        if let Some((choice_idx, _score)) = self.matching_choice_idx(&normalized) {
            return self.apply_choice(
                choice_idx,
                player_input,
                resolved_target,
                resolved_char_id.clone(),
                "keyword_fallback",
            );
        }

        // 2. Check authored in-world Q&A topics.
        // When addressing a specific character, only consider topics where that character speaks.
        if let Some(topic_idx) =
            self.matching_topic_idx(&normalized, resolved_target, resolved_char_id.as_deref())
        {
            let topic_id = self.scene.topics[topic_idx].id.clone();
            let raw_segments = self.scene.topics[topic_idx].segments.clone();

            // If addressing a Character on a topic where that character does not speak,
            // respond with an in-character redirect rather than leaking narrator-only or other-character info.
            if resolved_target == Speaker::Character {
                let char_speaks = raw_segments.iter().any(|s| {
                    s.speaker == Speaker::Character
                        && (resolved_char_id.is_none()
                            || s.character_id.as_deref() == resolved_char_id.as_deref()
                            || (s.character_id.is_none()
                                && self.scene.default_character_id()
                                    == resolved_char_id.as_deref()))
                });
                if !char_speaks {
                    let res = self.next_redirect_for(
                        Speaker::Character,
                        resolved_char_id.as_deref(),
                        "keyword_fallback",
                    );
                    self.record_history(
                        player_input,
                        resolved_target,
                        resolved_char_id.as_deref(),
                        &res.segments,
                    );
                    return res;
                }
            }

            let segments = if !self.character_present() {
                narrator_only_segments(&raw_segments)
            } else {
                raw_segments
            };
            if let Some(ambience) = self.scene.topics[topic_idx].ambience.clone() {
                self.current_ambience = Some(ambience);
            }
            self.update_presence(&segments);
            let res = self.build_response(
                &topic_id,
                "keyword_fallback",
                Some(resolved_target),
                resolved_char_id.clone(),
                &segments,
            );
            self.record_history(
                player_input,
                resolved_target,
                resolved_char_id.as_deref(),
                &res.segments,
            );
            return res;
        }

        // 3. Unknown or off-topic question -> in-world redirect without breaking immersion.
        let res = self.next_redirect_for(
            resolved_target,
            resolved_char_id.as_deref(),
            "keyword_fallback",
        );
        self.record_history(
            player_input,
            resolved_target,
            resolved_char_id.as_deref(),
            &res.segments,
        );
        res
    }

    /// Best deterministic-choice match as (choice_idx, score), if any keyword hit.
    fn matching_choice_idx(&self, normalized: &str) -> Option<(usize, usize)> {
        self.scene
            .choices
            .iter()
            .enumerate()
            .filter_map(|(idx, rule)| {
                let score = match_score(normalized, &rule.keywords);
                (score > 0).then_some((idx, score))
            })
            .max_by_key(|(_, score)| *score)
    }

    /// Play the scripted ending of the choice at `choice_idx`, update scene state
    /// and record the turn history. `interpreter` marks which path decided it.
    fn apply_choice(
        &mut self,
        choice_idx: usize,
        player_input: &str,
        resolved_target: Speaker,
        resolved_char_id: Option<String>,
        interpreter: &'static str,
    ) -> TurnResponse {
        let choice_id = self.scene.choices[choice_idx].id.clone();
        let ending_id = self.scene.choices[choice_idx].ending_id.clone();
        let choice_ambience = self.scene.choices[choice_idx].ambience.clone();
        let segments = self.scene.choices[choice_idx].segments.clone();
        self.status = GameStatus::Ended;
        self.ending_id = Some(ending_id);
        if let Some(ambience) = choice_ambience {
            self.current_ambience = Some(ambience);
        }
        self.update_presence(&segments);
        let res = self.build_response(
            &choice_id,
            interpreter,
            Some(resolved_target),
            resolved_char_id.clone(),
            &segments,
        );
        self.record_history(
            player_input,
            resolved_target,
            resolved_char_id.as_deref(),
            &res.segments,
        );
        res
    }

    fn matching_topic_idx(
        &self,
        normalized: &str,
        target: Speaker,
        character_id: Option<&str>,
    ) -> Option<usize> {
        if normalized.is_empty() {
            return None;
        }
        self.scene
            .topics
            .iter()
            .enumerate()
            .filter(|(_, rule)| {
                if target != Speaker::Character {
                    return true;
                }
                rule.segments.iter().any(|s| {
                    s.speaker == Speaker::Character
                        && (character_id.is_none()
                            || s.character_id.as_deref() == character_id
                            || (s.character_id.is_none()
                                && self.scene.default_character_id() == character_id))
                })
            })
            .filter_map(|(idx, rule)| {
                let score = match_score(normalized, &rule.keywords);
                (score > 0).then_some((idx, score))
            })
            .max_by_key(|(_, score)| *score)
            .map(|(idx, _)| idx)
    }

    fn record_history(
        &mut self,
        player_input: &str,
        target: Speaker,
        target_character_id: Option<&str>,
        reply_segments: &[SpeechSegment],
    ) {
        let target_label = self.scene.speaker_label_for(target, target_character_id);
        self.history.push(ChatMessage {
            role: "user".to_string(),
            content: format!("[Addressing {target_label}]: {player_input}"),
        });
        let assistant_text = reply_segments
            .iter()
            .map(|s| format!("[{}]: {}", s.speaker_name, s.text))
            .collect::<Vec<_>>()
            .join(" ");
        self.history.push(ChatMessage {
            role: "assistant".to_string(),
            content: assistant_text,
        });
        if self.history.len() > MAX_HISTORY_MESSAGES {
            let excess = self.history.len() - MAX_HISTORY_MESSAGES;
            self.history.drain(0..excess);
        }
    }

    fn next_redirect_for(
        &mut self,
        target: Speaker,
        target_character_id: Option<&str>,
        interpreter: &'static str,
    ) -> TurnResponse {
        let matching: Vec<&Vec<ScriptSegment>> = self
            .scene
            .redirects
            .iter()
            .filter(|segs| {
                segs.first().is_some_and(|s| {
                    s.speaker == target
                        && (target != Speaker::Character
                            || target_character_id.is_none()
                            || s.character_id.as_deref() == target_character_id
                            || (s.character_id.is_none()
                                && self.scene.default_character_id() == target_character_id))
                })
            })
            .collect();

        let segments = if !matching.is_empty() {
            let idx = self.redirect_idx % matching.len();
            self.redirect_idx += 1;
            matching[idx].clone()
        } else {
            let idx = self.redirect_idx % self.scene.redirects.len();
            self.redirect_idx += 1;
            let mut segs = self.scene.redirects[idx].clone();
            if !self.character_present() {
                for seg in &mut segs {
                    seg.speaker = Speaker::Narrator;
                    seg.character_id = None;
                }
            }
            segs
        };

        self.update_presence(&segments);
        self.build_response(
            "off_topic_redirect",
            interpreter,
            Some(target),
            target_character_id.map(str::to_string),
            &segments,
        )
    }

    fn build_response(
        &self,
        intent: &str,
        interpreter: &'static str,
        addressed_to: Option<Speaker>,
        addressed_character_id: Option<String>,
        raw_segments: &[ScriptSegment],
    ) -> TurnResponse {
        let segments: Vec<SpeechSegment> = raw_segments
            .iter()
            .map(|seg| {
                let char_id = if seg.speaker == Speaker::Character {
                    seg.character_id
                        .clone()
                        .or_else(|| self.scene.default_character_id().map(str::to_string))
                } else {
                    None
                };
                let cid_ref = char_id.as_deref();
                SpeechSegment {
                    speaker: seg.speaker,
                    character_id: char_id.clone(),
                    speaker_name: self
                        .scene
                        .speaker_label_for(seg.speaker, cid_ref)
                        .to_string(),
                    text: seg.text.clone(),
                    voice: self
                        .scene
                        .voice_for_target(seg.speaker, cid_ref)
                        .map(str::to_string),
                    instruct: self
                        .scene
                        .instruct_for_target(seg.speaker, cid_ref)
                        .to_string(),
                    ref_audio: self
                        .scene
                        .ref_audio_for_target(seg.speaker, cid_ref)
                        .map(str::to_string),
                    ref_text: self
                        .scene
                        .ref_text_for_target(seg.speaker, cid_ref)
                        .map(str::to_string),
                }
            })
            .collect();

        // Narrator is the default addressee; the player explicitly selects a character when desired.
        let default_target = Speaker::Narrator;

        TurnResponse {
            scene_id: self.scene.id.clone(),
            language: self.scene.language.clone(),
            scene_title: self.scene.title.clone(),
            status: self.status,
            ending_id: self.ending_id.clone(),
            matched_intent: intent.to_string(),
            interpreter,
            turn_count: self.turn_count,
            addressed_to,
            addressed_character_id,
            available_targets: self.available_targets(),
            default_target,
            ambience: self.current_ambience.clone(),
            segments,
        }
    }
}

/// When no character is present yet, keep narrator-only segments (or coerce to Narrator).
fn narrator_only_segments(raw: &[ScriptSegment]) -> Vec<ScriptSegment> {
    let narrator_only: Vec<ScriptSegment> = raw
        .iter()
        .filter(|s| s.speaker == Speaker::Narrator)
        .cloned()
        .collect();
    if !narrator_only.is_empty() {
        return narrator_only;
    }
    raw.iter()
        .map(|s| ScriptSegment {
            speaker: Speaker::Narrator,
            character_id: None,
            text: s.text.clone(),
        })
        .collect()
}

/// Score how well `normalized_input` matches a list of keywords/phrases.
/// Multi-word phrases receive higher weight than single-word hits.
fn match_score(normalized_input: &str, keywords: &[String]) -> usize {
    let padded_input = format!(" {normalized_input} ");
    let mut score = 0;

    for raw_kw in keywords {
        let kw = normalize_text(raw_kw);
        if kw.is_empty() {
            continue;
        }
        let padded_kw = format!(" {kw} ");
        if padded_input.contains(&padded_kw) {
            let words = kw.split_whitespace().count();
            score += words * 2;
        }
    }

    score
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_session() -> GameSession {
        GameSession::new(Scene::load_default().unwrap())
    }

    #[test]
    fn start_includes_narrator_handoff_to_character() {
        let mut session = test_session();
        let intro = session.start();
        assert_eq!(intro.status, GameStatus::Active);
        assert_eq!(intro.segments.len(), 2);
        assert_eq!(intro.segments[0].speaker, Speaker::Narrator);
        assert_eq!(intro.segments[1].speaker, Speaker::Character);
        assert_eq!(intro.segments[1].speaker_name, "Maren");
    }

    #[test]
    fn answers_in_world_questions_without_ending_scene() {
        let mut session = test_session();
        session.start();

        let door = session.handle_turn("What is behind the gate?");
        assert_eq!(door.status, GameStatus::Active);
        assert_eq!(door.matched_intent, "door");
        assert!(
            door.segments
                .iter()
                .any(|s| s.speaker == Speaker::Character)
        );

        let inv = session.handle_turn("What am I carrying in my pack?");
        assert_eq!(inv.status, GameStatus::Active);
        assert_eq!(inv.matched_intent, "inventory");
    }

    #[test]
    fn redirects_off_topic_questions_in_world() {
        let mut session = test_session();
        session.start();

        let off1 = session.handle_turn("Who won the football game yesterday?");
        assert_eq!(off1.status, GameStatus::Active);
        assert_eq!(off1.matched_intent, "off_topic_redirect");

        let off2 = session.handle_turn("Give me a pasta recipe");
        assert_eq!(off2.status, GameStatus::Active);
        assert_eq!(off2.matched_intent, "off_topic_redirect");
        assert_ne!(off1.segments[0].text, off2.segments[0].text);
    }

    #[test]
    fn reaches_both_scripted_endings_across_two_runs() {
        let mut session = test_session();
        session.start();

        let end_a = session.handle_turn("I show the key and call out code Four-Seven");
        assert_eq!(end_a.status, GameStatus::Ended);
        assert_eq!(end_a.ending_id.as_deref(), Some("access_granted"));

        // Further turns after ending do not break state.
        let after = session.handle_turn("What is behind the gate?");
        assert_eq!(after.status, GameStatus::Ended);
        assert_eq!(after.matched_intent, "already_ended");

        // Second run -> Ending B.
        session.start();
        let end_b = session.handle_turn("I will bypass and jam the cell into the panel");
        assert_eq!(end_b.status, GameStatus::Ended);
        assert_eq!(end_b.ending_id.as_deref(), Some("lower_conduit_intruder"));
    }

    #[test]
    fn restricts_target_to_narrator_when_character_has_not_spoken() {
        let mut scene = Scene::load_default().unwrap();
        scene.intro.retain(|seg| seg.speaker == Speaker::Narrator);
        let mut session = GameSession::new(scene);

        let intro = session.start();
        assert_eq!(intro.available_targets.len(), 1);
        assert_eq!(intro.available_targets[0].speaker, Speaker::Narrator);
        assert_eq!(intro.default_target, Speaker::Narrator);

        // Requesting Character before any character has spoken clamps to Narrator.
        let turn =
            session.handle_turn_with_target("What is behind the gate?", Some(Speaker::Character));
        assert_eq!(turn.addressed_to, Some(Speaker::Narrator));
        assert!(turn.segments.iter().all(|s| s.speaker == Speaker::Narrator));
        assert_eq!(turn.available_targets.len(), 1);
    }

    #[test]
    fn allows_switching_between_narrator_and_character_once_present() {
        let mut session = test_session();
        let intro = session.start();
        assert_eq!(intro.available_targets.len(), 2);
        assert_eq!(intro.available_targets[0].speaker, Speaker::Narrator);
        assert_eq!(intro.available_targets[1].speaker, Speaker::Character);
        assert_eq!(intro.available_targets[1].name, "Maren");

        // Omitting target resolves to the advertised default (Narrator) and returns complete topic replies.
        let maren_info = session.handle_turn("Who is Maren?");
        assert_eq!(maren_info.addressed_to, Some(Speaker::Narrator));
        assert_eq!(maren_info.matched_intent, "character");
        assert_eq!(maren_info.segments.len(), 2);

        // Addressing Maren on a narrator-only topic (player's private pack) uses Maren's redirect
        // instead of leaking narrator-only inventory details.
        let maren_pack =
            session.handle_turn_with_target("What is in my pack?", Some(Speaker::Character));
        assert_eq!(maren_pack.addressed_to, Some(Speaker::Character));
        assert_eq!(maren_pack.matched_intent, "off_topic_redirect");
        assert_eq!(maren_pack.segments[0].speaker, Speaker::Character);

        // Addressing Maren on off-topic returns Maren's redirect.
        let maren = session
            .handle_turn_with_target("Who won the game yesterday?", Some(Speaker::Character));
        assert_eq!(maren.addressed_to, Some(Speaker::Character));
        assert_eq!(maren.segments[0].speaker, Speaker::Character);
    }

    #[test]
    fn last_broadcast_supports_two_characters_and_three_endings() {
        let scene = Scene::load_story("last-broadcast", "en").unwrap();
        let mut session = GameSession::new(scene);
        let intro = session.start();
        assert_eq!(intro.available_targets.len(), 3);
        assert_eq!(
            intro.available_targets[1].character_id.as_deref(),
            Some("technician")
        );
        assert_eq!(
            intro.available_targets[2].character_id.as_deref(),
            Some("caller")
        );

        let caller_reply =
            session.handle_turn_addressed("Who are you?", Some(Speaker::Character), Some("caller"));
        assert_eq!(
            caller_reply.addressed_character_id.as_deref(),
            Some("caller")
        );
        assert_eq!(caller_reply.segments[0].speaker_name, "Marta");

        let tech_reply = session.handle_turn_addressed(
            "Why are you afraid of the tape?",
            Some(Speaker::Character),
            Some("technician"),
        );
        assert_eq!(
            tech_reply.addressed_character_id.as_deref(),
            Some("technician")
        );
        assert_eq!(tech_reply.segments[0].speaker_name, "Clara");

        let ending1 = session.handle_turn("Play the tape on air!");
        assert_eq!(ending1.status, GameStatus::Ended);
        assert_eq!(ending1.ending_id.as_deref(), Some("truth_on_air"));

        session.start();
        let ending2 = session.handle_turn("Put Marta on air live.");
        assert_eq!(ending2.status, GameStatus::Ended);
        assert_eq!(ending2.ending_id.as_deref(), Some("caller_live"));

        session.start();
        let ending3 = session.handle_turn("Let's sign off and shut down.");
        assert_eq!(ending3.status, GameStatus::Ended);
        assert_eq!(ending3.ending_id.as_deref(), Some("quiet_signoff"));
    }

    #[test]
    fn last_broadcast_headphone_preview_and_ambiguous_why_route_correctly() {
        for (lang, headphone_prompt, why_prompt) in [
            ("en", "Play the tape through my headphones", "Why?"),
            ("es", "Reproducir la cinta por los auriculares", "¿Por qué?"),
        ] {
            let scene = Scene::load_story("last-broadcast", lang).unwrap();
            let mut session = GameSession::new(scene);
            session.start();

            let preview = session.handle_turn(headphone_prompt);
            assert_eq!(preview.status, GameStatus::Active);
            assert_eq!(preview.matched_intent, "listen_headphones");

            let clara_why = session.handle_turn_addressed(
                why_prompt,
                Some(Speaker::Character),
                Some("technician"),
            );
            assert_eq!(clara_why.matched_intent, "technician_secret");
            assert_eq!(clara_why.segments[0].speaker_name, "Clara");
        }
    }

    #[test]
    fn ambience_transitions_follow_scene_topics_and_choices() {
        let scene = Scene::load_story("relay-nine", "en").unwrap();
        let mut session = GameSession::new(scene);

        let intro = session.start();
        assert_eq!(intro.ambience.as_deref(), Some("storm_coast"));

        let storm = session.handle_turn("What is happening with the storm?");
        assert_eq!(storm.ambience.as_deref(), Some("storm_squall"));

        // Off-topic redirect preserves the active ambience.
        let redirect = session.handle_turn("What is the capital of France?");
        assert_eq!(redirect.matched_intent, "off_topic_redirect");
        assert_eq!(redirect.ambience.as_deref(), Some("storm_squall"));

        let ending = session.handle_turn("I override the panel and bypass the lock.");
        assert_eq!(ending.status, GameStatus::Ended);
        assert_eq!(ending.ambience.as_deref(), Some("alarm_tension"));
    }

    #[test]
    fn llm_in_world_turn_updates_topic_ambience() {
        let scene = Scene::load_story("relay-nine", "en").unwrap();
        let mut session = GameSession::new(scene);
        session.start();

        let reply = session.apply_llm_action_addressed(
            "How bad is the storm outside?",
            Some(Speaker::Narrator),
            None,
            LlmAction::InWorld(vec![ScriptSegment {
                speaker: Speaker::Narrator,
                character_id: None,
                text: "The squall is closing in fast.".to_string(),
            }]),
        );
        assert_eq!(reply.matched_intent, "in_world_llm");
        assert_eq!(reply.ambience.as_deref(), Some("storm_squall"));
    }

    #[test]
    fn explicit_decisive_commits_short_circuit_but_weak_matches_do_not() {
        let scene = Scene::load_story("relay-nine", "en").unwrap();
        let mut session = GameSession::new(scene);
        session.start();

        // Weak single-keyword phrasing stays a question (LLM/fallback territory).
        assert!(
            session
                .try_decisive_commit("How can I convince Maren to open the gate?", None, None)
                .is_none()
        );
        assert!(
            session
                .try_decisive_commit("Who are you?", None, None)
                .is_none()
        );

        assert!(
            session
                .try_decisive_commit("What does the code Four-Seven mean?", None, None)
                .is_none()
        );

        // Tied top-scoring choices are ambiguous; the interpreter decides.
        assert!(
            session
                .try_decisive_commit("talk to maren or rig the box", None, None)
                .is_none()
        );

        let committed = session
            .try_decisive_commit("I show the key and call out code Four-Seven", None, None)
            .expect("explicit commit must short-circuit the LLM");
        assert_eq!(committed.status, GameStatus::Ended);
        assert_eq!(committed.ending_id.as_deref(), Some("access_granted"));
        assert_eq!(committed.interpreter, "keyword_commit");

        // Once ended, nothing further commits.
        assert!(
            session
                .try_decisive_commit("I show the key and call out code Four-Seven", None, None)
                .is_none()
        );

        // Spanish scene: the key + Cuatro-Siete utterance commits, questions do not.
        let mut es = GameSession::new(Scene::load_for_language("es").unwrap());
        es.start();
        assert!(
            es.try_decisive_commit("¿Cómo puedo convencer a Maren?", None, None)
                .is_none()
        );
        // Questions that mention strong keywords still go to the interpreter.
        assert!(
            es.try_decisive_commit("¿Qué significa el código Cuatro-Siete?", None, None)
                .is_none()
        );
        let es_commit = es
            .try_decisive_commit(
                "Aquí tienes la llave de latón del botero, el código Cuatro-Siete. Compruébalo y ábreme.",
                None,
                None,
            )
            .expect("explicit spanish commit");
        assert_eq!(es_commit.status, GameStatus::Ended);
        assert_eq!(es_commit.ending_id.as_deref(), Some("access_granted"));
    }
}
