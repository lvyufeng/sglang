use std::collections::{HashMap, HashSet};

#[cfg(feature = "openai")]
use serde_json::{Value, json};

#[cfg(feature = "openai")]
use super::{
    BEAM_TOOL_CLOSE_TOKEN, TOOL_CLOSES, beam_json_param_keys, closer_prefix_at_eof,
    grammar::{beam_answer_text, st_sequence},
};
use super::{
    CONTENT_CLOSES, CONTENT_OPEN, START_ANCHOR, THINK_CLOSES, THINK_OPEN, find_beam_tool_closer,
    find_earliest_literal, find_tool_opener,
};
#[cfg(feature = "openai")]
use crate::py::python_json;

/// Prepend Beam's answer opener when continuing at an assistant message start
/// (`entrypoints/openai/serving_chat.py:_append_assistant_prefix_to_prompt_ids`,
/// `parser/response_template.py:ResponseTemplateReasoningDetector.answer_opener`).
pub fn prepend_beam_continuation_opener(prompt: &str, continuation: &mut String) {
    if !continuation.is_empty() && prompt.ends_with(START_ANCHOR) {
        continuation.insert_str(0, CONTENT_OPEN);
    }
}

#[cfg(feature = "openai")]
pub(crate) fn beam_starts_message(prefix: &str) -> bool {
    prefix.ends_with(START_ANCHOR)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RawRegionState {
    Outside,
    InThinking,
    InContent,
    InToolCall { tool_name: String },
}

struct RawRegionScan {
    state: RawRegionState,
    tail: String,
    #[cfg(feature = "openai")]
    content_opened: bool,
    #[cfg(feature = "openai")]
    reasoning_closed: bool,
}

/// Where a constrained JSON-schema grammar begins in a Beam response
/// (`parser/response_template.py:GRAMMAR_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BeamGrammarStart {
    FromStart,
    AfterReasoning,
    AtAnswer,
}

fn scan_beam_regions(
    prefix: &str,
    output: &str,
    json_keys: &HashMap<String, HashSet<String>>,
    constrained: bool,
) -> RawRegionScan {
    let tail = match prefix.rfind(START_ANCHOR) {
        Some(idx) => &prefix[idx + START_ANCHOR.len()..],
        None => prefix,
    };
    let mut text = String::with_capacity(tail.len() + output.len());
    text.push_str(tail);
    text.push_str(output);
    let mut pos = 0usize;
    let mut state = RawRegionState::Outside;
    #[cfg(feature = "openai")]
    let mut content_opened = false;
    #[cfg(feature = "openai")]
    let mut reasoning_closed = false;
    while pos < text.len() {
        let slice = &text[pos..];
        match &state {
            RawRegionState::Outside => {
                let think_pos = slice.find(THINK_OPEN);
                let content_pos = slice.find(CONTENT_OPEN);
                let tool_match = find_tool_opener(slice);
                let earliest = [
                    think_pos.map(|p| (p, 0u8)),
                    content_pos.map(|p| (p, 1u8)),
                    tool_match.map(|(p, _, _)| (p, 2u8)),
                ]
                .into_iter()
                .flatten()
                .min_by_key(|&(p, k)| (p, k));
                match earliest {
                    Some((p, 0)) => {
                        pos += p + THINK_OPEN.len();
                        state = RawRegionState::InThinking;
                    }
                    Some((p, 1)) => {
                        pos += p + CONTENT_OPEN.len();
                        #[cfg(feature = "openai")]
                        {
                            content_opened = true;
                        }
                        state = RawRegionState::InContent;
                    }
                    Some((p, 2)) => {
                        let (_, name, end) = tool_match.expect("matched tool opener");
                        let tool_name = name.to_owned();
                        pos += end.max(p);
                        state = RawRegionState::InToolCall { tool_name };
                    }
                    _ => break,
                }
            }
            RawRegionState::InThinking => {
                if let Some((p, len)) = find_earliest_literal(slice, THINK_CLOSES) {
                    pos += p + len;
                    #[cfg(feature = "openai")]
                    {
                        reasoning_closed = true;
                    }
                    state = RawRegionState::Outside;
                } else {
                    break;
                }
            }
            RawRegionState::InContent => {
                if let Some((p, len)) = find_earliest_literal(slice, CONTENT_CLOSES) {
                    pos += p + len;
                    state = RawRegionState::Outside;
                } else {
                    break;
                }
            }
            RawRegionState::InToolCall { tool_name } => {
                let keys = constrained.then(|| json_keys.get(tool_name)).flatten();
                if let Some((p, len)) = find_beam_tool_closer(slice, constrained, keys) {
                    pos += p + len;
                    state = RawRegionState::Outside;
                } else {
                    break;
                }
            }
        }
    }
    RawRegionScan {
        state,
        tail: text[pos..].to_owned(),
        #[cfg(feature = "openai")]
        content_opened,
        #[cfg(feature = "openai")]
        reasoning_closed,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BeamPrefixState {
    Outside,
    InThinking,
    InContent,
    InToolCall { tool_name: String, body: String },
}

pub(crate) fn beam_assistant_tail(prefix: &str) -> &str {
    match prefix.rfind(START_ANCHOR) {
        Some(idx) => &prefix[idx + START_ANCHOR.len()..],
        None => prefix,
    }
}

pub(crate) fn beam_prefix_region_state_with_keys(
    prefix: &str,
    json_keys: &HashMap<String, HashSet<String>>,
    constrained: bool,
) -> BeamPrefixState {
    let scan = scan_beam_regions(prefix, "", json_keys, constrained);
    match scan.state {
        RawRegionState::InContent => BeamPrefixState::InContent,
        RawRegionState::InThinking => BeamPrefixState::InThinking,
        RawRegionState::InToolCall { tool_name } => BeamPrefixState::InToolCall {
            tool_name,
            body: scan.tail,
        },
        RawRegionState::Outside => BeamPrefixState::Outside,
    }
}

#[cfg(feature = "openai")]
pub(crate) fn beam_answer_rest_structural_tag_for_prefix(prefix: &str) -> Option<String> {
    let empty = HashMap::new();
    (beam_prefix_region_state_with_keys(prefix, &empty, false) == BeamPrefixState::InContent).then(
        || {
            let tag = json!({
                "type": "structural_tag",
                "format": st_sequence(beam_answer_text()),
            });
            python_json(&tag, true)
        },
    )
}

#[cfg(feature = "openai")]
fn beam_json_output_started(prefix: &str, output: &str) -> bool {
    let empty = HashMap::new();
    scan_beam_regions(prefix, output, &empty, false).content_opened
}

#[cfg(feature = "openai")]
fn beam_reasoning_closed(prefix: &str, output: &str) -> bool {
    let empty = HashMap::new();
    scan_beam_regions(prefix, output, &empty, false).reasoning_closed
}

#[cfg(feature = "openai")]
fn beam_raw_open_tool_call_closer(
    prefix: &str,
    output: &str,
    tools: &[Value],
    constrained: bool,
) -> Option<&'static str> {
    let json_keys = if constrained {
        beam_json_param_keys(tools)
    } else {
        HashMap::new()
    };
    let scan = scan_beam_regions(prefix, output, &json_keys, constrained);
    match scan.state {
        RawRegionState::InToolCall { .. }
            if closer_prefix_at_eof(&scan.tail, TOOL_CLOSES).is_none() =>
        {
            Some(BEAM_TOOL_CLOSE_TOKEN)
        }
        _ => None,
    }
}

#[cfg(feature = "openai")]
#[derive(Debug, Clone, Default)]
pub(crate) struct BeamStopSettlementConfig {
    pub tool_grammar: bool,
    pub grammar_start: Option<BeamGrammarStart>,
    pub no_stop_trim: bool,
    pub call_token_id: Option<i64>,
    pub caller_stop_token_ids: Vec<i64>,
    pub prompt_prefix: String,
}

#[cfg(feature = "openai")]
impl BeamStopSettlementConfig {
    pub fn active(&self) -> bool {
        self.tool_grammar || self.grammar_start.is_some()
    }

    pub fn holds_calls(&self) -> bool {
        self.tool_grammar || self.grammar_start == Some(BeamGrammarStart::AtAnswer)
    }
}

#[cfg(feature = "openai")]
pub(crate) fn settle_beam_stop(
    config: &BeamStopSettlementConfig,
    text: &mut String,
    full_raw_output: &str,
    finish_type: Option<&str>,
    matched_stop_token_id: Option<i64>,
    tools: &[Value],
) {
    if !config.active() {
        return;
    }
    let is_call_closer = matched_stop_token_id
        .is_some_and(|id| config.call_token_id.is_some_and(|call_id| call_id == id));
    let trim = if config.tool_grammar {
        let Some(matched_id) = matched_stop_token_id else {
            return;
        };
        if finish_type != Some("stop") || config.caller_stop_token_ids.contains(&matched_id) {
            return;
        }
        if !is_call_closer {
            if let Some(closer) =
                beam_raw_open_tool_call_closer(&config.prompt_prefix, full_raw_output, tools, true)
            {
                text.push_str(closer);
            }
            return;
        }
        full_raw_output
            .strip_suffix(BEAM_TOOL_CLOSE_TOKEN)
            .is_some_and(|without| {
                beam_raw_open_tool_call_closer(&config.prompt_prefix, without, tools, true)
                    .is_none()
            })
    } else {
        config.grammar_start == Some(BeamGrammarStart::FromStart)
    };
    if !is_call_closer || config.no_stop_trim || !text.ends_with(BEAM_TOOL_CLOSE_TOKEN) {
        return;
    }
    let should_trim = if !config.tool_grammar && !trim {
        match config.grammar_start {
            Some(BeamGrammarStart::AtAnswer) => {
                beam_json_output_started(&config.prompt_prefix, full_raw_output)
            }
            Some(BeamGrammarStart::AfterReasoning) => {
                beam_reasoning_closed(&config.prompt_prefix, full_raw_output)
            }
            Some(BeamGrammarStart::FromStart) => true,
            None => false,
        }
    } else {
        trim
    };
    if should_trim {
        text.truncate(text.len() - BEAM_TOOL_CLOSE_TOKEN.len());
    }
}
