//! Beam-1.0 Harmony/XML channel format, grammar generation, parameter coercion,
//! and stop settlement (`parser/beam.py`, `parser/response_template.py`,
//! `function_call/beam_detector.py`).

mod grammar;
mod settle;
mod xml;

#[cfg(feature = "openai")]
pub(crate) use grammar::{
    REASONING_IN_GRAMMAR_KEY, beam_json_answer_structural_tag, beam_tool_choice_structural_tag_opt,
    beam_turn_structural_tag,
};
pub use settle::BeamGrammarStart;
pub(crate) use settle::{
    BeamPrefixState, beam_assistant_tail, beam_prefix_region_state_with_keys,
    prepend_beam_continuation_opener,
};
#[cfg(feature = "openai")]
pub(crate) use settle::{
    BeamStopSettlementConfig, beam_answer_rest_structural_tag_for_prefix, beam_starts_message,
    settle_beam_stop,
};
pub(crate) use xml::{
    beam_json_param_keys, closer_prefix_at_eof, coerce_xml_value, find_beam_tool_closer,
    find_earliest_literal, find_tool_opener, longest_literal_prefix_hold,
    parse_xml_parameters_with_json_keys, partial_tool_opener_len, resolve_property_schema,
    schema_types,
};

pub(crate) const START_ANCHOR: &str = "<|start|>assistant";

#[cfg(feature = "openai")]
pub const BEAM_MESSAGE_START_SUFFIX: &str = START_ANCHOR;
#[cfg(any(feature = "openai", feature = "tokenizer"))]
pub(crate) const BEAM_TOOL_CLOSE_TOKEN: &str = "<|call|>";
pub(crate) const THINK_OPEN: &str = "<|channel|>analysis<|message|>";
pub(crate) const THINK_CLOSES: &[&str] = &[
    "<|end|><|start|>assistant",
    "<|end|>",
    "<|return|>",
    "<|call|>",
];
#[cfg(feature = "openai")]
pub(crate) const THINK_END: &str = "<|end|><|start|>assistant";
pub(crate) const CONTENT_OPEN: &str = "<|channel|>final<|message|>";
pub(crate) const CONTENT_CLOSES: &[&str] = &["<|return|>", "<|end|>", "<|call|>"];
pub(crate) const TOOL_CLOSES: &[&str] = &["<|end|><|start|>assistant", "<|call|>"];

/// Apply any parser-specific continuation opener for `continue_final_message`
/// (`entrypoints/openai/serving_chat.py:_append_assistant_prefix_to_prompt_ids`).
pub fn apply_continuation_opener(
    reasoning_parser: Option<&str>,
    prompt: &str,
    continuation: &mut String,
) {
    if reasoning_parser == Some("beam") {
        prepend_beam_continuation_opener(prompt, continuation);
    }
}

/// Stop token IDs that the detokenizer must preserve in decoded text for the
/// configured tool-call parser (e.g. Beam's `<|call|>` closing delimiter).
#[cfg(all(feature = "tokenizer", any(feature = "parser", feature = "openai")))]
pub fn preserved_stop_token_ids(
    tool_call_parser: Option<&str>,
    tokenizer: Option<&dyn crate::TextTokenizer>,
) -> Vec<i64> {
    if tool_call_parser == Some("beam")
        && let Some(tokenizer) = tokenizer
        && let Ok(ids) = tokenizer.encode(BEAM_TOOL_CLOSE_TOKEN, false)
        && ids.len() == 1
    {
        vec![i64::from(ids[0])]
    } else {
        Vec::new()
    }
}
