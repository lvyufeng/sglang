use std::collections::HashSet;

use serde_json::{Map, Value, json};

use super::{
    CONTENT_CLOSES, CONTENT_OPEN, THINK_CLOSES, THINK_END, THINK_OPEN, TOOL_CLOSES,
    xml::{
        ANNOTATION_KEYS, MAX_SCHEMA_DEPTH, OBJECT_KEYS, PARAM_CLOSE, PARAM_FOLLOW,
        PARAM_OPEN_PREFIX, PARAM_OPEN_SUFFIX, STRING_REGEX_KEYS, TEXT_ALLOWED_KEYS,
        TOOL_OPEN_PREFIX, parse_xml_parameters_with_json_keys, resolve_schema_rec, schema_types,
    },
};
#[cfg(feature = "openai")]
use super::{
    settle::{BeamGrammarStart, beam_answer_rest_structural_tag_for_prefix, beam_starts_message},
    xml::TOOL_OPEN_SUFFIX,
};
#[cfg(feature = "openai")]
use crate::ProcessorError;
#[cfg(feature = "openai")]
use crate::py::python_json;

fn st_const(value: &str) -> Value {
    json!({"type": "const_string", "value": value})
}

fn st_one_of(mut elements: Vec<Value>) -> Value {
    if elements.len() == 1 {
        elements.pop().expect("single element")
    } else {
        json!({"type": "or", "elements": elements})
    }
}

#[cfg(feature = "openai")]
fn st_const_strings(values: &[&str]) -> Value {
    st_one_of(values.iter().map(|v| st_const(v)).collect())
}

pub(super) fn st_sequence(elements: Vec<Value>) -> Value {
    json!({"type": "sequence", "elements": elements})
}

fn st_optional(content: Value) -> Value {
    json!({"type": "optional", "content": content})
}

fn st_tag(begin: String, content: Value, ends: Vec<String>) -> Value {
    json!({"type": "tag", "begin": begin, "content": content, "end": ends})
}

fn beam_param_excludes() -> Vec<String> {
    vec![
        TOOL_CLOSES[0].to_owned(),
        TOOL_CLOSES[1].to_owned(),
        PARAM_FOLLOW.to_owned(),
        PARAM_CLOSE.to_owned(),
    ]
}

fn st_any_text(excludes: Vec<String>) -> Value {
    if excludes.is_empty() {
        json!({"type": "any_text"})
    } else {
        json!({"type": "any_text", "excludes": excludes})
    }
}

fn st_json_schema(schema: Value) -> Value {
    json!({"type": "json_schema", "json_schema": schema})
}

fn beam_any_text() -> Value {
    st_any_text(beam_param_excludes())
}

fn beam_param_ends(last: bool) -> Vec<String> {
    if last {
        vec![PARAM_CLOSE.to_owned()]
    } else {
        vec![
            format!("{PARAM_CLOSE}{PARAM_OPEN_PREFIX}"),
            format!("{PARAM_CLOSE}\n{PARAM_OPEN_PREFIX}"),
            PARAM_FOLLOW.to_owned(),
        ]
    }
}

fn beam_wrap_arguments(body: Value, optional: bool) -> Value {
    let wrapped = st_sequence(vec![
        json!({"type": "regex", "pattern": "\\n?"}),
        st_const(PARAM_OPEN_PREFIX),
        body,
    ]);
    if optional {
        st_optional(wrapped)
    } else {
        wrapped
    }
}

fn beam_any_parameters() -> Value {
    let param = |last: bool| {
        st_tag(
            String::new(),
            st_sequence(vec![
                json!({"type": "regex", "pattern": "[^\"]+"}),
                st_const(PARAM_OPEN_SUFFIX),
                beam_any_text(),
            ]),
            beam_param_ends(last),
        )
    };
    let more = json!({"type": "star", "content": param(false)});
    beam_wrap_arguments(st_sequence(vec![more, param(true)]), true)
}

fn string_choices(schema: &Value) -> Option<Vec<String>> {
    let Value::Object(map) = schema else {
        return None;
    };
    if let Some(c) = map.get("const") {
        return c.as_str().map(|s| vec![s.to_owned()]);
    }
    let Value::Array(items) = map.get("enum")? else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    items
        .iter()
        .map(|item| item.as_str().map(str::to_owned))
        .collect()
}

fn valid_xml_param_key(key: &str) -> bool {
    if key.is_empty() || key.contains('"') {
        return false;
    }
    let sample = format!("{PARAM_OPEN_PREFIX}{key}{PARAM_OPEN_SUFFIX}0{PARAM_CLOSE}");
    if TOOL_CLOSES.iter().any(|closer| sample.contains(closer)) {
        return false;
    }
    let parsed = parse_xml_parameters_with_json_keys(&sample, None);
    parsed.len() == 1 && parsed[0].0 == key
}

fn string_format_regex(format: &str) -> Option<&'static str> {
    match format {
        "date" => Some(r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"),
        "time" => Some(
            r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:(?:[0-5][0-9]|60)(?:\.[0-9]+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
        ),
        "date-time" => Some(
            r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])T(?:[01][0-9]|2[0-3]):[0-5][0-9]:(?:[0-5][0-9]|60)(?:\.[0-9]+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
        ),
        "email" => Some(
            r"[A-Za-z0-9_!#$%&'*+/=?^`{|}~-]+(?:\.[A-Za-z0-9_!#$%&'*+/=?^`{|}~-]+)*@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9][A-Za-z0-9-]*[A-Za-z0-9])*",
        ),
        "hostname" => {
            Some(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*")
        }
        "ipv4" => Some(
            r"(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9]?[0-9])",
        ),
        "uuid" => Some(r"[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}"),
        "uri" => Some(
            r"[A-Za-z][A-Za-z+.-]*:(?://(?:(?:[A-Za-z0-9_.~!$&'()*+,;=:-]|%[0-9A-Fa-f]{2})*@)?(?:[A-Za-z0-9_.~!$&'()*+,;=-]|%[0-9A-Fa-f]{2})*(?::[0-9]*)?(?:/(?:[A-Za-z0-9_.~!$&'()*+,;=:@-]|%[0-9A-Fa-f]{2})*)*|/?(?:(?:[A-Za-z0-9_.~!$&'()*+,;=:@-]|%[0-9A-Fa-f]{2})+(?:/(?:[A-Za-z0-9_.~!$&'()*+,;=:@-]|%[0-9A-Fa-f]{2})*)*)?)(?:\?(?:[A-Za-z0-9_.~!$&'()*+,;=:@/?-]|%[0-9A-Fa-f]{2})*)?(?:#(?:[A-Za-z0-9_.~!$&'()*+,;=:@/?-]|%[0-9A-Fa-f]{2})*)?",
        ),
        _ => None,
    }
}

fn parse_regex_hex_escape(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    digits: usize,
) -> Option<char> {
    let mut val = 0u32;
    for _ in 0..digits {
        let d = chars.next()?.to_digit(16)?;
        val = (val << 4) | d;
    }
    char::from_u32(val)
}

fn decode_regex_escape(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
) -> Option<Result<char, char>> {
    let esc = chars.next()?;
    match esc {
        'n' => Some(Ok('\n')),
        'r' => Some(Ok('\r')),
        't' => Some(Ok('\t')),
        'f' => Some(Ok('\x0c')),
        'v' => Some(Ok('\x0b')),
        'a' => Some(Ok('\x07')),
        'b' => Some(Ok('\x08')),
        'x' => parse_regex_hex_escape(chars, 2).map(Ok),
        'u' => parse_regex_hex_escape(chars, 4).map(Ok),
        'U' => parse_regex_hex_escape(chars, 8).map(Ok),
        's' | 'S' | 'd' | 'D' | 'w' | 'W' => Some(Err(esc)),
        other => Some(Ok(other)),
    }
}

fn regex_may_write_beam_exclude(pattern: &str) -> bool {
    let mut chars = pattern.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '<' | '\n' | '.' => return true,
            '\\' => match decode_regex_escape(&mut chars) {
                Some(Ok('<' | '\n')) => return true,
                Some(Err('s' | 'S' | 'D' | 'W')) => return true,
                Some(Ok(_) | Err(_)) => {}
                None => return true,
            },
            '[' => {
                let negated = chars.next_if_eq(&'^').is_some();
                let mut has_lt = false;
                let mut has_nl = false;
                let mut first = true;
                let mut prev: Option<char> = None;
                let mut closed = false;
                while let Some(c) = chars.next() {
                    if c == ']' && !first {
                        closed = true;
                        break;
                    }
                    first = false;
                    if c == '-' && prev.is_some() && chars.peek().is_some_and(|&next| next != ']') {
                        let start = prev.take().unwrap();
                        let end = match chars.next() {
                            Some('\\') => match decode_regex_escape(&mut chars) {
                                Some(Ok(e)) => e,
                                _ => return true,
                            },
                            Some(e) => e,
                            None => return true,
                        };
                        if (start..=end).contains(&'<') {
                            has_lt = true;
                        }
                        if (start..=end).contains(&'\n') {
                            has_nl = true;
                        }
                        continue;
                    }
                    match c {
                        '\\' => match decode_regex_escape(&mut chars) {
                            Some(Ok(decoded)) => {
                                has_lt |= decoded == '<';
                                has_nl |= decoded == '\n';
                                prev = Some(decoded);
                            }
                            Some(Err('s')) => {
                                has_nl = true;
                                prev = None;
                            }
                            Some(Err('S')) => {
                                has_lt = true;
                                prev = None;
                            }
                            Some(Err('D' | 'W')) => {
                                has_lt = true;
                                has_nl = true;
                                prev = None;
                            }
                            Some(Err(_)) => prev = None,
                            None => return true,
                        },
                        other => {
                            has_lt |= other == '<';
                            has_nl |= other == '\n';
                            prev = Some(other);
                        }
                    }
                }
                if !closed {
                    return true;
                }
                if negated {
                    if !(has_lt && has_nl) {
                        return true;
                    }
                } else if has_lt || has_nl {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn strict_string_regex(map: &Map<String, Value>, types: &[String]) -> Option<Value> {
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !STRING_REGEX_KEYS.contains(&k.as_str()))
    {
        return None;
    }
    if types.len() != 1 || types[0] != "string" {
        return None;
    }
    let pattern = if let Some(fmt) = map.get("format") {
        string_format_regex(fmt.as_str()?)?
    } else {
        map.get("pattern")?.as_str()?
    };
    if regex_may_write_beam_exclude(pattern) || regex::Regex::new(pattern).is_err() {
        return None;
    }
    Some(json!({"type": "regex", "pattern": pattern}))
}

fn strict_text_param_value(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Option<Value> {
    if depth >= MAX_SCHEMA_DEPTH {
        return None;
    }
    let resolved = resolve_schema_rec(schema, root, seen, depth)?;
    if resolved == Value::Bool(true) {
        return Some(beam_any_text());
    }
    let Value::Object(map) = &resolved else {
        return None;
    };
    let types = schema_types(&resolved);
    if map.contains_key("format") || map.contains_key("pattern") {
        return strict_string_regex(map, &types);
    }
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !TEXT_ALLOWED_KEYS.contains(&k.as_str()))
    {
        return None;
    }
    let has_branches = map
        .get("anyOf")
        .and_then(Value::as_array)
        .is_some_and(|b| !b.is_empty())
        || map
            .get("oneOf")
            .and_then(Value::as_array)
            .is_some_and(|b| !b.is_empty());
    if map.contains_key("enum") || map.contains_key("const") {
        let choices = string_choices(&resolved)?;
        if has_branches || types.iter().any(|t| t != "string") {
            return None;
        }
        let safe = choices.iter().all(|choice| {
            let sample = format!("{PARAM_OPEN_PREFIX}k{PARAM_OPEN_SUFFIX}{choice}{PARAM_CLOSE}");
            !TOOL_CLOSES.iter().any(|c| sample.contains(c))
                && parse_xml_parameters_with_json_keys(&sample, None)
                    == vec![("k".to_owned(), choice.clone())]
        });
        if !safe {
            return None;
        }
        return Some(st_one_of(choices.iter().map(|c| st_const(c)).collect()));
    }
    let any_text = beam_any_text();
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = map.get(kw) {
            for branch in branches {
                if strict_text_param_value(branch, root, seen, depth + 1) != Some(any_text.clone())
                {
                    return None;
                }
            }
        }
    }
    Some(any_text)
}

fn strict_param_value(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Option<Value> {
    if schema == &Value::Bool(false) || depth >= MAX_SCHEMA_DEPTH {
        return None;
    }
    let resolved = resolve_schema_rec(schema, root, seen, depth)?;
    let types = schema_types(&resolved);
    if !types.is_empty() && !types.iter().any(|t| t == "string") {
        let Value::Object(mut obj) = resolved else {
            return None;
        };
        let mut json_schema = if obj.get("nullable") == Some(&Value::Bool(true)) {
            let mut wrap = Map::new();
            wrap.insert(
                "anyOf".to_owned(),
                Value::Array(vec![Value::Object(obj), json!({"type": "null"})]),
            );
            wrap
        } else {
            std::mem::take(&mut obj)
        };
        if let Value::Object(root_map) = root {
            for def_key in ["$defs", "definitions"] {
                if let Some(defs) = root_map.get(def_key) {
                    json_schema
                        .entry(def_key.to_owned())
                        .or_insert_with(|| defs.clone());
                }
            }
        }
        return Some(st_json_schema(Value::Object(json_schema)));
    }
    strict_text_param_value(&resolved, root, seen, depth)
}

pub(super) fn strict_xml_arguments(parameters: &Value) -> Result<Option<Value>, String> {
    let Value::Object(map) = parameters else {
        return Ok(None);
    };
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !OBJECT_KEYS.contains(&k.as_str()))
    {
        return Ok(None);
    }
    let Some(props_val) = map.get("properties") else {
        return Ok(match map.get("additionalProperties") {
            Some(Value::Bool(false)) => Some(st_const("")),
            None | Some(Value::Bool(true)) => Some(beam_any_parameters()),
            Some(Value::Object(m)) if m.is_empty() => Some(beam_any_parameters()),
            _ => None,
        });
    };
    let Value::Object(properties) = props_val else {
        return Ok(None);
    };
    if matches!(map.get("additionalProperties"), Some(v) if v != &Value::Bool(false)) {
        return Ok(None);
    }
    let required: Vec<String> = match map.get("required") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => {
            let mut req = Vec::with_capacity(items.len());
            for item in items {
                let Some(name) = item.as_str() else {
                    return Ok(None);
                };
                req.push(name.to_owned());
            }
            req
        }
        _ => return Ok(None),
    };
    let mut keys: Vec<String> = properties.keys().cloned().collect();
    for req in &required {
        if !properties.contains_key(req) {
            keys.push(req.clone());
        }
    }
    if keys.is_empty() {
        return Ok(Some(st_const("")));
    }
    let mut more_tags: Vec<(String, Value)> = Vec::with_capacity(keys.len());
    let mut final_tags: Vec<(String, Value)> = Vec::with_capacity(keys.len());
    for key in &keys {
        if !valid_xml_param_key(key) {
            return Err(format!(
                "parameter name {key:?} cannot be encoded in tool calls"
            ));
        }
        let mut seen = HashSet::new();
        let val_format = match properties.get(key) {
            Some(prop_schema) => match strict_param_value(prop_schema, parameters, &mut seen, 0) {
                Some(fmt) => fmt,
                None => return Ok(None),
            },
            None => beam_any_text(),
        };
        let begin = format!("{key}{PARAM_OPEN_SUFFIX}");
        more_tags.push((
            key.clone(),
            st_tag(begin.clone(), val_format.clone(), beam_param_ends(false)),
        ));
        final_tags.push((
            key.clone(),
            st_tag(begin, val_format, beam_param_ends(true)),
        ));
    }
    let req_set: HashSet<&str> = required.iter().map(String::as_str).collect();
    let ordered = |order: &[String]| -> Value {
        let before: Vec<Value> = order
            .iter()
            .map(|k| {
                let tag = more_tags
                    .iter()
                    .find(|(name, _)| name == k)
                    .expect("key present")
                    .1
                    .clone();
                if req_set.contains(k.as_str()) {
                    tag
                } else {
                    st_optional(tag)
                }
            })
            .collect();
        let finals: Vec<Value> = order
            .iter()
            .map(|k| {
                final_tags
                    .iter()
                    .find(|(name, _)| name == k)
                    .expect("key present")
                    .1
                    .clone()
            })
            .collect();
        fn build_last(before: &[Value], finals: &[Value], start: usize, stop: usize) -> Value {
            if stop - start == 1 {
                return finals[start].clone();
            }
            let mid = (start + stop) / 2;
            let mut right = before[start..mid].to_vec();
            right.push(build_last(before, finals, mid, stop));
            st_one_of(vec![
                build_last(before, finals, start, mid),
                st_sequence(right),
            ])
        }
        let first = order
            .iter()
            .enumerate()
            .filter(|(_, k)| req_set.contains(k.as_str()))
            .map(|(i, _)| i)
            .max()
            .unwrap_or(0);
        let mut elems = before[..first].to_vec();
        elems.push(build_last(&before, &finals, first, order.len()));
        st_sequence(elems)
    };
    let mut sorted_keys = keys.clone();
    sorted_keys.sort();
    let mut orders = vec![ordered(&keys)];
    if sorted_keys != keys {
        orders.push(ordered(&sorted_keys));
    }
    Ok(Some(beam_wrap_arguments(
        st_one_of(orders),
        required.is_empty(),
    )))
}

#[cfg(feature = "openai")]
pub const REASONING_IN_GRAMMAR_KEY: &str = "__sglang_reasoning_in_grammar";

#[cfg(feature = "openai")]
fn escape_regex_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if matches!(
            ch,
            '.' | '^' | '$' | '*' | '+' | '?' | '{' | '}' | '[' | ']' | '\\' | '|' | '(' | ')'
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

#[cfg(feature = "openai")]
fn beam_thinking_tag() -> Value {
    st_tag(
        THINK_OPEN.to_owned(),
        st_sequence(vec![
            json!({"type": "regex", "pattern": "[^<]"}),
            st_any_text(Vec::new()),
        ]),
        THINK_CLOSES.iter().map(|s| (*s).to_owned()).collect(),
    )
}

#[cfg(feature = "openai")]
pub(super) fn beam_answer_text() -> Vec<Value> {
    vec![
        st_any_text(CONTENT_CLOSES.iter().map(|s| (*s).to_owned()).collect()),
        st_optional(st_const_strings(CONTENT_CLOSES)),
    ]
}

#[cfg(feature = "openai")]
fn beam_reply_format() -> Value {
    let mut elems = vec![st_const(CONTENT_OPEN)];
    elems.extend(beam_answer_text());
    st_sequence(elems)
}

#[cfg(feature = "openai")]
fn beam_tool_calls_elements_opt(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
) -> Result<Option<Vec<Value>>, ProcessorError> {
    let default_params = json!({"type": "object", "properties": {}});
    let mut arg_formats = Vec::with_capacity(tools.len());
    for &(_, parameters, strict) in tools {
        let params = parameters.unwrap_or(&default_params);
        let args = match strict_xml_arguments(params) {
            Ok(Some(fmt)) => fmt,
            Ok(None) if strict => return Ok(None),
            Ok(None) => beam_any_parameters(),
            Err(msg) if strict => return Err(ProcessorError::InvalidRequest(msg)),
            Err(_) => beam_any_parameters(),
        };
        arg_formats.push(args);
    }
    let mut call_formats = Vec::with_capacity(tools.len());
    for (&(name, _, _), args) in tools.iter().zip(arg_formats) {
        if name.is_empty() || name.chars().any(|c| c.is_whitespace() || c == '<') {
            return Err(ProcessorError::InvalidRequest(format!(
                "tool name {name:?} cannot be encoded in tool calls"
            )));
        }
        let pattern = format!(
            "{TOOL_OPEN_PREFIX}{}{}",
            escape_regex_literal(name),
            escape_regex_literal(TOOL_OPEN_SUFFIX),
        );
        let opener = json!({"type": "regex", "pattern": pattern});
        call_formats.push(st_sequence(vec![opener, args]));
    }
    let call = st_one_of(call_formats);
    let closers = st_const_strings(TOOL_CLOSES);
    let mut elements = vec![call.clone()];
    if parallel_tool_calls {
        elements.push(json!({
            "type": "star",
            "content": st_sequence(vec![closers.clone(), call]),
        }));
    }
    elements.push(st_optional(closers));
    Ok(Some(elements))
}

#[cfg(feature = "openai")]
pub(crate) fn beam_tool_choice_structural_tag_opt(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<Option<String>, ProcessorError> {
    let Some(mut elements) = beam_tool_calls_elements_opt(tools, parallel_tool_calls)? else {
        return Ok(None);
    };
    if include_thinking {
        elements.insert(0, beam_thinking_tag());
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    Ok(Some(python_json(&tag, true)))
}

#[cfg(feature = "openai")]
pub(crate) fn beam_turn_structural_tag(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<String, ProcessorError> {
    let reply = beam_reply_format();
    let mut elements = if tools.is_empty() {
        vec![reply]
    } else {
        let Some(call_elems) = beam_tool_calls_elements_opt(tools, parallel_tool_calls)? else {
            let requested = if tools.iter().any(|&(_, _, strict)| strict) {
                "strict tools"
            } else {
                "parallel_tool_calls=False"
            };
            return Err(ProcessorError::InvalidRequest(format!(
                "BeamDetector cannot enforce {requested} with automatic tool choice for this response template"
            )));
        };
        vec![st_one_of(vec![st_sequence(call_elems), reply])]
    };
    if include_thinking {
        elements.insert(0, beam_thinking_tag());
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    Ok(python_json(&tag, true))
}

#[cfg(feature = "openai")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BeamToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

#[cfg(feature = "openai")]
pub struct BeamGrammarInput<'a> {
    pub is_beam_reasoning: bool,
    pub is_beam_tools: bool,
    pub thinking: bool,
    pub prompt_prefix: &'a str,
    pub tools: &'a [(&'a str, Option<&'a Value>, bool)],
    pub tool_choice: &'a BeamToolChoice,
    pub parallel_tool_calls: bool,
    pub enable_turn_grammar: bool,
    pub existing_json_schema: Option<&'a str>,
    pub has_other_constraint: bool,
}

#[cfg(feature = "openai")]
#[derive(Debug, Default)]
pub struct BeamGrammarPlan {
    pub structural_tag: Option<String>,
    pub json_schema: Option<String>,
    pub clear_json_schema: bool,
    pub reasoning_in_grammar: bool,
    pub clear_require_reasoning: bool,
    pub tool_grammar: bool,
    pub grammar_start: Option<BeamGrammarStart>,
    pub constrained: bool,
    pub json_call_array: bool,
    pub skip_tool_extraction: bool,
}

#[cfg(feature = "openai")]
pub(crate) fn beam_json_call_array_schema(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
) -> Result<String, ProcessorError> {
    let schemas: Vec<Value> = tools
        .iter()
        .map(|(name, params, _)| {
            let parameters = params
                .filter(|p| !p.is_null())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            json!({
                "properties": {
                    "name": {"type": "string", "enum": [name]},
                    "parameters": parameters,
                },
                "required": ["name", "parameters"],
            })
        })
        .collect();
    let items = if schemas.len() == 1 {
        schemas.into_iter().next().expect("one schema")
    } else {
        json!({"type": "object", "anyOf": schemas})
    };
    let mut schema = json!({
        "type": "array",
        "minItems": 1,
        "items": items,
    });
    if !parallel_tool_calls {
        schema["maxItems"] = json!(1);
    }
    for key in ["$defs", "definitions"] {
        let mut merged = Map::new();
        for (_, params, _) in tools {
            if let Some(defs) = params.and_then(|p| p.get(key)).and_then(Value::as_object) {
                for (def_name, def_val) in defs {
                    if let Some(existing) = merged.get(def_name) {
                        if existing != def_val {
                            return Err(ProcessorError::InvalidRequest(format!(
                                "Tool definition '{def_name}' has multiple schemas, which is not supported."
                            )));
                        }
                    } else {
                        merged.insert(def_name.clone(), def_val.clone());
                    }
                }
            }
        }
        if !merged.is_empty() {
            schema[key] = Value::Object(merged);
        }
    }
    Ok(python_json(&schema, true))
}

/// Plan Beam sampling constraints and parser state for both lowered and typed chat routes.
#[cfg(feature = "openai")]
pub fn plan_beam_grammar(input: &BeamGrammarInput<'_>) -> Result<BeamGrammarPlan, ProcessorError> {
    let mut plan = BeamGrammarPlan::default();
    let existing_json_schema = input.existing_json_schema.filter(|s| !s.is_empty());
    let no_output_constraint = existing_json_schema.is_none() && !input.has_other_constraint;
    let has_tools = !input.tools.is_empty() && *input.tool_choice != BeamToolChoice::None;
    let explicit_non_parallel = input.is_beam_tools && has_tools && !input.parallel_tool_calls;
    let explicit_strict_tools =
        input.is_beam_tools && has_tools && input.tools.iter().any(|(_, _, strict)| *strict);
    if (explicit_non_parallel || explicit_strict_tools) && input.has_other_constraint {
        return Err(ProcessorError::InvalidRequest(
            "tool_choice cannot be combined with regex, ebnf, or structural_tag".into(),
        ));
    }

    let starts_message = beam_starts_message(input.prompt_prefix);
    let is_forced_tool = input.is_beam_tools
        && matches!(
            input.tool_choice,
            BeamToolChoice::Required | BeamToolChoice::Named(_)
        );
    let json_answer = !is_forced_tool && existing_json_schema.is_some();

    if is_forced_tool {
        if !no_output_constraint {
            return Err(ProcessorError::InvalidRequest(
                "tool_choice cannot be combined with response_format".into(),
            ));
        }
        let (selected, xml_parallel): (Vec<_>, bool) = match input.tool_choice {
            BeamToolChoice::Named(name) => (
                input
                    .tools
                    .iter()
                    .copied()
                    .filter(|(tname, _, _)| *tname == name.as_str())
                    .collect(),
                false,
            ),
            _ => (input.tools.to_vec(), input.parallel_tool_calls),
        };
        if selected.is_empty() {
            return Err(ProcessorError::InvalidRequest("invalid tool_choice".into()));
        }
        let include_thinking = input.thinking && input.is_beam_reasoning && starts_message;
        if let Some(tag) =
            beam_tool_choice_structural_tag_opt(&selected, xml_parallel, include_thinking)?
        {
            plan.structural_tag = Some(tag);
            plan.tool_grammar = true;
            plan.reasoning_in_grammar = include_thinking;
        } else {
            plan.json_schema = Some(beam_json_call_array_schema(
                &selected,
                input.parallel_tool_calls,
            )?);
            plan.json_call_array = true;
            if input.is_beam_reasoning {
                plan.grammar_start = Some(if input.thinking {
                    BeamGrammarStart::AfterReasoning
                } else {
                    BeamGrammarStart::FromStart
                });
            }
        }
    } else if input.is_beam_reasoning
        && input.thinking
        && !input.has_other_constraint
        && let Some(schema) = existing_json_schema
    {
        let beam_tools: &[(&str, Option<&Value>, bool)] = if has_tools && input.is_beam_tools {
            input.tools
        } else {
            &[]
        };
        let mut from_start = starts_message;
        let mut tag = beam_json_answer_structural_tag(
            schema,
            beam_tools,
            input.parallel_tool_calls,
            from_start,
        )?;
        if tag.is_none() && from_start {
            from_start = false;
            tag = beam_json_answer_structural_tag(
                schema,
                beam_tools,
                input.parallel_tool_calls,
                false,
            )?;
        }
        if let Some(tag) = tag {
            plan.grammar_start = Some(BeamGrammarStart::AtAnswer);
            plan.clear_json_schema = true;
            plan.structural_tag = Some(tag);
            plan.reasoning_in_grammar = from_start;
        } else {
            plan.grammar_start = Some(BeamGrammarStart::AfterReasoning);
        }
    } else if input.is_beam_reasoning
        && !input.thinking
        && !input.has_other_constraint
        && existing_json_schema.is_some()
    {
        plan.grammar_start = Some(BeamGrammarStart::FromStart);
    } else if input.is_beam_tools
        && no_output_constraint
        && (explicit_non_parallel || explicit_strict_tools || input.enable_turn_grammar)
    {
        if let Some(rest_tag) = beam_answer_rest_structural_tag_for_prefix(input.prompt_prefix) {
            plan.structural_tag = Some(rest_tag);
            plan.tool_grammar = true;
            plan.clear_require_reasoning = true;
        } else {
            let beam_tools: &[(&str, Option<&Value>, bool)] =
                if has_tools { input.tools } else { &[] };
            let include_thinking = input.thinking && input.is_beam_reasoning && starts_message;
            plan.structural_tag = Some(beam_turn_structural_tag(
                beam_tools,
                input.parallel_tool_calls,
                include_thinking,
            )?);
            plan.tool_grammar = true;
            plan.reasoning_in_grammar = include_thinking;
        }
    }

    plan.constrained = plan.tool_grammar || plan.grammar_start == Some(BeamGrammarStart::AtAnswer);
    plan.skip_tool_extraction = input.is_beam_tools
        && json_answer
        && plan.grammar_start != Some(BeamGrammarStart::AtAnswer);
    Ok(plan)
}

#[cfg(feature = "openai")]
pub(crate) fn beam_json_answer_structural_tag(
    schema_json: &str,
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<Option<String>, ProcessorError> {
    let schema: Value = serde_json::from_str(schema_json)
        .map_err(|error| ProcessorError::InvalidRequest(format!("invalid json_schema: {error}")))?;
    let reply = st_sequence(vec![st_const(CONTENT_OPEN), st_json_schema(schema)]);
    let mut elements = if tools.is_empty() {
        vec![reply]
    } else {
        let Some(call_elems) = beam_tool_calls_elements_opt(tools, parallel_tool_calls)? else {
            return Ok(None);
        };
        vec![st_one_of(vec![st_sequence(call_elems), reply])]
    };
    if include_thinking {
        elements.insert(0, beam_thinking_tag());
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    Ok(Some(python_json(&tag, true)))
}

fn closes_match(value: Option<&Value>, allowed: &[&str], required: Option<&str>) -> bool {
    let Some(value) = value else {
        return false;
    };
    let strings: Vec<&str> = match value {
        Value::String(s) => vec![s.as_str()],
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return false;
                };
                out.push(s);
            }
            out
        }
        _ => return false,
    };
    !strings.is_empty()
        && strings.iter().all(|s| allowed.contains(s))
        && required.is_none_or(|req| strings.contains(&req))
}

/// Verify that any checkpoint-defined `response_template` in `tokenizer_config.json`
/// uses Beam's Harmony delimiters. Returns `Err` when the checkpoint declares custom
/// delimiters (e.g. `<think>` / `<answer>`) that the Rust Beam parser does not support.
pub fn validate_beam_response_template(
    tokenizer_path: &str,
    revision: Option<&str>,
) -> Result<(), String> {
    let Some(path) =
        crate::model_files::resolve_model_file(tokenizer_path, revision, "tokenizer_config.json")
    else {
        return Ok(());
    };
    let Ok(bytes) = std::fs::read(&path) else {
        return Ok(());
    };
    let Ok(config) = serde_json::from_slice::<Value>(&bytes) else {
        return Ok(());
    };
    let Some(template) = config.get("response_template").and_then(Value::as_object) else {
        return Ok(());
    };
    if let Some(anchor) = template.get("start_anchor_pattern").and_then(Value::as_str)
        && anchor != r"<\|start\|>assistant"
    {
        return Err(
            "checkpoint response_template uses custom delimiters not supported by the Rust Beam parser"
                .into(),
        );
    }
    let Some(fields) = template.get("fields").and_then(Value::as_object) else {
        return Err(
            "checkpoint response_template is missing fields required by the Rust Beam parser"
                .into(),
        );
    };
    let thinking_ok = fields
        .get("thinking")
        .and_then(Value::as_object)
        .is_some_and(|t| {
            t.get("open").and_then(Value::as_str) == Some(THINK_OPEN)
                && closes_match(t.get("close"), THINK_CLOSES, Some(THINK_END))
        });
    let content_ok = fields
        .get("content")
        .and_then(Value::as_object)
        .is_some_and(|c| {
            c.get("open").and_then(Value::as_str) == Some(CONTENT_OPEN)
                && closes_match(c.get("close"), CONTENT_CLOSES, None)
        });
    let tool_calls_ok = fields
        .get("tool_calls")
        .map(|tc| {
            const BEAM_TAG_PATTERN: &str = concat!(
                r#"<rfl:parameter name="(?P<key>[^"]+)">\n"#,
                r#"(?P<value>.*?)\n"#,
                r#"(?:</rfl:parameter>|(?=<rfl:parameter name="))"#,
            );
            tc.as_object().is_some_and(|tc| {
                let open_ok = tc
                    .get("open_pattern")
                    .and_then(Value::as_str)
                    .is_some_and(|p| {
                        p.contains(TOOL_OPEN_PREFIX)
                            && p.contains(r"<\|channel\|>analysis <\|constrain\|>xml<\|message\|>")
                    });
                let close_ok = closes_match(tc.get("close"), TOOL_CLOSES, None);
                let content_ok = tc.get("content").and_then(Value::as_str) == Some("xml-inline");
                let args_ok = tc
                    .get("content_args")
                    .and_then(Value::as_object)
                    .is_some_and(|a| {
                        let tag_ok =
                            a.get("tag_pattern").and_then(Value::as_str) == Some(BEAM_TAG_PATTERN);
                        let vp_ok = a.get("value_parser").is_none_or(|vp| {
                            vp.as_object().is_some_and(|vp| {
                                vp.get("name").and_then(Value::as_str) == Some("text")
                                    && vp
                                        .get("args")
                                        .and_then(|va| va.get("strip"))
                                        .and_then(Value::as_bool)
                                        != Some(true)
                            })
                        });
                        tag_ok && vp_ok
                    });
                let transform_ok = tc.get("transform").is_none_or(|t| {
                    t.get("type").and_then(Value::as_str) == Some("function")
                        && t.pointer("/function/name").and_then(Value::as_str) == Some("{name}")
                        && t.pointer("/function/arguments").and_then(Value::as_str)
                            == Some("{content}")
                });
                open_ok && close_ok && content_ok && args_ok && transform_ok
            })
        })
        .unwrap_or(true);
    if !thinking_ok || !content_ok || !tool_calls_ok {
        return Err(
            "checkpoint response_template uses custom delimiters not supported by the Rust Beam parser"
                .into(),
        );
    }
    Ok(())
}
