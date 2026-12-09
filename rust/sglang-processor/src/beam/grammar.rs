use std::collections::HashSet;

use serde_json::{Map, Value, json};

#[cfg(feature = "openai")]
use super::{
    CONTENT_CLOSES, CONTENT_OPEN, THINK_CLOSES, THINK_OPEN,
    xml::{TOOL_OPEN_PREFIX, TOOL_OPEN_SUFFIX},
};
use super::{
    TOOL_CLOSES,
    xml::{
        ANNOTATION_KEYS, MAX_SCHEMA_DEPTH, OBJECT_KEYS, PARAM_CLOSE, PARAM_FOLLOW,
        PARAM_OPEN_PREFIX, PARAM_OPEN_SUFFIX, STRING_REGEX_KEYS, TEXT_ALLOWED_KEYS,
        parse_xml_parameters_with_json_keys, resolve_schema_rec, schema_types,
    },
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

fn regex_may_write_beam_exclude(pattern: &str) -> bool {
    pattern.contains('<')
        || pattern.contains('\n')
        || pattern.contains('.')
        || pattern.contains("[^")
        || pattern.contains("\\n")
        || pattern.contains("\\s")
        || pattern.contains("\\S")
        || pattern.contains("\\D")
        || pattern.contains("\\W")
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
pub(crate) const REASONING_IN_GRAMMAR_KEY: &str = "__sglang_reasoning_in_grammar";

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
