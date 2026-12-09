use std::collections::{HashMap, HashSet};

use serde_json::Value;

use super::grammar::strict_xml_arguments;
use super::{START_ANCHOR, TOOL_CLOSES};
use crate::py::{python_float, python_json, python_json_reencode};

pub(super) const TOOL_OPEN_PREFIX: &str = " to=";
pub(super) const TOOL_OPEN_SUFFIX: &str = "<|channel|>analysis <|constrain|>xml<|message|>";
pub(super) const PARAM_OPEN_PREFIX: &str = "<rfl:parameter name=\"";
pub(super) const PARAM_OPEN_SUFFIX: &str = "\">\n";
pub(super) const PARAM_CLOSE: &str = "\n</rfl:parameter>";
pub(super) const PARAM_FOLLOW: &str = "\n<rfl:parameter name=\"";

pub(super) const ANNOTATION_KEYS: &[&str] = &[
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "$comment",
    "$schema",
    "$id",
];
pub(super) const OBJECT_KEYS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "$defs",
    "definitions",
];
pub(super) const TEXT_ALLOWED_KEYS: &[&str] =
    &["type", "nullable", "enum", "const", "anyOf", "oneOf"];
pub(super) const STRING_REGEX_KEYS: &[&str] =
    &["type", "format", "pattern", "minLength", "maxLength"];
const JSON_TYPE_ORDER: &[&str] = &[
    "object", "array", "string", "number", "integer", "boolean", "null",
];
pub(super) const MAX_SCHEMA_DEPTH: usize = 32;
const MAX_INT_STR_DIGITS: usize = 4300;

fn match_tool_opener_at(text: &str, pos: usize) -> Option<(&str, usize)> {
    let rest = text.get(pos..)?.strip_prefix(TOOL_OPEN_PREFIX)?;
    let name_end = rest
        .find(|c: char| c.is_whitespace() || c == '<')
        .unwrap_or(rest.len());
    if name_end == 0 {
        return None;
    }
    let name = &rest[..name_end];
    if !rest[name_end..].starts_with(TOOL_OPEN_SUFFIX) {
        return None;
    }
    Some((
        name,
        pos + TOOL_OPEN_PREFIX.len() + name_end + TOOL_OPEN_SUFFIX.len(),
    ))
}

pub(crate) fn find_tool_opener(text: &str) -> Option<(usize, &str, usize)> {
    let mut offset = 0;
    while let Some(rel) = text[offset..].find(TOOL_OPEN_PREFIX) {
        let start = offset + rel;
        if let Some((name, end)) = match_tool_opener_at(text, start) {
            return Some((start, name, end));
        }
        offset = start + 1;
    }
    None
}

pub(crate) fn partial_tool_opener_len(text: &str) -> usize {
    if let Some(idx) = text.rfind(TOOL_OPEN_PREFIX) {
        let rest = &text[idx + TOOL_OPEN_PREFIX.len()..];
        if rest.is_empty() {
            return text.len() - idx;
        }
        match rest.find(|c: char| c.is_whitespace() || c == '<') {
            None => return text.len() - idx,
            Some(name_end) if name_end > 0 && TOOL_OPEN_SUFFIX.starts_with(&rest[name_end..]) => {
                return text.len() - idx;
            }
            _ => {}
        }
    }
    longest_literal_prefix_hold(text, &[TOOL_OPEN_PREFIX])
}

pub(crate) fn longest_literal_prefix_hold(text: &str, literals: &[&str]) -> usize {
    let mut best = 0;
    for &lit in literals {
        let max_len = lit.len().saturating_sub(1).min(text.len());
        for len in (best + 1..=max_len).rev() {
            if lit.is_char_boundary(len)
                && text.is_char_boundary(text.len() - len)
                && text.ends_with(&lit[..len])
            {
                best = len;
                break;
            }
        }
    }
    best
}

pub(crate) fn find_earliest_literal(text: &str, literals: &[&str]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for &lit in literals {
        if let Some(pos) = text.find(lit)
            && best.is_none_or(|(best_pos, _)| pos < best_pos)
        {
            best = Some((pos, lit.len()));
        }
    }
    best
}

pub(crate) fn closer_prefix_at_eof(text: &str, closers: &[&str]) -> Option<usize> {
    for &closer in closers {
        if !closer.ends_with(START_ANCHOR) || closer == START_ANCHOR {
            continue;
        }
        let min_cut = closer.len() - START_ANCHOR.len();
        for cut in (min_cut..closer.len()).rev() {
            if closer.is_char_boundary(cut) && text.ends_with(&closer[..cut]) {
                return Some(cut);
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonScan {
    Complete(usize),
    Incomplete,
    Literal,
}

fn advance_json_value(text: &str, start: usize, limit: usize) -> JsonScan {
    let bytes = &text.as_bytes()[..limit];
    let mut i = start;
    while i < limit && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    if i >= limit {
        return JsonScan::Incomplete;
    }
    if !matches!(bytes[i], b'"' | b'[' | b'{') {
        return JsonScan::Literal;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    while i < limit {
        let b = bytes[i];
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
                if depth == 0 {
                    return JsonScan::Complete(i + 1);
                }
            }
        } else {
            match b {
                b'"' => in_string = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return JsonScan::Complete(i + 1);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    JsonScan::Incomplete
}

fn find_xml_tag_end(body: &str, search_from: usize, limit: usize) -> Option<usize> {
    let slice = &body[search_from..limit];
    let close_match = slice.find(PARAM_CLOSE).map(|r| search_from + r);
    let follow_match = slice.find(PARAM_FOLLOW).map(|r| search_from + r);
    match (close_match, follow_match) {
        (Some(c), Some(f)) if f < c => Some(f + 1),
        (Some(c), _) => Some(c + PARAM_CLOSE.len()),
        (None, Some(f)) => Some(f + 1),
        (None, None) => None,
    }
}

fn closer_inside_xml_content(body: &str, end: usize, json_keys: Option<&HashSet<String>>) -> bool {
    let mut pos = 0;
    while pos < end {
        let Some(rel) = body[pos..end].find(PARAM_OPEN_PREFIX) else {
            return longest_literal_prefix_hold(&body[pos..end], &[PARAM_OPEN_PREFIX]) > 0;
        };
        let open_pos = pos + rel;
        let key_start = open_pos + PARAM_OPEN_PREFIX.len();
        let Some(key_rel) = body[key_start..end].find('"') else {
            return true;
        };
        let key_end = key_start + key_rel;
        if key_end == key_start {
            pos = open_pos + 1;
            continue;
        }
        let after_quote = &body[key_end..end];
        if !after_quote.starts_with(PARAM_OPEN_SUFFIX) {
            if PARAM_OPEN_SUFFIX.starts_with(after_quote) {
                return true;
            }
            pos = open_pos + 1;
            continue;
        }
        let key = &body[key_start..key_end];
        let val_start = key_end + PARAM_OPEN_SUFFIX.len();
        let is_json = json_keys.is_some_and(|keys| keys.contains(key));
        let search_from = if is_json {
            match advance_json_value(body, val_start, end) {
                JsonScan::Incomplete => return true,
                JsonScan::Complete(json_end) => json_end,
                JsonScan::Literal => val_start,
            }
        } else {
            val_start
        };
        let Some(tag_end) = find_xml_tag_end(body, search_from, end) else {
            return false;
        };
        pos = tag_end;
    }
    false
}

pub(crate) fn find_beam_tool_closer(
    body: &str,
    constrained: bool,
    json_keys: Option<&HashSet<String>>,
) -> Option<(usize, usize)> {
    if !constrained {
        return find_earliest_literal(body, TOOL_CLOSES);
    }
    let mut offset = 0;
    while let Some((rel, len)) = find_earliest_literal(&body[offset..], TOOL_CLOSES) {
        let pos = offset + rel;
        if !closer_inside_xml_content(body, pos, json_keys) {
            return Some((pos, len));
        }
        offset = pos + body[pos..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

pub(crate) fn beam_json_param_keys(tools: &[Value]) -> HashMap<String, HashSet<String>> {
    let mut out = HashMap::new();
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(params) = func.get("parameters").filter(|v| v.is_object()) else {
            continue;
        };
        let strict = func.get("strict").and_then(Value::as_bool).unwrap_or(false);
        let held = strict || matches!(strict_xml_arguments(params), Ok(Some(_)));
        if !held {
            continue;
        }
        let Some(props) = params.get("properties").and_then(Value::as_object) else {
            continue;
        };
        let mut keys = HashSet::new();
        for (key, prop_schema) in props {
            let resolved = resolve_property_schema(prop_schema, params);
            let types = schema_types(&resolved);
            if !types.is_empty() && !types.iter().any(|t| t == "string") {
                keys.insert(key.clone());
            }
        }
        if !keys.is_empty() {
            out.insert(name.to_owned(), keys);
        }
    }
    out
}

pub(crate) fn parse_xml_parameters_with_json_keys(
    body: &str,
    json_keys: Option<&HashSet<String>>,
) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut pos = 0;
    while let Some(rel) = body[pos..].find(PARAM_OPEN_PREFIX) {
        let open_pos = pos + rel;
        let key_start = open_pos + PARAM_OPEN_PREFIX.len();
        let Some(key_rel) = body[key_start..].find('"') else {
            break;
        };
        let key_end = key_start + key_rel;
        if key_end == key_start || !body[key_end..].starts_with(PARAM_OPEN_SUFFIX) {
            pos = open_pos + 1;
            continue;
        }
        let key = &body[key_start..key_end];
        let val_start = key_end + PARAM_OPEN_SUFFIX.len();
        let search_from = if json_keys.is_some_and(|keys| keys.contains(key)) {
            match advance_json_value(body, val_start, body.len()) {
                JsonScan::Complete(json_end) => json_end,
                JsonScan::Incomplete | JsonScan::Literal => val_start,
            }
        } else {
            val_start
        };
        let close_match = body[search_from..]
            .find(PARAM_CLOSE)
            .map(|r| search_from + r);
        let follow_match = body[search_from..]
            .find(PARAM_FOLLOW)
            .map(|r| search_from + r);
        let (val_end, next_pos) = match (close_match, follow_match) {
            (Some(c), Some(f)) if f < c => (f, f + 1),
            (Some(c), _) => (c, c + PARAM_CLOSE.len()),
            (None, Some(f)) => (f, f + 1),
            (None, None) => {
                pos = open_pos + 1;
                continue;
            }
        };
        pairs.push((key.to_owned(), body[val_start..val_end].to_owned()));
        pos = next_pos;
    }
    pairs
}

fn resolve_local_ref<'a>(pointer: &str, root: &'a Value) -> Option<&'a Value> {
    let path = pointer.strip_prefix("#/")?;
    let mut cur = root;
    for part in path.split('/') {
        let key = part.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&key)?;
    }
    Some(cur)
}

fn json_value_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn order_json_types(set: &HashSet<&'static str>) -> Vec<&'static str> {
    JSON_TYPE_ORDER
        .iter()
        .copied()
        .filter(|t| set.contains(t))
        .collect()
}

fn infer_schema_types_rec(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Vec<&'static str> {
    if depth >= MAX_SCHEMA_DEPTH {
        return JSON_TYPE_ORDER.to_vec();
    }
    match schema {
        Value::Bool(true) => return JSON_TYPE_ORDER.to_vec(),
        Value::Bool(false) => return Vec::new(),
        _ => {}
    }
    let Value::Object(map) = schema else {
        return JSON_TYPE_ORDER.to_vec();
    };
    if let Some(Value::String(r)) = map.get("$ref") {
        if !seen.insert(r.clone()) {
            return JSON_TYPE_ORDER.to_vec();
        }
        let result = match resolve_local_ref(r, root) {
            Some(target) => infer_schema_types_rec(target, root, seen, depth + 1),
            None => JSON_TYPE_ORDER.to_vec(),
        };
        seen.remove(r);
        return result;
    }
    match map.get("type") {
        Some(Value::String(s)) => {
            if let Some(&known) = JSON_TYPE_ORDER.iter().find(|&&t| t == s.as_str()) {
                return vec![known];
            }
            return JSON_TYPE_ORDER.to_vec();
        }
        Some(Value::Array(arr)) => {
            let wanted: HashSet<&str> = arr.iter().filter_map(Value::as_str).collect();
            return JSON_TYPE_ORDER
                .iter()
                .copied()
                .filter(|t| wanted.contains(t))
                .collect();
        }
        _ => {}
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(options)) = map.get(kw) {
            let mut union = HashSet::new();
            for option in options {
                if option.is_object() || option.is_boolean() {
                    for t in infer_schema_types_rec(option, root, seen, depth + 1) {
                        union.insert(t);
                    }
                }
            }
            return order_json_types(&union);
        }
    }
    if let Some(Value::Array(options)) = map.get("allOf") {
        let mut constrained: Vec<HashSet<&'static str>> = Vec::new();
        for option in options {
            if option.is_object() || option.is_boolean() {
                let set: HashSet<&'static str> =
                    infer_schema_types_rec(option, root, seen, depth + 1)
                        .into_iter()
                        .collect();
                if set.len() < JSON_TYPE_ORDER.len() {
                    constrained.push(set);
                }
            }
        }
        if let Some((first, rest)) = constrained.split_first() {
            let mut result = first.clone();
            if result.contains("number") {
                result.insert("integer");
            }
            for types in rest {
                let mut widened = types.clone();
                if widened.contains("number") {
                    widened.insert("integer");
                }
                result.retain(|t| widened.contains(t));
            }
            if result.contains("number") && result.contains("integer") {
                result.remove("integer");
            }
            return order_json_types(&result);
        }
    }
    if let Some(c) = map.get("const") {
        return vec![json_value_type(c)];
    }
    if let Some(Value::Array(items)) = map.get("enum") {
        let mut set = HashSet::new();
        for item in items {
            set.insert(json_value_type(item));
        }
        return order_json_types(&set);
    }
    for key in [
        "properties",
        "required",
        "additionalProperties",
        "patternProperties",
        "minProperties",
        "maxProperties",
    ] {
        if map.contains_key(key) {
            return vec!["object"];
        }
    }
    for key in [
        "items",
        "prefixItems",
        "contains",
        "minItems",
        "maxItems",
        "uniqueItems",
    ] {
        if map.contains_key(key) {
            return vec!["array"];
        }
    }
    for key in ["pattern", "format", "minLength", "maxLength"] {
        if map.contains_key(key) {
            return vec!["string"];
        }
    }
    for key in [
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    ] {
        if map.contains_key(key) {
            return vec!["number"];
        }
    }
    JSON_TYPE_ORDER.to_vec()
}

pub(crate) fn resolve_property_schema(schema: &Value, root: &Value) -> Value {
    let mut seen = HashSet::new();
    resolve_schema_rec(schema, root, &mut seen, 0).unwrap_or_else(|| schema.clone())
}

pub(super) fn resolve_schema_rec(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Option<Value> {
    if depth >= MAX_SCHEMA_DEPTH {
        return None;
    }
    let Value::Object(map) = schema else {
        return Some(schema.clone());
    };
    let has_ref = map.contains_key("$ref");
    let has_all_of = map.contains_key("allOf");
    if has_ref ^ has_all_of {
        let rest_allowed = map.keys().all(|k| {
            k == "$ref" || k == "allOf" || k == "nullable" || ANNOTATION_KEYS.contains(&k.as_str())
        });
        if rest_allowed {
            if let Some(Value::String(r)) = map.get("$ref") {
                if !seen.insert(r.clone()) {
                    return None;
                }
                let resolved = match resolve_local_ref(r, root) {
                    Some(Value::Object(target)) => {
                        let mut merged = target.clone();
                        for (k, v) in map {
                            if k != "$ref" && k != "allOf" {
                                merged.insert(k.clone(), v.clone());
                            }
                        }
                        resolve_schema_rec(&Value::Object(merged), root, seen, depth + 1)
                    }
                    _ => Some(schema.clone()),
                };
                seen.remove(r);
                return resolved;
            } else if let Some(Value::Array(branches)) = map.get("allOf")
                && branches.len() == 1
                && let Value::Object(target) = &branches[0]
            {
                let mut merged = target.clone();
                for (k, v) in map {
                    if k != "$ref" && k != "allOf" {
                        merged.insert(k.clone(), v.clone());
                    }
                }
                return resolve_schema_rec(&Value::Object(merged), root, seen, depth + 1);
            }
        }
    }
    let mut out = map.clone();
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(items)) = map.get(kw) {
            let mut resolved = Vec::with_capacity(items.len());
            for item in items {
                resolved.push(resolve_schema_rec(item, root, seen, depth + 1)?);
            }
            out.insert(kw.to_owned(), Value::Array(resolved));
        }
    }
    if !out.contains_key("type") && !out.contains_key("anyOf") && !out.contains_key("oneOf") {
        let out_val = Value::Object(out.clone());
        let inferred = infer_schema_types_rec(&out_val, root, seen, depth);
        if inferred.len() < JSON_TYPE_ORDER.len() {
            if inferred.len() == 1 {
                out.insert("type".to_owned(), Value::String(inferred[0].to_owned()));
            } else if !inferred.is_empty() {
                out.insert(
                    "type".to_owned(),
                    Value::Array(
                        inferred
                            .into_iter()
                            .map(|t| Value::String(t.to_owned()))
                            .collect(),
                    ),
                );
            }
        }
    }
    Some(Value::Object(out))
}

pub(crate) fn schema_types(schema: &Value) -> Vec<String> {
    let Value::Object(map) = schema else {
        return Vec::new();
    };
    let mut types = Vec::new();
    match map.get("type") {
        Some(Value::String(s)) => types.push(s.clone()),
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    types.push(s.to_owned());
                }
            }
        }
        _ => {}
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = map.get(kw) {
            for branch in branches {
                types.extend(schema_types(branch));
            }
        }
    }
    if map.get("nullable") == Some(&Value::Bool(true)) && !types.iter().any(|t| t == "null") {
        types.push("null".to_owned());
    }
    types
}

fn parse_int_str(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let (neg, body) = match trimmed.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, trimmed.strip_prefix('+').unwrap_or(trimmed)),
    };
    if body.is_empty()
        || body.len() > MAX_INT_STR_DIGITS
        || !body.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let stripped = body.trim_start_matches('0');
    if stripped.is_empty() {
        Some("0".to_owned())
    } else if neg {
        Some(format!("-{stripped}"))
    } else {
        Some(stripped.to_owned())
    }
}

fn is_strict_json_int(raw: &str) -> bool {
    let digits = raw.strip_prefix('-').unwrap_or(raw);
    !digits.is_empty()
        && digits.len() <= MAX_INT_STR_DIGITS
        && digits.bytes().all(|b| b.is_ascii_digit())
        && (digits.len() == 1 || !digits.starts_with('0'))
}

fn raw_json_matches_type(raw: &str, type_name: &str) -> bool {
    if is_strict_json_int(raw) {
        return type_name == "integer" || type_name == "number";
    }
    let Ok(decoded) = serde_json::from_str::<Value>(raw) else {
        return false;
    };
    match decoded {
        Value::Bool(_) => type_name == "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => {
            type_name == "integer" || type_name == "number"
        }
        Value::Number(_) => type_name == "number",
        Value::Null => type_name == "null",
        Value::Object(_) => type_name == "object",
        Value::Array(_) => type_name == "array",
        Value::String(_) => type_name == "string",
    }
}

fn raw_is_valid_json(raw: &str) -> bool {
    is_strict_json_int(raw) || serde_json::from_str::<Value>(raw).is_ok()
}

pub(crate) fn coerce_xml_value(raw: &str, types: &[String]) -> String {
    let mut active: Vec<&str> = types.iter().map(String::as_str).collect();
    if active.contains(&"string") && active.iter().any(|&t| t != "string") {
        if raw != raw.trim() || !raw_is_valid_json(raw) {
            return python_json(&Value::String(raw.to_owned()), false);
        }
        active.retain(|&t| raw_json_matches_type(raw, t));
    }
    for type_name in active {
        match type_name {
            "integer" => {
                if let Some(int_str) = parse_int_str(raw) {
                    return int_str;
                }
                if let Ok(num) = raw.trim().parse::<f64>()
                    && num.is_finite()
                    && num.fract() == 0.0
                {
                    return if num == 0.0 {
                        "0".to_owned()
                    } else {
                        format!("{num:.0}")
                    };
                }
            }
            "number" => {
                if let Some(int_str) = parse_int_str(raw) {
                    return int_str;
                }
                if let Ok(num) = raw.trim().parse::<f64>()
                    && num.is_finite()
                {
                    if num.fract() == 0.0 && !raw.contains('.') {
                        return if num == 0.0 {
                            "0".to_owned()
                        } else {
                            format!("{num:.0}")
                        };
                    }
                    return python_float(num);
                }
            }
            "boolean" => match raw.trim().to_ascii_lowercase().as_str() {
                "true" | "1" => return "true".to_owned(),
                "false" | "0" => return "false".to_owned(),
                _ => {}
            },
            "null" => match raw.trim() {
                "null" | "None" => return "null".to_owned(),
                _ => {}
            },
            "object" => {
                if raw
                    .trim_start_matches([' ', '\t', '\n', '\r'])
                    .starts_with('{')
                    && let Some(dumped) = python_json_reencode(raw)
                {
                    return dumped;
                }
            }
            "array" => {
                if raw
                    .trim_start_matches([' ', '\t', '\n', '\r'])
                    .starts_with('[')
                    && let Some(dumped) = python_json_reencode(raw)
                {
                    return dumped;
                }
            }
            _ => {}
        }
    }
    python_json(&Value::String(raw.to_owned()), false)
}
