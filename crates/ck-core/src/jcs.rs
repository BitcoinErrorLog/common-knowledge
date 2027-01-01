// SPDX-License-Identifier: Apache-2.0

//! Strict RFC 7493 I-JSON duplicate-key-rejecting parser and RFC 8785 JCS canonicalizer.

use std::collections::HashSet;
use std::fmt::{self, Write as _};

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

pub const MAX_SAFE_INT: i64 = 9_007_199_254_740_991;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            Self::Object(e) => Some(e),
            _ => None,
        }
    }
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(n) => Some(*n),
            Self::Int(n) => u64::try_from(*n).ok(),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }
    pub fn without_key(&self, removed: &str) -> Option<JsonValue> {
        let e = self
            .as_object()?
            .iter()
            .filter(|(k, _)| k != removed)
            .cloned()
            .collect();
        Some(JsonValue::Object(e))
    }
    pub fn max_depth(&self) -> usize {
        match self {
            Self::Object(e) => 1 + e.iter().map(|(_, v)| v.max_depth()).max().unwrap_or(0),
            Self::Array(a) => 1 + a.iter().map(Self::max_depth).max().unwrap_or(0),
            _ => 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JcsError(pub String);
impl fmt::Display for JcsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for JcsError {}

struct StrictJsonVisitor;
impl<'de> Visitor<'de> for StrictJsonVisitor {
    type Value = JsonValue;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RFC 7493 I-JSON value without duplicate object keys")
    }
    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(JsonValue::Null)
    }
    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
        Ok(JsonValue::Bool(v))
    }
    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
        Ok(JsonValue::Int(v))
    }
    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
        Ok(JsonValue::Uint(v))
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        v.is_finite()
            .then_some(JsonValue::Float(v))
            .ok_or_else(|| E::custom("non-finite float forbidden in I-JSON"))
    }
    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        Ok(JsonValue::String(v.to_owned()))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut items = Vec::new();
        while let Some(el) = seq.next_element()? {
            items.push(el);
        }
        Ok(JsonValue::Array(items))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let (mut seen, mut entries) = (HashSet::new(), Vec::new());
        while let Some((k, v)) = map.next_entry::<String, JsonValue>()? {
            if !seen.insert(k.clone()) {
                return Err(de::Error::custom(format!("duplicate JSON key: '{k}'")));
            }
            entries.push((k, v));
        }
        Ok(JsonValue::Object(entries))
    }
}

impl<'de> Deserialize<'de> for JsonValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(StrictJsonVisitor)
    }
}

pub fn parse_strict_ijson(bytes: &[u8]) -> Result<JsonValue, JcsError> {
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return Err(JcsError("UTF-8 BOM forbidden in strict I-JSON".into()));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| JcsError(e.to_string()))?;
    let mut de = serde_json::Deserializer::from_str(text);
    let val = JsonValue::deserialize(&mut de).map_err(|e| JcsError(e.to_string()))?;
    de.end().map_err(|e| JcsError(e.to_string()))?;
    Ok(val)
}

pub fn assert_ijson_safe_integers(value: &JsonValue) -> Result<(), JcsError> {
    match value {
        JsonValue::Int(n) if !(-MAX_SAFE_INT..=MAX_SAFE_INT).contains(n) => Err(JcsError(
            "integer outside RFC 7493 safe range [-(2^53-1), 2^53-1]".into(),
        )),
        JsonValue::Uint(n) if *n > MAX_SAFE_INT as u64 => Err(JcsError(
            "integer outside RFC 7493 safe range [-(2^53-1), 2^53-1]".into(),
        )),
        JsonValue::Float(f) if !f.is_finite() || f.abs() > MAX_SAFE_INT as f64 => Err(JcsError(
            "number outside RFC 7493 safe range [-(2^53-1), 2^53-1]".into(),
        )),
        JsonValue::Array(items) => items.iter().try_for_each(assert_ijson_safe_integers),
        JsonValue::Object(entries) => {
            let mut seen = HashSet::new();
            for (key, value) in entries {
                if !seen.insert(key) {
                    return Err(JcsError("duplicate JSON key in object".into()));
                }
                assert_ijson_safe_integers(value)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn reject_unsafe_integer_tokens(text: &str) -> Result<(), JcsError> {
    let bytes = text.as_bytes();
    let (mut i, mut in_string, mut escaped) = (0usize, false, false);
    while i < bytes.len() {
        if in_string {
            if escaped {
                escaped = false;
            } else if bytes[i] == b'\\' {
                escaped = true;
            } else if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if bytes[i] == b'-' || bytes[i].is_ascii_digit() {
            let start = i;
            i += 1;
            while i < bytes.len()
                && !matches!(bytes[i], b',' | b']' | b'}' | b' ' | b'\t' | b'\r' | b'\n')
            {
                i += 1;
            }
            let token = &text[start..i];
            if token.contains(['.', 'e', 'E']) {
                continue;
            }
            let digits = token.strip_prefix('-').unwrap_or(token);
            if digits.len() > 16 {
                return Err(JcsError(
                    "integer outside RFC 7493 safe range [-(2^53-1), 2^53-1]".into(),
                ));
            }
            let value = token
                .parse::<i64>()
                .map_err(|e| JcsError(format!("invalid integer token: {e}")))?;
            if !(-MAX_SAFE_INT..=MAX_SAFE_INT).contains(&value) {
                return Err(JcsError(
                    "integer outside RFC 7493 safe range [-(2^53-1), 2^53-1]".into(),
                ));
            }
        } else {
            i += 1;
        }
    }
    Ok(())
}

pub fn parse_strict_ijson_safe(bytes: &[u8]) -> Result<JsonValue, JcsError> {
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return Err(JcsError("UTF-8 BOM forbidden in strict I-JSON".into()));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| JcsError(e.to_string()))?;
    reject_unsafe_integer_tokens(text)?;
    let value = parse_strict_ijson(bytes)?;
    assert_ijson_safe_integers(&value)?;
    Ok(value)
}

pub fn format_ecma262_f64(value: f64) -> Result<String, JcsError> {
    if !value.is_finite() {
        return Err(JcsError("non-finite float forbidden in JCS".into()));
    }
    if value == 0.0 {
        return Ok("0".into());
    }
    let (sign, abs_val) = (if value < 0.0 { "-" } else { "" }, value.abs());
    if abs_val.fract() == 0.0 && abs_val <= MAX_SAFE_INT as f64 {
        return Ok(format!("{sign}{}", abs_val as i64));
    }
    let mut buf = ryu::Buffer::new();
    let rep = buf.format_finite(abs_val);
    let (mant, exp10) = match rep.find(['e', 'E']) {
        Some(i) => (
            &rep[..i],
            rep[i + 1..]
                .parse::<i32>()
                .map_err(|e| JcsError(e.to_string()))?,
        ),
        None => (rep, 0),
    };
    let (digits, mut n) = match mant.find('.') {
        Some(d) => (
            format!("{}{}", &mant[..d], &mant[d + 1..]),
            d as i32 + exp10,
        ),
        None => (mant.to_owned(), mant.len() as i32 + exp10),
    };
    let stripped = digits.trim_start_matches('0');
    n -= (digits.len() - stripped.len()) as i32;
    let s = stripped.trim_end_matches('0');
    let k = s.len() as i32;
    let body = if k <= n && n <= 21 {
        format!("{s}{}", "0".repeat((n - k) as usize))
    } else if 0 < n && n <= 21 {
        format!("{}.{}", &s[..n as usize], &s[n as usize..])
    } else if -6 < n && n <= 0 {
        format!("0.{}{s}", "0".repeat((-n) as usize))
    } else {
        let ev = n - 1;
        let m_out = if k == 1 {
            s.to_owned()
        } else {
            format!("{}.{}", &s[..1], &s[1..])
        };
        format!("{m_out}e{}{}", if ev >= 0 { '+' } else { '-' }, ev.abs())
    };
    Ok(format!("{sign}{body}"))
}

fn push_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{0009}' => out.push_str("\\t"),
            '\u{000A}' => out.push_str("\\n"),
            '\u{000C}' => out.push_str("\\f"),
            '\u{000D}' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_jcs(value: &JsonValue, out: &mut String) -> Result<(), JcsError> {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Int(n) if (-MAX_SAFE_INT..=MAX_SAFE_INT).contains(n) => {
            let _ = write!(out, "{n}");
        }
        JsonValue::Int(n) => out.push_str(&format_ecma262_f64(*n as f64)?),
        JsonValue::Uint(n) if *n <= MAX_SAFE_INT as u64 => {
            let _ = write!(out, "{n}");
        }
        JsonValue::Uint(n) => out.push_str(&format_ecma262_f64(*n as f64)?),
        JsonValue::Float(f) => out.push_str(&format_ecma262_f64(*f)?),
        JsonValue::String(s) => push_escaped_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_jcs(item, out)?;
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            let mut seen = HashSet::new();
            for (key, _) in entries {
                if !seen.insert(key.as_str()) {
                    return Err(JcsError("duplicate JSON key in object".into()));
                }
            }
            let mut sorted: Vec<(&(String, JsonValue), Vec<u16>)> = entries
                .iter()
                .map(|p| (p, p.0.encode_utf16().collect()))
                .collect();
            sorted.sort_by(|a, b| a.1.cmp(&b.1));
            out.push('{');
            for (i, ((k, v), _)) in sorted.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_escaped_string(k, out);
                out.push(':');
                write_jcs(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

pub fn canonicalize_jcs(value: &JsonValue) -> Result<Vec<u8>, JcsError> {
    let mut out = String::new();
    write_jcs(value, &mut out)?;
    Ok(out.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jcs_float_roundtrip_exact_sub_1e8_c05_values() {
        let raw = br#"{"a":2.7944295766246796e-9,"b":3.2897209964794085e-9}"#;
        let parsed = parse_strict_ijson(raw).expect("parse strict I-JSON");
        let jcs = canonicalize_jcs(&parsed).expect("canonicalize JCS");
        assert_eq!(
            std::str::from_utf8(&jcs).unwrap(),
            r#"{"a":2.7944295766246796e-9,"b":3.2897209964794085e-9}"#
        );
    }
}
