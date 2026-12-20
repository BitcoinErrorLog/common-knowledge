// SPDX-License-Identifier: Apache-2.0

//! Strict RFC 7493 I-JSON duplicate-key-rejecting parser and RFC 8785 JCS canonicalizer.

use std::collections::HashSet;
use std::fmt;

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
            Self::Object(entries) => Some(entries),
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

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            Self::Uint(n) => i64::try_from(*n).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(n) => Some(*n),
            Self::Int(n) if *n >= 0 => Some(*n as u64),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub fn without_key(&self, removed: &str) -> Option<JsonValue> {
        let entries = self.as_object()?;
        let filtered = entries
            .iter()
            .filter(|(k, _)| k != removed)
            .cloned()
            .collect();
        Some(JsonValue::Object(filtered))
    }

    pub fn max_depth(&self) -> usize {
        match self {
            Self::Object(entries) => {
                1 + entries.iter().map(|(_, v)| v.max_depth()).max().unwrap_or(0)
            }
            Self::Array(items) => 1 + items.iter().map(Self::max_depth).max().unwrap_or(0),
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
        f.write_str("a valid RFC 7493 I-JSON value without duplicate object keys")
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
        if !v.is_finite() {
            return Err(E::custom("non-finite IEEE 754 number forbidden in I-JSON"));
        }
        Ok(JsonValue::Float(v))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        Ok(JsonValue::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
        Ok(JsonValue::String(v))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut items = Vec::new();
        while let Some(elem) = seq.next_element::<JsonValue>()? {
            items.push(elem);
        }
        Ok(JsonValue::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut seen = HashSet::new();
        let mut entries = Vec::new();
        while let Some((k, v)) = map.next_entry::<String, JsonValue>()? {
            if !seen.insert(k.clone()) {
                return Err(de::Error::custom(format!("duplicate JSON object key: '{k}'")));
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

/// Parses UTF-8 JSON strictly, rejecting UTF-8 BOM, duplicate keys, and trailing tokens.
pub fn parse_strict_ijson(bytes: &[u8]) -> Result<JsonValue, JcsError> {
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return Err(JcsError("UTF-8 BOM is forbidden in strict I-JSON".into()));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|e| JcsError(format!("invalid UTF-8 in JSON input: {e}")))?;
    let mut de = serde_json::Deserializer::from_str(text);
    let val = JsonValue::deserialize(&mut de).map_err(|e| JcsError(e.to_string()))?;
    de.end().map_err(|e| JcsError(format!("trailing JSON data: {e}")))?;
    Ok(val)
}

/// Formats a finite `f64` per ECMA-262 `Number::toString` (RFC 8785 Section 3.2.2.3).
pub fn format_ecma262_f64(value: f64) -> Result<String, JcsError> {
    if !value.is_finite() {
        return Err(JcsError("non-finite float cannot be serialized in JCS".into()));
    }
    if value == 0.0 {
        return Ok("0".into());
    }
    let sign = if value < 0.0 { "-" } else { "" };
    let abs_val = value.abs();
    if abs_val.fract() == 0.0 && abs_val <= MAX_SAFE_INT as f64 {
        return Ok(format!("{sign}{}", abs_val as i64));
    }

    let mut buf = ryu::Buffer::new();
    let rep = buf.format_finite(abs_val);
    let (mant, exp10): (&str, i32) = match rep.find(['e', 'E']) {
        Some(idx) => {
            let e = rep[idx + 1..]
                .parse::<i32>()
                .map_err(|err| JcsError(err.to_string()))?;
            (&rep[..idx], e)
        }
        None => (rep, 0),
    };

    let (digits, mut n): (String, i32) = match mant.find('.') {
        Some(dot) => {
            let int_part = &mant[..dot];
            let frac_part = &mant[dot + 1..];
            (format!("{int_part}{frac_part}"), int_part.len() as i32 + exp10)
        }
        None => (mant.to_owned(), mant.len() as i32 + exp10),
    };

    let stripped_lead = digits.trim_start_matches('0');
    n -= (digits.len() - stripped_lead.len()) as i32;
    let s = stripped_lead.trim_end_matches('0');
    let k = s.len() as i32;

    let body = if k <= n && n <= 21 {
        format!("{s}{}", "0".repeat((n - k) as usize))
    } else if 0 < n && n <= 21 {
        let split = n as usize;
        format!("{}.{}", &s[..split], &s[split..])
    } else if -6 < n && n <= 0 {
        format!("0.{}{s}", "0".repeat((-n) as usize))
    } else {
        let exp_val = n - 1;
        let exp_sign = if exp_val >= 0 { '+' } else { '-' };
        let mant_out = if k == 1 {
            s.to_owned()
        } else {
            format!("{}.{}", &s[..1], &s[1..])
        };
        format!("{mant_out}e{exp_sign}{}", exp_val.abs())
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
                use std::fmt::Write as _;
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
        JsonValue::Int(n) => {
            if (-MAX_SAFE_INT..=MAX_SAFE_INT).contains(n) {
                out.push_str(&n.to_string());
            } else {
                out.push_str(&format_ecma262_f64(*n as f64)?);
            }
        }
        JsonValue::Uint(n) => {
            if *n <= MAX_SAFE_INT as u64 {
                out.push_str(&n.to_string());
            } else {
                out.push_str(&format_ecma262_f64(*n as f64)?);
            }
        }
        JsonValue::Float(f) => out.push_str(&format_ecma262_f64(*f)?),
        JsonValue::String(s) => push_escaped_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_jcs(item, out)?;
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            let mut sorted: Vec<(&(String, JsonValue), Vec<u16>)> = entries
                .iter()
                .map(|pair| (pair, pair.0.encode_utf16().collect()))
                .collect();
            sorted.sort_by(|a, b| a.1.cmp(&b.1));
            out.push('{');
            for (idx, ((k, v), _)) in sorted.into_iter().enumerate() {
                if idx > 0 {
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

/// Serializes a `JsonValue` to UTF-8 RFC 8785 JCS canonical bytes.
pub fn canonicalize_jcs(value: &JsonValue) -> Result<Vec<u8>, JcsError> {
    let mut out = String::new();
    write_jcs(value, &mut out)?;
    Ok(out.into_bytes())
}
