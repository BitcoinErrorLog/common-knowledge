// SPDX-License-Identifier: Apache-2.0

//! Credible-Exit 4-state auto-pause FSM (`ck fsm`), Draft 2020-12 v1 schema engine,
//! and `:rwe` AEAD + RFC 9180 HPKE grants.

#![forbid(unsafe_code)]

#[macro_export]
macro_rules! chk {
    ($c:expr, $e:expr) => {
        if !$c {
            return Err($e);
        }
    };
}

pub mod fsm;
pub mod rwe;

use std::collections::{HashMap, HashSet};
use std::{fmt, sync::OnceLock};

use ck_core::crypto::{decode_canonical_ed25519_sig as dec_sig, z32_decode};
use ck_core::jcs::{canonicalize_jcs as jcs, parse_strict_ijson as pijson, JsonValue as Jv};
use ck_core::paths::{
    is_valid_hash_id as is_hi, is_valid_pubky_id as is_pk, is_valid_slug_id as is_slug,
    is_valid_timestamp_id as is_ts, parse_canonical_storage_path as ppath,
    parse_common_knowledge_uri as puri, validate_relative_path as vrel,
};

macro_rules! sc {
    ($f:literal) => {
        include_str!(concat!(
            "../../../schemas/v1/common-knowledge.",
            $f,
            ".v1.schema.json"
        ))
    };
}
const SCHEMAS: &[(&str, &str)] = &[
    ("common-knowledge.project.v1", sc!("project")),
    ("common-knowledge.experiment.v1", sc!("experiment")),
    ("common-knowledge.dataset.v1", sc!("dataset")),
    ("common-knowledge.checkpoint.v1", sc!("checkpoint")),
    ("common-knowledge.contribution.v1", sc!("contribution")),
    ("common-knowledge.attestation.v1", sc!("attestation")),
    ("common-knowledge.release.v1", sc!("release")),
    ("common-knowledge.fork.v1", sc!("fork")),
    ("node_policy", sc!("priv.node_policy")),
    ("sponsor_allowances", sc!("priv.sponsor_allowances")),
    ("fsm_state", sc!("priv.fsm_state")),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FsmError {
    InvalidPath(String),
    ScopeDenied(String),
    Crypto(String),
    NonceCeilingExceeded(String),
    IndexSealerBoundary(String),
    Schema(String),
    GrantPreflight(String),
    RollbackDetected(String),
    AuthorizedHardViolation {
        evidence_blake3: String,
        reason: String,
    },
    Io(String),
}
impl fmt::Display for FsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for FsmError {}

pub(crate) fn js<'a>(v: &'a Jv, k: &str) -> Option<&'a str> {
    v.get(k).and_then(Jv::as_str)
}
pub(crate) fn ju(v: &Jv, k: &str) -> Option<u64> {
    v.get(k).and_then(Jv::as_u64)
}
pub(crate) fn ga<'a>(v: &'a Jv, k: &str) -> Option<&'a [Jv]> {
    v.get(k).and_then(Jv::as_array)
}
pub(crate) fn gb(v: &Jv, k: &str) -> Option<bool> {
    match v.get(k) {
        Some(Jv::Bool(b)) => Some(*b),
        _ => None,
    }
}
pub(crate) fn jf_val(v: &Jv) -> Option<f64> {
    match v {
        Jv::Float(f) if f.is_finite() => Some(*f),
        Jv::Int(n) => Some(*n as f64),
        Jv::Uint(n) => Some(*n as f64),
        _ => None,
    }
}
pub(crate) fn closed(v: &Jv, req: &str) -> bool {
    let r: HashSet<&str> = req.split_whitespace().collect();
    let ok = |e: &[(String, Jv)]| e.len() == r.len() && r.iter().all(|k| v.get(k).is_some());
    v.as_object().is_some_and(ok)
}
pub(crate) fn hex_s(s: &str, lo: usize, hi: usize) -> bool {
    (lo..=hi).contains(&s.len()) && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn pat_ok(pat: &str, s: &str) -> bool {
    let b = s.as_bytes();
    let an = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit();
    let idc = |c: u8| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-');
    let dg = |x: &str| x.bytes().all(|c| c.is_ascii_digit());
    let num = |x: &str| !x.is_empty() && dg(x) && (x == "0" || !x.starts_with('0'));
    let id = |x: &str| !x.is_empty() && x.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-');
    let url = |pfx: &str, nf: bool| {
        s.strip_prefix(pfx).is_some_and(|r| {
            if r.is_empty() || r.bytes().any(|c| c <= 0x20 || c == 0x7F) {
                return false;
            }
            let (hp, p) = r.split_once('/').unwrap_or((r, ""));
            if hp.is_empty() || hp.contains('@') {
                return false;
            }
            let pc = |x: &str| {
                !x.is_empty()
                    && !x.starts_with('0')
                    && dg(x)
                    && x.parse::<u16>().is_ok_and(|p| p > 0)
            };
            let (host_ok, pt) = if let Some(rest6) = hp.strip_prefix('[') {
                let Some((h6, tail)) = rest6.split_once(']') else {
                    return false;
                };
                let pt = if tail.is_empty() {
                    None
                } else {
                    let Some(port_s) = tail.strip_prefix(':') else {
                        return false;
                    };
                    Some(port_s)
                };
                (h6.parse::<std::net::Ipv6Addr>().is_ok(), pt)
            } else {
                if hp.contains(['[', ']']) {
                    return false;
                }
                let (h, pt) = hp.split_once(':').map_or((hp, None), |(a, b)| (a, Some(b)));
                let hc = |c: u8| c.is_ascii_alphanumeric() || c == b'.' || c == b'-';
                (!h.is_empty() && h.bytes().all(hc), pt)
            };
            let qc = |c: u8| !c.is_ascii_whitespace() && (!nf || (c != b'#' && c != b'@'));
            host_ok && pt.is_none_or(pc) && p.bytes().all(qc)
        })
    };
    match pat {
        "^[0-9a-f]{64}$" => hex_s(s, 64, 64),
        "^[0-9a-f]{40}$" => hex_s(s, 40, 40),
        "^[a-f0-9]{16,64}$" => hex_s(s, 16, 64),
        "^s[0-9]{12}$" => b.len() == 13 && b[0] == b's' && dg(&s[1..]),
        "^d[0-9]{8}$" => b.len() == 9 && b[0] == b'd' && dg(&s[1..]),
        "^[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]$" => is_pk(s),
        "^[ybndrfg8ejkmcpqxot1uwisza345h769]{25}[acehorwy]$" => z32_decode(s, 16).is_ok(),
        "^[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]$" => is_ts(s),
        "^[0-9A-HJKMNP-TV-Z]{25}[048CGMRW]$" => is_hi(s),
        "^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$" => is_slug(s),
        "^[A-Za-z0-9_-]{85}[AEIMQUYcgkosw048]$" => dec_sig(s).is_ok(),
        "^[a-z0-9]{2,16}$" => (2..=16).contains(&b.len()) && b.iter().all(|&c| an(c)),
        "^[A-Za-z0-9._-]+$" => !b.is_empty() && b.iter().all(|&c| idc(c)),
        p if p.starts_with("^[a-z0-9][a-z0-9-]") => {
            (2..=32).contains(&b.len()) && an(b[0]) && b.iter().all(|&c| an(c) || c == b'-')
        }
        p if p.starts_with(r"^(?!\.{1,2}$)") => {
            !b.is_empty() && !matches!(s, "." | "..") && b.iter().all(|&c| idc(c))
        }
        p if p.starts_with("^/pub/common-knowledge/v1/") => ppath(s).is_ok(),
        p if p.starts_with("^pubky://") => puri(s).is_ok(),
        p if p.starts_with("^https://") => url("https://", true),
        p if p.starts_with("^(?:https|udp)://") => url("https://", false) || url("udp://", false),
        p if p.starts_with("^magnet:") => {
            s.strip_prefix("magnet:?xt=urn:btmh:1220").is_some_and(|r| {
                let d = r.len() == 64 || r.as_bytes().get(64) == Some(&b'&');
                let ws = !b.iter().any(u8::is_ascii_whitespace);
                r.len() >= 64 && hex_s(&r[..64], 64, 64) && d && ws
            })
        }
        p if p.starts_with("^urn:common-knowledge:dataset:") => {
            let r = s
                .strip_prefix("urn:common-knowledge:dataset:")
                .unwrap_or("");
            let p: Vec<_> = r.split('/').collect();
            p.len() == 3 && is_pk(p[0]) && is_slug(p[1]) && is_hi(p[2])
        }
        p if p.starts_with("^(?!(?:.*/)?\\.{1,2}") => vrel(s, p.contains("[pP][kK][lL]")).is_ok(),
        p if p.starts_with("^(0|[1-9][0-9]*)\\.") => {
            let (mp, bld) = s.split_once('+').map_or((s, None), |(a, b)| (a, Some(b)));
            let (core, pre) = mp.split_once('-').map_or((mp, None), |(a, b)| (a, Some(b)));
            let cp: Vec<_> = core.split('.').collect();
            let pok = pre.is_none_or(|p| p.split('.').all(|x| id(x) && (!dg(x) || num(x))));
            let bok = bld.is_none_or(|b| b.split('.').all(id));
            cp.len() == 3 && cp.into_iter().all(num) && pok && bok
        }
        p if p.starts_with("^(?:0BSD|Apache-2") => s
            .split(" AND ")
            .all(|x| ck_core::spdx::DATASET_AND_BASE_WEIGHTS_SPDX.contains(&x)),
        p if p.starts_with("^(?:[0-9]+") => match s.split_once('.') {
            Some((i, f)) => dg(i) && dg(f) && f.len() <= 18 && (!i.is_empty() || !f.is_empty()),
            None => !s.is_empty() && dg(s),
        },
        p if p.starts_with("^[0-9a-f]{8}-[0-9a-f]{4}-4") => {
            let ps: Vec<_> = s.split('-').collect();
            let lens = [8, 4, 4, 4, 12];
            let ok = ps.len() == 5 && lens.iter().zip(&ps).all(|(&n, p)| hex_s(p, n, n));
            ok && b[14] == b'4' && matches!(b[19], b'8' | b'9' | b'a' | b'b')
        }
        _ => false,
    }
}

fn eval_schema(val: &Jv, sc: &Jv, defs: &Jv) -> bool {
    fn aa(v: &Jv) -> &[Jv] {
        v.as_array().unwrap()
    }
    let ev = |v: &Jv, s: &Jv| eval_schema(v, s, defs);
    let jeq = |a: &Jv, b: &Jv| jcs(a).ok() == jcs(b).ok();
    let has = |k: &Jv| k.as_str().is_some_and(|s| val.get(s).is_some());
    let au = |v: &Jv| v.as_u64().unwrap();
    let (ao, as_, ar) = (val.as_object(), val.as_str(), val.as_array());
    let Some(kws) = sc.as_object() else {
        return false;
    };
    kws.iter().all(|(k, v)| match k.as_str() {
        "$ref" => {
            let n = v.as_str().unwrap().rsplit("#/$defs/").next().unwrap();
            defs.get(n).is_some_and(|d| ev(val, d))
        }
        "type" => match v.as_str().unwrap_or("") {
            "object" => ao.is_some(),
            "array" => ar.is_some(),
            "string" => as_.is_some(),
            "boolean" => matches!(val, Jv::Bool(_)),
            "null" => matches!(val, Jv::Null),
            "integer" => matches!(val, Jv::Int(_) | Jv::Uint(_)),
            "number" => jf_val(val).is_some(),
            _ => false,
        },
        "const" => jeq(val, v),
        "enum" => aa(v).iter().any(|x| jeq(val, x)),
        "minLength" => as_.is_none_or(|s| s.chars().count() as u64 >= au(v)),
        "maxLength" => as_.is_none_or(|s| s.chars().count() as u64 <= au(v)),
        "pattern" => as_.is_none_or(|s| pat_ok(v.as_str().unwrap(), s)),
        "minimum" => jf_val(val).is_none_or(|x| x >= jf_val(v).unwrap()),
        "exclusiveMinimum" => jf_val(val).is_none_or(|x| x > jf_val(v).unwrap()),
        "maximum" => jf_val(val).is_none_or(|x| x <= jf_val(v).unwrap()),
        "minItems" => ar.is_none_or(|a| a.len() as u64 >= au(v)),
        "maxItems" => ar.is_none_or(|a| a.len() as u64 <= au(v)),
        "uniqueItems" => ar.is_none_or(|a| {
            let mut sn = HashSet::with_capacity(a.len());
            !matches!(v, Jv::Bool(true)) || a.iter().all(|x| jcs(x).is_ok_and(|b| sn.insert(b)))
        }),
        "items" => ar.is_none_or(|a| a.iter().all(|x| ev(x, v))),
        "contains" => ar.is_none_or(|a| a.iter().any(|x| ev(x, v))),
        "required" => ao.is_none() || aa(v).iter().all(has),
        "properties" => ao.is_none_or(|e| e.iter().all(|(k, x)| v.get(k).is_none_or(|s| ev(x, s)))),
        "additionalProperties" => ao.is_none_or(|e| {
            let pr = sc.get("properties");
            let ex = |x| if let Jv::Bool(b) = v { *b } else { ev(x, v) };
            e.iter()
                .all(|(k, x)| pr.and_then(|p| p.get(k)).is_some() || ex(x))
        }),
        "propertyNames" => ao.is_none_or(|e| e.iter().all(|(k, _)| ev(&Jv::String(k.clone()), v))),
        "dependentRequired" => {
            let f = |(dk, rq): &(String, Jv)| val.get(dk).is_none() || aa(rq).iter().all(has);
            ao.is_none() || v.as_object().unwrap().iter().all(f)
        }
        "allOf" => aa(v).iter().all(|s| ev(val, s)),
        "anyOf" => aa(v).iter().any(|s| ev(val, s)),
        "oneOf" => aa(v).iter().filter(|s| ev(val, s)).count() == 1,
        "not" => !ev(val, v),
        "if" => {
            if ev(val, v) {
                sc.get("then").is_none_or(|t| ev(val, t))
            } else {
                sc.get("else").is_none_or(|e| ev(val, e))
            }
        }
        _ => true,
    })
}

pub fn eval_schema_with_defs(val: &Jv, schema: &Jv, defs: &Jv) -> bool {
    eval_schema(val, schema, defs)
}

pub(crate) fn validate_schema_v1(key: &str, val: &Jv) -> Result<(), String> {
    static CACHE: OnceLock<(Jv, HashMap<&'static str, Jv>)> = OnceLock::new();
    let (defs, map) = CACHE.get_or_init(|| {
        let cm = pijson(sc!("common").as_bytes()).unwrap();
        let ps = SCHEMAS
            .iter()
            .map(|&(k, s)| (k, pijson(s.as_bytes()).unwrap()));
        (cm.get("$defs").unwrap().clone(), ps.collect())
    });
    let sc = map.get(key).ok_or_else(|| format!("schema:{key}"))?;
    chk!(eval_schema(val, sc, defs), format!("schema:{key}"));
    Ok(())
}
