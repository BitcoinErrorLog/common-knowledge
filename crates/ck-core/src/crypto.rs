// SPDX-License-Identifier: Apache-2.0

//! Strict RFC 8032 Ed25519 verification (`y < p` + `ed25519-dalek::verify_strict`),
//! z-base-32, fetched-URI binding, context-bound publisher authorization, and record verifiers.

use std::collections::HashSet;
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use ed25519_dalek::{Signature, VerifyingKey};
use sha2::{Digest, Sha256};

use crate::jcs::{
    assert_ijson_safe_integers, canonicalize_jcs, parse_strict_ijson_safe, JsonValue,
};
use crate::paths::{day_bucket, is_valid_timestamp_id, parse_canonical_storage_path, step_bucket};
use crate::{
    DELEGATION_SIG_DOMAIN, METADATA_TORRENT_SIG_DOMAIN, MIRROR_CHALLENGE_SIG_DOMAIN,
    RECORD_SIG_DOMAIN,
};

const Z32: &[u8; 32] = b"ybndrfg8ejkmcpqxot1uwisza345h769";
const CROCK: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const CANONICAL_SIG_LAST: &[u8] = b"AEIMQUYcgkosw048";
pub const MIN_TIMESTAMP_MICROS: u64 = 1_727_740_800_000_000;
pub const MAX_SAFE_TIMESTAMP_MICROS: u64 = 9_007_199_254_740_991;
pub const MAX_FUTURE_SKEW_MICROS: u64 = 7_200_000_000;

const DELEGATION_KEYS: &[&str] = &[
    "schema_version",
    "delegation_id",
    "project_uri",
    "project_record_blake3",
    "experiment_uri",
    "experiment_record_blake3",
    "coordinator_pubkey",
    "delegate_pubkey",
    "allowed_roles",
    "not_before",
    "expires_at",
    "coordinator_signature",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CryptoError(pub String);
impl fmt::Display for CryptoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for CryptoError {}

fn cerr(msg: impl Into<String>) -> CryptoError {
    CryptoError(msg.into())
}
fn ensure(cond: bool, msg: &str) -> Result<(), CryptoError> {
    if cond {
        Ok(())
    } else {
        Err(cerr(msg))
    }
}
fn some_c<T>(o: Option<T>, m: &str) -> Result<T, CryptoError> {
    o.ok_or_else(|| cerr(m))
}
fn req_val<'a>(v: &'a JsonValue, k: &str) -> Result<&'a JsonValue, CryptoError> {
    v.get(k).ok_or_else(|| cerr(format!("missing '{k}'")))
}
fn opt_str<'a>(v: &'a JsonValue, k: &str) -> Option<&'a str> {
    v.get(k).and_then(JsonValue::as_str)
}
fn req_str<'a>(v: &'a JsonValue, k: &str) -> Result<&'a str, CryptoError> {
    opt_str(v, k).ok_or_else(|| cerr(format!("missing '{k}'")))
}
fn req_u64(v: &JsonValue, k: &str) -> Result<u64, CryptoError> {
    v.get(k)
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| cerr(format!("missing '{k}'")))
}

pub fn z32_encode(data: &[u8]) -> String {
    let (mut out, mut buf, mut bits) = (
        String::with_capacity((data.len() * 8).div_ceil(5)),
        0u32,
        0u32,
    );
    for &b in data {
        buf = (buf << 8) | u32::from(b);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(Z32[((buf >> bits) & 0x1F) as usize] as char);
        }
    }
    if bits > 0 {
        out.push(Z32[((buf << (5 - bits)) & 0x1F) as usize] as char);
    }
    out
}

pub fn z32_decode(text: &str, expected_bytes: usize) -> Result<Vec<u8>, CryptoError> {
    ensure(
        text.len() == (expected_bytes * 8).div_ceil(5),
        "invalid z32 length",
    )?;
    let (mut out, mut buf, mut bits) = (Vec::with_capacity(expected_bytes), 0u32, 0u32);
    for b in text.bytes() {
        let idx = Z32
            .iter()
            .position(|&c| c == b)
            .ok_or_else(|| cerr("invalid z32 char"))?;
        buf = (buf << 5) | (idx as u32);
        bits += 5;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    ensure(
        (bits == 0 || (buf & ((1u32 << bits) - 1)) == 0) && out.len() == expected_bytes,
        "invalid z32 pad",
    )?;
    Ok(out)
}

pub fn derive_paykit_app_id(app_signing_pubkey: &[u8; 32]) -> String {
    z32_encode(&blake3::hash(app_signing_pubkey).as_bytes()[..16])
}

pub fn crockford_decode_timestamp_id(ts_id: &str) -> Result<u64, CryptoError> {
    ensure(ts_id.len() == 13, "TimestampId must be 13 chars")?;
    let mut val = 0u128;
    for b in ts_id.bytes() {
        let idx = CROCK
            .iter()
            .position(|&c| c == b)
            .ok_or_else(|| cerr("invalid Crockford char"))?;
        val = (val << 5) | (idx as u128);
    }
    ensure((val & 1) == 0, "non-zero dangling bit in TimestampId")?;
    u64::try_from(val >> 1).map_err(|_| cerr("TimestampId overflows u64"))
}

pub fn decode_canonical_ed25519_sig(sig_str: &str) -> Result<[u8; 64], CryptoError> {
    let b = sig_str.as_bytes();
    ensure(
        b.len() == 86 && CANONICAL_SIG_LAST.contains(&b[85]),
        "non-canonical Base64url sig",
    )?;
    let dec = URL_SAFE_NO_PAD
        .decode(sig_str)
        .map_err(|e| cerr(e.to_string()))?;
    ensure(
        dec.len() == 64 && URL_SAFE_NO_PAD.encode(&dec) == sig_str,
        "Base64url round-trip failed",
    )?;
    dec.try_into().map_err(|_| cerr("invalid signature length"))
}

fn has_canonical_y(pt: &[u8; 32]) -> bool {
    !((pt[31] & 0x7F) == 0x7F && pt[1..31].iter().all(|&b| b == 0xFF) && pt[0] >= 0xED)
}

/// Strict RFC 8032 Ed25519 verification rejecting `y >= p`, small-order `A`/`R`, and `S >= L`.
pub fn ed25519_verify_strict(pk: &[u8; 32], sig: &[u8; 64], msg: &[u8]) -> Result<(), CryptoError> {
    let r: [u8; 32] = sig[..32].try_into().unwrap();
    ensure(
        has_canonical_y(pk) && has_canonical_y(&r),
        "non-canonical Ed25519 point y >= p",
    )?;
    let vk = VerifyingKey::from_bytes(pk).map_err(|e| cerr(e.to_string()))?;
    vk.verify_strict(msg, &Signature::from_bytes(sig))
        .map_err(|e| cerr(e.to_string()))
}

pub(crate) fn verify_domain_sig(
    signer_z32: &str,
    sig: &[u8; 64],
    domain: &[u8],
    body: &[u8],
) -> Result<(), CryptoError> {
    let pk: [u8; 32] = z32_decode(signer_z32, 32)?
        .try_into()
        .map_err(|_| cerr("bad pubkey"))?;
    let mut pre = Vec::with_capacity(domain.len() + body.len());
    pre.extend_from_slice(domain);
    pre.extend_from_slice(body);
    ed25519_verify_strict(&pk, sig, &pre)
}

pub(crate) fn check_compact_sig(
    sig_obj: &JsonValue,
    expected_signer: &str,
) -> Result<[u8; 64], CryptoError> {
    let entries = sig_obj
        .as_object()
        .ok_or_else(|| cerr("signature must be object"))?;
    let ok = entries.len() == 4
        && opt_str(sig_obj, "alg") == Some("Ed25519")
        && opt_str(sig_obj, "canonicalization") == Some("JCS-RFC8785")
        && opt_str(sig_obj, "signer") == Some(expected_signer);
    ensure(ok, "signature metadata or signer mismatch")?;
    decode_canonical_ed25519_sig(req_str(sig_obj, "sig")?)
}

pub fn record_canonical_blake3(record: &JsonValue) -> Result<String, CryptoError> {
    Ok(
        blake3::hash(&canonicalize_jcs(record).map_err(|e| cerr(e.0))?)
            .to_hex()
            .to_string(),
    )
}

fn record_uri(record: &JsonValue) -> Result<String, CryptoError> {
    Ok(format!(
        "pubky://{}{}",
        req_str(record, "author_pubkey")?,
        req_str(req_val(record, "signature")?, "canonical_storage_path")?
    ))
}

const RECORD_SIG_KEYS: &[&str] = &[
    "alg",
    "signer",
    "canonicalization",
    "canonical_storage_path",
    "payload_blake3",
    "sig",
];

pub fn verify_public_record_signature(
    rec: &JsonValue,
    fetched_uri: Option<&str>,
    now: Option<u64>,
) -> Result<String, CryptoError> {
    assert_ijson_safe_integers(rec).map_err(|e| cerr(e.0))?;
    let sig = req_val(rec, "signature")?;
    let sig_entries = sig
        .as_object()
        .ok_or_else(|| cerr("signature must be object"))?;
    let sig_closed = sig_entries.len() == RECORD_SIG_KEYS.len()
        && RECORD_SIG_KEYS
            .iter()
            .all(|k| sig_entries.iter().any(|(ek, _)| ek == k));
    ensure(sig_closed, "signature failed closed-world 6-key check")?;
    let meta =
        req_str(sig, "alg")? == "Ed25519" && req_str(sig, "canonicalization")? == "JCS-RFC8785";
    ensure(meta, "bad sig alg/jcs")?;
    let author = req_str(rec, "author_pubkey")?;
    let signer = req_str(sig, "signer")?;
    let path = req_str(sig, "canonical_storage_path")?;
    ensure(signer == author, "signature.signer != author_pubkey")?;
    let uri_ok = fetched_uri.is_none_or(|u| u == format!("pubky://{author}{path}"));
    ensure(uri_ok, "fetched_uri mismatch")?;

    let parsed = parse_canonical_storage_path(path).map_err(|e| cerr(e.0))?;
    ensure(
        opt_str(rec, "schema_version") == Some(parsed.schema_version),
        "schema mismatch",
    )?;
    for (k, v) in &parsed.params {
        ensure(opt_str(rec, k) == Some(v.as_str()), "path param != body")?;
    }

    let created = req_u64(rec, "created_at")?;
    ensure(
        (MIN_TIMESTAMP_MICROS..=MAX_SAFE_TIMESTAMP_MICROS).contains(&created),
        "created_at out of valid UnixMicros range",
    )?;
    if let Some(upd) = rec
        .get("updated_at")
        .filter(|v| !matches!(v, JsonValue::Null))
    {
        let u = some_c(upd.as_u64(), "updated_at not u64")?;
        ensure(
            u >= created && u <= MAX_SAFE_TIMESTAMP_MICROS,
            "updated_at out of range",
        )?;
    }
    let eff_now = now.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_micros()).unwrap_or(u64::MAX))
    });
    ensure(
        created <= eff_now.saturating_add(MAX_FUTURE_SKEW_MICROS),
        "created_at > now + 2h",
    )?;

    if let Some(sb) = parsed.params.get("step_bucket") {
        let st_v = rec.get("global_step").or_else(|| rec.get("target_step"));
        let st = some_c(st_v.and_then(JsonValue::as_u64), "missing step")?;
        ensure(
            step_bucket(st).map_err(|e| cerr(e.0))? == *sb,
            "step_bucket mismatch",
        )?;
    }
    if let Some(db) = parsed.params.get("day_bucket") {
        ensure(day_bucket(created) == *db, "day_bucket mismatch")?;
    }
    let tid_key = match parsed.schema_version {
        "common-knowledge.experiment.v1" => Some("experiment_id"),
        "common-knowledge.checkpoint.v1" => Some("checkpoint_id"),
        "common-knowledge.contribution.v1"
        | "common-knowledge.attestation.v1"
        | "common-knowledge.fork.v1" => Some("timestamp_id"),
        "common-knowledge.key-rotation.v1.1" => Some("rotation_id"),
        "common-knowledge.key-delegation.v1.1" => Some("delegation_id"),
        _ => None,
    };
    if let Some(tk) = tid_key {
        let tid = crockford_decode_timestamp_id(req_str(rec, tk)?)?;
        ensure(tid == created, "TimestampId != created_at")?;
    }

    let body = some_c(rec.without_key("signature"), "record must be object")?;
    let jcs = canonicalize_jcs(&body).map_err(|e| cerr(e.0))?;
    let pb3 = blake3::hash(&jcs).to_hex();
    ensure(
        req_str(sig, "payload_blake3")? == pb3.as_str(),
        "payload_blake3 mismatch",
    )?;

    let mut payload = Vec::with_capacity(path.len() + 1 + jcs.len());
    payload.extend_from_slice(path.as_bytes());
    payload.push(0);
    payload.extend_from_slice(&jcs);
    let sig_b = decode_canonical_ed25519_sig(req_str(sig, "sig")?)?;
    verify_domain_sig(signer, &sig_b, RECORD_SIG_DOMAIN, &payload)?;
    record_canonical_blake3(rec)
}

pub fn verify_fetched_public_record(
    record: &JsonValue,
    fetched_uri: &str,
    now_unix_us: Option<u64>,
) -> Result<String, CryptoError> {
    ensure(!fetched_uri.is_empty(), "fetched_uri is required")?;
    verify_public_record_signature(record, Some(fetched_uri), now_unix_us)
}

pub fn verify_fetched_public_record_bytes(
    raw: &[u8],
    fetched_uri: &str,
    now_unix_us: Option<u64>,
) -> Result<String, CryptoError> {
    let record = parse_strict_ijson_safe(raw).map_err(|e| cerr(e.0))?;
    verify_fetched_public_record(&record, fetched_uri, now_unix_us)
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExperimentBinding<'a> {
    Untrained,
    Trained {
        experiment_uri: &'a str,
        experiment_record_blake3: &'a str,
    },
}

pub fn extract_experiment_binding(val: &JsonValue) -> Result<ExperimentBinding<'_>, CryptoError> {
    let opt_typed_str = |key: &str| -> Result<Option<&str>, CryptoError> {
        match val.get(key) {
            None | Some(JsonValue::Null) => Ok(None),
            Some(JsonValue::String(s)) if !s.is_empty() => Ok(Some(s.as_str())),
            _ => Err(cerr(format!("{key} must be a non-empty string or null"))),
        }
    };
    match (
        opt_typed_str("experiment_uri")?,
        opt_typed_str("experiment_record_blake3")?,
    ) {
        (None, None) => Ok(ExperimentBinding::Untrained),
        (Some(experiment_uri), Some(experiment_record_blake3)) => {
            ensure(
                is_hex64(experiment_record_blake3),
                "experiment_record_blake3 must be 64-char lowercase hex",
            )?;
            Ok(ExperimentBinding::Trained {
                experiment_uri,
                experiment_record_blake3,
            })
        }
        _ => Err(cerr(
            "experiment_uri and experiment_record_blake3 must both be present or both absent",
        )),
    }
}

pub fn verify_publisher_delegation(
    del: &JsonValue,
    expected_coord: &str,
    record: &JsonValue,
    required_role: &str,
) -> Result<(), CryptoError> {
    assert_ijson_safe_integers(del).map_err(|e| cerr(e.0))?;
    assert_ijson_safe_integers(record).map_err(|e| cerr(e.0))?;
    let entries = del
        .as_object()
        .ok_or_else(|| cerr("delegation must be object"))?;
    let schema_ok = entries.len() == DELEGATION_KEYS.len()
        && DELEGATION_KEYS
            .iter()
            .all(|k| entries.iter().any(|(ek, _)| ek == k))
        && req_str(del, "schema_version")? == "common-knowledge.delegation.v1"
        && is_valid_timestamp_id(req_str(del, "delegation_id")?);
    ensure(
        schema_ok,
        "PublisherDelegation failed closed-world schema check",
    )?;

    let del_exp = extract_experiment_binding(del)?;
    let rec_exp = extract_experiment_binding(record)?;
    let bound = req_str(del, "coordinator_pubkey")? == expected_coord
        && req_str(del, "delegate_pubkey")? == req_str(record, "author_pubkey")?
        && req_str(del, "project_uri")? == req_str(record, "project_uri")?
        && req_str(del, "project_record_blake3")? == req_str(record, "project_record_blake3")?
        && del_exp == rec_exp;
    ensure(bound, "PublisherDelegation binding mismatch")?;

    let roles = req_val(del, "allowed_roles")?
        .as_array()
        .ok_or_else(|| cerr("missing allowed_roles"))?;
    let mut rset = HashSet::new();
    for r in roles {
        let s = r.as_str().ok_or_else(|| cerr("role must be string"))?;
        ensure(
            (s == "checkpoint" || s == "release") && rset.insert(s),
            "invalid allowed_roles",
        )?;
    }
    ensure(
        rset.contains(required_role),
        "delegation missing required role",
    )?;

    let (created, nb, exp) = (
        req_u64(record, "created_at")?,
        req_u64(del, "not_before")?,
        req_u64(del, "expires_at")?,
    );
    ensure(
        nb <= exp && created >= nb && created <= exp,
        "created_at outside delegation window",
    )?;

    let sig_arr = check_compact_sig(req_val(del, "coordinator_signature")?, expected_coord)?;
    let jcs = canonicalize_jcs(&del.without_key("coordinator_signature").unwrap())
        .map_err(|e| cerr(e.0))?;
    verify_domain_sig(expected_coord, &sig_arr, DELEGATION_SIG_DOMAIN, &jcs)
}

#[derive(Default, Clone, Copy)]
pub struct ParentAuthContext<'a> {
    pub project: Option<&'a JsonValue>,
    pub experiment: Option<&'a JsonValue>,
    pub delegation: Option<&'a JsonValue>,
    pub release: Option<&'a JsonValue>,
    pub release_project: Option<&'a JsonValue>,
    pub release_experiment: Option<&'a JsonValue>,
    pub release_delegation: Option<&'a JsonValue>,
    pub release_checkpoint: Option<&'a JsonValue>,
    pub key_graph: Option<&'a crate::key_lifecycle::KeyAuthorityGraph>,
}

fn is_direct_or_rotated(
    rec: &JsonValue,
    principal: &str,
    kg: Option<&crate::key_lifecycle::KeyAuthorityGraph>,
) -> Result<bool, CryptoError> {
    if let Some(g) = kg {
        Ok(matches!(
            g.resolve_record_authority(rec, Some(principal))
                .map(|r| r.mode),
            Ok(crate::key_lifecycle::AuthorityMode::Direct
                | crate::key_lifecycle::AuthorityMode::Rotated)
        ))
    } else {
        Ok(req_str(rec, "author_pubkey")? == principal)
    }
}

fn verify_proj_binding(
    rec: &JsonValue,
    proj: &JsonValue,
    now_unix_us: Option<u64>,
) -> Result<(String, String, String), CryptoError> {
    ensure(
        req_str(proj, "schema_version")? == "common-knowledge.project.v1",
        "ProjectRecord required",
    )?;
    let (b3, uri) = (
        verify_public_record_signature(proj, None, now_unix_us)?,
        record_uri(proj)?,
    );
    ensure(
        req_str(rec, "project_uri")? == uri && req_str(rec, "project_record_blake3")? == b3,
        "project mismatch",
    )?;
    Ok((uri, b3, req_str(proj, "author_pubkey")?.to_owned()))
}

fn verify_exp_binding(
    rec: &JsonValue,
    proj_uri: &str,
    proj_b3: &str,
    proj_author: &str,
    exp_opt: Option<&JsonValue>,
    now_unix_us: Option<u64>,
    kg: Option<&crate::key_lifecycle::KeyAuthorityGraph>,
) -> Result<String, CryptoError> {
    let ExperimentBinding::Trained {
        experiment_uri,
        experiment_record_blake3,
    } = extract_experiment_binding(rec)?
    else {
        return Err(cerr("trained experiment_uri binding required"));
    };
    let exp = exp_opt.ok_or_else(|| cerr("ExperimentRecord required (fail-closed)"))?;
    ensure(
        req_str(exp, "schema_version")? == "common-knowledge.experiment.v1",
        "ExperimentRecord schema invalid",
    )?;
    let (eb3, euri) = (
        verify_public_record_signature(exp, None, now_unix_us)?,
        record_uri(exp)?,
    );
    let ok = is_direct_or_rotated(exp, proj_author, kg)?
        && req_str(exp, "project_uri")? == proj_uri
        && req_str(exp, "project_record_blake3")? == proj_b3
        && experiment_uri == euri
        && experiment_record_blake3 == eb3;
    ensure(ok, "ExperimentRecord binding mismatch")?;
    Ok(req_str(exp, "coordinator_pubkey")?.to_owned())
}

fn verify_checkpoint_signer(
    ckpt: &JsonValue,
    coord: &str,
    explicit_del: Option<&JsonValue>,
    kg: Option<&crate::key_lifecycle::KeyAuthorityGraph>,
) -> Result<(), CryptoError> {
    let embedded = ckpt
        .get("publisher_delegation")
        .filter(|v| !matches!(v, JsonValue::Null));
    let deleg = match (explicit_del, embedded) {
        (Some(ed), Some(em)) => {
            ensure(em == ed, "parent_delegation disagrees with embedded")?;
            Some(ed)
        }
        (Some(ed), None) => Some(ed),
        (None, em) => em,
    };
    match (is_direct_or_rotated(ckpt, coord, kg)?, deleg) {
        (true, None) => Ok(()),
        (_, Some(d)) => verify_publisher_delegation(d, coord, ckpt, "checkpoint"),
        _ => Err(cerr("unauthorized CheckpointManifest publisher")),
    }
}

pub fn verify_publisher_authorization(
    rec: &JsonValue,
    proj: &JsonValue,
    exp: Option<&JsonValue>,
    par_ckpt: Option<&JsonValue>,
    allow_fork: bool,
    now: Option<u64>,
    pctx: ParentAuthContext<'_>,
) -> Result<(), CryptoError> {
    verify_auth_inner(rec, proj, exp, par_ckpt, allow_fork, now, pctx, None, 0)
}

#[allow(clippy::too_many_arguments)]
fn verify_auth_inner(
    rec: &JsonValue,
    proj: &JsonValue,
    exp: Option<&JsonValue>,
    par_ckpt: Option<&JsonValue>,
    allow_fork: bool,
    now: Option<u64>,
    pctx: ParentAuthContext<'_>,
    explicit_del: Option<&JsonValue>,
    depth: usize,
) -> Result<(), CryptoError> {
    ensure(depth <= 8, "parent_release lineage depth exceeded")?;
    verify_public_record_signature(rec, None, now)?;
    let (p_uri, p_b3, p_auth) = verify_proj_binding(rec, proj, now)?;
    let kg = pctx.key_graph;
    let nn = |k: &str| rec.get(k).filter(|x| !matches!(x, JsonValue::Null));
    let emb_del = nn("publisher_delegation");
    if let (Some(ed), Some(em)) = (explicit_del, emb_del) {
        ensure(em == ed, "explicit delegation mismatch")?;
    }
    let del = explicit_del.or(emb_del);

    match req_str(rec, "schema_version")? {
        "common-knowledge.checkpoint.v1" => {
            let coord = verify_exp_binding(rec, &p_uri, &p_b3, &p_auth, exp, now, kg)?;
            verify_checkpoint_signer(rec, &coord, explicit_del, kg)?;
            let seq = req_u64(rec, "checkpoint_seq")?;
            let step = req_u64(rec, "global_step")?;
            let pu_v = nn("parent_checkpoint_uri");
            let pb_v = nn("parent_checkpoint_blake3");
            let pm_v = nn("parent_bundle_merkle_blake3");
            if seq == 0 {
                let g = step == 0 && pu_v.is_none() && pb_v.is_none() && pm_v.is_none();
                ensure(g && par_ckpt.is_none(), "invalid genesis checkpoint")?;
                return Ok(());
            }
            let par = some_c(par_ckpt, "parent_checkpoint required")?;
            let sv_ok = req_str(par, "schema_version")? == "common-knowledge.checkpoint.v1";
            ensure(sv_ok, "bad parent_checkpoint")?;
            let ab3 = verify_public_record_signature(par, None, now)?;
            let auri = record_uri(par)?;
            let u_ok = pu_v.and_then(JsonValue::as_str) == Some(auri.as_str());
            let b_ok = pb_v.and_then(JsonValue::as_str) == Some(ab3.as_str());
            ensure(u_ok && b_ok, "parent URI/b3 mismatch")?;
            let pm_s = some_c(pm_v.and_then(JsonValue::as_str), "missing parent merkle")?;
            ensure(
                opt_str(par, "bundle_merkle_blake3") == Some(pm_s),
                "merkle mismatch",
            )?;
            let ps = req_u64(par, "checkpoint_seq")?;
            let pst = req_u64(par, "global_step")?;
            let same = par.get("project_uri") == rec.get("project_uri")
                && par.get("experiment_uri") == rec.get("experiment_uri");
            if same {
                let (u, b, pa) = verify_proj_binding(par, proj, now)?;
                let pc = verify_exp_binding(par, &u, &b, &pa, exp, now, kg)?;
                verify_checkpoint_signer(par, &pc, pctx.delegation, kg)?;
                ensure(
                    ps.checked_add(1) == Some(seq) && step > pst,
                    "bad monotonicity",
                )
            } else if allow_fork {
                ensure(
                    par.get("project_uri") != rec.get("project_uri"),
                    "same project",
                )?;
                let pp = some_c(pctx.project, "fork anchor requires parent_project")?;
                let (u, b, pa) = verify_proj_binding(par, pp, now)?;
                let pc = verify_exp_binding(par, &u, &b, &pa, pctx.experiment, now, kg)?;
                verify_checkpoint_signer(par, &pc, pctx.delegation, kg)?;
                ensure(seq == 1 && step >= pst, "invalid fork anchor lineage")
            } else {
                Err(cerr(
                    "parent_checkpoint belongs to different project/experiment",
                ))
            }
        }
        "common-knowledge.release.v1" => {
            let pru = nn("parent_release_uri");
            let prb = nn("parent_release_blake3");
            let prs = nn("parent_artifact_sha256");
            if let Some(u) = pru.and_then(JsonValue::as_str) {
                let b3 = some_c(prb.and_then(JsonValue::as_str), "parent_release_blake3")?;
                let sha = some_c(prs.and_then(JsonValue::as_str), "parent_artifact_sha256")?;
                let pr = some_c(pctx.release, "parent_release required")?;
                let ok_sv = req_str(pr, "schema_version")? == "common-knowledge.release.v1";
                ensure(ok_sv, "bad parent_release")?;
                let ab3 = verify_public_record_signature(pr, None, now)?;
                let auri = record_uri(pr)?;
                let arts = some_c(
                    pr.get("artifacts").and_then(JsonValue::as_array),
                    "bad arts",
                )?;
                let has = arts.iter().all(|x| opt_str(x, "sha256").is_some())
                    && arts.iter().any(|x| opt_str(x, "sha256") == Some(sha));
                ensure(u == auri && b3 == ab3 && has, "parent_release mismatch")?;
                let same_p = opt_str(pr, "project_uri") == Some(p_uri.as_str());
                let pr_proj = some_c(
                    pctx.release_project.or(same_p.then_some(proj)),
                    "no pr_proj",
                )?;
                let same_e =
                    |e: &&JsonValue| record_uri(e).ok().as_deref() == opt_str(pr, "experiment_uri");
                let pr_exp = pctx.release_experiment.or_else(|| exp.filter(same_e));
                let rctx = ParentAuthContext {
                    key_graph: kg,
                    ..Default::default()
                };
                let (rc, rd) = (pctx.release_checkpoint, pctx.release_delegation);
                verify_auth_inner(pr, pr_proj, pr_exp, rc, false, now, rctx, rd, depth + 1)?;
            } else {
                let ok = pru.is_none() && prb.is_none() && prs.is_none() && pctx.release.is_none();
                ensure(ok, "orphaned parent_release fields")?;
            }
            match extract_experiment_binding(rec)? {
                ExperimentBinding::Trained { .. } => {
                    let coord = verify_exp_binding(rec, &p_uri, &p_b3, &p_auth, exp, now, kg)?;
                    let direct = is_direct_or_rotated(rec, &p_auth, kg)?
                        || is_direct_or_rotated(rec, &coord, kg)?;
                    match (direct, del) {
                        (true, None) => Ok(()),
                        (_, Some(d)) => verify_publisher_delegation(d, &coord, rec, "release"),
                        _ => Err(cerr("unauthorized trained ReleaseRecord publisher")),
                    }
                }
                ExperimentBinding::Untrained => {
                    match (is_direct_or_rotated(rec, &p_auth, kg)?, del) {
                        (true, None) => Ok(()),
                        (_, Some(d)) => verify_publisher_delegation(d, &p_auth, rec, "release"),
                        _ => Err(cerr("unauthorized untrained ReleaseRecord publisher")),
                    }
                }
            }
        }
        _ => Err(cerr("unsupported schema for publisher authorization")),
    }
}

pub fn verify_metadata_torrent_descriptor(
    desc: &JsonValue,
    authorized: &HashSet<&str>,
) -> Result<(), CryptoError> {
    assert_ijson_safe_integers(desc).map_err(|e| cerr(e.0))?;
    let pub_key = req_str(desc, "publisher_pubkey")?;
    ensure(authorized.contains(pub_key), "unauthorized MTD publisher")?;
    let recs = desc
        .get("records")
        .and_then(JsonValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| cerr("empty MTD"))?;
    let mut prev: Option<&[u8]> = None;
    for entry in recs {
        let p = req_str(entry, "canonical_storage_path")?.as_bytes();
        ensure(
            prev.is_none_or(|pr| p > pr),
            "MTD paths not ascending unique",
        )?;
        prev = Some(p);
    }
    let mut sh = Sha256::new();
    sh.update(b"common-knowledge-project-dht-v1\0");
    sh.update(req_str(desc, "project_uri")?.as_bytes());
    let hex_t = hex::encode(&sh.finalize()[..20]);
    ensure(
        req_str(desc, "project_dht_topic_hex")? == hex_t,
        "MTD topic mismatch",
    )?;
    let sig_arr = check_compact_sig(req_val(desc, "publisher_signature")?, pub_key)?;
    let body = desc.without_key("publisher_signature").unwrap();
    let jcs = canonicalize_jcs(&body).map_err(|e| cerr(e.0))?;
    verify_domain_sig(pub_key, &sig_arr, METADATA_TORRENT_SIG_DOMAIN, &jcs)
}

pub fn verify_mirror_challenge_proof(rec: &JsonValue) -> Result<(), CryptoError> {
    assert_ijson_safe_integers(rec).map_err(|e| cerr(e.0))?;
    let sv_ok = req_str(rec, "schema_version")? == "common-knowledge.contribution.v1";
    ensure(
        sv_ok && req_str(rec, "kind")? == "mirror_receipt",
        "not mirror_receipt",
    )?;
    let proof = req_val(rec, "bep52_challenge_proof")?;
    let ch = req_str(proof, "challenger_pubkey")?;
    let diff = req_str(rec, "author_pubkey")? != ch && req_str(rec, "mirror_operator")? != ch;
    ensure(diff, "self-challenged mirror_receipt")?;
    let pt = req_str(proof, "target_record_blake3")?;
    ensure(
        pt == req_str(rec, "target_record_blake3")?,
        "target_record_blake3 mismatch",
    )?;
    let (iss, exp, cre) = (
        req_u64(proof, "issued_at")?,
        req_u64(proof, "expires_at")?,
        req_u64(rec, "created_at")?,
    );
    let win = exp > iss && exp - iss <= 3_600_000_000 && cre >= iss && cre <= exp;
    ensure(win, "invalid challenge window")?;
    let js = |s: &str| JsonValue::String(s.to_owned());
    let obj = JsonValue::Object(vec![
        ("challenger_pubkey".into(), js(ch)),
        (
            "challenge_nonce".into(),
            js(req_str(proof, "challenge_nonce")?),
        ),
        ("target_record_blake3".into(), js(pt)),
        ("endpoint_uri".into(), js(req_str(proof, "endpoint_uri")?)),
        ("issued_at".into(), JsonValue::Uint(iss)),
        ("expires_at".into(), JsonValue::Uint(exp)),
    ]);
    let sig_arr = check_compact_sig(req_val(proof, "challenger_signature")?, ch)?;
    let jcs = canonicalize_jcs(&obj).map_err(|e| cerr(e.0))?;
    verify_domain_sig(ch, &sig_arr, MIRROR_CHALLENGE_SIG_DOMAIN, &jcs)
}
