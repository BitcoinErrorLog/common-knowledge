// SPDX-License-Identifier: Apache-2.0

//! Strict RFC 8032 Ed25519 verification (`y < p` + `ed25519-dalek::verify_strict`),
//! z-base-32, fetched-URI binding, context-bound publisher authorization, and record verifiers.

use std::collections::HashSet;
use std::fmt;

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use ed25519_dalek::{Signature, VerifyingKey};
use sha2::{Digest, Sha256};

use crate::jcs::{canonicalize_jcs, JsonValue};
use crate::paths::{day_bucket, is_valid_timestamp_id, parse_canonical_storage_path, step_bucket};
use crate::{
    DELEGATION_SIG_DOMAIN, METADATA_TORRENT_SIG_DOMAIN, MIRROR_CHALLENGE_SIG_DOMAIN,
    RECORD_SIG_DOMAIN,
};

const Z32: &[u8; 32] = b"ybndrfg8ejkmcpqxot1uwisza345h769";
const CROCK: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const CANONICAL_SIG_LAST: &[u8] = b"AEIMQUYcgkosw048";
pub const MIN_TIMESTAMP_MICROS: u64 = 1_727_740_800_000_000;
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
fn req_str<'a>(v: &'a JsonValue, k: &str) -> Result<&'a str, CryptoError> {
    v.get(k)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| cerr(format!("missing '{k}'")))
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

fn verify_domain_sig(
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

fn check_compact_sig(sig_obj: &JsonValue, expected_signer: &str) -> Result<[u8; 64], CryptoError> {
    let entries = sig_obj
        .as_object()
        .ok_or_else(|| cerr("signature must be object"))?;
    let ok = entries.len() == 4
        && sig_obj.get("alg").and_then(JsonValue::as_str) == Some("Ed25519")
        && sig_obj.get("canonicalization").and_then(JsonValue::as_str) == Some("JCS-RFC8785")
        && sig_obj.get("signer").and_then(JsonValue::as_str) == Some(expected_signer);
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
    let sig = record
        .get("signature")
        .ok_or_else(|| cerr("missing signature"))?;
    Ok(format!(
        "pubky://{}{}",
        req_str(record, "author_pubkey")?,
        req_str(sig, "canonical_storage_path")?
    ))
}

pub fn verify_public_record_signature(
    record: &JsonValue,
    fetched_uri: Option<&str>,
    now_unix_us: Option<u64>,
) -> Result<String, CryptoError> {
    let sig = record
        .get("signature")
        .ok_or_else(|| cerr("missing signature"))?;
    ensure(
        req_str(sig, "alg")? == "Ed25519" && req_str(sig, "canonicalization")? == "JCS-RFC8785",
        "bad sig alg/jcs",
    )?;
    let (author, signer, path) = (
        req_str(record, "author_pubkey")?,
        req_str(sig, "signer")?,
        req_str(sig, "canonical_storage_path")?,
    );
    ensure(signer == author, "signature.signer != author_pubkey")?;
    ensure(
        fetched_uri.is_none_or(|u| u == format!("pubky://{author}{path}")),
        "fetched_uri mismatch",
    )?;

    let parsed = parse_canonical_storage_path(path).map_err(|e| cerr(e.0))?;
    ensure(
        record.get("schema_version").and_then(JsonValue::as_str) == Some(parsed.schema_version),
        "path schema mismatch",
    )?;
    for (k, v) in &parsed.params {
        ensure(
            record.get(k).and_then(JsonValue::as_str) == Some(v.as_str()),
            "path param != body",
        )?;
    }

    let created = req_u64(record, "created_at")?;
    ensure(created >= MIN_TIMESTAMP_MICROS, "created_at below minimum")?;
    if let Some(upd) = record
        .get("updated_at")
        .filter(|v| !matches!(v, JsonValue::Null))
    {
        ensure(
            upd.as_u64().ok_or_else(|| cerr("updated_at not u64"))? >= created,
            "updated_at < created_at",
        )?;
    }
    ensure(
        now_unix_us.is_none_or(|now| created <= now.saturating_add(MAX_FUTURE_SKEW_MICROS)),
        "created_at > now + 2h",
    )?;

    if let Some(sb) = parsed.params.get("step_bucket") {
        let st = record
            .get("global_step")
            .or_else(|| record.get("target_step"))
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| cerr("missing step"))?;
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
        _ => None,
    };
    if let Some(tk) = tid_key {
        ensure(
            crockford_decode_timestamp_id(req_str(record, tk)?)? == created,
            "TimestampId != created_at",
        )?;
    }

    let body = record
        .without_key("signature")
        .ok_or_else(|| cerr("record must be object"))?;
    let jcs = canonicalize_jcs(&body).map_err(|e| cerr(e.0))?;
    ensure(
        req_str(sig, "payload_blake3")? == blake3::hash(&jcs).to_hex().as_str(),
        "payload_blake3 mismatch",
    )?;

    let mut payload = Vec::with_capacity(path.len() + 1 + jcs.len());
    payload.extend_from_slice(path.as_bytes());
    payload.push(0);
    payload.extend_from_slice(&jcs);
    verify_domain_sig(
        signer,
        &decode_canonical_ed25519_sig(req_str(sig, "sig")?)?,
        RECORD_SIG_DOMAIN,
        &payload,
    )?;
    record_canonical_blake3(record)
}

pub fn verify_fetched_public_record(
    record: &JsonValue,
    fetched_uri: &str,
    now_unix_us: Option<u64>,
) -> Result<String, CryptoError> {
    ensure(!fetched_uri.is_empty(), "fetched_uri is required")?;
    verify_public_record_signature(record, Some(fetched_uri), now_unix_us)
}

pub fn verify_publisher_delegation(
    del: &JsonValue,
    expected_coord: &str,
    record: &JsonValue,
    required_role: &str,
) -> Result<(), CryptoError> {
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

    let bound = req_str(del, "coordinator_pubkey")? == expected_coord
        && del.get("delegate_pubkey") == record.get("author_pubkey")
        && del.get("project_uri") == record.get("project_uri")
        && del.get("project_record_blake3") == record.get("project_record_blake3")
        && del.get("experiment_uri") == record.get("experiment_uri")
        && del.get("experiment_record_blake3") == record.get("experiment_record_blake3");
    ensure(bound, "PublisherDelegation binding mismatch")?;

    let roles = del
        .get("allowed_roles")
        .and_then(JsonValue::as_array)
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

    let csig = del
        .get("coordinator_signature")
        .ok_or_else(|| cerr("missing coordinator_signature"))?;
    let sig_arr = check_compact_sig(csig, expected_coord)?;
    let jcs = canonicalize_jcs(&del.without_key("coordinator_signature").unwrap())
        .map_err(|e| cerr(e.0))?;
    verify_domain_sig(expected_coord, &sig_arr, DELEGATION_SIG_DOMAIN, &jcs)
}

pub fn verify_publisher_authorization(
    record: &JsonValue,
    project: &JsonValue,
    experiment: Option<&JsonValue>,
    parent_checkpoint: Option<&JsonValue>,
    allow_cross_project_fork_anchor: bool,
    now_unix_us: Option<u64>,
) -> Result<(), CryptoError> {
    verify_public_record_signature(record, None, now_unix_us)?;
    ensure(
        req_str(project, "schema_version")? == "common-knowledge.project.v1",
        "ProjectRecord required",
    )?;
    let (proj_b3, proj_uri) = (
        verify_public_record_signature(project, None, now_unix_us)?,
        record_uri(project)?,
    );
    ensure(
        req_str(record, "project_uri")? == proj_uri
            && req_str(record, "project_record_blake3")? == proj_b3,
        "project context mismatch",
    )?;

    let verify_exp = |exp_opt: Option<&JsonValue>| -> Result<String, CryptoError> {
        let exp = exp_opt.ok_or_else(|| cerr("ExperimentRecord required (fail-closed)"))?;
        ensure(
            req_str(exp, "schema_version")? == "common-knowledge.experiment.v1",
            "ExperimentRecord schema invalid",
        )?;
        let (exp_b3, exp_uri) = (
            verify_public_record_signature(exp, None, now_unix_us)?,
            record_uri(exp)?,
        );
        let ok = req_str(exp, "project_uri")? == proj_uri
            && req_str(exp, "project_record_blake3")? == proj_b3
            && req_str(record, "experiment_uri")? == exp_uri
            && req_str(record, "experiment_record_blake3")? == exp_b3;
        ensure(ok, "ExperimentRecord binding mismatch")?;
        Ok(req_str(exp, "coordinator_pubkey")?.to_owned())
    };

    let author = req_str(record, "author_pubkey")?;
    let del = record
        .get("publisher_delegation")
        .filter(|v| !matches!(v, JsonValue::Null));

    match req_str(record, "schema_version")? {
        "common-knowledge.checkpoint.v1" => {
            let coord = verify_exp(experiment)?;
            match (author == coord.as_str(), del) {
                (true, None) => {}
                (_, Some(d)) => verify_publisher_delegation(d, &coord, record, "checkpoint")?,
                _ => return Err(cerr("unauthorized CheckpointManifest publisher")),
            }
            let (seq, step) = (
                req_u64(record, "checkpoint_seq")?,
                req_u64(record, "global_step")?,
            );
            let p_uri = record
                .get("parent_checkpoint_uri")
                .and_then(JsonValue::as_str);
            let p_b3 = record
                .get("parent_checkpoint_blake3")
                .and_then(JsonValue::as_str);
            let p_m = record
                .get("parent_bundle_merkle_blake3")
                .and_then(JsonValue::as_str);
            if seq == 0 {
                ensure(
                    step == 0
                        && p_uri.is_none()
                        && p_b3.is_none()
                        && p_m.is_none()
                        && parent_checkpoint.is_none(),
                    "invalid genesis checkpoint",
                )?;
                return Ok(());
            }
            let par =
                parent_checkpoint.ok_or_else(|| cerr("parent_checkpoint required for seq > 0"))?;
            ensure(
                req_str(par, "schema_version")? == "common-knowledge.checkpoint.v1",
                "invalid parent_checkpoint",
            )?;
            let (ap_b3, ap_uri) = (
                verify_public_record_signature(par, None, now_unix_us)?,
                record_uri(par)?,
            );
            ensure(
                p_uri == Some(ap_uri.as_str()) && p_b3 == Some(ap_b3.as_str()),
                "parent URI/blake3 mismatch",
            )?;
            ensure(
                p_m.is_none_or(|pm| {
                    par.get("bundle_merkle_blake3").and_then(JsonValue::as_str) == Some(pm)
                }),
                "parent bundle merkle mismatch",
            )?;
            let (p_seq, p_step) = (
                req_u64(par, "checkpoint_seq")?,
                req_u64(par, "global_step")?,
            );
            let same = par.get("project_uri") == record.get("project_uri")
                && par.get("experiment_uri") == record.get("experiment_uri");
            if same {
                ensure(
                    p_seq.checked_add(1) == Some(seq) && step > p_step,
                    "checkpoint monotonicity violation",
                )
            } else if allow_cross_project_fork_anchor {
                ensure(
                    par.get("project_uri") != record.get("project_uri")
                        && seq == 1
                        && step >= p_step,
                    "invalid fork anchor lineage",
                )
            } else {
                Err(cerr(
                    "parent_checkpoint belongs to different project/experiment",
                ))
            }
        }
        "common-knowledge.release.v1" => {
            if record
                .get("experiment_uri")
                .is_some_and(|v| !matches!(v, JsonValue::Null))
            {
                let coord = verify_exp(experiment)?;
                match (author == coord.as_str(), del) {
                    (true, None) => Ok(()),
                    (_, Some(d)) => verify_publisher_delegation(d, &coord, record, "release"),
                    _ => Err(cerr("unauthorized trained ReleaseRecord publisher")),
                }
            } else {
                ensure(
                    record
                        .get("experiment_record_blake3")
                        .is_none_or(|v| matches!(v, JsonValue::Null)),
                    "untrained release has experiment_record_blake3",
                )?;
                let p_auth = req_str(project, "author_pubkey")?;
                match (author == p_auth, del) {
                    (true, None) => Ok(()),
                    (_, Some(d)) => verify_publisher_delegation(d, p_auth, record, "release"),
                    _ => Err(cerr("unauthorized untrained ReleaseRecord publisher")),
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
    let pub_key = req_str(desc, "publisher_pubkey")?;
    ensure(
        authorized.contains(pub_key),
        "unauthorized MetadataTorrentDescriptor publisher",
    )?;
    let recs = desc
        .get("records")
        .and_then(JsonValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| cerr("empty MTD records"))?;
    let mut prev: Option<&[u8]> = None;
    for entry in recs {
        let p = req_str(entry, "canonical_storage_path")?.as_bytes();
        ensure(
            prev.is_none_or(|pr| p > pr),
            "MTD records must be strictly ascending unique",
        )?;
        prev = Some(p);
    }
    let topic = Sha256::new()
        .chain_update(b"common-knowledge-project-dht-v1\0")
        .chain_update(req_str(desc, "project_uri")?.as_bytes())
        .finalize();
    ensure(
        req_str(desc, "project_dht_topic_hex")? == hex::encode(&topic[..20]),
        "project_dht_topic_hex mismatch",
    )?;
    let psig = desc
        .get("publisher_signature")
        .ok_or_else(|| cerr("missing publisher_signature"))?;
    let sig_arr = check_compact_sig(psig, pub_key)?;
    let jcs = canonicalize_jcs(&desc.without_key("publisher_signature").unwrap())
        .map_err(|e| cerr(e.0))?;
    verify_domain_sig(pub_key, &sig_arr, METADATA_TORRENT_SIG_DOMAIN, &jcs)
}

pub fn verify_mirror_challenge_proof(record: &JsonValue) -> Result<(), CryptoError> {
    ensure(
        req_str(record, "schema_version")? == "common-knowledge.contribution.v1"
            && req_str(record, "kind")? == "mirror_receipt",
        "not mirror_receipt",
    )?;
    let proof = record
        .get("bep52_challenge_proof")
        .ok_or_else(|| cerr("missing bep52_challenge_proof"))?;
    let challenger = req_str(proof, "challenger_pubkey")?;
    ensure(
        req_str(record, "author_pubkey")? != challenger
            && req_str(record, "mirror_operator")? != challenger,
        "self-challenged mirror_receipt",
    )?;
    let p_target = req_str(proof, "target_record_blake3")?;
    ensure(
        p_target == req_str(record, "target_record_blake3")?,
        "challenge target_record_blake3 mismatch",
    )?;
    let (issued, expires, created) = (
        req_u64(proof, "issued_at")?,
        req_u64(proof, "expires_at")?,
        req_u64(record, "created_at")?,
    );
    ensure(
        expires > issued
            && expires - issued <= 3_600_000_000
            && created >= issued
            && created <= expires,
        "invalid challenge window",
    )?;
    let obj = JsonValue::Object(vec![
        (
            "challenger_pubkey".into(),
            JsonValue::String(challenger.into()),
        ),
        (
            "challenge_nonce".into(),
            JsonValue::String(req_str(proof, "challenge_nonce")?.into()),
        ),
        (
            "target_record_blake3".into(),
            JsonValue::String(p_target.into()),
        ),
        (
            "endpoint_uri".into(),
            JsonValue::String(req_str(proof, "endpoint_uri")?.into()),
        ),
        ("issued_at".into(), JsonValue::Uint(issued)),
        ("expires_at".into(), JsonValue::Uint(expires)),
    ]);
    let csig = proof
        .get("challenger_signature")
        .ok_or_else(|| cerr("missing challenger_signature"))?;
    let sig_arr = check_compact_sig(csig, challenger)?;
    verify_domain_sig(
        challenger,
        &sig_arr,
        MIRROR_CHALLENGE_SIG_DOMAIN,
        &canonicalize_jcs(&obj).map_err(|e| cerr(e.0))?,
    )
}
