// SPDX-License-Identifier: Apache-2.0

//! Strict RFC 8032 Ed25519 verification (`ed25519-dalek::verify_strict`), z-base-32, and record verifiers.

use std::collections::HashSet;
use std::fmt;

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use ed25519_dalek::{Signature, VerifyingKey};
use sha2::{Digest, Sha256};

use crate::jcs::{canonicalize_jcs, JsonValue};
use crate::paths::{day_bucket, parse_canonical_storage_path, step_bucket};
use crate::{
    DELEGATION_SIG_DOMAIN, METADATA_TORRENT_SIG_DOMAIN, MIRROR_CHALLENGE_SIG_DOMAIN,
    RECORD_SIG_DOMAIN,
};

const Z32_ALPHABET: &[u8; 32] = b"ybndrfg8ejkmcpqxot1uwisza345h769";
const CROCKFORD: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const CANONICAL_SIG_LAST: &[u8] = b"AEIMQUYcgkosw048";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CryptoError(pub String);

impl fmt::Display for CryptoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CryptoError {}

pub fn z32_encode(data: &[u8]) -> String {
    let total_bits = data.len() * 8;
    let out_chars = total_bits.div_ceil(5);
    let mut out = String::with_capacity(out_chars);
    let mut bit_buf: u32 = 0;
    let mut bits_in_buf: u32 = 0;
    for &b in data {
        bit_buf = (bit_buf << 8) | u32::from(b);
        bits_in_buf += 8;
        while bits_in_buf >= 5 {
            bits_in_buf -= 5;
            let idx = ((bit_buf >> bits_in_buf) & 0x1F) as usize;
            out.push(Z32_ALPHABET[idx] as char);
        }
    }
    if bits_in_buf > 0 {
        let idx = ((bit_buf << (5 - bits_in_buf)) & 0x1F) as usize;
        out.push(Z32_ALPHABET[idx] as char);
    }
    out
}

pub fn z32_decode(text: &str, expected_bytes: usize) -> Result<Vec<u8>, CryptoError> {
    let expected_chars = (expected_bytes * 8).div_ceil(5);
    if text.len() != expected_chars {
        return Err(CryptoError(format!("invalid z32 length: {}", text.len())));
    }
    let mut out = Vec::with_capacity(expected_bytes);
    let mut bit_buf: u32 = 0;
    let mut bits_in_buf: u32 = 0;
    for b in text.bytes() {
        let idx = Z32_ALPHABET
            .iter()
            .position(|&c| c == b)
            .ok_or_else(|| CryptoError("invalid z-base-32 character".into()))?;
        bit_buf = (bit_buf << 5) | (idx as u32);
        bits_in_buf += 5;
        if bits_in_buf >= 8 {
            bits_in_buf -= 8;
            out.push(((bit_buf >> bits_in_buf) & 0xFF) as u8);
        }
    }
    if bits_in_buf > 0 && (bit_buf & ((1u32 << bits_in_buf) - 1)) != 0 {
        return Err(CryptoError("non-zero dangling pad bits in z-base-32".into()));
    }
    if out.len() != expected_bytes {
        return Err(CryptoError("decoded z32 length mismatch".into()));
    }
    Ok(out)
}

pub fn derive_paykit_app_id(app_signing_pubkey: &[u8; 32]) -> String {
    let hash = blake3::hash(app_signing_pubkey);
    z32_encode(&hash.as_bytes()[..16])
}

pub fn crockford_decode_timestamp_id(ts_id: &str) -> Result<u64, CryptoError> {
    if ts_id.len() != 13 {
        return Err(CryptoError("TimestampId must be 13 chars".into()));
    }
    let mut val: u128 = 0;
    for b in ts_id.bytes() {
        let idx = CROCKFORD
            .iter()
            .position(|&c| c == b)
            .ok_or_else(|| CryptoError("invalid Crockford character".into()))?;
        val = (val << 5) | (idx as u128);
    }
    if (val & 1) != 0 {
        return Err(CryptoError("non-zero dangling bit in TimestampId".into()));
    }
    Ok((val >> 1) as u64)
}

pub fn decode_canonical_ed25519_sig(sig_str: &str) -> Result<[u8; 64], CryptoError> {
    let bytes = sig_str.as_bytes();
    if bytes.len() != 86 || !CANONICAL_SIG_LAST.contains(&bytes[85]) {
        return Err(CryptoError("non-canonical Base64url Ed25519 signature".into()));
    }
    let decoded = URL_SAFE_NO_PAD
        .decode(sig_str)
        .map_err(|e| CryptoError(format!("Base64url decode error: {e}")))?;
    if decoded.len() != 64 || URL_SAFE_NO_PAD.encode(&decoded) != sig_str {
        return Err(CryptoError("Base64url signature failed canonical round-trip".into()));
    }
    let mut arr = [0u8; 64];
    arr.copy_from_slice(&decoded);
    Ok(arr)
}

/// Strict RFC 8032 Ed25519 verification via `ed25519_dalek::VerifyingKey::verify_strict`.
/// Rejects small-order public keys (including identity `0100..00`), small-order `R`, and `S >= L`.
pub fn ed25519_verify_strict(
    pubkey_32b: &[u8; 32],
    sig_64b: &[u8; 64],
    message: &[u8],
) -> Result<(), CryptoError> {
    let vk = VerifyingKey::from_bytes(pubkey_32b)
        .map_err(|e| CryptoError(format!("invalid Ed25519 public key: {e}")))?;
    let sig = Signature::from_bytes(sig_64b);
    vk.verify_strict(message, &sig)
        .map_err(|e| CryptoError(format!("strict RFC 8032 Ed25519 verification failed: {e}")))
}

pub fn record_canonical_blake3(record: &JsonValue) -> Result<String, CryptoError> {
    let jcs = canonicalize_jcs(record).map_err(|e| CryptoError(e.0))?;
    Ok(blake3::hash(&jcs).to_hex().to_string())
}

pub fn verify_public_record_signature(record: &JsonValue) -> Result<String, CryptoError> {
    let sig = record
        .get("signature")
        .ok_or_else(|| CryptoError("missing signature object".into()))?;
    if sig.get("alg").and_then(JsonValue::as_str) != Some("Ed25519")
        || sig.get("canonicalization").and_then(JsonValue::as_str) != Some("JCS-RFC8785")
    {
        return Err(CryptoError("unsupported signature alg or canonicalization".into()));
    }

    let author = record
        .get("author_pubkey")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| CryptoError("missing author_pubkey".into()))?;
    let signer = sig
        .get("signer")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| CryptoError("missing signature.signer".into()))?;
    if signer != author {
        return Err(CryptoError("signature.signer != author_pubkey".into()));
    }

    let storage_path = sig
        .get("canonical_storage_path")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| CryptoError("missing canonical_storage_path".into()))?;
    let parsed = parse_canonical_storage_path(storage_path).map_err(|e| CryptoError(e.0))?;
    if record.get("schema_version").and_then(JsonValue::as_str) != Some(parsed.schema_version) {
        return Err(CryptoError("storage path schema does not match schema_version".into()));
    }
    for (k, v) in &parsed.params {
        if record.get(k).and_then(JsonValue::as_str) != Some(v.as_str()) {
            return Err(CryptoError(format!("path param {k} does not match body")));
        }
    }

    if let Some(sb) = parsed.params.get("step_bucket") {
        let step_val = record
            .get("global_step")
            .or_else(|| record.get("target_step"))
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| CryptoError("missing step field for step_bucket".into()))?;
        if step_bucket(step_val).map_err(|e| CryptoError(e.0))? != *sb {
            return Err(CryptoError("step_bucket mismatch".into()));
        }
    }
    if let Some(db) = parsed.params.get("day_bucket") {
        let created = record
            .get("created_at")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| CryptoError("missing created_at for day_bucket".into()))?;
        if day_bucket(created) != *db {
            return Err(CryptoError("day_bucket mismatch".into()));
        }
    }
    let own_tid = match parsed.schema_version {
        "common-knowledge.experiment.v1" => Some("experiment_id"),
        "common-knowledge.checkpoint.v1" => Some("checkpoint_id"),
        "common-knowledge.contribution.v1"
        | "common-knowledge.attestation.v1"
        | "common-knowledge.fork.v1" => Some("timestamp_id"),
        _ => None,
    };
    if let Some(tid_key) = own_tid {
        let tid = record
            .get(tid_key)
            .and_then(JsonValue::as_str)
            .ok_or_else(|| CryptoError(format!("missing {tid_key}")))?;
        let created = record
            .get("created_at")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| CryptoError("missing created_at".into()))?;
        if crockford_decode_timestamp_id(tid)? != created {
            return Err(CryptoError(format!("decoded {tid_key} != created_at")));
        }
    }

    let body = record
        .without_key("signature")
        .ok_or_else(|| CryptoError("record must be an object".into()))?;
    let jcs_bytes = canonicalize_jcs(&body).map_err(|e| CryptoError(e.0))?;
    let computed_payload = blake3::hash(&jcs_bytes).to_hex().to_string();
    if sig.get("payload_blake3").and_then(JsonValue::as_str) != Some(computed_payload.as_str()) {
        return Err(CryptoError("payload_blake3 mismatch".into()));
    }

    let mut preimage = Vec::with_capacity(
        RECORD_SIG_DOMAIN.len() + storage_path.len() + 1 + jcs_bytes.len(),
    );
    preimage.extend_from_slice(RECORD_SIG_DOMAIN);
    preimage.extend_from_slice(storage_path.as_bytes());
    preimage.push(0);
    preimage.extend_from_slice(&jcs_bytes);

    let pk_vec = z32_decode(signer, 32)?;
    let mut pk_arr = [0u8; 32];
    pk_arr.copy_from_slice(&pk_vec);
    let sig_arr = decode_canonical_ed25519_sig(
        sig.get("sig")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| CryptoError("missing signature.sig".into()))?,
    )?;
    ed25519_verify_strict(&pk_arr, &sig_arr, &preimage)?;
    record_canonical_blake3(record)
}

pub fn verify_publisher_delegation(
    delegation: &JsonValue,
    expected_coordinator: &str,
    record: &JsonValue,
    required_role: &str,
) -> Result<(), CryptoError> {
    if delegation.get("coordinator_pubkey").and_then(JsonValue::as_str) != Some(expected_coordinator)
        || delegation.get("delegate_pubkey") != record.get("author_pubkey")
        || delegation.get("project_uri") != record.get("project_uri")
        || delegation.get("project_record_blake3") != record.get("project_record_blake3")
        || delegation.get("experiment_uri") != record.get("experiment_uri")
        || delegation.get("experiment_record_blake3") != record.get("experiment_record_blake3")
    {
        return Err(CryptoError("PublisherDelegation binding mismatch".into()));
    }
    let has_role = delegation
        .get("allowed_roles")
        .and_then(JsonValue::as_array)
        .is_some_and(|roles| roles.iter().any(|r| r.as_str() == Some(required_role)));
    if !has_role {
        return Err(CryptoError("PublisherDelegation missing required role".into()));
    }
    let created = record
        .get("created_at")
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| CryptoError("missing created_at".into()))?;
    let nb = delegation
        .get("not_before")
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| CryptoError("missing not_before".into()))?;
    let exp = delegation
        .get("expires_at")
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| CryptoError("missing expires_at".into()))?;
    if created < nb || created > exp {
        return Err(CryptoError("record created_at outside delegation validity window".into()));
    }

    let csig = delegation
        .get("coordinator_signature")
        .ok_or_else(|| CryptoError("missing coordinator_signature".into()))?;
    if csig.get("signer").and_then(JsonValue::as_str) != Some(expected_coordinator) {
        return Err(CryptoError("coordinator_signature.signer mismatch".into()));
    }
    let unsigned = delegation
        .without_key("coordinator_signature")
        .ok_or_else(|| CryptoError("delegation must be an object".into()))?;
    let jcs = canonicalize_jcs(&unsigned).map_err(|e| CryptoError(e.0))?;
    let mut preimage = Vec::with_capacity(DELEGATION_SIG_DOMAIN.len() + jcs.len());
    preimage.extend_from_slice(DELEGATION_SIG_DOMAIN);
    preimage.extend_from_slice(&jcs);

    let pk_vec = z32_decode(expected_coordinator, 32)?;
    let mut pk_arr = [0u8; 32];
    pk_arr.copy_from_slice(&pk_vec);
    let sig_arr = decode_canonical_ed25519_sig(
        csig.get("sig")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| CryptoError("missing coordinator_signature.sig".into()))?,
    )?;
    ed25519_verify_strict(&pk_arr, &sig_arr, &preimage)
}

pub fn verify_metadata_torrent_descriptor(
    descriptor: &JsonValue,
    authorized_publishers: &HashSet<&str>,
) -> Result<(), CryptoError> {
    let publisher = descriptor
        .get("publisher_pubkey")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| CryptoError("missing publisher_pubkey".into()))?;
    if !authorized_publishers.contains(publisher) {
        return Err(CryptoError("unauthorized MetadataTorrentDescriptor publisher".into()));
    }
    let project_uri = descriptor
        .get("project_uri")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| CryptoError("missing project_uri".into()))?;
    let mut topic_h = Sha256::new();
    topic_h.update(b"common-knowledge-project-dht-v1\0");
    topic_h.update(project_uri.as_bytes());
    let expected_topic = hex::encode(&topic_h.finalize()[..20]);
    if descriptor.get("project_dht_topic_hex").and_then(JsonValue::as_str)
        != Some(expected_topic.as_str())
    {
        return Err(CryptoError("project_dht_topic_hex mismatch".into()));
    }

    let psig = descriptor
        .get("publisher_signature")
        .ok_or_else(|| CryptoError("missing publisher_signature".into()))?;
    if psig.get("signer").and_then(JsonValue::as_str) != Some(publisher) {
        return Err(CryptoError("publisher_signature.signer mismatch".into()));
    }
    let unsigned = descriptor
        .without_key("publisher_signature")
        .ok_or_else(|| CryptoError("descriptor must be object".into()))?;
    let jcs = canonicalize_jcs(&unsigned).map_err(|e| CryptoError(e.0))?;
    let mut preimage = Vec::with_capacity(METADATA_TORRENT_SIG_DOMAIN.len() + jcs.len());
    preimage.extend_from_slice(METADATA_TORRENT_SIG_DOMAIN);
    preimage.extend_from_slice(&jcs);

    let pk_vec = z32_decode(publisher, 32)?;
    let mut pk_arr = [0u8; 32];
    pk_arr.copy_from_slice(&pk_vec);
    let sig_arr = decode_canonical_ed25519_sig(
        psig.get("sig")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| CryptoError("missing publisher_signature.sig".into()))?,
    )?;
    ed25519_verify_strict(&pk_arr, &sig_arr, &preimage)
}

pub fn verify_mirror_challenge_proof(record: &JsonValue) -> Result<(), CryptoError> {
    let proof = record
        .get("bep52_challenge_proof")
        .ok_or_else(|| CryptoError("missing bep52_challenge_proof".into()))?;
    let challenger = proof
        .get("challenger_pubkey")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| CryptoError("missing challenger_pubkey".into()))?;
    if record.get("author_pubkey").and_then(JsonValue::as_str) == Some(challenger)
        || record.get("mirror_operator").and_then(JsonValue::as_str) == Some(challenger)
    {
        return Err(CryptoError("self-challenged mirror_receipt forbidden".into()));
    }
    let issued = proof
        .get("issued_at")
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| CryptoError("missing issued_at".into()))?;
    let expires = proof
        .get("expires_at")
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| CryptoError("missing expires_at".into()))?;
    let created = record
        .get("created_at")
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| CryptoError("missing created_at".into()))?;
    if expires <= issued || expires - issued > 3_600_000_000 || created < issued || created > expires
    {
        return Err(CryptoError("invalid mirror challenge time window".into()));
    }
    let challenge_obj = JsonValue::Object(vec![
        ("challenger_pubkey".into(), JsonValue::String(challenger.into())),
        (
            "challenge_nonce".into(),
            proof
                .get("challenge_nonce")
                .cloned()
                .ok_or_else(|| CryptoError("missing challenge_nonce".into()))?,
        ),
        (
            "target_record_blake3".into(),
            proof
                .get("target_record_blake3")
                .cloned()
                .ok_or_else(|| CryptoError("missing target_record_blake3".into()))?,
        ),
        (
            "endpoint_uri".into(),
            proof
                .get("endpoint_uri")
                .cloned()
                .ok_or_else(|| CryptoError("missing endpoint_uri".into()))?,
        ),
        ("issued_at".into(), JsonValue::Uint(issued)),
        ("expires_at".into(), JsonValue::Uint(expires)),
    ]);
    let jcs = canonicalize_jcs(&challenge_obj).map_err(|e| CryptoError(e.0))?;
    let mut preimage = Vec::with_capacity(MIRROR_CHALLENGE_SIG_DOMAIN.len() + jcs.len());
    preimage.extend_from_slice(MIRROR_CHALLENGE_SIG_DOMAIN);
    preimage.extend_from_slice(&jcs);

    let csig = proof
        .get("challenger_signature")
        .ok_or_else(|| CryptoError("missing challenger_signature".into()))?;
    let pk_vec = z32_decode(challenger, 32)?;
    let mut pk_arr = [0u8; 32];
    pk_arr.copy_from_slice(&pk_vec);
    let sig_arr = decode_canonical_ed25519_sig(
        csig.get("sig")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| CryptoError("missing challenger_signature.sig".into()))?,
    )?;
    ed25519_verify_strict(&pk_arr, &sig_arr, &preimage)
}
