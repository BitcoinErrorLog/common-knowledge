// SPDX-License-Identifier: Apache-2.0

//! Canonical 12-digit step buckets, UTC day buckets, Pubky URI parsing, bundle Merkle, and BEP 52.

use std::collections::{HashMap, HashSet};
use std::fmt;

use sha2::{Digest, Sha256};

use crate::{MAX_STORAGE_PATH_BYTES, MAX_URI_CODEPOINTS, PUB_NAMESPACE};

const Z32_CHARS: &str = "ybndrfg8ejkmcpqxot1uwisza345h769";
const CROCKFORD: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";

const BANNED_EXTS: &[&str] = &[
    ".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".bin", ".joblib", ".dill", ".cloudpickle",
    ".npz", ".zip", ".tar", ".gz", ".bz2", ".xz", ".zst", ".whl", ".so", ".dll", ".dylib", ".exe",
];

const WINDOWS_RESERVED: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathError(pub String);

impl fmt::Display for PathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PathError {}

pub fn is_valid_pubky_id(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() == 52
        && bytes[..51].iter().all(|&b| Z32_CHARS.as_bytes().contains(&b))
        && matches!(bytes[51], b'y' | b'o')
}

pub fn is_valid_timestamp_id(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() == 13
        && bytes[..12].iter().all(|b| CROCKFORD.contains(b))
        && b"02468ACEGJMPRTWY".contains(&bytes[12])
}

pub fn is_valid_hash_id(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() == 26
        && bytes[..25].iter().all(|b| CROCKFORD.contains(b))
        && b"048CGMRW".contains(&bytes[25])
}

pub fn is_valid_slug_id(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 64 {
        return false;
    }
    let valid_edge = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit();
    if !valid_edge(b[0]) || !valid_edge(b[b.len() - 1]) {
        return false;
    }
    b.iter().all(|&c| valid_edge(c) || c == b'-')
}

/// Canonical 12-digit step bucket `s{(step / 500) * 500:012}`.
pub fn step_bucket(step: u64) -> Result<String, PathError> {
    if step > 999_999_999_999 {
        return Err(PathError(format!("step out of 12-digit range: {step}")));
    }
    Ok(format!("s{:012}", (step / 500) * 500))
}

/// Canonical UTC calendar day bucket `dYYYYMMDD` computed from UNIX microseconds.
pub fn day_bucket(unix_micros: u64) -> String {
    let days = (unix_micros / 86_400_000_000) as i64;
    // Howard Hinnant's civil_from_days algorithm (exact proleptic Gregorian UTC date).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("d{y:04}{m:02}{d:02}")
}

pub fn build_checkpoint_path(
    project_slug: &str,
    experiment_id: &str,
    global_step: u64,
    checkpoint_id: &str,
) -> Result<String, PathError> {
    if !is_valid_slug_id(project_slug)
        || !is_valid_timestamp_id(experiment_id)
        || !is_valid_timestamp_id(checkpoint_id)
    {
        return Err(PathError("invalid checkpoint path component".into()));
    }
    let path = format!(
        "{PUB_NAMESPACE}checkpoints/{project_slug}/{experiment_id}/{}/{checkpoint_id}.json",
        step_bucket(global_step)?
    );
    if path.len() > MAX_STORAGE_PATH_BYTES {
        return Err(PathError("checkpoint storage path exceeds 964 B".into()));
    }
    Ok(path)
}

pub fn build_attestation_path(
    project_slug: &str,
    created_at_micros: u64,
    timestamp_id: &str,
) -> Result<String, PathError> {
    if !is_valid_slug_id(project_slug) || !is_valid_timestamp_id(timestamp_id) {
        return Err(PathError("invalid attestation path component".into()));
    }
    let path = format!(
        "{PUB_NAMESPACE}attestations/{project_slug}/{}/{timestamp_id}.json",
        day_bucket(created_at_micros)
    );
    if path.len() > MAX_STORAGE_PATH_BYTES {
        return Err(PathError("attestation storage path exceeds 964 B".into()));
    }
    Ok(path)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedPath {
    pub schema_version: &'static str,
    pub params: HashMap<&'static str, String>,
}

pub fn parse_canonical_storage_path(path: &str) -> Result<ParsedPath, PathError> {
    if path.len() > MAX_STORAGE_PATH_BYTES || !path.starts_with(PUB_NAMESPACE) || !path.ends_with(".json")
    {
        return Err(PathError(format!("invalid canonical storage path: {path}")));
    }
    let inner = &path[PUB_NAMESPACE.len()..path.len() - 5];
    let segs: Vec<&str> = inner.split('/').collect();
    let mut params = HashMap::new();
    match segs.as_slice() {
        ["projects", slug] if is_valid_slug_id(slug) => {
            params.insert("project_slug", (*slug).into());
            Ok(ParsedPath { schema_version: "common-knowledge.project.v1", params })
        }
        ["experiments", slug, eid] if is_valid_slug_id(slug) && is_valid_timestamp_id(eid) => {
            params.insert("project_slug", (*slug).into());
            params.insert("experiment_id", (*eid).into());
            Ok(ParsedPath { schema_version: "common-knowledge.experiment.v1", params })
        }
        ["datasets", slug, did] if is_valid_slug_id(slug) && is_valid_hash_id(did) => {
            params.insert("project_slug", (*slug).into());
            params.insert("dataset_id", (*did).into());
            Ok(ParsedPath { schema_version: "common-knowledge.dataset.v1", params })
        }
        ["checkpoints", slug, eid, sb, cid]
            if is_valid_slug_id(slug)
                && is_valid_timestamp_id(eid)
                && sb.len() == 13
                && sb.starts_with('s')
                && sb[1..].bytes().all(|b| b.is_ascii_digit())
                && is_valid_timestamp_id(cid) =>
        {
            params.insert("project_slug", (*slug).into());
            params.insert("experiment_id", (*eid).into());
            params.insert("step_bucket", (*sb).into());
            params.insert("checkpoint_id", (*cid).into());
            Ok(ParsedPath { schema_version: "common-knowledge.checkpoint.v1", params })
        }
        ["contributions", slug, eid, sb, tid]
            if is_valid_slug_id(slug)
                && is_valid_timestamp_id(eid)
                && sb.len() == 13
                && sb.starts_with('s')
                && sb[1..].bytes().all(|b| b.is_ascii_digit())
                && is_valid_timestamp_id(tid) =>
        {
            params.insert("project_slug", (*slug).into());
            params.insert("experiment_id", (*eid).into());
            params.insert("step_bucket", (*sb).into());
            params.insert("timestamp_id", (*tid).into());
            Ok(ParsedPath { schema_version: "common-knowledge.contribution.v1", params })
        }
        ["attestations", slug, db, tid]
            if is_valid_slug_id(slug)
                && db.len() == 9
                && db.starts_with('d')
                && db[1..].bytes().all(|b| b.is_ascii_digit())
                && is_valid_timestamp_id(tid) =>
        {
            params.insert("project_slug", (*slug).into());
            params.insert("day_bucket", (*db).into());
            params.insert("timestamp_id", (*tid).into());
            Ok(ParsedPath { schema_version: "common-knowledge.attestation.v1", params })
        }
        ["releases", slug, rid] if is_valid_slug_id(slug) && is_valid_slug_id(rid) => {
            params.insert("project_slug", (*slug).into());
            params.insert("release_id", (*rid).into());
            Ok(ParsedPath { schema_version: "common-knowledge.release.v1", params })
        }
        ["forks", pslug, tid] if is_valid_slug_id(pslug) && is_valid_timestamp_id(tid) => {
            params.insert("parent_project_slug", (*pslug).into());
            params.insert("timestamp_id", (*tid).into());
            Ok(ParsedPath { schema_version: "common-knowledge.fork.v1", params })
        }
        _ => Err(PathError(format!("unrecognized canonical storage path: {path}"))),
    }
}

pub fn parse_common_knowledge_uri(uri: &str) -> Result<(String, ParsedPath), PathError> {
    if uri.chars().count() > MAX_URI_CODEPOINTS {
        return Err(PathError("URI exceeds 1,024 code points".into()));
    }
    let rest = uri
        .strip_prefix("pubky://")
        .ok_or_else(|| PathError("URI must start with pubky://".into()))?;
    if rest.len() < 53 || !rest.is_char_boundary(52) {
        return Err(PathError("invalid PubkyId host in URI".into()));
    }
    let owner = &rest[..52];
    if !is_valid_pubky_id(owner) {
        return Err(PathError(format!("invalid PubkyId host: {owner}")));
    }
    let parsed = parse_canonical_storage_path(&rest[52..])?;
    Ok((owner.to_owned(), parsed))
}

pub fn validate_relative_path(path: &str, safe_only: bool) -> Result<(), PathError> {
    if path.is_empty() || path.len() > 512 || path.starts_with('/') || path.ends_with('/') || path.contains("//")
    {
        return Err(PathError(format!("invalid relative path: {path}")));
    }
    let mut last_seg = "";
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." || seg.len() > 255 {
            return Err(PathError(format!("forbidden segment '{seg}' in {path}")));
        }
        if seg.ends_with('.') || seg.ends_with(' ') {
            return Err(PathError(format!("trailing dot/space in segment '{seg}'")));
        }
        if !seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err(PathError(format!("non-canonical chars in segment '{seg}'")));
        }
        let stem = seg.split('.').next().unwrap_or("").to_ascii_uppercase();
        if WINDOWS_RESERVED.contains(&stem.as_str()) {
            return Err(PathError(format!("Windows reserved name '{seg}'")));
        }
        last_seg = seg;
    }
    if safe_only {
        if let Some(dot) = last_seg.rfind('.') {
            if dot > 0 {
                let ext = last_seg[dot..].to_ascii_lowercase();
                if BANNED_EXTS.contains(&ext.as_str()) {
                    return Err(PathError(format!("banned artifact extension '{ext}'")));
                }
            }
        }
    }
    Ok(())
}

pub fn compute_bundle_merkle_blake3(entries: &[(&str, u64, &str, &str)]) -> Result<String, PathError> {
    if entries.is_empty() {
        return Err(PathError("bundle entries must not be empty".into()));
    }
    let mut seen_fold = HashSet::new();
    for &(rel, _, _, _) in entries {
        validate_relative_path(rel, false)?;
        if !seen_fold.insert(rel.to_ascii_lowercase()) {
            return Err(PathError(format!("duplicate or case-fold collision on '{rel}'")));
        }
    }
    let mut sorted = entries.to_vec();
    sorted.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let mut buf = String::new();
    for (rel, len, sha256_hex, blake3_hex) in sorted {
        buf.push_str(&format!("{rel}\t{len}\t{sha256_hex}\t{blake3_hex}\n"));
    }
    Ok(blake3::hash(buf.as_bytes()).to_hex().to_string())
}

pub fn crockford_encode_hash_id(digest16: &[u8; 16]) -> String {
    let mut out = String::with_capacity(26);
    let mut bit_buf: u32 = 0;
    let mut bits_in_buf: u32 = 0;
    for &b in digest16 {
        bit_buf = (bit_buf << 8) | u32::from(b);
        bits_in_buf += 8;
        while bits_in_buf >= 5 {
            bits_in_buf -= 5;
            out.push(CROCKFORD[((bit_buf >> bits_in_buf) & 0x1F) as usize] as char);
        }
    }
    if bits_in_buf > 0 {
        out.push(CROCKFORD[((bit_buf << (5 - bits_in_buf)) & 0x1F) as usize] as char);
    }
    out
}

pub fn compute_dataset_id(
    author_pubkey: &str,
    project_slug: &str,
    shards_merkle_hex: &str,
) -> Result<String, PathError> {
    if !is_valid_pubky_id(author_pubkey) || !is_valid_slug_id(project_slug) {
        return Err(PathError("invalid author_pubkey or project_slug".into()));
    }
    let raw = hex::decode(shards_merkle_hex).map_err(|e| PathError(e.to_string()))?;
    if raw.len() != 32 {
        return Err(PathError("shards_merkle_blake3 must be 32 bytes".into()));
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"common-knowledge-dataset-id-v1\0");
    hasher.update(author_pubkey.as_bytes());
    hasher.update(b"\0");
    hasher.update(project_slug.as_bytes());
    hasher.update(b"\0");
    hasher.update(&raw);
    let digest = hasher.finalize();
    let mut first16 = [0u8; 16];
    first16.copy_from_slice(&digest.as_bytes()[..16]);
    Ok(crockford_encode_hash_id(&first16))
}

fn sha256_merkle_root(leaves: &[[u8; 32]], pad_leaf: [u8; 32]) -> [u8; 32] {
    let mut n = 1usize;
    while n < leaves.len() {
        n <<= 1;
    }
    let mut layer = Vec::with_capacity(n);
    layer.extend_from_slice(leaves);
    layer.resize(n, pad_leaf);
    while layer.len() > 1 {
        let mut next = Vec::with_capacity(layer.len() / 2);
        for pair in layer.chunks_exact(2) {
            let mut h = Sha256::new();
            h.update(pair[0]);
            h.update(pair[1]);
            next.push(h.finalize().into());
        }
        layer = next;
    }
    layer[0]
}

/// Computes exact BEP 52 `(pieces_root, piece_layers)` with full `blocks_per_piece` tail padding.
pub fn compute_bep52_merkle(
    data: &[u8],
    piece_length: usize,
) -> Result<(Option<String>, Vec<String>), PathError> {
    const BLOCK_SIZE: usize = 16_384;
    if !(BLOCK_SIZE..=67_108_864).contains(&piece_length) || !piece_length.is_power_of_two() {
        return Err(PathError("invalid BEP 52 piece_length".into()));
    }
    if data.is_empty() {
        return Ok((None, Vec::new()));
    }
    if data.len() <= BLOCK_SIZE {
        let digest: [u8; 32] = Sha256::digest(data).into();
        return Ok((Some(hex::encode(digest)), Vec::new()));
    }

    let zero32 = [0u8; 32];
    let blocks: Vec<[u8; 32]> = data
        .chunks(BLOCK_SIZE)
        .map(|chunk| Sha256::digest(chunk).into())
        .collect();
    let bpp = piece_length / BLOCK_SIZE;

    if data.len() <= piece_length {
        return Ok((Some(hex::encode(sha256_merkle_root(&blocks, zero32))), Vec::new()));
    }

    let mut piece_hashes = Vec::new();
    for chunk in blocks.chunks(bpp) {
        let mut padded = chunk.to_vec();
        if padded.len() < bpp {
            padded.resize(bpp, zero32);
        }
        piece_hashes.push(sha256_merkle_root(&padded, zero32));
    }
    let zero_piece = sha256_merkle_root(&vec![zero32; bpp], zero32);
    let root = sha256_merkle_root(&piece_hashes, zero_piece);
    Ok((
        Some(hex::encode(root)),
        piece_hashes.iter().map(hex::encode).collect(),
    ))
}
