// SPDX-License-Identifier: Apache-2.0

//! Canonical 12-digit step buckets, UTC day buckets, Pubky URI parsing, bundle Merkle, and BEP 52.

use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write as _};

use sha2::{Digest, Sha256};

use crate::{MAX_STORAGE_PATH_BYTES, MAX_URI_CODEPOINTS, PUB_NAMESPACE};

const Z32: &[u8] = b"ybndrfg8ejkmcpqxot1uwisza345h769";
const CROCK: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const BANNED_EXTS: &[&str] = &[
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".ckpt",
    ".bin",
    ".mar",
    ".joblib",
    ".dill",
    ".cloudpickle",
    ".npy",
    ".npz",
    ".zip",
    ".tar",
    ".gz",
    ".bz2",
    ".xz",
    ".zst",
    ".whl",
    ".so",
    ".pyd",
    ".dll",
    ".dylib",
    ".exe",
];
const WIN_RESERVED: &[&str] = &[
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

fn perr(m: impl Into<String>) -> PathError {
    PathError(m.into())
}
fn is_b32(s: &str, n: usize, alpha: &[u8], tail: &[u8]) -> bool {
    let b = s.as_bytes();
    b.len() == n && b[..n - 1].iter().all(|c| alpha.contains(c)) && tail.contains(&b[n - 1])
}
pub fn is_valid_pubky_id(s: &str) -> bool {
    is_b32(s, 52, Z32, b"yo")
}
pub fn is_valid_timestamp_id(s: &str) -> bool {
    is_b32(s, 13, CROCK, b"02468ACEGJMPRTWY")
}
pub fn is_valid_hash_id(s: &str) -> bool {
    is_b32(s, 26, CROCK, b"048CGMRW")
}
pub fn is_valid_slug_id(s: &str) -> bool {
    let b = s.as_bytes();
    let e = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit();
    !b.is_empty()
        && b.len() <= 64
        && e(b[0])
        && e(b[b.len() - 1])
        && b.iter().all(|&c| e(c) || c == b'-')
}
fn is_bkt(s: &str, pfx: u8, len: usize) -> bool {
    let b = s.as_bytes();
    b.len() == len && b[0] == pfx && b[1..].iter().all(u8::is_ascii_digit)
}
fn vpath(p: String) -> Result<String, PathError> {
    parse_canonical_storage_path(&p)?;
    Ok(p)
}

pub fn step_bucket(step: u64) -> Result<String, PathError> {
    if step > 999_999_999_999 {
        return Err(perr("step out of 12-digit range"));
    }
    Ok(format!("s{:012}", (step / 500) * 500))
}

pub fn day_bucket(unix_micros: u64) -> String {
    let z = (unix_micros / 86_400_000_000) as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe as i64 + era * 400 + i64::from(m <= 2);
    format!("d{y:04}{m:02}{d:02}")
}

pub fn build_project_path(s: &str) -> Result<String, PathError> {
    vpath(format!("{PUB_NAMESPACE}projects/{s}.json"))
}
pub fn build_experiment_path(s: &str, e: &str) -> Result<String, PathError> {
    vpath(format!("{PUB_NAMESPACE}experiments/{s}/{e}.json"))
}
pub fn build_dataset_path(s: &str, d: &str) -> Result<String, PathError> {
    vpath(format!("{PUB_NAMESPACE}datasets/{s}/{d}.json"))
}
pub fn build_checkpoint_path(s: &str, e: &str, step: u64, c: &str) -> Result<String, PathError> {
    vpath(format!(
        "{PUB_NAMESPACE}checkpoints/{s}/{e}/{}/{c}.json",
        step_bucket(step)?
    ))
}
pub fn build_contribution_path(s: &str, e: &str, step: u64, t: &str) -> Result<String, PathError> {
    vpath(format!(
        "{PUB_NAMESPACE}contributions/{s}/{e}/{}/{t}.json",
        step_bucket(step)?
    ))
}
pub fn build_attestation_path(s: &str, us: u64, t: &str) -> Result<String, PathError> {
    vpath(format!(
        "{PUB_NAMESPACE}attestations/{s}/{}/{t}.json",
        day_bucket(us)
    ))
}
pub fn build_release_path(s: &str, r: &str) -> Result<String, PathError> {
    vpath(format!("{PUB_NAMESPACE}releases/{s}/{r}.json"))
}
pub fn build_fork_path(ps: &str, t: &str) -> Result<String, PathError> {
    vpath(format!("{PUB_NAMESPACE}forks/{ps}/{t}.json"))
}
pub fn build_common_knowledge_uri(owner: &str, path: &str) -> Result<String, PathError> {
    if !is_valid_pubky_id(owner) {
        return Err(perr("invalid owner_pubkey"));
    }
    parse_canonical_storage_path(path)?;
    let uri = format!("pubky://{owner}{path}");
    if uri.chars().count() > MAX_URI_CODEPOINTS {
        return Err(perr("URI exceeds 1,024 code points"));
    }
    Ok(uri)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedPath {
    pub schema_version: &'static str,
    pub params: HashMap<&'static str, String>,
}

fn ok_p(sv: &'static str, pairs: &[(&'static str, &str)]) -> Result<ParsedPath, PathError> {
    let params = pairs.iter().map(|&(k, v)| (k, v.to_owned())).collect();
    Ok(ParsedPath {
        schema_version: sv,
        params,
    })
}

pub fn parse_canonical_storage_path(path: &str) -> Result<ParsedPath, PathError> {
    let ok = path.len() <= MAX_STORAGE_PATH_BYTES
        && path.starts_with(PUB_NAMESPACE)
        && path.ends_with(".json");
    if !ok {
        return Err(perr("invalid canonical storage path"));
    }
    let segs: Vec<&str> = path[PUB_NAMESPACE.len()..path.len() - 5]
        .split('/')
        .collect();
    let (sl, ts, hs) = (is_valid_slug_id, is_valid_timestamp_id, is_valid_hash_id);
    match segs.as_slice() {
        ["projects", s] if sl(s) => ok_p("common-knowledge.project.v1", &[("project_slug", s)]),
        ["experiments", s, e] if sl(s) && ts(e) => ok_p(
            "common-knowledge.experiment.v1",
            &[("project_slug", s), ("experiment_id", e)],
        ),
        ["datasets", s, d] if sl(s) && hs(d) => ok_p(
            "common-knowledge.dataset.v1",
            &[("project_slug", s), ("dataset_id", d)],
        ),
        ["checkpoints", s, e, sb, c] if sl(s) && ts(e) && is_bkt(sb, b's', 13) && ts(c) => ok_p(
            "common-knowledge.checkpoint.v1",
            &[
                ("project_slug", s),
                ("experiment_id", e),
                ("step_bucket", sb),
                ("checkpoint_id", c),
            ],
        ),
        ["contributions", s, e, sb, t] if sl(s) && ts(e) && is_bkt(sb, b's', 13) && ts(t) => ok_p(
            "common-knowledge.contribution.v1",
            &[
                ("project_slug", s),
                ("experiment_id", e),
                ("step_bucket", sb),
                ("timestamp_id", t),
            ],
        ),
        ["attestations", s, db, t] if sl(s) && is_bkt(db, b'd', 9) && ts(t) => ok_p(
            "common-knowledge.attestation.v1",
            &[("project_slug", s), ("day_bucket", db), ("timestamp_id", t)],
        ),
        ["releases", s, r] if sl(s) && sl(r) => ok_p(
            "common-knowledge.release.v1",
            &[("project_slug", s), ("release_id", r)],
        ),
        ["forks", ps, t] if sl(ps) && ts(t) => ok_p(
            "common-knowledge.fork.v1",
            &[("parent_project_slug", ps), ("timestamp_id", t)],
        ),
        _ => Err(perr("unrecognized canonical storage path")),
    }
}

pub fn parse_common_knowledge_uri(uri: &str) -> Result<(String, ParsedPath), PathError> {
    if uri.chars().count() > MAX_URI_CODEPOINTS {
        return Err(perr("URI exceeds 1,024 code points"));
    }
    let rest = uri
        .strip_prefix("pubky://")
        .ok_or_else(|| perr("missing pubky://"))?;
    if rest.len() < 53 || !rest.is_char_boundary(52) || !is_valid_pubky_id(&rest[..52]) {
        return Err(perr("invalid PubkyId host in URI"));
    }
    Ok((
        rest[..52].to_owned(),
        parse_canonical_storage_path(&rest[52..])?,
    ))
}

pub fn validate_relative_path(path: &str, safe_only: bool) -> Result<(), PathError> {
    if path.is_empty()
        || path.len() > 512
        || path.starts_with('/')
        || path.ends_with('/')
        || path.contains("//")
    {
        return Err(perr("invalid relative path"));
    }
    let mut last = "";
    for seg in path.split('/') {
        let bad_seg = seg.is_empty()
            || seg == "."
            || seg == ".."
            || seg.len() > 255
            || seg.ends_with('.')
            || seg.ends_with(' ')
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
        let stem = seg.split('.').next().unwrap_or("").to_ascii_uppercase();
        if bad_seg || WIN_RESERVED.contains(&stem.as_str()) {
            return Err(perr(format!("invalid path segment '{seg}'")));
        }
        last = seg;
    }
    if safe_only {
        if let Some(dot) = last.rfind('.') {
            if BANNED_EXTS.contains(&last[dot..].to_ascii_lowercase().as_str()) {
                return Err(perr("banned artifact extension"));
            }
        }
    }
    Ok(())
}

pub fn compute_bundle_merkle_blake3(
    entries: &[(&str, u64, &str, &str)],
) -> Result<String, PathError> {
    if entries.is_empty() {
        return Err(perr("bundle entries must not be empty"));
    }
    let mut seen = HashSet::new();
    for &(rel, ..) in entries {
        validate_relative_path(rel, false)?;
        if !seen.insert(rel.to_ascii_lowercase()) {
            return Err(perr("duplicate or case-fold collision"));
        }
    }
    let mut sorted = entries.to_vec();
    sorted.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let mut buf = String::new();
    for (r, l, s, b) in sorted {
        let _ = writeln!(buf, "{r}\t{l}\t{s}\t{b}");
    }
    Ok(blake3::hash(buf.as_bytes()).to_hex().to_string())
}

pub fn crockford_encode_hash_id(digest16: &[u8; 16]) -> String {
    let (mut out, mut buf, mut bits) = (String::with_capacity(26), 0u32, 0u32);
    for &b in digest16 {
        buf = (buf << 8) | u32::from(b);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(CROCK[((buf >> bits) & 0x1F) as usize] as char);
        }
    }
    if bits > 0 {
        out.push(CROCK[((buf << (5 - bits)) & 0x1F) as usize] as char);
    }
    out
}

pub fn compute_dataset_id(
    author: &str,
    slug: &str,
    shards_merkle_hex: &str,
) -> Result<String, PathError> {
    if !is_valid_pubky_id(author) || !is_valid_slug_id(slug) {
        return Err(perr("invalid author_pubkey or project_slug"));
    }
    let raw = hex::decode(shards_merkle_hex).map_err(|e| perr(e.to_string()))?;
    if raw.len() != 32 {
        return Err(perr("shards_merkle_blake3 must be 32 bytes"));
    }
    let mut h = blake3::Hasher::new();
    for p in [
        b"common-knowledge-dataset-id-v1\0".as_slice(),
        author.as_bytes(),
        b"\0",
        slug.as_bytes(),
        b"\0",
        &raw,
    ] {
        h.update(p);
    }
    Ok(crockford_encode_hash_id(
        &h.finalize().as_bytes()[..16].try_into().unwrap(),
    ))
}

pub fn compute_dataset_urn(author: &str, slug: &str, did: &str) -> Result<String, PathError> {
    if !is_valid_pubky_id(author) || !is_valid_slug_id(slug) || !is_valid_hash_id(did) {
        return Err(perr("invalid dataset URN components"));
    }
    Ok(format!(
        "urn:common-knowledge:dataset:{author}/{slug}/{did}"
    ))
}

fn sha256_merkle_root(leaves: &[[u8; 32]], pad: [u8; 32]) -> [u8; 32] {
    let mut layer = leaves.to_vec();
    layer.resize(leaves.len().next_power_of_two(), pad);
    while layer.len() > 1 {
        layer = layer
            .chunks_exact(2)
            .map(|p| {
                Sha256::new()
                    .chain_update(p[0])
                    .chain_update(p[1])
                    .finalize()
                    .into()
            })
            .collect();
    }
    layer[0]
}

pub fn compute_bep52_merkle(
    data: &[u8],
    pl: usize,
) -> Result<(Option<String>, Vec<String>), PathError> {
    const BLK: usize = 16_384;
    if !(BLK..=67_108_864).contains(&pl) || !pl.is_power_of_two() {
        return Err(perr("invalid BEP 52 piece_length"));
    }
    if data.is_empty() {
        return Ok((None, Vec::new()));
    }
    if data.len() <= BLK {
        return Ok((Some(hex::encode(Sha256::digest(data))), Vec::new()));
    }
    let (z32, bpp) = ([0u8; 32], pl / BLK);
    let blocks: Vec<[u8; 32]> = data.chunks(BLK).map(|c| Sha256::digest(c).into()).collect();
    if data.len() <= pl {
        return Ok((
            Some(hex::encode(sha256_merkle_root(&blocks, z32))),
            Vec::new(),
        ));
    }
    let pieces: Vec<[u8; 32]> = blocks
        .chunks(bpp)
        .map(|ch| {
            let mut p = ch.to_vec();
            p.resize(bpp, z32);
            sha256_merkle_root(&p, z32)
        })
        .collect();
    let zpiece = sha256_merkle_root(&vec![z32; bpp], z32);
    Ok((
        Some(hex::encode(sha256_merkle_root(&pieces, zpiece))),
        pieces.iter().map(hex::encode).collect(),
    ))
}
