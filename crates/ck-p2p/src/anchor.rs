// SPDX-License-Identifier: Apache-2.0

use std::io::Read as _;
use std::path::Path;

use ck_core::crypto::{verify_public_record_signature, verify_publisher_delegation};
use ck_core::jcs::{canonicalize_jcs, JsonValue};
use ck_core::paths::{compute_bundle_merkle_blake3, is_valid_pubky_id};
use sha2::{Digest as _, Sha256};

use crate::bep52::TorrentBundleDescriptor;
use crate::{ok_e, some_e, P2pError, P2pError::Policy as P};

pub const MAX_SIGNED_RECORD_BYTES: u64 = 1_048_576;
pub const MAX_DESCRIPTOR_BYTES: u64 = 4 * 1024 * 1024;
pub const MAX_TORRENT_BYTES: u64 = 16 * 1024 * 1024;

type Row = (String, u64, String, String, Option<String>);

pub fn read_regular_nofollow_bounded(
    path: &Path,
    max_bytes: u64,
    label: &str,
) -> Result<Vec<u8>, P2pError> {
    let (file, _) = ck_core::validators::open_regular_nofollow(path)
        .map_err(|e| P2pError::Io(format!("{label}: {e}")))?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| P2pError::Io(format!("{label}: {e}")))?;
    if buf.len() as u64 > max_bytes {
        return Err(P(format!("{label} exceeds {max_bytes} byte limit")));
    }
    Ok(buf)
}

fn rs<'a>(v: &'a JsonValue, key: &str) -> Result<&'a str, P2pError> {
    some_e(v.get(key).and_then(JsonValue::as_str), P, key)
}

pub fn verify_signed_bundle_anchor(
    desc: &TorrentBundleDescriptor,
    rec: &JsonValue,
    authorized_publisher: &str,
    supplied_delegation: Option<&JsonValue>,
    torrent_bytes: Option<&[u8]>,
) -> Result<(), P2pError> {
    ok_e(
        is_valid_pubky_id(authorized_publisher),
        P,
        "authorized publisher",
    )?;
    verify_public_record_signature(rec, None, None).map_err(|e| P(e.0))?;
    let (entries_key, role) = match rs(rec, "schema_version")? {
        "common-knowledge.release.v1" => ("artifacts", "release"),
        "common-knowledge.checkpoint.v1" => ("files", "checkpoint"),
        _ => {
            return Err(P(
                "signed anchor must be ReleaseRecord or CheckpointManifest".into(),
            ))
        }
    };
    let entries = some_e(
        rec.get(entries_key).and_then(JsonValue::as_array),
        P,
        entries_key,
    )?;
    let mut record_rows: Vec<Row> = Vec::with_capacity(entries.len());
    for entry in entries {
        let pieces_root = match entry.get("pieces_root") {
            Some(JsonValue::String(s)) => Some(s.clone()),
            Some(JsonValue::Null) => None,
            _ => return Err(P("record pieces_root must be string or null".into())),
        };
        record_rows.push((
            rs(entry, "relative_path")?.into(),
            some_e(
                entry.get("byte_length").and_then(JsonValue::as_u64),
                P,
                "byte_length",
            )?,
            rs(entry, "sha256")?.into(),
            rs(entry, "blake3")?.into(),
            pieces_root,
        ));
    }
    let merkle_rows: Vec<_> = record_rows
        .iter()
        .map(|(p, n, s, b, _)| (p.as_str(), *n, s.as_str(), b.as_str()))
        .collect();
    let computed = compute_bundle_merkle_blake3(&merkle_rows).map_err(|e| P(e.0))?;
    let record_merkle = rs(rec, "bundle_merkle_blake3")?;
    ok_e(
        computed == record_merkle,
        P,
        "record bundle merkle mismatch",
    )?;

    let embedded = rec
        .get("publisher_delegation")
        .filter(|v| !matches!(v, JsonValue::Null));
    if let (Some(embedded), Some(supplied)) = (embedded, supplied_delegation) {
        let same = canonicalize_jcs(embedded).map_err(|e| P(e.0))?
            == canonicalize_jcs(supplied).map_err(|e| P(e.0))?;
        ok_e(same, P, "embedded and supplied delegations differ")?;
    }
    let delegation = supplied_delegation.or(embedded);
    let author = rs(rec, "author_pubkey")?;
    if author == authorized_publisher {
        if let Some(del) = delegation {
            verify_publisher_delegation(del, authorized_publisher, rec, role)
                .map_err(|e| P(e.0))?;
        }
    } else {
        let del = some_e(delegation, P, "publisher delegation required")?;
        verify_publisher_delegation(del, authorized_publisher, rec, role).map_err(|e| P(e.0))?;
    }

    ok_e(
        desc.bundle_merkle_blake3 == record_merkle,
        P,
        "descriptor bundle merkle mismatch",
    )?;
    let mut descriptor_rows: Vec<Row> = desc
        .files
        .iter()
        .map(|f| {
            (
                f.relative_path.clone(),
                f.byte_length,
                f.sha256.clone(),
                f.blake3.clone(),
                f.pieces_root.clone(),
            )
        })
        .collect();
    record_rows.sort();
    descriptor_rows.sort();
    ok_e(
        descriptor_rows == record_rows,
        P,
        "descriptor and signed record files differ",
    )?;

    for locator in rec
        .get("bundle_locators")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[])
    {
        if locator.get("scheme").and_then(JsonValue::as_str) != Some("btih-v2") {
            continue;
        }
        if let Some(bt) = &desc.transports.bittorrent_v2 {
            let ih = locator.get("infohash_v2").and_then(JsonValue::as_str);
            let pl = locator.get("piece_length").and_then(JsonValue::as_u64);
            ok_e(
                ih == Some(bt.btih_v2.as_str()),
                P,
                "signed btih_v2 mismatch",
            )?;
            ok_e(
                pl == Some(desc.bep52_piece_length as u64),
                P,
                "signed piece_length mismatch",
            )?;
        }
        match (torrent_bytes, locator.get("torrent_metainfo_sha256")) {
            (Some(raw), Some(JsonValue::String(expected))) => {
                ok_e(
                    hex::encode(Sha256::digest(raw)) == *expected,
                    P,
                    "torrent metainfo sha256 mismatch",
                )?;
            }
            (_, Some(JsonValue::Null) | None) => {}
            (None, Some(JsonValue::String(_))) => {}
            (_, Some(_)) => {
                return Err(P("invalid torrent_metainfo_sha256".into()));
            }
        }
    }
    Ok(())
}
