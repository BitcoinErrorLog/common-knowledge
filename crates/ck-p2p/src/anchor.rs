// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use ck_core::crypto::{
    record_canonical_blake3, verify_public_record_signature, verify_publisher_delegation,
};
use ck_core::jcs::{canonicalize_jcs, JsonValue};
use ck_core::key_lifecycle::build_key_authority_graph;
use ck_core::paths::{compute_bundle_merkle_blake3, is_valid_pubky_id};
use sha2::{Digest as _, Sha256};

use crate::bep52::TorrentBundleDescriptor;
use crate::{ok_e, some_e, P2pError, P2pError::Policy as P};

pub const MAX_SIGNED_RECORD_BYTES: u64 = 1_048_576;
pub const MAX_DESCRIPTOR_BYTES: u64 = 4 * 1024 * 1024;
pub const MAX_TORRENT_BYTES: u64 = 16 * 1024 * 1024;

type Row = (String, String, u64, String, String, Option<String>);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AnchorProvenance {
    pub bittorrent_v2_anchored: bool,
}

pub fn read_regular_nofollow_bounded(
    path: &Path,
    max_bytes: u64,
    label: &str,
) -> Result<Vec<u8>, P2pError> {
    let (dir, name) = ck_dirfd::VerifiedDir::open_parent_and_name(path, false)
        .map_err(|e| P2pError::Io(format!("{label}: {e}")))?;
    dir.read_file_bounded_nofollow(&name, max_bytes)
        .map_err(|e| P2pError::Io(format!("{label}: {e}")))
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
) -> Result<AnchorProvenance, P2pError> {
    verify_signed_bundle_anchor_with_keys(
        desc,
        rec,
        authorized_publisher,
        supplied_delegation,
        torrent_bytes,
        &[],
    )
}

pub fn verify_signed_bundle_anchor_with_keys(
    desc: &TorrentBundleDescriptor,
    rec: &JsonValue,
    authorized_publisher: &str,
    supplied_delegation: Option<&JsonValue>,
    torrent_bytes: Option<&[u8]>,
    key_records: &[JsonValue],
) -> Result<AnchorProvenance, P2pError> {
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
            rs(entry, "role")?.into(),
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
        .map(|(p, _, n, s, b, _)| (p.as_str(), *n, s.as_str(), b.as_str()))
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
    let created_at = some_e(
        rec.get("created_at").and_then(JsonValue::as_u64),
        P,
        "created_at",
    )?;
    let rec_b3 = record_canonical_blake3(rec).map_err(|e| P(e.0))?;
    let graph =
        build_key_authority_graph(key_records, &[], None, None, None).map_err(|e| P(e.0))?;
    let direct = graph.root_of(author) == graph.root_of(authorized_publisher);
    if direct {
        graph
            .resolve_record_authority(rec, Some(authorized_publisher))
            .map_err(|e| P(e.0))?;
    }
    if !direct || delegation.is_some() {
        let del = some_e(delegation, P, "publisher delegation required")?;
        let coord = rs(del, "coordinator_pubkey")?;
        ok_e(
            graph.root_of(coord) == graph.root_of(authorized_publisher),
            P,
            "delegation coordinator mismatch",
        )?;
        verify_publisher_delegation(del, coord, rec, role).map_err(|e| P(e.0))?;
        let del_b3 = record_canonical_blake3(del).map_err(|e| P(e.0))?;
        graph
            .check_key_active(coord, created_at, &rec_b3)
            .map_err(|e| P(e.0))?;
        graph
            .check_key_active(author, created_at, &rec_b3)
            .map_err(|e| P(e.0))?;
        graph
            .check_publisher_delegation_not_revoked(
                coord,
                rs(del, "delegation_id")?,
                &del_b3,
                created_at,
                &rec_b3,
            )
            .map_err(|e| P(e.0))?;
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
                f.role.clone(),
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

    let locators: Vec<_> = rec
        .get("bundle_locators")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[])
        .iter()
        .filter(|l| l.get("scheme").and_then(JsonValue::as_str) == Some("btih-v2"))
        .collect();
    let bt = desc.transports.bittorrent_v2.as_ref();
    ok_e(
        !(locators.is_empty() && torrent_bytes.is_some()),
        P,
        "signed record has no btih-v2 locator for --torrent",
    )?;
    let needs_match = torrent_bytes.is_some() || (bt.is_some() && !locators.is_empty());
    let (mut matched, mut anchored) = (false, false);
    for locator in locators {
        let this_match = if let Some(bt) = bt {
            locator.get("infohash_v2").and_then(JsonValue::as_str) == Some(bt.btih_v2.as_str())
                && locator.get("piece_length").and_then(JsonValue::as_u64)
                    == Some(desc.bep52_piece_length as u64)
                && locator.get("piece_length").and_then(JsonValue::as_u64)
                    == Some(bt.piece_length as u64)
                && match locator.get("torrent_name") {
                    None | Some(JsonValue::Null) => true,
                    Some(JsonValue::String(name)) => name == &desc.info_name,
                    _ => false,
                }
        } else {
            torrent_bytes.is_none()
        };
        if !this_match {
            continue;
        }
        matched = true;
        match locator.get("torrent_metainfo_sha256") {
            Some(JsonValue::String(expected)) => {
                if let Some(bt) = bt {
                    ok_e(
                        bt.torrent_sha256 == *expected,
                        P,
                        "descriptor torrent sha256 not signed",
                    )?;
                }
                if let Some(raw) = torrent_bytes {
                    ok_e(
                        hex::encode(Sha256::digest(raw)) == *expected,
                        P,
                        "torrent metainfo sha256 mismatch",
                    )?;
                }
                anchored = bt.is_some();
            }
            Some(JsonValue::Null) | None => {
                anchored |= torrent_bytes.is_some() && bt.is_some();
            }
            _ => return Err(P("invalid torrent_metainfo_sha256".into())),
        }
    }
    ok_e(
        !needs_match || matched,
        P,
        "no matching signed btih-v2 locator",
    )?;
    Ok(AnchorProvenance {
        bittorrent_v2_anchored: anchored,
    })
}
