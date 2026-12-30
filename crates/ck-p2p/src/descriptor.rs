// SPDX-License-Identifier: Apache-2.0

//! Pre-network `MetadataTorrentDescriptor` verifier and BEP 19 records fetcher
//! enforcing `verify_publisher_authorization` (`V1-P0-01`) and freshness bounds.

use std::collections::{HashMap, HashSet};
use std::time::{SystemTime, UNIX_EPOCH};

use ck_core::crypto::{
    record_canonical_blake3, verify_fetched_public_record, verify_metadata_torrent_descriptor,
    verify_publisher_authorization, ParentAuthContext, MIN_TIMESTAMP_MICROS,
};
use ck_core::jcs::{parse_strict_ijson_safe, JsonValue};
use ck_core::key_lifecycle::{build_key_authority_graph, AuthorityMode};
use ck_core::paths::{
    compute_bep52_merkle, compute_bundle_merkle_blake3, compute_dataset_id, compute_dataset_urn,
    is_valid_pubky_id, is_valid_slug_id, parse_canonical_storage_path, parse_common_knowledge_uri,
    validate_relative_path,
};
use sha2::{Digest as _, Sha256};

use crate::bep52::validate_name;
use crate::https_range::{parse_and_validate_url, HttpMirrorClient, MirrorFetchConfig};
use crate::{hex64, ok_e, some_e, P2pError, P2pError::Descriptor as D, P2pError::Integrity as I};

pub const METADATA_TORRENT_PIECE_LENGTH: usize = 16_384;
pub const MAX_METADATA_RECORD_BYTES: usize = 524_288;
pub const MAX_METADATA_BUNDLE_BYTES: usize = 67_108_864;
const MTD_K: &str = "schema_version project_slug project_uri project_dht_topic_hex publisher_pubkey \
    created_at btih_v2 torrent_name piece_length https_records_base_urls records publisher_signature";
const REC_K: &str = "canonical_storage_path author_pubkey byte_length sha256 blake3 pieces_root";

type Res<T> = Result<T, P2pError>;

fn gs<'a>(v: &'a JsonValue, k: &str) -> Option<&'a str> {
    v.get(k).and_then(JsonValue::as_str)
}
fn rstr<'a>(v: &'a JsonValue, k: &str) -> Result<&'a str, P2pError> {
    some_e(gs(v, k), D, k)
}
fn exact(o: &[(String, JsonValue)], req: &str) -> bool {
    let ks: Vec<_> = req.split_whitespace().collect();
    o.len() == ks.len() && ks.iter().all(|k| o.iter().any(|(ek, _)| ek == k))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedMetadataRecordRef {
    pub canonical_storage_path: String,
    pub author_pubkey: String,
    pub byte_length: usize,
    pub sha256: String,
    pub blake3: String,
    pub pieces_root: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedMetadataTorrentDescriptor {
    pub project_slug: String,
    pub project_uri: String,
    pub publisher_pubkey: String,
    pub https_records_base_urls: Vec<String>,
    pub records: Vec<VerifiedMetadataRecordRef>,
}

pub fn verify_metadata_descriptor_bytes(
    raw: &[u8],
    auth: &HashSet<&str>,
    allow_priv: bool,
) -> Res<VerifiedMetadataTorrentDescriptor> {
    ok_e(raw.len() <= MAX_METADATA_RECORD_BYTES, D, "MTD > 512 KiB")?;
    let v = parse_strict_ijson_safe(raw).map_err(|e| D(e.0))?;
    let o = some_e(v.as_object(), D, "obj")?;
    let sv = rstr(&v, "schema_version")?;
    let mtd_ok = exact(o, MTD_K) && sv == "common-knowledge.metadata-torrent.v1";
    ok_e(mtd_ok, D, "MTD")?;
    let (slug, puri) = (rstr(&v, "project_slug")?, rstr(&v, "project_uri")?);
    let (pub_pk, btih) = (rstr(&v, "publisher_pubkey")?, rstr(&v, "btih_v2")?);
    let (_, pp) = parse_common_knowledge_uri(puri).map_err(|e| D(e.0))?;
    let ts = v.get("created_at").and_then(JsonValue::as_u64);
    let ts_ok = ts.is_some_and(|t| t >= MIN_TIMESTAMP_MICROS);
    validate_name(rstr(&v, "torrent_name")?).map_err(|e| D(e.to_string()))?;
    let pl_ok = v.get("piece_length").and_then(JsonValue::as_u64) == Some(16_384);
    let ps_ok = pp.params.get("project_slug").map(String::as_str) == Some(slug);
    let pv_ok = pp.schema_version == "common-knowledge.project.v1" && ps_ok;
    let m_ok = ts_ok && pv_ok && is_valid_slug_id(slug) && is_valid_pubky_id(pub_pk) && hex64(btih);
    ok_e(m_ok && pl_ok, D, "meta")?;

    let mut base_urls = Vec::new();
    let urls = v
        .get("https_records_base_urls")
        .and_then(JsonValue::as_array);
    for u in some_e(urls.filter(|a| (1..=16).contains(&a.len())), D, "urls")? {
        let s = some_e(u.as_str(), D, "url")?;
        parse_and_validate_url(s, allow_priv).map_err(|e| D(e.to_string()))?;
        base_urls.push(s.to_owned());
    }
    let (mut records, mut agg, mut prev) = (Vec::new(), 0usize, None::<&str>);
    let rarr = v.get("records").and_then(JsonValue::as_array);
    for e in some_e(rarr.filter(|a| (1..=4096).contains(&a.len())), D, "recs")? {
        ok_e(exact(some_e(e.as_object(), D, "rec")?, REC_K), D, "keys")?;
        let path = rstr(e, "canonical_storage_path")?;
        let ap = rstr(e, "author_pubkey")?;
        ok_e(prev.is_none_or(|p| p < path), D, "records order/dup")?;
        prev = Some(path);
        let (sha, b3) = (rstr(e, "sha256")?, rstr(e, "blake3")?);
        let pr = rstr(e, "pieces_root")?;
        parse_canonical_storage_path(path).map_err(|er| D(er.0))?;
        let bl = e.get("byte_length").and_then(JsonValue::as_u64);
        let blen = some_e(bl.and_then(|n| usize::try_from(n).ok()), D, "len")?;
        agg = agg.saturating_add(blen);
        let cap = (1..=MAX_METADATA_RECORD_BYTES).contains(&blen);
        let hok = cap && agg <= MAX_METADATA_BUNDLE_BYTES && is_valid_pubky_id(ap);
        ok_e(hok && hex64(sha) && hex64(b3) && hex64(pr), D, "digests")?;
        records.push(VerifiedMetadataRecordRef {
            canonical_storage_path: path.into(),
            author_pubkey: ap.into(),
            byte_length: blen,
            sha256: sha.into(),
            blake3: b3.into(),
            pieces_root: pr.into(),
        });
    }
    verify_metadata_torrent_descriptor(&v, auth).map_err(|e| D(e.0))?;
    Ok(VerifiedMetadataTorrentDescriptor {
        project_slug: slug.into(),
        project_uri: puri.into(),
        publisher_pubkey: pub_pk.into(),
        https_records_base_urls: base_urls,
        records,
    })
}

pub fn fetch_verified_metadata_records(
    raw: &[u8],
    auth: &HashSet<&str>,
    cfg: &MirrorFetchConfig,
    cli: &HttpMirrorClient,
) -> Result<(VerifiedMetadataTorrentDescriptor, Vec<(String, JsonValue)>), P2pError> {
    let desc = verify_metadata_descriptor_bytes(raw, auth, cfg.allow_private_mirror)?;
    let d_now = SystemTime::now().duration_since(UNIX_EPOCH);
    let now = Some(d_now.map_or(MIN_TIMESTAMP_MICROS, |d| {
        d.as_micros().min(u64::MAX as u128) as u64
    }));
    let mut fails = vec![0usize; desc.https_records_base_urls.len()];
    let (mut out, mut by_uri) = (Vec::new(), HashMap::new());
    for rec in &desc.records {
        let (mut last, mut ok_v) = (None, None);
        let rp = &rec.canonical_storage_path;
        for (m, base) in desc.https_records_base_urls.iter().enumerate() {
            if fails[m] >= crate::https_range::MIRROR_QUARANTINE_THRESHOLD {
                continue;
            }
            let url = format!("{}{rp}", base.trim_end_matches('/'));
            let bl = rec.byte_length as u64;
            let res = cli.fetch_range(&url, 0, bl - 1, bl, None, cfg);
            match res.and_then(|(b, _)| verify_rec(rec, &b, now)) {
                Ok(v) => {
                    ok_v = Some(v);
                    break;
                }
                Err(e) => {
                    fails[m] += 1;
                    last = Some(e);
                }
            }
        }
        let val = ok_v.ok_or_else(|| last.unwrap_or_else(|| D("all mirrors failed".into())))?;
        by_uri.insert(format!("pubky://{}{rp}", rec.author_pubkey), val.clone());
        out.push((rp.clone(), val));
    }
    verify_records_publisher_auth(&desc, &out, &by_uri, now)?;
    Ok((desc, out))
}

fn verify_rec(e: &VerifiedMetadataRecordRef, raw: &[u8], now: Option<u64>) -> Res<JsonValue> {
    let (pr, _) = compute_bep52_merkle(raw, 16_384).map_err(|er| I(er.0))?;
    let ok = raw.len() == e.byte_length
        && hex::encode(Sha256::digest(raw)) == e.sha256
        && blake3::hash(raw).to_hex().as_str() == e.blake3
        && pr.as_deref() == Some(e.pieces_root.as_str());
    ok_e(ok, I, "hash mismatch")?;
    let v = parse_strict_ijson_safe(raw).map_err(|er| D(er.0))?;
    let uri = format!("pubky://{}{}", e.author_pubkey, e.canonical_storage_path);
    verify_fetched_public_record(&v, &uri, now).map_err(|er| D(er.0))?;
    for ak in ["files", "artifacts", "shards"] {
        for it in v.get(ak).and_then(JsonValue::as_array).unwrap_or(&[]) {
            validate_relative_path(rstr(it, "relative_path")?, true).map_err(|er| D(er.0))?;
        }
    }
    Ok(v)
}

pub fn verify_records_publisher_auth(
    desc: &VerifiedMetadataTorrentDescriptor,
    records: &[(String, JsonValue)],
    by_uri: &HashMap<String, JsonValue>,
    now: Option<u64>,
) -> Result<(), P2pError> {
    let gu = |v: &JsonValue, k: &str| gs(v, k).and_then(|u| by_uri.get(u));
    let (rp, du) = (by_uri.get(&desc.project_uri), desc.project_uri.as_str());
    let (mut anc, mut prev_n) = (HashSet::<&str>::new(), usize::MAX);
    while anc.len() != prev_n {
        prev_n = anc.len();
        for (u, rec) in by_uri {
            let fk = match gs(rec, "schema_version") {
                Some("common-knowledge.checkpoint.v1") => "parent_checkpoint_uri",
                Some("common-knowledge.release.v1") => "parent_release_uri",
                _ => continue,
            };
            if gs(rec, "project_uri") == Some(du) || anc.contains(u.as_str()) {
                if let Some((au, ar)) = gs(rec, fk).and_then(|x| Some((x, by_uri.get(x)?))) {
                    let uris = [Some(au), gs(ar, "project_uri"), gs(ar, "experiment_uri")];
                    anc.extend(uris.into_iter().flatten());
                }
            }
        }
    }
    let rots: Vec<JsonValue> = records
        .iter()
        .filter(|(_, r)| gs(r, "schema_version") == Some("common-knowledge.key-rotation.v1.1"))
        .map(|(_, r)| r.clone())
        .collect();
    let dels: Vec<JsonValue> = records
        .iter()
        .filter(|(_, r)| gs(r, "schema_version") == Some("common-knowledge.key-delegation.v1.1"))
        .map(|(_, r)| r.clone())
        .collect();
    let kg = build_key_authority_graph(&rots, &dels, None, None, now).map_err(|e| D(e.0))?;
    let is_dr = |r: &JsonValue, p: &str| {
        matches!(
            kg.resolve_record_authority(r, Some(p)).map(|x| x.mode),
            Ok(AuthorityMode::Direct | AuthorityMode::Rotated)
        )
    };
    // Pre-collect dataset_manifest_ref pins ONLY from verified, authorized ExperimentRecords.
    let mut pinned_datasets: HashSet<(String, String, String)> = HashSet::new();
    for (_, rec) in records {
        if gs(rec, "schema_version") != Some("common-knowledge.experiment.v1") {
            continue;
        }
        let Ok(puri) = rstr(rec, "project_uri") else {
            continue;
        };
        if !(puri == du || anc.contains(puri)) {
            continue;
        }
        let Some(p) = by_uri.get(puri) else {
            continue;
        };
        let Ok(pb3) = record_canonical_blake3(p) else {
            continue;
        };
        let Some(p_auth) = gs(p, "author_pubkey") else {
            continue;
        };
        if gs(rec, "project_record_blake3") != Some(pb3.as_str()) || !is_dr(rec, p_auth) {
            continue;
        }
        if let Some(dref) = rec.get("dataset_manifest_ref") {
            if let (Some(mu), Some(rb3), Some(durn)) = (
                gs(dref, "manifest_uri"),
                gs(dref, "record_blake3"),
                gs(dref, "dataset_urn"),
            ) {
                pinned_datasets.insert((mu.to_owned(), rb3.to_owned(), durn.to_owned()));
            }
        }
    }
    for (path, rec) in records {
        kg.resolve_record_authority(rec, None).map_err(|e| D(e.0))?;
        let ruri = format!("pubky://{}{path}", gs(rec, "author_pubkey").unwrap_or(""));
        let is_anc = anc.contains(ruri.as_str());
        let sv = gs(rec, "schema_version").unwrap_or("");
        match sv {
            "common-knowledge.project.v1" => ok_e(ruri == du || is_anc, D, "unrelated project")?,
            "common-knowledge.key-rotation.v1.1" | "common-knowledge.key-delegation.v1.1" => {}
            "common-knowledge.experiment.v1"
            | "common-knowledge.checkpoint.v1"
            | "common-knowledge.release.v1" => {
                let puri = rstr(rec, "project_uri")?;
                ok_e(puri == du || is_anc, D, "unrelated record")?;
                let p = some_e(by_uri.get(puri), D, "no proj")?;
                if sv == "common-knowledge.experiment.v1" {
                    let pb3 = record_canonical_blake3(p).map_err(|e| D(e.0))?;
                    let ok = gs(rec, "project_record_blake3") == Some(pb3.as_str())
                        && gs(p, "author_pubkey").is_some_and(|pa| is_dr(rec, pa));
                    ok_e(ok, D, "unauth exp")?;
                } else {
                    let pc = gu(rec, "parent_checkpoint_uri");
                    let pr = gu(rec, "parent_release_uri");
                    let fk = pc.is_some_and(|x| gs(x, "project_uri") != gs(rec, "project_uri"));
                    let g = |o: Option<&JsonValue>, k| o.and_then(|x| gu(x, k));
                    let pctx = ParentAuthContext {
                        project: g(pc, "project_uri"),
                        experiment: g(pc, "experiment_uri"),
                        release: pr,
                        release_project: g(pr, "project_uri"),
                        release_experiment: g(pr, "experiment_uri"),
                        key_graph: Some(&kg),
                        ..Default::default()
                    };
                    let e = gu(rec, "experiment_uri");
                    let vr = verify_publisher_authorization(rec, p, e, pc, fk, now, pctx);
                    vr.map_err(|er| D(er.0))?;
                }
            }
            "common-knowledge.dataset.v1" => {
                let p = some_e(rp, D, "no proj")?;
                let (au, sl) = (rstr(rec, "author_pubkey")?, rstr(rec, "project_slug")?);
                let ds_b3 = record_canonical_blake3(rec).map_err(|e| D(e.0))?;
                let sh = some_e(rec.get("shards").and_then(JsonValue::as_array), D, "shards")?;
                let mut rows = Vec::with_capacity(sh.len());
                for s in sh {
                    let bl = some_e(s.get("byte_length").and_then(JsonValue::as_u64), D, "len")?;
                    let (rp, sh2) = (rstr(s, "relative_path")?, rstr(s, "sha256")?);
                    rows.push((rp, bl, sh2, rstr(s, "blake3")?));
                }
                let sm = compute_bundle_merkle_blake3(&rows).map_err(|e| D(e.0))?;
                let did = compute_dataset_id(au, sl, &sm).map_err(|e| D(e.0))?;
                let urn = compute_dataset_urn(au, sl, &did).map_err(|e| D(e.0))?;
                let first_party = (gs(p, "author_pubkey").is_some_and(|pa| is_dr(rec, pa))
                    || is_dr(rec, &desc.publisher_pubkey))
                    && sl == desc.project_slug;
                let pinned_third_party =
                    pinned_datasets.contains(&(ruri.clone(), ds_b3, urn.clone()));
                let m_ok = gs(rec, "shards_merkle_blake3") == Some(sm.as_str())
                    && gs(rec, "dataset_id") == Some(did.as_str())
                    && gs(rec, "dataset_urn") == Some(urn.as_str())
                    && (first_party || pinned_third_party);
                ok_e(m_ok, D, "unauth/invalid ds")?;
            }
            "common-knowledge.attestation.v1" | "common-knowledge.contribution.v1" => {
                ok_e(gs(rec, "project_uri") == Some(du), D, "unrelated rec")?;
            }
            "common-knowledge.fork.v1" => {
                let p1 = gs(rec, "parent_project_uri") == Some(du);
                let p2 = gs(rec, "new_project_uri") == Some(du);
                let np = some_e(gu(rec, "new_project_uri"), D, "missing new project")?;
                let np_ok = gs(np, "schema_version") == Some("common-knowledge.project.v1")
                    && record_canonical_blake3(np).ok().as_deref() == gs(rec, "new_project_blake3")
                    && gs(np, "author_pubkey").is_some_and(|pa| is_dr(rec, pa));
                ok_e((p1 || p2) && np_ok, D, "unrelated/unauth fork")?;
            }
            _ => return Err(D("unknown schema".into())),
        }
    }
    Ok(())
}
