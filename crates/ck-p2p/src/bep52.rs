// SPDX-License-Identifier: Apache-2.0

//! Deterministic BEP 52 BitTorrent v2 metainfo builder, parser, and streaming Merkle verifier.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use ck_core::paths::{compute_bundle_merkle_blake3, validate_relative_path};
use ck_core::validators::open_regular_nofollow;
use ck_dht::bencode::{decode, dict, encode, BVal};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use unicode_normalization::UnicodeNormalization as _;

use crate::{ok_e, some_e, P2pError, P2pError::Bep52 as B};

pub const BEP52_BLOCK_SIZE: usize = 16_384;
pub const MIN_PIECE_LENGTH: usize = 16_384;
pub const MAX_PIECE_LENGTH: usize = 67_108_864;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleFileEntry {
    pub relative_path: String,
    pub role: String,
    pub byte_length: u64,
    pub sha256: String,
    pub blake3: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pieces_root: Option<String>,
    pub media_type: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitTorrentV2TransportDescriptor {
    pub btih_v2: String,
    pub mainline_dht_info_hash: String,
    pub piece_length: usize,
    pub torrent_sha256: String,
    pub torrent_manifest_uri: String,
    pub magnet: String,
    pub trackers: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpsMirrorDescriptor {
    pub base_url: String,
    pub bep19_webseed: bool,
    pub supports_range: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleTransports {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bittorrent_v2: Option<BitTorrentV2TransportDescriptor>,
    pub https_mirrors: Vec<HttpsMirrorDescriptor>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TorrentBundleDescriptor {
    pub schema: String,
    pub bundle_merkle_blake3: String,
    pub info_name: String,
    pub total_bytes: u64,
    pub file_count: usize,
    pub bep52_piece_length: usize,
    pub files: Vec<BundleFileEntry>,
    pub transports: BundleTransports,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedV2Torrent {
    pub info_name: String,
    pub piece_length: usize,
    pub btih_v2: String,
    pub torrent_sha256: String,
    pub files: BTreeMap<String, (u64, Option<String>)>,
    pub piece_layers: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct PackedBundle {
    pub descriptor: TorrentBundleDescriptor,
    pub torrent_bytes: Vec<u8>,
}

pub fn validate_piece_length(pl: usize) -> Result<(), P2pError> {
    let ok = (MIN_PIECE_LENGTH..=MAX_PIECE_LENGTH).contains(&pl) && pl.is_power_of_two();
    ok_e(ok, B, "pl")
}
pub fn validate_fileset_paths<'a>(ps: impl IntoIterator<Item = &'a str>) -> Result<(), P2pError> {
    let (mut ex, mut fl, mut n) = (HashSet::new(), HashSet::new(), 0usize);
    for r in ps {
        n += 1;
        let nfc: String = r.nfc().collect();
        let ok = ex.insert(r.to_owned()) && fl.insert(nfc.to_lowercase());
        ok_e(ok, B, "collision")?;
        validate_relative_path(r, true).map_err(|e| B(e.0))?;
    }
    ok_e(n > 0, B, "empty FileSet")
}
fn h2(a: [u8; 32], b: [u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(a);
    h.update(b);
    h.finalize().into()
}
fn fold(mut layer: Vec<[u8; 32]>, tgt: usize, pad: [u8; 32]) -> [u8; 32] {
    layer.resize(tgt, pad);
    while layer.len() > 1 {
        layer = layer.chunks_exact(2).map(|p| h2(p[0], p[1])).collect();
    }
    layer[0]
}
pub fn fold_piece_layer_to_root(hs: &[[u8; 32]], pl: usize) -> Result<[u8; 32], P2pError> {
    validate_piece_length(pl)?;
    ok_e(!hs.is_empty(), B, "empty layer")?;
    let mut pad = [0u8; 32];
    for _ in 0..(pl / BEP52_BLOCK_SIZE).trailing_zeros() {
        pad = h2(pad, pad);
    }
    Ok(fold(hs.to_vec(), hs.len().next_power_of_two(), pad))
}
pub fn compute_single_piece_hash(b: &[u8], pl: usize, mp: bool) -> Result<[u8; 32], P2pError> {
    validate_piece_length(pl)?;
    ok_e(!b.is_empty() && b.len() <= pl, B, "piece len")?;
    let bs: Vec<_> = b
        .chunks(BEP52_BLOCK_SIZE)
        .map(|c| Sha256::digest(c).into())
        .collect();
    let tgt = if mp {
        pl / BEP52_BLOCK_SIZE
    } else {
        bs.len().next_power_of_two()
    };
    Ok(fold(bs, tgt, [0; 32]))
}

pub(crate) fn walk_regular_files(dir: &Path) -> Result<Vec<(String, PathBuf, u64)>, P2pError> {
    let dm = fs::symlink_metadata(dir)?;
    ok_e(!dm.file_type().is_symlink() && dm.is_dir(), B, "not dir")?;
    let (mut list, mut st) = (Vec::new(), vec![dir.to_path_buf()]);
    while let Some(cur) = st.pop() {
        for e in fs::read_dir(&cur)? {
            let p = e?.path();
            let m = fs::symlink_metadata(&p)?;
            ok_e(!m.file_type().is_symlink(), B, "symlink")?;
            if m.is_dir() {
                st.push(p);
            } else {
                ok_e(m.is_file(), B, "non-regular file")?;
                let rel = p.strip_prefix(dir).map_err(|e| B(e.to_string()))?;
                list.push((rel.to_string_lossy().replace('\\', "/"), p, m.len()));
            }
        }
    }
    Ok(list)
}

pub fn pack_directory(
    dir: &Path,
    pl_ov: Option<usize>,
    uri: &str,
    ms: Vec<HttpsMirrorDescriptor>,
) -> Result<PackedBundle, P2pError> {
    let mut fs_list = walk_regular_files(dir)?;
    fs_list.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    validate_fileset_paths(fs_list.iter().map(|i| i.0.as_str()))?;
    for (rel, _, _) in &fs_list {
        ck_core::validators::validate_artifact_extension(rel).map_err(|e| B(e.0))?;
    }
    let sum = fs_list.iter().try_fold(0u64, |a, i| a.checked_add(i.2));
    let total = some_e(sum, B, "ovf")?;
    let pl = pl_ov.unwrap_or(match total {
        ..=536_870_912 => 262_144,
        536_870_913..=8_589_934_592 => 1_048_576,
        _ => 4_194_304,
    });
    validate_piece_length(pl)?;

    let (mut es, mut lb, mut tree) = (Vec::new(), BTreeMap::new(), BTreeMap::new());
    let mut buf = vec![0u8; pl];
    for (rel, path, len) in fs_list {
        let (file, open_len) = open_regular_nofollow(&path).map_err(|e| B(e.0))?;
        ok_e(open_len == len, B, "size changed during pack")?;
        let mut rd = BufReader::new(file);
        let (mut sha, mut b3, mut phs) = (Sha256::new(), blake3::Hasher::new(), Vec::new());
        let (mp, mut rem) = (len > pl as u64, len);
        while rem > 0 {
            let tk = rem.min(pl as u64) as usize;
            rd.read_exact(&mut buf[..tk])?;
            sha.update(&buf[..tk]);
            b3.update(&buf[..tk]);
            phs.push(compute_single_piece_hash(&buf[..tk], pl, mp)?);
            rem -= tk as u64;
        }
        let mut leaf = BTreeMap::from([(b"length".to_vec(), BVal::Int(len as i64))]);
        let pieces_root = if len == 0 {
            None
        } else {
            let rt = if mp {
                fold_piece_layer_to_root(&phs, pl)?
            } else {
                phs[0]
            };
            leaf.insert(b"pieces root".to_vec(), BVal::bytes(rt.to_vec()));
            if mp {
                let raw: Vec<u8> = phs.into_iter().flatten().collect();
                lb.insert(rt.to_vec(), BVal::bytes(raw));
            }
            Some(hex::encode(rt))
        };
        let mut cur = &mut tree;
        for seg in rel.split('/') {
            let k = seg.as_bytes().to_vec();
            let e = cur.entry(k).or_insert_with(|| BVal::Dict(BTreeMap::new()));
            let BVal::Dict(m) = e else {
                return Err(B("conflict".into()));
            };
            cur = m;
        }
        let dup = cur.insert(Vec::new(), BVal::Dict(leaf)).is_some();
        ok_e(!dup, B, "dup leaf")?;
        let ext = Path::new(&rel).extension().and_then(|e| e.to_str());
        let cyclonedx = rel.ends_with(".cdx.json")
            || Path::new(&rel).file_name().and_then(|n| n.to_str()) == Some("cyclonedx-sbom.json");
        let (role, mt) = if cyclonedx {
            ("sbom_cyclonedx", "application/vnd.cyclonedx+json")
        } else {
            match ext.unwrap_or("").to_ascii_lowercase().as_str() {
                "safetensors" => ("model_weights", "application/x-safetensors"),
                "gguf" => ("model_weights", "application/x-gguf"),
                "tok16" => ("dataset_shard", "application/octet-stream"),
                "jsonl" => ("records_bundle", "application/x-ndjson"),
                "json" => ("metadata_json", "application/json"),
                "jinja" => ("chat_template", "text/plain; charset=utf-8"),
                _ => ("source_file", "text/plain; charset=utf-8"),
            }
        };
        es.push(BundleFileEntry {
            relative_path: rel,
            role: role.into(),
            byte_length: len,
            sha256: hex::encode(sha.finalize()),
            blake3: b3.finalize().to_hex().to_string(),
            pieces_root,
            media_type: mt.into(),
        });
    }
    let mut refs = Vec::with_capacity(es.len());
    for e in &es {
        let (r, l, s, b) = (&e.relative_path, e.byte_length, &e.sha256, &e.blake3);
        refs.push((r.as_str(), l, s.as_str(), b.as_str()));
    }
    let merkle = compute_bundle_merkle_blake3(&refs).map_err(|e| B(e.0))?;
    let name = format!("ck-{}", &merkle[..16]);
    let info = dict([
        ("file tree", BVal::Dict(tree)),
        ("meta version", BVal::Int(2)),
        ("name", BVal::str(&name)),
        ("piece length", BVal::Int(pl as i64)),
    ]);
    let btih = hex::encode(Sha256::digest(encode(&info)));
    let tb = encode(&dict([("info", info), ("piece layers", BVal::Dict(lb))]));
    let bt = BitTorrentV2TransportDescriptor {
        mainline_dht_info_hash: btih[..40].into(),
        magnet: format!("magnet:?xt=urn:btmh:1220{btih}&dn={name}"),
        torrent_sha256: hex::encode(Sha256::digest(&tb)),
        btih_v2: btih,
        piece_length: pl,
        torrent_manifest_uri: uri.into(),
        trackers: Vec::new(),
    };
    let descriptor = TorrentBundleDescriptor {
        schema: "common-knowledge.torrent-bundle.v1".into(),
        bundle_merkle_blake3: merkle,
        info_name: name,
        total_bytes: total,
        file_count: es.len(),
        bep52_piece_length: pl,
        files: es,
        transports: BundleTransports {
            bittorrent_v2: Some(bt),
            https_mirrors: ms,
        },
    };
    Ok(PackedBundle {
        descriptor,
        torrent_bytes: tb,
    })
}

pub fn parse_and_verify_v2_torrent(
    tb: &[u8],
    exp_btih: Option<&str>,
    exp_sha: Option<&str>,
) -> Result<ParsedV2Torrent, P2pError> {
    let tsha = hex::encode(Sha256::digest(tb));
    ok_e(exp_sha.is_none_or(|e| e == tsha), B, "sha")?;
    let root = decode(tb).map_err(|e| B(e.0))?;
    let info = some_e(root.dict_get(b"info"), B, "info")?;
    ok_e(info.get_int(b"meta version") == Some(2), B, "v2")?;
    let name = some_e(info.get_str(b"name"), B, "name")?.to_owned();
    validate_name(&name)?;
    let pl_i = info.get_int(b"piece length");
    let pl = some_e(pl_i.and_then(|n| usize::try_from(n).ok()), B, "pl")?;
    validate_piece_length(pl)?;
    let btih = hex::encode(Sha256::digest(encode(info)));
    ok_e(exp_btih.is_none_or(|e| e == btih), B, "btih")?;
    let ft_v = info.dict_get(b"file tree").and_then(BVal::as_dict);
    let ft = some_e(ft_v, B, "tree")?;
    let (mut files, mut st) = (BTreeMap::new(), vec![(String::new(), ft)]);
    while let Some((pfx, node)) = st.pop() {
        for (k, v) in node {
            let sub = some_e(v.as_dict(), B, "dict")?;
            if k.is_empty() {
                ok_e(!pfx.is_empty(), B, "root")?;
                let li = sub.get(b"length".as_slice()).and_then(BVal::as_int);
                let len = some_e(li.and_then(|n| u64::try_from(n).ok()), B, "len")?;
                let pr = match sub.get(b"pieces root".as_slice()) {
                    None => None,
                    Some(rv) => Some(hex::encode(some_e(
                        rv.as_bytes().filter(|x| x.len() == 32),
                        B,
                        "pr",
                    )?)),
                };
                files.insert(pfx.clone(), (len, pr));
            } else {
                let seg = std::str::from_utf8(k).map_err(|_| B("UTF-8".into()))?;
                let next = if pfx.is_empty() {
                    seg.into()
                } else {
                    format!("{pfx}/{seg}")
                };
                st.push((next, sub));
            }
        }
    }
    validate_fileset_paths(files.keys().map(String::as_str))?;

    let mut piece_layers = BTreeMap::new();
    let ld_v = root.dict_get(b"piece layers").and_then(BVal::as_dict);
    for (rk, val) in some_e(ld_v, B, "layers")? {
        let cat = some_e(val.as_bytes(), B, "layer")?;
        let dok = rk.len() == 32 && !cat.is_empty() && cat.len() % 32 == 0;
        ok_e(dok, B, "dim")?;
        let ch: Vec<[u8; 32]> = cat
            .chunks_exact(32)
            .map(|c| c.try_into().unwrap())
            .collect();
        let rt = fold_piece_layer_to_root(&ch, pl)?;
        ok_e(rt.as_slice() == rk.as_slice(), B, "root")?;
        piece_layers.insert(hex::encode(rk), ch.iter().map(hex::encode).collect());
    }
    for &(len, ref pr) in files.values() {
        if len == 0 {
            ok_e(pr.is_none(), B, "0B pr")?;
            continue;
        }
        let rh = some_e(pr.as_ref(), B, "no pr")?;
        let exp = if len > pl as u64 {
            len.div_ceil(pl as u64) as usize
        } else {
            0
        };
        let got = piece_layers.get(rh).map_or(0, Vec::len);
        let cok = got == exp && (exp > 0 || !piece_layers.contains_key(rh));
        ok_e(cok, B, "cnt")?;
    }
    Ok(ParsedV2Torrent {
        info_name: name,
        piece_length: pl,
        btih_v2: btih,
        torrent_sha256: tsha,
        files,
        piece_layers,
    })
}

pub fn verify_torrent_matches_descriptor(
    p: &ParsedV2Torrent,
    d: &TorrentBundleDescriptor,
) -> Result<(), P2pError> {
    let bt_ok = match d.transports.bittorrent_v2.as_ref() {
        Some(bt) => p.btih_v2 == bt.btih_v2 && p.torrent_sha256 == bt.torrent_sha256,
        None => true,
    };
    let sum = p
        .files
        .values()
        .try_fold(0u64, |a, &(l, _)| a.checked_add(l));
    let fok = d
        .files
        .iter()
        .all(|f| p.files.get(&f.relative_path) == Some(&(f.byte_length, f.pieces_root.clone())));
    let m1 = d.schema == "common-knowledge.torrent-bundle.v1" && bt_ok;
    let m2 = p.piece_length == d.bep52_piece_length;
    let m3 = p.info_name == d.info_name && p.files.len() == d.files.len();
    let ok = m1 && m2 && m3 && p.files.len() == d.file_count && sum == Some(d.total_bytes) && fok;
    ok_e(ok, B, "mismatch")
}

pub(crate) fn validate_name(n: &str) -> Result<(), P2pError> {
    let cs = n
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    let ok = !n.is_empty() && n.len() <= 128 && !matches!(n, "." | "..") && cs;
    ok_e(ok, B, "name")
}
