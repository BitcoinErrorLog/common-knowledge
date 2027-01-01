// SPDX-License-Identifier: Apache-2.0

//! Integration & security tests for `crates/ck-p2p`.

use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use ck_core::crypto::z32_encode;
use ck_core::jcs::{canonicalize_jcs, parse_strict_ijson, JsonValue};
use ck_core::paths::compute_bep52_merkle;
use ck_p2p::{anchor::*, bep52::*, descriptor::*, https_range::*, seeding::*, P2pError};
use ed25519_dalek::{Signer as _, SigningKey};
use sha2::{Digest as _, Sha256};
use MirrorFault as F;

static SEQ: AtomicU64 = AtomicU64::new(0);

fn tdir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let d = std::env::temp_dir().join(format!("ck-p2p-{tag}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}
fn pcfg(ca: Option<PathBuf>) -> MirrorFetchConfig {
    MirrorFetchConfig {
        allow_private_mirror: true,
        ca_cert_path: ca,
        write_verified_marker: true,
        persist_bittorrent_v2_marker: true,
        ..Default::default()
    }
}
fn jcs_val(v: &serde_json::Value) -> Vec<u8> {
    canonicalize_jcs(&parse_strict_ijson(v.to_string().as_bytes()).unwrap()).unwrap()
}
fn rpath(r: &JsonValue) -> &str {
    let sig = r.get("signature").unwrap();
    sig.get("canonical_storage_path").unwrap().as_str().unwrap()
}
fn mk_st(vals: &[f32]) -> Vec<u8> {
    let (n, sz) = (vals.len(), vals.len() * 4);
    let h = format!(r#"{{"w":{{"dtype":"F32","shape":[{n}],"data_offsets":[0,{sz}]}}}}"#);
    let mut out = [(h.len() as u64).to_le_bytes().as_slice(), h.as_bytes()].concat();
    out.extend(vals.iter().flat_map(|v| v.to_le_bytes()));
    out
}
fn mk_gguf(vals: &[f32], bad_align: bool) -> Vec<u8> {
    let mut b = b"GGUF\x03\0\0\0\x01\0\0\0\0\0\0\0\x03\0\0\0\0\0\0\0".to_vec();
    let kvs: &[(&str, &[u8])] = &[
        ("general.architecture", &[8, 0, 0, 0]),
        ("llama", &[]),
        ("general.license", &[8, 0, 0, 0]),
        ("Apache-2.0", &[]),
        ("general.file_type", &[4, 0, 0, 0, 0, 0, 0, 0]),
        ("w", &[1, 0, 0, 0]),
    ];
    for &(s, t) in kvs {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
        b.extend(t);
    }
    b.extend((vals.len() as u64).to_le_bytes());
    b.extend([0, 0, 0, 0]);
    b.extend(if bad_align { 3u64 } else { 0 }.to_le_bytes());
    b.resize(b.len().div_ceil(32) * 32, 0);
    b.extend(vals.iter().flat_map(|v| v.to_le_bytes()));
    b
}
fn resign_rec(mut v: serde_json::Value, sk: &SigningKey, path: &str) -> (String, Vec<u8>) {
    let pk = z32_encode(&sk.verifying_key().to_bytes());
    v["author_pubkey"] = serde_json::json!(pk);
    v.as_object_mut().unwrap().remove("signature");
    let cj = jcs_val(&v);
    let pb3 = blake3::hash(&cj).to_hex().to_string();
    let pre = [ck_core::RECORD_SIG_DOMAIN, path.as_bytes(), &[0], &cj].concat();
    let sig = URL_SAFE_NO_PAD.encode(sk.sign(&pre).to_bytes());
    v["signature"] = serde_json::json!({"alg":"Ed25519","signer":pk,"canonicalization":"JCS-RFC8785","canonical_storage_path":path,"payload_blake3":pb3,"sig":sig});
    (pk, jcs_val(&v))
}

fn as_serde(value: &JsonValue) -> serde_json::Value {
    serde_json::from_slice(&canonicalize_jcs(value).unwrap()).unwrap()
}

fn resign_json(value: serde_json::Value, sk: &SigningKey) -> JsonValue {
    let path = value["signature"]["canonical_storage_path"]
        .as_str()
        .unwrap()
        .to_owned();
    parse_strict_ijson(&resign_rec(value, sk, &path).1).unwrap()
}

fn anchored_record(
    base: &JsonValue,
    desc: &TorrentBundleDescriptor,
    torrent: &[u8],
    sk: &SigningKey,
    strip_delegation: bool,
) -> JsonValue {
    let mut value = as_serde(base);
    if strip_delegation {
        value
            .as_object_mut()
            .unwrap()
            .remove("publisher_delegation");
    }
    let entries: Vec<_> = desc
        .files
        .iter()
        .map(|f| {
            serde_json::json!({
                "relative_path": f.relative_path,
                "role": f.role,
                "byte_length": f.byte_length,
                "sha256": f.sha256,
                "blake3": f.blake3,
                "pieces_root": f.pieces_root,
                "license_spdx": "Apache-2.0"
            })
        })
        .collect();
    let key = if value["schema_version"] == "common-knowledge.release.v1" {
        "artifacts"
    } else {
        "files"
    };
    value[key] = serde_json::Value::Array(entries);
    value["bundle_merkle_blake3"] = serde_json::json!(desc.bundle_merkle_blake3);
    let bt = desc.transports.bittorrent_v2.as_ref().unwrap();
    value["bundle_locators"] = serde_json::json!([{
        "scheme": "btih-v2",
        "infohash_v2": bt.btih_v2,
        "torrent_name": desc.info_name,
        "piece_length": desc.bep52_piece_length,
        "is_multi_file": true,
        "torrent_metainfo_sha256": hex::encode(Sha256::digest(torrent)),
        "magnet_uri": format!("magnet:?xt=urn:btmh:1220{}", bt.btih_v2),
        "web_seeds": []
    }, {
        "scheme": "https",
        "url": desc.transports.https_mirrors[0].base_url,
        "supports_range": true,
        "bep19_webseed": true
    }]);
    resign_json(value, sk)
}

fn timestamp_id(unix_micros: u64) -> String {
    const CK: &[u8] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
    (0..13)
        .map(|i| CK[(((unix_micros << 1) >> (60 - i * 5)) & 31) as usize] as char)
        .collect()
}

fn rotation_record(
    old: &SigningKey,
    new: &SigningKey,
    created_at: u64,
    effective_at: u64,
) -> JsonValue {
    let id = timestamp_id(created_at);
    let old_pk = z32_encode(&old.verifying_key().to_bytes());
    let new_pk = z32_encode(&new.verifying_key().to_bytes());
    let body = serde_json::json!({
        "schema_version": "common-knowledge.key-rotation.v1.1", "rotation_id": id,
        "seq": 1, "old_pubkey": old_pk, "new_pubkey": new_pk, "effective_at": effective_at
    });
    let pre = [ck_core::KEY_ROTATION_NEW_KEY_DOMAIN, &jcs_val(&body)].concat();
    let new_key_signature = serde_json::json!({
        "alg": "Ed25519", "signer": new_pk, "canonicalization": "JCS-RFC8785",
        "sig": URL_SAFE_NO_PAD.encode(new.sign(&pre).to_bytes())
    });
    let rec = serde_json::json!({
        "schema_version": "common-knowledge.key-rotation.v1.1", "rotation_id": id,
        "seq": 1, "prev_rotation_blake3": null, "mode": "rotate", "created_at": created_at,
        "author_pubkey": old_pk, "old_pubkey": old_pk, "new_pubkey": new_pk,
        "effective_at": effective_at, "revoked_from": null, "recovery_pubkey": null,
        "revoked_delegation_id": null, "new_key_signature": new_key_signature,
        "signature": {"canonical_storage_path": ck_core::paths::build_key_rotation_path(&id).unwrap()}
    });
    resign_json(rec, old)
}

fn revocation_record(
    signer: &SigningKey,
    created_at: u64,
    revoked_from: u64,
    delegation: Option<(&str, &str)>,
) -> JsonValue {
    let id = timestamp_id(created_at);
    let pk = z32_encode(&signer.verifying_key().to_bytes());
    let (mode, did, ext) =
        delegation.map_or(("revoke", serde_json::Value::Null, None), |(did, b3)| {
            (
                "revoke_delegation",
                serde_json::json!(did),
                Some(serde_json::json!({"revocation_target_blake3": b3})),
            )
        });
    let mut rec = serde_json::json!({
        "schema_version": "common-knowledge.key-rotation.v1.1", "rotation_id": id,
        "seq": 1, "prev_rotation_blake3": null, "mode": mode, "created_at": created_at,
        "author_pubkey": pk, "old_pubkey": pk, "new_pubkey": null, "effective_at": null,
        "revoked_from": revoked_from, "recovery_pubkey": null, "revoked_delegation_id": did,
        "new_key_signature": null, "reason": "compromise",
        "signature": {"canonical_storage_path": ck_core::paths::build_key_rotation_path(&id).unwrap()}
    });
    if let Some(ext) = ext {
        rec["ext"] = ext;
    }
    resign_json(rec, signer)
}

#[test]
fn metadata_descriptor_pre_network_and_publisher_authorization() {
    use fetch_verified_metadata_records as fetch_mtd;
    use verify_metadata_descriptor_bytes as verify_mtd;
    let vp = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/v1/golden-vectors.v1.json");
    let gv: JsonValue = parse_strict_ijson(&fs::read(vp).unwrap()).unwrap();
    let gmtd = gv.get("metadata_torrent_descriptor").unwrap();
    let gpub = gmtd.get("publisher_pubkey").unwrap().as_str().unwrap();
    let graw = canonicalize_jcs(gmtd).unwrap();
    let v0 = verify_mtd(&graw, &HashSet::from([gpub]), false).unwrap();
    assert_eq!(v0.records.len(), 7);

    let recs = gv.get("public_records").unwrap().as_array().unwrap();
    let (sdir, mut rrefs) = (tdir("mtd"), Vec::new());
    let put = |path: &str, raw: &[u8]| {
        let p = sdir.join(path.trim_start_matches('/'));
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, raw).unwrap();
    };
    let put_ref = |path: &str, auth: &str, raw: &[u8]| {
        put(path, raw);
        let (pr, _) = compute_bep52_merkle(raw, METADATA_TORRENT_PIECE_LENGTH).unwrap();
        let (sh, b3) = (hex::encode(Sha256::digest(raw)), blake3::hash(raw).to_hex());
        serde_json::json!({"canonical_storage_path":path,"author_pubkey":auth,"byte_length":raw.len(),"sha256":sh,"blake3":b3.as_str(),"pieces_root":pr.unwrap()})
    };
    let add_r = |r: &JsonValue, list: &mut Vec<serde_json::Value>| {
        let a = r.get("author_pubkey").unwrap().as_str().unwrap();
        list.push(put_ref(rpath(r), a, &canonicalize_jcs(r).unwrap()));
    };
    recs[..4].iter().for_each(|r| add_r(r, &mut rrefs));
    rrefs.sort_by_key(|v| v["canonical_storage_path"].as_str().unwrap().to_owned());

    let s = LocalRangeMirrorServer::start_bundle_dir(&sdir, "records", F::Ok).unwrap();
    let sk = SigningKey::from_bytes(&[0x11; 32]);
    let pk = z32_encode(&sk.verifying_key().to_bytes());
    let base = format!("{}records/", s.base_url());
    let sign_mtd = |rs: &[serde_json::Value]| {
        let mut b: serde_json::Value = serde_json::from_slice(&graw).unwrap();
        b.as_object_mut().unwrap().remove("publisher_signature");
        b["publisher_pubkey"] = serde_json::json!(pk);
        b["https_records_base_urls"] = serde_json::json!([base]);
        b["records"] = serde_json::json!(rs);
        let pre = [ck_core::METADATA_TORRENT_SIG_DOMAIN, &jcs_val(&b)].concat();
        let sig = URL_SAFE_NO_PAD.encode(sk.sign(&pre).to_bytes());
        b["publisher_signature"] = serde_json::json!({"alg":"Ed25519","signer":pk,"canonicalization":"JCS-RFC8785","sig":sig});
        b.to_string().into_bytes()
    };
    let (cli, pc) = (HttpMirrorClient::new(), pcfg(None));
    let auth = HashSet::from([pk.as_str()]);
    let run_m = |rs: &[serde_json::Value]| fetch_mtd(&sign_mtd(rs), &auth, &pc, &cli);
    let (mut bad, good, mut rev) = (sign_mtd(&rrefs), sign_mtd(&rrefs), rrefs.clone());
    bad[10] ^= 1;
    rev.reverse();
    let dup = [rrefs[0].clone(), rrefs[0].clone()];
    assert!(fetch_mtd(&bad, &auth, &pc, &cli).is_err());
    assert!(fetch_mtd(&good, &HashSet::new(), &pc, &cli).is_err());
    assert!(verify_mtd(&sign_mtd(&rev), &auth, true).is_err());
    assert!(verify_mtd(&sign_mtd(&dup), &auth, true).is_err());
    assert_eq!((cli.requests_attempted(), s.request_count()), (0, 0));
    assert_eq!(run_m(&rrefs).unwrap().1.len(), 4);

    let atk_k = SigningKey::from_bytes(&[0x99; 32]);
    let jval = |r: &JsonValue| -> serde_json::Value {
        serde_json::from_slice(&canonicalize_jcs(r).unwrap()).unwrap()
    };
    let bad_m = |mut rs: Vec<serde_json::Value>| {
        rs.sort_by_key(|v| v["canonical_storage_path"].as_str().unwrap().to_owned());
        assert!(matches!(run_m(&rs), Err(P2pError::Descriptor(_))));
    };
    let mut sm = rrefs.clone();
    add_r(&recs[12], &mut sm);
    add_r(&recs[13], &mut sm);
    bad_m(sm.clone());

    add_r(&recs[5], &mut sm);
    add_r(&recs[14], &mut sm);
    let mut att_v = jval(&recs[8]);
    let ck14_a = recs[14].get("author_pubkey").unwrap().as_str().unwrap();
    let ck14_u = format!("pubky://{ck14_a}{}", rpath(&recs[14]));
    att_v["parent_checkpoint_uri"] = serde_json::json!(ck14_u);
    let (ap2, att_raw) = resign_rec(att_v, &atk_k, rpath(&recs[8]));
    sm.push(put_ref(rpath(&recs[8]), &ap2, &att_raw));
    bad_m(sm);

    let mut fk_v = jval(&recs[15]);
    let fk_p = rpath(&recs[15]).replace("olmicro-150m-diloco", "other-proj");
    fk_v["parent_project_slug"] = serde_json::json!("other-proj");
    let op_u = format!("pubky://{ap2}/pub/common-knowledge/v1/projects/other-proj.json");
    fk_v["parent_project_uri"] = serde_json::json!(op_u);
    let (fpk, fk_raw) = resign_rec(fk_v, &sk, &fk_p);
    let mut sm_fk = rrefs.clone();
    sm_fk.push(put_ref(&fk_p, &fpk, &fk_raw));
    bad_m(sm_fk);

    let check_t = |orig: &JsonValue, key: &SigningKey, edit: fn(&mut serde_json::Value)| {
        let (raw0, mut val, p) = (canonicalize_jcs(orig).unwrap(), jval(orig), rpath(orig));
        edit(&mut val);
        let (npk, nraw) = resign_rec(val, key, p);
        let (av, u) = (
            parse_strict_ijson(&nraw).unwrap(),
            format!("pubky://{npk}{p}"),
        );
        ck_core::crypto::verify_fetched_public_record(&av, &u, None).unwrap();
        let mut rs = rrefs.clone();
        let k = "canonical_storage_path";
        let i = rs.iter().position(|v| v[k] == p).unwrap();
        rs[i] = put_ref(p, &npk, &nraw);
        let out = run_m(&rs);
        put(p, &raw0);
        assert!(matches!(out, Err(P2pError::Descriptor(_))));
    };
    let ds =
        |v: &mut serde_json::Value| v["shards_merkle_blake3"] = serde_json::json!("f".repeat(64));
    check_t(&recs[1], &sk, ds);
    check_t(&recs[3], &atk_k, |_| {});
    let _ = fs::remove_dir_all(&sdir);
}

#[test]
fn bep52_bep19_ssrf_streaming_staging_preflight_tls_and_faults() {
    let p0 = "98ec5530fe01fc4a7a656e4024f79a1cea2b50b0852be0ec4475cb454c49e191";
    let pt = "e2a496cae3dac0881605e2a4eda507d556953a8ea68dd92dc037fa061363c965";
    let r16 = "1632b84ca0759c5d457866e7849ed443aac9a95a042c551439868198d5dc5b41";
    let r256 = "95f03806bfec3e98969e6f01ea02114d6944bf8b4e323d300bfabe2a0f98278f";
    let r512 = "aca50d9d57bc7e54a09502e1f9a84fbb70f1678df1eb657bbb3f1e07ae5e7272";
    for (sz, er) in [(0, ""), (16_384, r16), (262_145, r256), (524_289, r512)] {
        let (r, l) = compute_bep52_merkle(&vec![0x64; sz], 262_144).unwrap();
        assert!(r.as_deref().unwrap_or("") == er && (sz != 262_145 || l == vec![p0, pt]));
    }
    assert!(validate_fileset_paths(["a/X.bin", "a/x.bin"]).is_err());
    assert!(validate_fileset_paths(["caf\u{00e9}.bin", "cafe\u{0301}.bin"]).is_err());
    assert!(validate_piece_length(0).is_err() && validate_piece_length(128 * 1024 * 1024).is_err());

    let ips = "127.0.0.1 10.0.0.1 172.16.5.1 192.168.1.1 169.254.169.254 100.64.0.1 \
        ::1 ::ffff:93.184.216.34 64:ff9b::127.0.0.1 2002:7f00:1::1 2001:db8::1 fc00::1 fe80::1";
    assert!(ips
        .split_whitespace()
        .all(|s| !is_public_unicast_ip(s.parse().unwrap())));
    assert!(is_public_unicast_ip("93.184.216.34".parse().unwrap()));
    assert!(parse_and_validate_url("http://example.com/", false).is_err());
    assert!(bep19_file_url("https://m.example/noslash", "b", "a.tok16", true).is_err());
    assert!(bep19_file_url("https://m.example/", "b", "../evil", true).is_err());

    let u = "https://mirror.example.org/p/w.tok16";
    let pu = parse_and_validate_url(u, false).unwrap();
    assert!(pu.scheme == "https" && pu.host == "mirror.example.org" && pu.port == 443);
    assert!(parse_and_validate_url("https://mirror.example.org:443/p/w.tok16?q=1", false).is_ok());
    assert!(parse_and_validate_url("https://user:pass@mirror.example.org/p", false).is_err());

    let mk_pq = |b: &[u8]| [b"PAR1", b, &(b.len() as u32).to_le_bytes(), b"PAR1"].concat();
    let (src, tok) = (tdir("src"), vec![0x42u8; 40_000]);
    for (n, b) in [
        ("model.safetensors", mk_st(&[1.0, -2.5, 0.25, 4.0])),
        ("model.gguf", mk_gguf(&[1.0, 2.0, 3.0, 4.0], false)),
        ("tokens.tok16", tok.clone()),
        ("data.parquet", mk_pq(b"\x15\x02\x00\x00")),
        ("meta.json", br#"{"ok":1}"#.to_vec()),
        ("rows.jsonl", b"{\"a\":1}\n{\"b\":2}\n".to_vec()),
    ] {
        fs::write(src.join(n), b).unwrap();
    }
    let pk = pack_directory(&src, Some(16_384), "https://m.example/b.torrent", vec![]).unwrap();
    let bt = pk.descriptor.transports.bittorrent_v2.as_ref().unwrap();
    let (eb, es) = (Some(bt.btih_v2.as_str()), Some(bt.torrent_sha256.as_str()));
    let parsed = parse_and_verify_v2_torrent(&pk.torrent_bytes, eb, es).unwrap();
    verify_torrent_matches_descriptor(&parsed, &pk.descriptor).unwrap();
    for (a, b) in [(1, 0), (0, 1)] {
        let mut d = pk.descriptor.clone();
        (d.total_bytes, d.file_count) = (d.total_bytes + a, d.file_count + b);
        assert!(verify_torrent_matches_descriptor(&parsed, &d).is_err());
    }

    let nm = &pk.descriptor.info_name;
    let srv = |f| LocalRangeMirrorServer::start_bundle_dir(&src, nm, f).unwrap();
    let (cli, pc, st0) = (HttpMirrorClient::new(), pcfg(None), tdir("pre"));
    let mir = |u: String| HttpsMirrorDescriptor {
        base_url: u,
        bep19_webseed: true,
        supports_range: true,
    };
    let run_f = |d: &TorrentBundleDescriptor, us: &[String], tb: Option<&[u8]>, st: &Path| {
        let mut c = d.clone();
        c.transports.https_mirrors = us.iter().cloned().map(mir).collect();
        fetch_verified_bundle(&c, tb, st, &pc, &cli)
    };
    let go = |us: &[String], st: &Path| run_f(&pk.descriptor, us, Some(&pk.torrent_bytes), st);
    let ent = |rel: &str, len: u64| {
        let mut e = pk.descriptor.files[0].clone();
        (e.relative_path, e.byte_length) = (rel.into(), len);
        e
    };

    let (dm, bs) = (["http://127.0.0.1:9/".into()], Some(&pk.torrent_bytes[..]));
    let bads = [
        (0, None, 0),
        (128 << 20, None, 0),
        (20_000, None, 0),
        (16_384, bs, 5),
    ];
    for (pl, tb, add_tot) in bads {
        let mut d = pk.descriptor.clone();
        (d.bep52_piece_length, d.total_bytes) = (pl, d.total_bytes + add_tot);
        assert!(run_f(&d, &dm, tb, &st0).is_err());
    }
    let no_tb = run_f(&pk.descriptor, &dm, None, &st0);
    assert!(matches!(no_tb, Err(P2pError::Bep52(_))));
    assert!(cli.requests_attempted() == 0 && !st0.join(".staging").exists());

    let (srv_ok, store) = (srv(F::Ok), tdir("store"));
    let bid = &pk.descriptor.bundle_merkle_blake3;
    let leg = store.join(".staging").join(format!("{bid}-active"));
    fs::create_dir_all(&leg).unwrap();
    fs::write(leg.join("evil.txt"), b"stale").unwrap();
    let pub_dir = go(&[srv_ok.base_url()], &store).unwrap();
    assert!(!pub_dir.join("evil.txt").exists() && pub_dir.join("model.gguf").is_file());
    assert_eq!(go(&[srv_ok.base_url()], &store).unwrap(), pub_dir);
    fs::write(pub_dir.join("meta.json"), b"{\"ok\":9}").unwrap();
    assert!(go(&[srv_ok.base_url()], &store).is_err());

    let fr = |u: &str, et: Option<&str>| cli.fetch_range(u, 0, 7, 8, et, &pc);
    let bu = srv_ok.base_url();
    let sa = bu.trim_start_matches("http://").trim_end_matches('/');
    let (mut rc, mut r416) = (TcpStream::connect(sa).unwrap(), String::new());
    let req = format!("GET /{nm}/meta.json HTTP/1.1\r\nHost: {sa}\r\nRange: bytes=10-5\r\nConnection: close\r\n\r\n");
    rc.write_all(req.as_bytes()).unwrap();
    rc.read_to_string(&mut r416).unwrap();
    let ok_u = format!("{bu}{nm}/meta.json");
    assert!(r416.starts_with("HTTP/1.1 416") && fr(&ok_u, None).unwrap().0 == br#"{"ok":1}"#);
    let srv_drop = srv(F::DropEtag);
    let drop_u = format!("{}{nm}/meta.json", srv_drop.base_url());
    let et0 = fr(&drop_u, None).unwrap().1;
    let ed = fr(&drop_u, et0.as_deref());
    assert!(matches!(ed, Err(P2pError::EtagPreconditionFailed(_))));
    assert!(fr(&ok_u, Some("W/\"weak\"")).is_err());
    let big_h = TcpListener::bind("127.0.0.1:0").unwrap();
    let bh_a = big_h.local_addr().unwrap();
    let bh_t = thread::spawn(move || {
        if let Ok((mut s, _)) = big_h.accept() {
            let _ = s.read(&mut [0u8; 512]);
            let _ = s.write_all(&vec![b'A'; MAX_HTTP_HEADER_BYTES + 2048]);
        }
    });
    assert!(fr(&format!("http://{bh_a}/x"), None).is_err());
    let _ = bh_t.join();

    let extra = tdir("extra");
    fs::write(extra.join("a.tok16"), "ab").unwrap();
    fs::write(extra.join("verified.json"), "{}").unwrap();
    assert!(verify_staging_exact_manifest(&extra, &[ent("a.tok16", 2)]).is_err());
    fs::remove_file(extra.join("verified.json")).unwrap();
    assert!(verify_staging_exact_manifest(&extra, &[ent("a.tok16", 2)]).is_ok());
    fs::write(extra.join("rogue.txt"), "x").unwrap();
    assert!(verify_staging_exact_manifest(&extra, &[ent("a.tok16", 2)]).is_err());
    #[cfg(unix)]
    {
        fs::remove_file(extra.join("rogue.txt")).unwrap();
        std::os::unix::fs::symlink(extra.join("a.tok16"), extra.join("sym.txt")).unwrap();
        assert!(verify_staging_exact_manifest(&extra, &[ent("a.tok16", 2)]).is_err());
    }
    use F::{AlwaysFlip, Corrupt0, DropEtag, DupCe, Oversized, Redirect, Status200, WeakEtag};
    let zero_prog_flts = [Corrupt0, Status200, DupCe, Oversized, Redirect];
    for flt in zero_prog_flts {
        let (s, st) = (srv(flt), tdir("flt"));
        let bad_r = go(&[s.base_url()], &st).is_err();
        assert!(bad_r && !st.join("bundles").join(bid).exists());
        assert_eq!(fs::read_dir(st.join(".staging")).unwrap().count(), 0);
        let _ = fs::remove_dir_all(&st);
    }
    // Faults that fail after verifying earlier files retain verified staging progress without promoting to bundles/.
    let partial_prog_flts = [DropEtag, WeakEtag, AlwaysFlip];
    for flt in partial_prog_flts {
        let (s, st) = (srv(flt), tdir("flt_part"));
        assert!(go(&[s.base_url()], &st).is_err());
        assert!(!st.join("bundles").join(bid).exists());
        // Retrying on the same store_root with a healthy mirror resumes cleanly and promotes!
        go(&[srv_ok.base_url()], &st).unwrap();
        assert!(st.join("bundles").join(bid).is_dir());
        let _ = fs::remove_dir_all(&st);
    }
    let (st_f, st_fb, rdir) = (tdir("flip"), tdir("fb"), tdir("res"));
    go(&[srv(F::FlipOnce).base_url()], &st_f).unwrap();
    go(&[srv(Corrupt0).base_url(), srv_ok.base_url()], &st_fb).unwrap();

    let fs_d = &pk.descriptor.files;
    let te = fs_d
        .iter()
        .find(|f| f.relative_path == "tokens.tok16")
        .unwrap();
    let (mut d_ok, rdest) = (pk.descriptor.clone(), rdir.join("tokens.tok16"));
    fs::write(&rdest, [&tok[..16_384], &[0xffu8; 4000]].concat()).unwrap();
    d_ok.transports.https_mirrors = vec![mir(bu)];
    let pr = te.pieces_root.as_deref().unwrap();
    let ls = parsed.piece_layers.get(pr).map(Vec::as_slice);
    let dl = download_file_resumable(&d_ok, te, ls, &rdest, None, &pc, &cli).unwrap();
    assert_eq!(dl, (tok.len() - 16_384) as u64);

    let fdir = tdir("fmt");
    let gg_t = [mk_gguf(&[1.0, 2.0], false), vec![0u8; 4]].concat();
    for (name, bytes) in [
        ("nan.safetensors", mk_st(&[f32::NAN, 1.0])),
        ("bad.gguf", b"NOPE1234567890".to_vec()),
        ("nan.gguf", mk_gguf(&[f32::INFINITY, 1.0], false)),
        ("unaligned.gguf", mk_gguf(&[1.0, 2.0], true)),
        ("trailing.gguf", gg_t),
        ("odd.tok16", vec![1, 2, 3]),
        ("bad.parquet", b"NOPE00000000NOPE".to_vec()),
        ("bogus.parquet", b"PAR1\xff\xff\xff\xffPAR1".to_vec()),
        ("pandas.parquet", mk_pq(b"pandas_meta")),
        ("bad.json", b"{bad".to_vec()),
        ("bad.jsonl", b"not-valid-json\n".to_vec()),
        ("nul.jsonl", b"{\"a\":1}\0\n".to_vec()),
        ("elf.tok16", b"\x7fELF\x02\x01\x01\x00".to_vec()),
    ] {
        let p = fdir.join(name);
        fs::write(&p, &bytes).unwrap();
        let e = ent(name, bytes.len() as u64);
        assert!(verify_artifact_file_streaming(&p, &e).is_err(), "{name}");
    }

    let tls_dir = tdir("tls");
    let (mut ch, ca_c, port) = start_tls_test_server(&tls_dir, false);
    let tc = pcfg(Some(ca_c));
    let url = format!("https://127.0.0.1:{port}/f.bin");
    assert!(cli.fetch_range(&url, 0, 15, 16, None, &pc).is_err());
    let (b, et) = cli.fetch_range(&url, 0, 15, 16, None, &tc).unwrap();
    assert!(b == b"hello-tls-range!" && et.as_deref() == Some("\"t1\""));
    let du = format!("https://127.0.0.1:{port}/down");
    let dr = cli.fetch_range(&du, 0, 15, 16, None, &tc);
    assert!(matches!(dr, Err(P2pError::Ssrf(_))));
    let _ = (ch.kill(), ch.wait());
    for d in [src, st0, store, extra, st_f, st_fb, rdir, fdir, tls_dir] {
        let _ = fs::remove_dir_all(d);
    }
}

fn mk_gguf_custom(
    arch: Option<&str>,
    file_type: Option<u32>,
    license: Option<&str>,
    bad_license_type: bool,
) -> Vec<u8> {
    mk_gguf_opts(
        arch,
        false,
        file_type,
        false,
        license,
        bad_license_type,
        None,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn mk_gguf_opts(
    arch: Option<&str>,
    bad_arch_type: bool,
    file_type: Option<u32>,
    bad_ft_type: bool,
    license: Option<&str>,
    bad_license_type: bool,
    align: Option<u32>,
    tensor_dt: u32,
) -> Vec<u8> {
    let mut kvc = 0u64;
    if arch.is_some() || bad_arch_type {
        kvc += 1;
    }
    if file_type.is_some() || bad_ft_type {
        kvc += 1;
    }
    if license.is_some() || bad_license_type {
        kvc += 1;
    }
    if align.is_some() {
        kvc += 1;
    }
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend(kvc.to_le_bytes());
    let push_s = |out: &mut Vec<u8>, s: &str| {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    };
    if bad_arch_type {
        push_s(&mut b, "general.architecture");
        b.extend(4u32.to_le_bytes());
        b.extend(7u32.to_le_bytes());
    } else if let Some(a) = arch {
        push_s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        push_s(&mut b, a);
    }
    if bad_ft_type {
        push_s(&mut b, "general.file_type");
        b.extend(8u32.to_le_bytes());
        push_s(&mut b, "q4_0");
    } else if let Some(ft) = file_type {
        push_s(&mut b, "general.file_type");
        b.extend(4u32.to_le_bytes());
        b.extend(ft.to_le_bytes());
    }
    if bad_license_type {
        push_s(&mut b, "general.license");
        b.extend(4u32.to_le_bytes());
        b.extend(1u32.to_le_bytes());
    } else if let Some(lic) = license {
        push_s(&mut b, "general.license");
        b.extend(8u32.to_le_bytes());
        push_s(&mut b, lic);
    }
    if let Some(al) = align {
        push_s(&mut b, "general.alignment");
        b.extend(4u32.to_le_bytes());
        b.extend(al.to_le_bytes());
    }
    push_s(&mut b, "w");
    b.extend(1u32.to_le_bytes());
    let n_elem: u64 = if tensor_dt == 8 { 32 } else { 2 };
    b.extend(n_elem.to_le_bytes());
    b.extend(tensor_dt.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    let eff_align = usize::try_from(align.unwrap_or(32).clamp(1, 8192)).unwrap();
    b.resize(b.len().div_ceil(eff_align) * eff_align, 0);
    if tensor_dt == 8 {
        b.extend(vec![0u8; 34]);
    } else {
        b.extend([1.0f32, 2.0f32].iter().flat_map(|v| v.to_le_bytes()));
    }
    b
}

fn mk_gguf_2d(
    arch: &str,
    file_type: u32,
    license: Option<&str>,
    tensor_name: &str,
    tensor_dt: u32,
) -> Vec<u8> {
    let kvc = 2u64 + u64::from(license.is_some());
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend(kvc.to_le_bytes());
    let push_s = |out: &mut Vec<u8>, s: &str| {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    };
    push_s(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    push_s(&mut b, arch);
    push_s(&mut b, "general.file_type");
    b.extend(4u32.to_le_bytes());
    b.extend(file_type.to_le_bytes());
    if let Some(lic) = license {
        push_s(&mut b, "general.license");
        b.extend(8u32.to_le_bytes());
        push_s(&mut b, lic);
    }
    push_s(&mut b, tensor_name);
    b.extend(2u32.to_le_bytes());
    let (d0, payload_len): (u64, usize) = match tensor_dt {
        2 => (32, 18),
        12 => (256, 144),
        14 => (256, 210),
        _ => (4, 16),
    };
    b.extend(d0.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend(tensor_dt.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.resize(b.len().div_ceil(32) * 32, 0);
    b.extend(vec![0u8; payload_len]);
    b
}

#[test]
fn gguf_optional_license_spdx_enforcement_and_large_json_cap() {
    let dir = tdir("gguf_json");
    let ent_for = |rel: &str, len: u64| BundleFileEntry {
        relative_path: rel.into(),
        role: "config".into(),
        byte_length: len,
        sha256: "0".repeat(64),
        blake3: "0".repeat(64),
        pieces_root: None,
        media_type: "application/octet-stream".into(),
    };

    // Valid GGUF from convert_hf_to_gguf.py (architecture + file_type, omitted general.license) passes for both F32 and 2D Q4_0.
    let g_nolic = mk_gguf_custom(Some("qwen3"), Some(0), None, false);
    let p_nolic = dir.join("qwen3-nolic.gguf");
    fs::write(&p_nolic, &g_nolic).unwrap();
    verify_artifact_file_streaming(&p_nolic, &ent_for("qwen3-nolic.gguf", g_nolic.len() as u64))
        .unwrap();

    let g_q4_nolic = mk_gguf_2d("qwen3", 2, None, "blk.0.attn_q.weight", 2);
    let p_q4_nolic = dir.join("qwen3-q4-nolic.gguf");
    fs::write(&p_q4_nolic, &g_q4_nolic).unwrap();
    verify_artifact_file_streaming(
        &p_q4_nolic,
        &ent_for("qwen3-q4-nolic.gguf", g_q4_nolic.len() as u64),
    )
    .unwrap();

    // Valid GGUF with permissive general.license passes.
    let g_oklic = mk_gguf_2d("qwen3", 2, Some("Apache-2.0"), "blk.0.attn_q.weight", 2);
    let p_oklic = dir.join("qwen3-oklic.gguf");
    fs::write(&p_oklic, &g_oklic).unwrap();
    verify_artifact_file_streaming(&p_oklic, &ent_for("qwen3-oklic.gguf", g_oklic.len() as u64))
        .unwrap();

    // Denied licenses, wrong KV types, missing architecture/file_type, missing primary dtype, and disallowed mixed-K fallback all fail closed.
    for (name, raw) in [
        (
            "nc.gguf",
            mk_gguf_custom(Some("qwen3"), Some(0), Some("CC-BY-NC-4.0"), false),
        ),
        (
            "gpl.gguf",
            mk_gguf_custom(Some("qwen3"), Some(0), Some("GPL-3.0"), false),
        ),
        (
            "gpl-only.gguf",
            mk_gguf_custom(Some("qwen3"), Some(0), Some("GPL-3.0-only"), false),
        ),
        (
            "bad-lic-type.gguf",
            mk_gguf_custom(Some("qwen3"), Some(0), None, true),
        ),
        (
            "no-arch.gguf",
            mk_gguf_custom(None, Some(0), Some("Apache-2.0"), false),
        ),
        (
            "no-ft.gguf",
            mk_gguf_custom(Some("qwen3"), None, Some("Apache-2.0"), false),
        ),
        (
            "empty-arch.gguf",
            mk_gguf_opts(Some(""), false, Some(0), false, None, false, None, 0),
        ),
        (
            "bad-arch-type.gguf",
            mk_gguf_opts(None, true, Some(0), false, None, false, None, 0),
        ),
        (
            "bad-ft-type.gguf",
            mk_gguf_opts(Some("qwen3"), false, None, true, None, false, None, 0),
        ),
        (
            "unsupported-ft.gguf",
            mk_gguf_opts(Some("qwen3"), false, Some(999), false, None, false, None, 0),
        ),
        (
            "incompat-dt.gguf",
            mk_gguf_opts(Some("qwen3"), false, Some(0), false, None, false, None, 8),
        ),
        (
            "q4-missing-primary.gguf",
            mk_gguf_custom(Some("qwen3"), Some(2), None, false),
        ),
        (
            "mixedk-core-fallback.gguf",
            mk_gguf_2d("qwen3", 14, None, "blk.0.attn_q.weight", 14),
        ),
        (
            "align-16.gguf",
            mk_gguf_opts(
                Some("qwen3"),
                false,
                Some(0),
                false,
                None,
                false,
                Some(16),
                0,
            ),
        ),
        (
            "align-8192.gguf",
            mk_gguf_opts(
                Some("qwen3"),
                false,
                Some(0),
                false,
                None,
                false,
                Some(8192),
                0,
            ),
        ),
    ] {
        let p = dir.join(name);
        fs::write(&p, &raw).unwrap();
        assert!(
            verify_artifact_file_streaming(&p, &ent_for(name, raw.len() as u64)).is_err(),
            "{name} should be rejected"
        );
    }

    // Valid 4 MiB JSONL line (per spec) passes; >4 MiB JSONL line fails closed.
    let jl_prefix = br#"{"pad":""#;
    let jl_suffix = b"\"}\n";
    let exact_pad = 4_194_304 - jl_prefix.len() - jl_suffix.len();
    let mut jl_ok = Vec::with_capacity(4_194_304);
    jl_ok.extend_from_slice(jl_prefix);
    jl_ok.resize(jl_prefix.len() + exact_pad, b'x');
    jl_ok.extend_from_slice(jl_suffix);
    assert_eq!(jl_ok.len(), 4_194_304);
    let p_jl_ok = dir.join("exact-4m.jsonl");
    fs::write(&p_jl_ok, &jl_ok).unwrap();
    verify_artifact_file_streaming(&p_jl_ok, &ent_for("exact-4m.jsonl", jl_ok.len() as u64))
        .unwrap();

    let mut jl_over = Vec::with_capacity(4_194_305);
    jl_over.extend_from_slice(jl_prefix);
    jl_over.resize(jl_prefix.len() + exact_pad + 1, b'x');
    jl_over.extend_from_slice(jl_suffix);
    let p_jl_over = dir.join("over-4m.jsonl");
    fs::write(&p_jl_over, &jl_over).unwrap();
    assert!(verify_artifact_file_streaming(
        &p_jl_over,
        &ent_for("over-4m.jsonl", jl_over.len() as u64)
    )
    .is_err());

    // Large JSON (1.5 MiB, modeling tokenizer.json / bm25 index) passes; >32 MiB JSON fails closed.
    let pad = "a".repeat(1_500_000);
    let big_ok = format!(r#"{{"pad":"{pad}"}}"#).into_bytes();
    let p_big = dir.join("tokenizer.json");
    fs::write(&p_big, &big_ok).unwrap();
    verify_artifact_file_streaming(&p_big, &ent_for("tokenizer.json", big_ok.len() as u64))
        .unwrap();

    let over_cap = 33_554_432usize + 64;
    let p_over = dir.join("oversized.json");
    let mut over_buf = vec![b' '; over_cap];
    over_buf[0] = b'{';
    over_buf[over_cap - 1] = b'}';
    fs::write(&p_over, &over_buf).unwrap();
    assert!(verify_artifact_file_streaming(
        &p_over,
        &ent_for("oversized.json", over_buf.len() as u64)
    )
    .is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn opt_in_seeding_policy_exit_24_and_safe_purge() {
    let (np0, sp0) = (NodePrivacyPolicy::default(), SeedingPolicy::default());
    let dir = tdir("seed");
    assert!(!sp0.enabled && !np0.allow_seeding);
    fs::write(dir.join("a.tok16"), vec![0x55u8; 20_000]).unwrap();
    let pk = pack_directory(&dir, Some(16_384), "https://m.example/b.torrent", vec![]).unwrap();
    let (d, mut no_bt) = (&pk.descriptor, pk.descriptor.clone());
    no_bt.transports.bittorrent_v2 = None;
    let (mut np_on, mut sp_on) = (np0.clone(), sp0.clone());
    np_on.allow_seeding = true;
    (sp_on.enabled, sp_on.acknowledged_ip_exposure) = (true, true);
    sp_on.bt_listen_port = Some(6881);
    use build_libtorrent_config as lt_cfg;
    let e24 = lt_cfg(&no_bt, &[], &sp_on, &np_on).unwrap_err().exit_code();
    assert!(e24 == EXIT_CODE_SEEDING_UNAVAILABLE && lt_cfg(d, &[], &sp_on, &np0).is_err());
    let peer = SocketAddrV4::new(Ipv4Addr::new(93, 184, 216, 34), 6881);
    let lt = lt_cfg(d, &[peer], &sp0, &np_on).unwrap();
    assert!(lt.anonymous_mode && lt.reject_peer_requests && lt.unchoke_slots_limit == 0);
    let p = Path::new("w.py");
    let cmd = build_libtorrent_worker_command(p, p, &dir, p, false);
    assert!(
        cmd.iter().any(|x| x == "--enable-dht=false") && cmd.iter().any(|x| x == "--zero-upload")
    );
    let (mut reg, id) = (SeedingRegistry::default(), d.bundle_merkle_blake3.as_str());
    let (bdir, out) = (dir.join("bundles").join(id), tdir("out"));
    fs::create_dir_all(&bdir).unwrap();
    fs::copy(dir.join("a.tok16"), bdir.join("a.tok16")).unwrap();
    fs::write(
        dir.join("bundles").join(format!("{id}.verified.json")),
        serde_json::to_vec(d).unwrap(),
    )
    .unwrap();
    reg.add_bundle(d, &bdir, 6881, true, &np_on).unwrap();
    for (dir_p, ok) in [(&out, false), (&bdir, true)] {
        reg.bundles.get_mut(id).unwrap().verified_dir = dir_p.to_string_lossy().into();
        assert_eq!(reg.remove_bundle(id, true, Some(&dir)).is_ok(), ok);
    }
    assert!(out.exists() && !bdir.exists());
    let _ = (fs::remove_dir_all(&dir), fs::remove_dir_all(&out));
}

fn start_tls_test_server(dir: &Path, keep_alive: bool) -> (std::process::Child, PathBuf, String) {
    let (ca_c, ca_k, cert, key) = (
        dir.join("ca.pem"),
        dir.join("ca.key"),
        dir.join("c.pem"),
        dir.join("k.pem"),
    );
    let ka = if keep_alive { "1" } else { "0" };
    let py = "\
import http.server, ssl, subprocess, sys, pathlib
ca_c, ca_k, c, k, ka = sys.argv[1:6]
ext, csr = pathlib.Path(c).with_suffix('.ext'), pathlib.Path(c).with_suffix('.csr')
subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-days','1','-subj','/CN=TestCA','-addext','basicConstraints=critical,CA:TRUE','-addext','keyUsage=critical,keyCertSign,cRLSign','-keyout',ca_k,'-out',ca_c], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.run(['openssl','req','-newkey','rsa:2048','-nodes','-subj','/CN=localhost','-keyout',k,'-out',str(csr)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
ext.write_text('basicConstraints=critical,CA:FALSE\\nkeyUsage=critical,digitalSignature,keyEncipherment\\nextendedKeyUsage=serverAuth\\nsubjectAltName=DNS:localhost,IP:127.0.0.1\\n')
subprocess.run(['openssl','x509','-req','-in',str(csr),'-CA',ca_c,'-CAkey',ca_k,'-CAcreateserial','-out',c,'-days','1','-extfile',str(ext)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
d = bytes(range(64)) if ka == '1' else b'hello-tls-range!'
class H(http.server.BaseHTTPRequestHandler):
 protocol_version = 'HTTP/1.1' if ka == '1' else 'HTTP/1.0'
 def log_message(self, *a): pass
 def do_GET(self):
  if self.path == '/down':
   self.send_response(302); self.send_header('Location', 'http://127.0.0.1:1/f'); self.send_header('Content-Length', '0'); self.end_headers(); return
  rng = self.headers.get('Range', f'bytes=0-{len(d)-1}')
  s, e = [int(x) for x in rng.split('=')[1].split('-')]
  chunk = d[s:e+1]
  self.send_response(206); self.send_header('Content-Range', f'bytes {s}-{e}/{len(d)}')
  self.send_header('Content-Length', str(len(chunk))); self.send_header('ETag', '\"t1\"')
  if ka == '1': self.send_header('Connection', 'keep-alive')
  self.end_headers(); self.wfile.write(chunk)
s = http.server.HTTPServer(('127.0.0.1', 0), H)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(c, k)
s.socket = ctx.wrap_socket(s.socket, server_side=True)
print(s.server_address[1], flush=True)
for _ in range(6):
 try: s.handle_request()
 except Exception: pass
";
    let mut pcmd = Command::new("python3");
    pcmd.args([
        "-c",
        py,
        ca_c.to_str().unwrap(),
        ca_k.to_str().unwrap(),
        cert.to_str().unwrap(),
        key.to_str().unwrap(),
        ka,
    ]);
    pcmd.stdout(Stdio::piped()).stderr(Stdio::null());
    let mut ch = pcmd.spawn().unwrap();
    let mut ps = String::new();
    let _ = BufReader::new(ch.stdout.take().unwrap()).read_line(&mut ps);
    (ch, ca_c, ps.trim().to_owned())
}

#[test]
fn in_process_rustls_keepalive_reuse_and_native_roots() {
    let tls_dir = tdir("tls_ka");
    let (mut ch, ca_c, port) = start_tls_test_server(&tls_dir, true);
    let url = format!("https://127.0.0.1:{port}/chunk.tok16");

    // Native root store rejects untrusted test CA.
    let cli_bad = HttpMirrorClient::new();
    assert!(cli_bad
        .fetch_range(&url, 0, 15, 64, None, &pcfg(None))
        .is_err());

    // Custom PEM CA succeeds AND reuses ONE pooled TLS connection across 3 Range requests!
    let cli = HttpMirrorClient::new();
    let tc = pcfg(Some(ca_c));
    let (b0, et0) = cli.fetch_range(&url, 0, 15, 64, None, &tc).unwrap();
    let (b1, _) = cli
        .fetch_range(&url, 16, 31, 64, et0.as_deref(), &tc)
        .unwrap();
    let (b2, _) = cli
        .fetch_range(&url, 32, 47, 64, et0.as_deref(), &tc)
        .unwrap();
    assert_eq!(b0, (0u8..16).collect::<Vec<_>>());
    assert_eq!(b1, (16u8..32).collect::<Vec<_>>());
    assert_eq!(b2, (32u8..48).collect::<Vec<_>>());
    assert_eq!(cli.requests_attempted(), 3);
    assert_eq!(
        cli.connections_opened(),
        1,
        "keep-alive TLS pool must reuse single socket across Range requests"
    );

    let _ = (ch.kill(), ch.wait(), fs::remove_dir_all(&tls_dir));
}

#[test]
fn metadata_descriptor_pinned_third_party_dataset_curator() {
    let vp = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/v1/golden-vectors.v1.json");
    let gv: JsonValue = parse_strict_ijson(&fs::read(vp).unwrap()).unwrap();
    let graw = canonicalize_jcs(gv.get("metadata_torrent_descriptor").unwrap()).unwrap();
    let recs = gv.get("public_records").unwrap().as_array().unwrap();
    let jval = |r: &JsonValue| -> serde_json::Value {
        serde_json::from_slice(&canonicalize_jcs(r).unwrap()).unwrap()
    };

    let (alice_sk, bob_sk, charlie_sk) = (
        SigningKey::from_bytes(&[0x11; 32]),
        SigningKey::from_bytes(&[0x44; 32]),
        SigningKey::from_bytes(&[0x77; 32]),
    );
    let alice_pk = z32_encode(&alice_sk.verifying_key().to_bytes());
    let bob_pk = z32_encode(&bob_sk.verifying_key().to_bytes());
    let sdir = tdir("mtd_3p");
    let put_ref = |path: &str, auth: &str, raw: &[u8]| {
        let p = sdir.join(path.trim_start_matches('/'));
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, raw).unwrap();
        let (pr, _) = compute_bep52_merkle(raw, METADATA_TORRENT_PIECE_LENGTH).unwrap();
        let (sh, b3) = (hex::encode(Sha256::digest(raw)), blake3::hash(raw).to_hex());
        serde_json::json!({"canonical_storage_path":path,"author_pubkey":auth,"byte_length":raw.len(),"sha256":sh,"blake3":b3.as_str(),"pieces_root":pr.unwrap()})
    };

    // Bob curates a third-party DatasetManifest under Bob's own project slug.
    let (bob_slug, mut bob_ds) = ("bob-curated-corpus", jval(&recs[1]));
    let shards_m = bob_ds["shards_merkle_blake3"].as_str().unwrap().to_owned();
    let bob_did = ck_core::paths::compute_dataset_id(&bob_pk, bob_slug, &shards_m).unwrap();
    let bob_urn = ck_core::paths::compute_dataset_urn(&bob_pk, bob_slug, &bob_did).unwrap();
    let bob_ds_path = ck_core::paths::build_dataset_path(bob_slug, &bob_did).unwrap();
    bob_ds["project_slug"] = serde_json::json!(bob_slug);
    bob_ds["dataset_id"] = serde_json::json!(bob_did);
    bob_ds["dataset_urn"] = serde_json::json!(bob_urn);
    let (_, bob_ds_raw) = resign_rec(bob_ds.clone(), &bob_sk, &bob_ds_path);
    let bob_ds_b3 = blake3::hash(&bob_ds_raw).to_hex().to_string();
    let bob_ds_uri = format!("pubky://{bob_pk}{bob_ds_path}");

    // Alice's ProjectRecord & ExperimentRecord pinning Bob's DatasetManifest by URI + record_blake3 + dataset_urn.
    let (proj_raw, proj_path, exp_path) = (
        canonicalize_jcs(&recs[0]).unwrap(),
        rpath(&recs[0]),
        rpath(&recs[2]),
    );
    let mut alice_exp = jval(&recs[2]);
    alice_exp["dataset_manifest_ref"]["manifest_uri"] = serde_json::json!(bob_ds_uri);
    alice_exp["dataset_manifest_ref"]["record_blake3"] = serde_json::json!(bob_ds_b3);
    alice_exp["dataset_manifest_ref"]["dataset_urn"] = serde_json::json!(bob_urn);
    let (_, alice_exp_raw) = resign_rec(alice_exp.clone(), &alice_sk, exp_path);

    let srv = LocalRangeMirrorServer::start_bundle_dir(&sdir, "records", F::Ok).unwrap();
    let base = format!("{}records/", srv.base_url());
    let (cli, pc, auth) = (
        HttpMirrorClient::new(),
        pcfg(None),
        HashSet::from([alice_pk.as_str()]),
    );
    let run_mtd = |mut rs: Vec<serde_json::Value>| {
        rs.sort_by_key(|v| v["canonical_storage_path"].as_str().unwrap().to_owned());
        let mut b: serde_json::Value = serde_json::from_slice(&graw).unwrap();
        b.as_object_mut().unwrap().remove("publisher_signature");
        b["publisher_pubkey"] = serde_json::json!(alice_pk);
        b["https_records_base_urls"] = serde_json::json!([base]);
        b["records"] = serde_json::json!(rs);
        let pre = [ck_core::METADATA_TORRENT_SIG_DOMAIN, &jcs_val(&b)].concat();
        let sig = URL_SAFE_NO_PAD.encode(alice_sk.sign(&pre).to_bytes());
        b["publisher_signature"] = serde_json::json!({"alg":"Ed25519","signer":alice_pk,"canonicalization":"JCS-RFC8785","sig":sig});
        fetch_verified_metadata_records(b.to_string().as_bytes(), &auth, &pc, &cli)
    };

    let pr_ref = put_ref(proj_path, &alice_pk, &proj_raw);
    let ae_ref = put_ref(exp_path, &alice_pk, &alice_exp_raw);
    let bd_ref = put_ref(&bob_ds_path, &bob_pk, &bob_ds_raw);
    // Positive: Alice's authorized ExperimentRecord pins Bob's third-party DatasetManifest.
    assert_eq!(
        run_mtd(vec![pr_ref.clone(), ae_ref.clone(), bd_ref])
            .unwrap()
            .1
            .len(),
        3
    );
    // Negative 1: Unpinned third-party DatasetManifest fails closed.
    assert!(matches!(
        run_mtd(vec![
            pr_ref.clone(),
            put_ref(&bob_ds_path, &bob_pk, &bob_ds_raw)
        ]),
        Err(P2pError::Descriptor(_))
    ));
    // Negative 2: Tampered record_blake3 mismatches experiment pin -> fails closed.
    bob_ds["created_at"] = serde_json::json!(bob_ds["created_at"].as_u64().unwrap() + 1);
    let (_, bob_bad_raw) = resign_rec(bob_ds, &bob_sk, &bob_ds_path);
    assert!(matches!(
        run_mtd(vec![
            pr_ref.clone(),
            ae_ref,
            put_ref(&bob_ds_path, &bob_pk, &bob_bad_raw)
        ]),
        Err(P2pError::Descriptor(_))
    ));
    // Negative 3: Unauthorized Charlie ExperimentRecord claiming Alice's project fails closed.
    let (charlie_pk, charlie_exp_raw) = resign_rec(alice_exp, &charlie_sk, exp_path);
    let bd_good = put_ref(&bob_ds_path, &bob_pk, &bob_ds_raw);
    assert!(matches!(
        run_mtd(vec![
            pr_ref.clone(),
            put_ref(exp_path, &charlie_pk, &charlie_exp_raw),
            bd_good
        ]),
        Err(P2pError::Descriptor(_))
    ));
    // P1-2: Descriptor resolves authority for all records (revoked direct/delegated contrib, retired rdel, ForkRecord).
    let (t0, teff, tc) = (
        1_797_768_000_000_000u64,
        1_797_768_000_100_000,
        1_797_768_000_020_000,
    );
    let pj = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
    let tid = |u: u64| -> String {
        let a = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
        (0..13)
            .map(|i| a[(((u << 1) >> (60 - i * 5)) & 31) as usize] as char)
            .collect()
    };
    let cs = |sk: &SigningKey, d: &[u8], b: &str| -> String {
        let p = z32_encode(&sk.verifying_key().to_bytes());
        let s = URL_SAFE_NO_PAD.encode(sk.sign(&[d, &jcs_val(&pj(b))].concat()).to_bytes());
        format!(
            r#"{{"alg":"Ed25519","signer":"{p}","canonicalization":"JCS-RFC8785","sig":"{s}"}}"#
        )
    };
    let (pu, pb3) = (
        format!("pubky://{alice_pk}{proj_path}"),
        blake3::hash(&proj_raw).to_hex(),
    );
    let (did, dt0, dex) = (tid(t0 + 10_000), t0 + 10_000, t0 + 200_000);
    let dp = format!("/pub/common-knowledge/v1/keys/delegations/{did}.json");
    let db = format!(
        r#"{{"schema_version":"common-knowledge.key-delegation.v1.1","delegation_id":"{did}","issuer_pubkey":"{alice_pk}","delegate_pubkey":"{charlie_pk}","allowed_record_types":["ContributionRecord"],"not_before":{dt0},"expires_at":{dex},"project_uri":"{pu}","experiment_uri":null}}"#
    );
    let ds = cs(&charlie_sk, ck_core::KEY_DELEGATION_COUNTERSIG_DOMAIN, &db);
    let dv = pj(&format!(
        r#"{{"created_at":{dt0},"delegate_signature":{ds},{}"#,
        &db[1..]
    ));
    let dr = put_ref(&dp, &alice_pk, &resign_rec(dv, &alice_sk, &dp).1);
    let du = format!("pubky://{alice_pk}{dp}");
    let g4 = |k| recs[4].get(k).unwrap().as_str().unwrap();
    let mc = |ts, sk: &SigningKey, u: Option<&str>| {
        let (id, mut v) = (tid(ts), jval(&recs[4]));
        let (sl, ei, sb) = (g4("project_slug"), g4("experiment_id"), g4("step_bucket"));
        let cp = format!("/pub/common-knowledge/v1/contributions/{sl}/{ei}/{sb}/{id}.json");
        (v["timestamp_id"], v["created_at"]) = (serde_json::json!(id), serde_json::json!(ts));
        if let Some(x) = u {
            v["ext"] = serde_json::json!({"key_delegation_uri": x});
        }
        let (pk, raw) = resign_rec(v, sk, &cp);
        put_ref(&cp, &pk, &raw)
    };
    let (cdir, cdel) = (mc(tc, &alice_sk, None), mc(tc + 1, &charlie_sk, Some(&du)));
    let cexp = mc(t0 + 300_000, &charlie_sk, Some(&du));
    let mr = |rid: u64, mode: &str, ex: &str| {
        let id = tid(rid);
        let rp = format!("/pub/common-knowledge/v1/keys/rotations/{id}.json");
        let s = format!(
            r#"{{"schema_version":"common-knowledge.key-rotation.v1.1","rotation_id":"{id}","seq":1,"prev_rotation_blake3":null,"mode":"{mode}","created_at":{rid},"old_pubkey":"{alice_pk}",{ex}}}"#
        );
        put_ref(&rp, &alice_pk, &resign_rec(pj(&s), &alice_sk, &rp).1)
    };
    let r1id = tid(t0 + 1_000);
    let r1b = format!(
        r#"{{"schema_version":"common-knowledge.key-rotation.v1.1","rotation_id":"{r1id}","seq":1,"old_pubkey":"{alice_pk}","new_pubkey":"{bob_pk}","effective_at":{teff}}}"#
    );
    let r1s = cs(&bob_sk, ck_core::KEY_ROTATION_NEW_KEY_DOMAIN, &r1b);
    let r1x = format!(
        r#""new_pubkey":"{bob_pk}","effective_at":{teff},"revoked_from":null,"recovery_pubkey":null,"revoked_delegation_id":null,"new_key_signature":{r1s}"#
    );
    let (rot1, rf) = (mr(t0 + 1_000, "rotate", &r1x), t0 + 15_000);
    let rb = r#""new_pubkey":null,"effective_at":null,"recovery_pubkey":null,"new_key_signature":null,"reason":"r""#;
    let rvx = format!(r#"{rb},"revoked_from":{rf},"revoked_delegation_id":null"#);
    let rdx = format!(r#"{rb},"revoked_from":{rf},"revoked_delegation_id":"{did}""#);
    let (rev_a, rd_ret) = (mr(rf, "revoke", &rvx), mr(teff, "revoke_delegation", &rdx));
    let (mut fv, mut fv_m, fmid) = (jval(&recs[15]), jval(&recs[15]), tid(t0 + 25_000));
    let (fp, fp2) = (
        rpath(&recs[15]),
        format!("/pub/common-knowledge/v1/forks/olmicro-150m-diloco/{fmid}.json"),
    );
    (fv["new_project_uri"], fv["new_project_blake3"]) =
        (pj(&format!(r#""{pu}""#)), pj(&format!(r#""{pb3}""#)));
    (fv_m["timestamp_id"], fv_m["created_at"]) =
        (serde_json::json!(fmid), serde_json::json!(t0 + 25_000));
    (fv_m["parent_project_uri"], fv_m["parent_project_blake3"]) = (
        fv["new_project_uri"].clone(),
        fv["new_project_blake3"].clone(),
    );
    let fk_bad = put_ref(fp, &charlie_pk, &resign_rec(fv, &charlie_sk, fp).1);
    let fk_miss_np = put_ref(&fp2, &charlie_pk, &resign_rec(fv_m, &charlie_sk, &fp2).1);
    assert_eq!(
        run_mtd(vec![pr_ref.clone(), dr.clone(), cdel.clone()])
            .unwrap()
            .1
            .len(),
        3
    );
    for mut bad in [
        vec![rev_a, cdir],
        vec![cdel.clone()],
        vec![dr.clone(), cexp],
        vec![rot1, dr, cdel, rd_ret],
        vec![fk_bad],
        vec![fk_miss_np],
    ] {
        bad.insert(0, pr_ref.clone());
        assert!(matches!(run_mtd(bad), Err(P2pError::Descriptor(_))));
    }
    let _ = fs::remove_dir_all(&sdir);
}

#[test]
fn symlink_hardening_and_resumable_partial_pieces_with_wire_budget() {
    let (src, tok) = (tdir("res_src"), vec![0x37u8; 40_000]);
    fs::write(src.join("tokens.tok16"), &tok).unwrap();
    fs::write(src.join("meta.json"), br#"{"step":5}"#).unwrap();

    #[cfg(unix)]
    {
        let sym_root = tdir("sym_root_parent").join("link_dir");
        std::os::unix::fs::symlink(&src, &sym_root).unwrap();
        assert!(pack_directory(
            &sym_root,
            Some(16_384),
            "https://m.example/b.torrent",
            vec![]
        )
        .is_err());
        let with_sym = tdir("with_sym_file");
        fs::write(with_sym.join("real.tok16"), &tok).unwrap();
        std::os::unix::fs::symlink(with_sym.join("real.tok16"), with_sym.join("link.tok16"))
            .unwrap();
        assert!(pack_directory(
            &with_sym,
            Some(16_384),
            "https://m.example/b.torrent",
            vec![]
        )
        .is_err());
        let e = BundleFileEntry {
            relative_path: "link.tok16".into(),
            role: "data".into(),
            byte_length: tok.len() as u64,
            sha256: "0".repeat(64),
            blake3: "0".repeat(64),
            pieces_root: None,
            media_type: "application/octet-stream".into(),
        };
        assert!(verify_artifact_file_streaming(&with_sym.join("link.tok16"), &e).is_err());
        let _ = (
            fs::remove_dir_all(sym_root.parent().unwrap()),
            fs::remove_dir_all(&with_sym),
        );
    }

    let pk = pack_directory(&src, Some(16_384), "https://m.example/b.torrent", vec![]).unwrap();
    let parsed = parse_and_verify_v2_torrent(&pk.torrent_bytes, None, None).unwrap();
    let nm = &pk.descriptor.info_name;
    let srv_bad_p1 = LocalRangeMirrorServer::start_bundle_dir(&src, nm, F::CorruptPiece1).unwrap();
    let srv_ok = LocalRangeMirrorServer::start_bundle_dir(&src, nm, F::Ok).unwrap();
    let mir = |u: String| HttpsMirrorDescriptor {
        base_url: u,
        bep19_webseed: true,
        supports_range: true,
    };
    let (cli, pc) = (HttpMirrorClient::new(), pcfg(None));

    let te = pk
        .descriptor
        .files
        .iter()
        .find(|f| f.relative_path == "tokens.tok16")
        .unwrap();
    let ls = parsed
        .piece_layers
        .get(te.pieces_root.as_deref().unwrap())
        .map(Vec::as_slice);
    let (rdir, mut d_bad, mut d_ok) = (
        tdir("partial_keep"),
        pk.descriptor.clone(),
        pk.descriptor.clone(),
    );
    let dest = rdir.join("tokens.tok16");
    d_bad.transports.https_mirrors = vec![mir(srv_bad_p1.base_url())];
    assert!(download_file_resumable(&d_bad, te, ls, &dest, None, &pc, &cli).is_err());
    assert!(dest.exists() && fs::metadata(&dest).unwrap().len() >= 16_384);
    d_ok.transports.https_mirrors = vec![mir(srv_ok.base_url())];
    assert_eq!(
        download_file_resumable(&d_ok, te, ls, &dest, None, &pc, &cli).unwrap(),
        (tok.len() - 16_384) as u64
    );

    // Multi-mirror bundle fetch: Mirror 0 serves piece 0 + fails piece 1 -> Mirror 1 fetches ONLY remaining 2 pieces!
    let srv_bad_p1_b =
        LocalRangeMirrorServer::start_bundle_dir(&src, nm, F::CorruptPiece1).unwrap();
    let srv_ok_b = LocalRangeMirrorServer::start_bundle_dir(&src, nm, F::Ok).unwrap();
    let (mut d_multi, store) = (pk.descriptor.clone(), tdir("partial_bundle"));
    d_multi.transports.https_mirrors = vec![mir(srv_bad_p1_b.base_url()), mir(srv_ok_b.base_url())];
    let verified_dir =
        fetch_verified_bundle(&d_multi, Some(&pk.torrent_bytes), &store, &pc, &cli).unwrap();
    assert_eq!(fs::read(verified_dir.join("tokens.tok16")).unwrap(), tok);
    assert_eq!(srv_ok_b.request_count(), 2);

    // 1.5x wire byte budget fail-closed check: repeated corruption across mirrors caps retries.
    let (s1, s2, s3) = (
        LocalRangeMirrorServer::start_bundle_dir(&src, nm, F::Corrupt0).unwrap(),
        LocalRangeMirrorServer::start_bundle_dir(&src, nm, F::Corrupt0).unwrap(),
        LocalRangeMirrorServer::start_bundle_dir(&src, nm, F::Corrupt0).unwrap(),
    );
    let (mut d_budget, bdir) = (pk.descriptor.clone(), tdir("budget_fail"));
    d_budget.transports.https_mirrors =
        vec![mir(s1.base_url()), mir(s2.base_url()), mir(s3.base_url())];
    let err = download_file_resumable(
        &d_budget,
        te,
        ls,
        &bdir.join("tokens.tok16"),
        None,
        &pc,
        &cli,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        P2pError::RangeProtocol(_) | P2pError::Integrity(_)
    ));
    assert!(s1.request_count() + s2.request_count() + s3.request_count() <= 4);
    for d in [src, rdir, store, bdir] {
        let _ = fs::remove_dir_all(d);
    }
}

#[test]
fn bt_worker_transport_dispatch_and_live_dht_seeding_loop() {
    let src = tdir("bt_src");
    let tok = vec![0x42u8; 20_000];
    fs::write(src.join("model.safetensors"), mk_st(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    fs::write(src.join("tokens.tok16"), &tok).unwrap();
    let pk = pack_directory(&src, Some(16_384), "https://m.example/b.torrent", vec![]).unwrap();
    let bt = pk.descriptor.transports.bittorrent_v2.as_ref().unwrap();
    let worker = default_worker_script_path();
    assert!(
        worker.is_file(),
        "ck_bt_worker.py must exist under crates/ck-p2p/scripts/"
    );

    // 1. Validate ck_bt_worker.py --dry-run-config accepts strict v2-only + enable_dht=false and rejects violations.
    let dry = tdir("bt_dry");
    let tp = dry.join("b.torrent");
    let cp = dry.join("cfg.json");
    fs::write(&tp, &pk.torrent_bytes).unwrap();
    let peer = SocketAddrV4::new(Ipv4Addr::new(93, 184, 216, 34), 6881);
    let iso = build_libtorrent_config(
        &pk.descriptor,
        &[peer],
        &SeedingPolicy::default(),
        &NodePrivacyPolicy::default(),
    )
    .unwrap();
    fs::write(&cp, serde_json::to_string_pretty(&iso).unwrap()).unwrap();

    let run_dry = |t: &Path, c: &Path, dht_arg: &str| {
        Command::new("python3")
            .args([
                worker.to_str().unwrap(),
                "--torrent",
                t.to_str().unwrap(),
                "--dir",
                dry.join("dl").to_str().unwrap(),
                "--config",
                c.to_str().unwrap(),
                dht_arg,
                "--zero-upload",
                "--dry-run-config",
            ])
            .output()
            .unwrap()
    };
    let ok_out = run_dry(&tp, &cp, "--enable-dht=false");
    assert!(
        ok_out.status.success(),
        "{}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let dry_json: serde_json::Value = serde_json::from_slice(&ok_out.stdout).unwrap();
    assert_eq!(dry_json["ok"], true);
    assert_eq!(dry_json["settings"]["enable_dht"], false);
    assert_eq!(dry_json["settings"]["unchoke_slots_limit"], 0);
    assert_eq!(dry_json["meta"]["btih_v2"], bt.btih_v2);

    // Negative: --enable-dht=true, config enable_dht=true, and hybrid v1+v2 torrent rejected.
    assert!(!run_dry(&tp, &cp, "--enable-dht=true").status.success());
    let mut bad_iso: serde_json::Value = serde_json::to_value(&iso).unwrap();
    bad_iso["enable_dht"] = serde_json::json!(true);
    let bad_cp = dry.join("bad_cfg.json");
    fs::write(&bad_cp, serde_json::to_string(&bad_iso).unwrap()).unwrap();
    assert!(!run_dry(&tp, &bad_cp, "--enable-dht=false").status.success());
    let hybrid_tp = dry.join("hybrid.torrent");
    fs::write(&hybrid_tp, b"d4:infod9:file treed4:a.pyde4:name1:b12:meta versionii2e12:piece lengthi16384e6:pieces20:01234567890123456789ee").unwrap();
    assert!(!run_dry(&hybrid_tp, &cp, "--enable-dht=false")
        .status
        .success());

    // 2. FetchTransport::Auto falls back to HTTPS when BT worker exits 24 (libtorrent unavailable) or no peers.
    let nm = &pk.descriptor.info_name;
    let srv = LocalRangeMirrorServer::start_bundle_dir(&src, nm, F::Ok).unwrap();
    let mut d_https = pk.descriptor.clone();
    d_https.transports.https_mirrors = vec![HttpsMirrorDescriptor {
        base_url: srv.base_url(),
        bep19_webseed: true,
        supports_range: true,
    }];
    let (cli, pc) = (HttpMirrorClient::new(), pcfg(None));
    let st_auto = tdir("auto_fb");
    let auto_opts = BtFetchOptions {
        explicit_peers: vec![peer],
        ..Default::default()
    };
    let auto_dir = fetch_verified_bundle_with_transport(
        &d_https,
        Some(&pk.torrent_bytes),
        &st_auto,
        FetchTransport::Auto,
        &pc,
        &auto_opts,
        &cli,
    )
    .unwrap();
    assert!(auto_dir.join("model.safetensors").is_file());

    // 3. FetchTransport::Bt with mock worker: valid bundle promotes; tampered safetensors fails closed!
    let mock_ok = dry.join("mock_ok.py");
    fs::write(
        &mock_ok,
        format!(
            "#!/usr/bin/env python3\nimport argparse, shutil, pathlib\nap=argparse.ArgumentParser()\nap.add_argument('--torrent')\nap.add_argument('--dir')\nap.add_argument('--config')\nap.add_argument('--enable-dht')\nap.add_argument('--zero-upload', action='store_true')\nap.add_argument('--seed', action='store_true')\nap.add_argument('--timeout-secs', default='10')\na=ap.parse_args()\nassert a.enable_dht=='false'\nshutil.copytree({:?}, pathlib.Path(a.dir)/{:?}, dirs_exist_ok=True)\n",
            src.to_str().unwrap(),
            nm
        ),
    )
    .unwrap();
    let st_bt_ok = tdir("bt_ok");
    let bt_ok_opts = BtFetchOptions {
        explicit_peers: vec![peer],
        worker_script: Some(mock_ok),
        ..Default::default()
    };
    let bt_dir = fetch_verified_bundle_with_transport(
        &pk.descriptor,
        Some(&pk.torrent_bytes),
        &st_bt_ok,
        FetchTransport::Bt,
        &pc,
        &bt_ok_opts,
        &cli,
    )
    .unwrap();
    assert_eq!(fs::read(bt_dir.join("tokens.tok16")).unwrap(), tok);

    // Negative BT: mock worker injects tampered safetensors -> post-download ck-core verification rejects!
    let mock_bad = dry.join("mock_bad.py");
    fs::write(
        &mock_bad,
        format!(
            "#!/usr/bin/env python3\nimport argparse, shutil, pathlib\nap=argparse.ArgumentParser()\nap.add_argument('--torrent')\nap.add_argument('--dir')\nap.add_argument('--config')\nap.add_argument('--enable-dht')\nap.add_argument('--zero-upload', action='store_true')\nap.add_argument('--seed', action='store_true')\nap.add_argument('--timeout-secs', default='10')\na=ap.parse_args()\ndst=pathlib.Path(a.dir)/{:?}\nshutil.copytree({:?}, dst, dirs_exist_ok=True)\n(dst/'tokens.tok16').write_bytes(b'\\x00'*20000)\n",
            nm,
            src.to_str().unwrap()
        ),
    )
    .unwrap();
    let st_bt_bad = tdir("bt_bad");
    let bt_bad_opts = BtFetchOptions {
        explicit_peers: vec![peer],
        worker_script: Some(mock_bad),
        ..Default::default()
    };
    assert!(fetch_verified_bundle_with_transport(
        &pk.descriptor,
        Some(&pk.torrent_bytes),
        &st_bt_bad,
        FetchTransport::Bt,
        &pc,
        &bt_bad_opts,
        &cli,
    )
    .is_err());
    assert!(!st_bt_bad
        .join("bundles")
        .join(&pk.descriptor.bundle_merkle_blake3)
        .exists());

    // 4. Live local ck-dht testnet: run_seeding_loop announces btih_v2 and read-only get_peers discovers our listen port!
    let mut boot = ck_dht::CkDhtNode::bind(
        "127.0.0.1:0".parse().unwrap(),
        ck_dht::DhtPrivacyConfig::local_testnet(true, false, false),
    )
    .unwrap();
    let boot_addr: SocketAddr = boot.local_addr();

    let mut reg = SeedingRegistry::default();
    let np_on = NodePrivacyPolicy {
        allow_seeding: true,
        allow_private_ip_mirrors: true,
        ..Default::default()
    };
    reg.add_bundle(&pk.descriptor, &bt_dir, 6889, true, &np_on)
        .unwrap();

    // Negative: seeding loop rejects default disabled privacy policy.
    assert!(matches!(
        run_seeding_loop(&reg, &SeedLoopConfig::default()),
        Err(P2pError::Policy(_))
    ));

    let loop_cfg = SeedLoopConfig {
        dht_bind_addr: "127.0.0.1:0".parse().unwrap(),
        dht_bootstrap: vec![boot_addr],
        node_policy: np_on,
        seeding_policy: SeedingPolicy {
            enabled: true,
            acknowledged_ip_exposure: true,
            announce_peer: true,
            ..Default::default()
        },
        announce_interval: std::time::Duration::from_millis(50),
        max_cycles: Some(1),
        ..Default::default()
    };
    let reports = run_seeding_loop(&reg, &loop_cfg).unwrap();
    assert_eq!(reports.len(), 1);
    let bid = &pk.descriptor.bundle_merkle_blake3;
    assert!(
        *reports[0].announced.get(bid).unwrap_or(&0) >= 1,
        "seed loop must announce btih_v2 to bootstrap DHT node"
    );

    let reader = ck_dht::CkDhtNode::bind(
        "127.0.0.1:0".parse().unwrap(),
        ck_dht::DhtPrivacyConfig::local_testnet(false, false, false),
    )
    .unwrap();
    let found = reader.get_peers(&bt.btih_v2, &[boot_addr]).unwrap();
    assert!(
        found.contains(&SocketAddr::V4(SocketAddrV4::new(
            Ipv4Addr::LOCALHOST,
            6889
        ))),
        "read-only get_peers must discover announced peer 127.0.0.1:6889, got {found:?}"
    );
    boot.shutdown().unwrap();

    for d in [src, dry, st_auto, st_bt_ok, st_bt_bad] {
        let _ = fs::remove_dir_all(d);
    }
}

#[test]
fn round2_bt_parity_ssrf_deadlines_persistent_resume_wire_budget_and_sbom() {
    use std::io::{Read as _, Write as _};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    let src = tdir("r2_src");
    let tok: Vec<u8> = (0..22_000u32)
        .flat_map(|i| ((i % 256) as u16).to_le_bytes())
        .collect();
    fs::write(src.join("meta.json"), br#"{"ok":true}"#).unwrap();
    fs::write(src.join("tokens.tok16"), &tok).unwrap();
    let pub_mir = HttpsMirrorDescriptor {
        base_url: "https://mirror.example.org/ck/".into(),
        bep19_webseed: true,
        supports_range: true,
    };
    let pk = pack_directory(
        &src,
        Some(16_384),
        "https://mirror.example.org/ck/b.torrent",
        vec![pub_mir],
    )
    .unwrap();
    let bt = pk.descriptor.transports.bittorrent_v2.as_ref().unwrap();
    let worker = default_worker_script_path();
    let dry = tdir("r2_dry");
    let tp = dry.join("b.torrent");
    fs::write(&tp, &pk.torrent_bytes).unwrap();

    // R2-7 & R2-9: Rust-serialized LibtorrentIsolationConfig round-trips into ck_bt_worker.py
    // in BOTH --zero-upload AND --seed modes with canonical listen_interfaces / injected_peers!
    let peer = SocketAddrV4::new(Ipv4Addr::new(93, 184, 216, 34), 6881);
    let iso_dl = build_libtorrent_config(
        &pk.descriptor,
        &[peer],
        &SeedingPolicy::default(),
        &NodePrivacyPolicy::default(),
    )
    .unwrap();
    let cp_dl = dry.join("cfg_dl.json");
    fs::write(&cp_dl, serde_json::to_string_pretty(&iso_dl).unwrap()).unwrap();
    let out_dl = Command::new("python3")
        .args([
            worker.to_str().unwrap(),
            "--torrent",
            tp.to_str().unwrap(),
            "--dir",
            dry.join("dl").to_str().unwrap(),
            "--config",
            cp_dl.to_str().unwrap(),
            "--enable-dht=false",
            "--zero-upload",
            "--dry-run-config",
        ])
        .output()
        .unwrap();
    assert!(
        out_dl.status.success(),
        "{}",
        String::from_utf8_lossy(&out_dl.stderr)
    );
    let j_dl: serde_json::Value = serde_json::from_slice(&out_dl.stdout).unwrap();
    assert_eq!(
        j_dl["peer_count"], 1,
        "injected_peers must round-trip from Rust"
    );
    assert_eq!(
        j_dl["web_seed_count"], 0,
        "libtorrent web_seeds disabled; Rust HttpMirrorClient owns BEP 19"
    );
    assert_eq!(j_dl["settings"]["listen_interfaces"], "0.0.0.0:0");
    assert_eq!(j_dl["settings"]["unchoke_slots_limit"], 0);
    assert_eq!(j_dl["settings"]["num_optimistic_unchoke_slots"], 0);
    assert_eq!(j_dl["settings"]["allowed_fast_set_size"], 0);
    assert_eq!(j_dl["settings"]["suggest_mode"], 0);
    assert_eq!(j_dl["settings"]["upload_rate_limit"], 0);
    assert_eq!(j_dl["settings"]["enable_incoming_tcp"], false);
    assert_eq!(j_dl["settings"]["enable_incoming_utp"], false);
    assert_eq!(j_dl["zero_upload_guards"]["reject_peer_requests"], true);
    assert_eq!(j_dl["zero_upload_guards"]["max_uploads"], 0);
    assert_eq!(j_dl["zero_upload_guards"]["allowed_fast_set_size"], 0);
    assert_eq!(
        j_dl["zero_upload_guards"]["enforcement_mechanism"],
        "choke_all_plus_allowed_fast_zero_plus_upload_abort"
    );

    let iso_seed = build_libtorrent_config(
        &pk.descriptor,
        &[],
        &SeedingPolicy {
            enabled: true,
            acknowledged_ip_exposure: true,
            bt_listen_port: Some(6881),
            ..Default::default()
        },
        &NodePrivacyPolicy {
            allow_seeding: true,
            ..Default::default()
        },
    )
    .unwrap();
    let cp_seed = dry.join("cfg_seed.json");
    fs::write(&cp_seed, serde_json::to_string_pretty(&iso_seed).unwrap()).unwrap();
    let out_seed = Command::new("python3")
        .args([
            worker.to_str().unwrap(),
            "--torrent",
            tp.to_str().unwrap(),
            "--dir",
            dry.join("seed_dl").to_str().unwrap(),
            "--config",
            cp_seed.to_str().unwrap(),
            "--enable-dht=false",
            "--seed",
            "--dry-run-config",
        ])
        .output()
        .unwrap();
    assert!(
        out_seed.status.success(),
        "{}",
        String::from_utf8_lossy(&out_seed.stderr)
    );
    let j_seed: serde_json::Value = serde_json::from_slice(&out_seed.stdout).unwrap();
    assert_eq!(j_seed["settings"]["listen_interfaces"], "0.0.0.0:6881");
    assert_eq!(j_seed["settings"]["unchoke_slots_limit"], 8);

    // R2-7 & R3-3: torrents with embedded announce, url-list, httpseeds, or nodes MUST be rejected by ck_bt_worker.py.
    for (fname, prefix) in [
        (
            "tracked.torrent",
            b"d8:announce24:http://tracker.invalid/a".as_slice(),
        ),
        (
            "urllist.torrent",
            b"d8:url-list28:https://mirror.example.org/a".as_slice(),
        ),
        (
            "httpseeds.torrent",
            b"d9:httpseeds28:https://mirror.example.org/a".as_slice(),
        ),
        ("nodes.torrent", b"d5:nodesll9:127.0.0.1i6881eee".as_slice()),
    ] {
        // Insert key at sorted bencode top-level position (before "info" for announce/httpseeds, after "info" for nodes/url-list).
        let raw = if fname == "tracked.torrent" || fname == "httpseeds.torrent" {
            let mut v = Vec::new();
            v.extend_from_slice(prefix);
            v.extend_from_slice(&pk.torrent_bytes[1..]);
            v
        } else {
            let mut v = pk.torrent_bytes[..pk.torrent_bytes.len() - 1].to_vec();
            v.extend_from_slice(&prefix[1..]);
            v.push(b'e');
            v
        };
        let bad_tp = dry.join(fname);
        fs::write(&bad_tp, &raw).unwrap();
        assert!(
            !Command::new("python3")
                .args([
                    worker.to_str().unwrap(),
                    "--torrent",
                    bad_tp.to_str().unwrap(),
                    "--dir",
                    dry.join("dl_tr").to_str().unwrap(),
                    "--config",
                    cp_dl.to_str().unwrap(),
                    "--enable-dht=false",
                    "--zero-upload",
                    "--dry-run-config",
                ])
                .output()
                .unwrap()
                .status
                .success(),
            "torrent '{fname}' must fail closed in ck_bt_worker.py"
        );
    }

    // R2-8 & R3-3: WebSeed SSRF enforcement in build_libtorrent_config AND ANY non-empty web_seeds rejected in ck_bt_worker.py!
    let mut d_priv = pk.descriptor.clone();
    d_priv.transports.https_mirrors = vec![HttpsMirrorDescriptor {
        base_url: "https://127.0.0.1/private/".into(),
        bep19_webseed: true,
        supports_range: true,
    }];
    assert!(matches!(
        build_libtorrent_config(
            &d_priv,
            &[peer],
            &SeedingPolicy::default(),
            &NodePrivacyPolicy::default(),
        ),
        Err(P2pError::Ssrf(_))
    ));
    for ws_url in ["https://192.168.1.10/ck/", "https://mirror.example.org/ck/"] {
        let mut bad_ws_json: serde_json::Value = serde_json::to_value(&iso_dl).unwrap();
        bad_ws_json["web_seeds"] = serde_json::json!([ws_url]);
        let cp_bad_ws = dry.join("cfg_bad_ws.json");
        fs::write(&cp_bad_ws, serde_json::to_string(&bad_ws_json).unwrap()).unwrap();
        assert!(
            !Command::new("python3")
                .args([
                    worker.to_str().unwrap(),
                    "--torrent",
                    tp.to_str().unwrap(),
                    "--dir",
                    dry.join("dl_ws").to_str().unwrap(),
                    "--config",
                    cp_bad_ws.to_str().unwrap(),
                    "--enable-dht=false",
                    "--zero-upload",
                    "--dry-run-config",
                ])
                .output()
                .unwrap()
                .status
                .success(),
            "ck_bt_worker.py must reject non-empty web_seeds ({ws_url})"
        );
    }

    // R2-10: Host-side BT subprocess deadline kills & reaps hung worker cleanly!
    let mock_hang = dry.join("mock_hang.py");
    fs::write(
        &mock_hang,
        "#!/usr/bin/env python3\nimport time\ntime.sleep(30)\n",
    )
    .unwrap();
    let st_hang = tdir("r2_bt_hang");
    let cli = HttpMirrorClient::new();
    let pc = pcfg(None);
    let t0 = Instant::now();
    let hang_res = fetch_verified_bundle_with_transport(
        &pk.descriptor,
        Some(&pk.torrent_bytes),
        &st_hang,
        FetchTransport::Bt,
        &pc,
        &BtFetchOptions {
            explicit_peers: vec![peer],
            worker_script: Some(mock_hang),
            bt_download_timeout: Duration::from_millis(250),
            ..Default::default()
        },
        &cli,
    );
    assert!(matches!(hang_res, Err(P2pError::RangeProtocol(_))));
    assert!(
        t0.elapsed() < Duration::from_secs(3),
        "host must kill hung BT worker promptly at bt_download_timeout"
    );

    // R2-11: Persistent seed loop with max_cycles: None runs >= 2 cycles & revalidates tampered bundle!
    let mut boot = ck_dht::CkDhtNode::bind(
        "127.0.0.1:0".parse().unwrap(),
        ck_dht::DhtPrivacyConfig::local_testnet(true, false, false),
    )
    .unwrap();
    let boot_addr = boot.local_addr();
    let srv_ok_seed =
        LocalRangeMirrorServer::start_bundle_dir(&src, &pk.descriptor.info_name, F::Ok).unwrap();
    let mut d_seed = pk.descriptor.clone();
    d_seed.transports.https_mirrors = vec![HttpsMirrorDescriptor {
        base_url: srv_ok_seed.base_url(),
        bep19_webseed: true,
        supports_range: true,
    }];
    let st_seed = tdir("r2_seed_store");
    let vdir =
        fetch_verified_bundle(&d_seed, Some(&pk.torrent_bytes), &st_seed, &pc, &cli).unwrap();
    let mut reg = SeedingRegistry::default();
    let np_on = NodePrivacyPolicy {
        allow_seeding: true,
        allow_private_ip_mirrors: true,
        ..Default::default()
    };
    reg.add_bundle(&d_seed, &vdir, 6891, true, &np_on).unwrap();
    let stop_flag = Arc::new(AtomicBool::new(false));
    let reps = run_seeding_loop(
        &reg,
        &SeedLoopConfig {
            dht_bind_addr: "127.0.0.1:0".parse().unwrap(),
            dht_bootstrap: vec![boot_addr],
            node_policy: np_on.clone(),
            seeding_policy: SeedingPolicy {
                enabled: true,
                acknowledged_ip_exposure: true,
                announce_peer: true,
                ..Default::default()
            },
            announce_interval: Duration::from_millis(45),
            max_cycles: None,
            max_duration: Some(Duration::from_millis(170)),
            stop_flag: Some(stop_flag),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        reps.len() >= 2,
        "persistent seed loop with max_cycles=None must run multiple cycles, got {}",
        reps.len()
    );
    // Tampering with verified_dir after registration MUST be caught at announce time!
    fs::write(vdir.join("meta.json"), br#"{"tampered":true}"#).unwrap();
    let bad_rep = run_seeding_loop(
        &reg,
        &SeedLoopConfig {
            dht_bind_addr: "127.0.0.1:0".parse().unwrap(),
            dht_bootstrap: vec![boot_addr],
            node_policy: np_on,
            seeding_policy: SeedingPolicy {
                enabled: true,
                acknowledged_ip_exposure: true,
                announce_peer: true,
                ..Default::default()
            },
            max_cycles: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(bad_rep[0].announced.is_empty());
    assert!(bad_rep[0].failed.contains_key(&d_seed.bundle_merkle_blake3));
    boot.shutdown().unwrap();

    // R2-12: Persistent bundle-level crash/retry resume (.part + .part.json)!
    let nm = &pk.descriptor.info_name;
    let srv_corrupt_p1 =
        LocalRangeMirrorServer::start_bundle_dir(&src, nm, F::CorruptPiece1).unwrap();
    let srv_ok_resume = LocalRangeMirrorServer::start_bundle_dir(&src, nm, F::Ok).unwrap();
    let st_resume = tdir("r2_bundle_resume");
    let mut d_fail1 = pk.descriptor.clone();
    d_fail1.transports.https_mirrors = vec![HttpsMirrorDescriptor {
        base_url: srv_corrupt_p1.base_url(),
        bep19_webseed: true,
        supports_range: true,
    }];
    assert!(
        fetch_verified_bundle(&d_fail1, Some(&pk.torrent_bytes), &st_resume, &pc, &cli).is_err()
    );
    let staging_dir = st_resume
        .join(".staging")
        .join(&pk.descriptor.bundle_merkle_blake3);
    assert!(
        staging_dir.join(".part.json").is_file(),
        ".part.json must persist on partial failure"
    );
    assert!(
        staging_dir.join("meta.json").is_file(),
        "verified completed file must persist"
    );
    assert!(
        staging_dir.join("tokens.tok16.part").is_file(),
        "verified .part prefix must persist"
    );
    // Second fetch_verified_bundle on SAME store_root resumes and fetches ONLY remaining pieces (2 requests: piece 1 + piece 2)!
    let mut d_retry = pk.descriptor.clone();
    d_retry.transports.https_mirrors = vec![HttpsMirrorDescriptor {
        base_url: srv_ok_resume.base_url(),
        bep19_webseed: true,
        supports_range: true,
    }];
    let resumed_dir =
        fetch_verified_bundle(&d_retry, Some(&pk.torrent_bytes), &st_resume, &pc, &cli).unwrap();
    assert_eq!(fs::read(resumed_dir.join("tokens.tok16")).unwrap(), tok);
    assert_eq!(
        srv_ok_resume.request_count(),
        2,
        "retry must skip verified meta.json and verified piece 0 of tokens.tok16"
    );

    // R2-13: Oversized 302/500 error body counts against 1.5x wire-byte budget!
    let l_budget = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_budget = l_budget.local_addr().unwrap();
    let h_budget = std::thread::spawn(move || {
        if let Ok((mut s, _)) = l_budget.accept() {
            let mut req = [0u8; 1024];
            let _ = s.read(&mut req);
            let big = vec![b'X'; 40_000];
            let hdr = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                big.len()
            );
            let _ = s.write_all(hdr.as_bytes());
            let _ = s.write_all(&big);
        }
    });
    let mut d_err_b = pk.descriptor.clone();
    d_err_b.transports.https_mirrors = vec![HttpsMirrorDescriptor {
        base_url: format!("http://{addr_budget}/"),
        bep19_webseed: true,
        supports_range: true,
    }];
    let me = pk
        .descriptor
        .files
        .iter()
        .find(|f| f.relative_path == "meta.json")
        .unwrap();
    let err_b = download_file_resumable(
        &d_err_b,
        me,
        None,
        &dry.join("err_budget.json"),
        None,
        &pc,
        &cli,
    )
    .unwrap_err();
    assert!(
        err_b.to_string().contains("1.5x"),
        "500 error body > 1.5x budget must trip budget error, got: {err_b}"
    );
    let _ = h_budget.join();

    // R2-14a: Overall Instant deadline defeats slowloris byte-dripper!
    let l_slow = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_slow = l_slow.local_addr().unwrap();
    let stop_slow = Arc::new(AtomicBool::new(false));
    let stop_slow_c = stop_slow.clone();
    let h_slow = std::thread::spawn(move || {
        if let Ok((mut s, _)) = l_slow.accept() {
            let mut req = [0u8; 1024];
            let _ = s.read(&mut req);
            for b in b"HTTP/1.1 206 Partial Content\r\nContent-Length: 4\r\n\r\nABCD" {
                if stop_slow_c.load(Ordering::Relaxed) || s.write_all(&[*b]).is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(35));
            }
        }
    });
    let mut slow_cfg = pcfg(None);
    slow_cfg.timeout = Duration::from_millis(180);
    let t_slow = Instant::now();
    assert!(cli
        .fetch_range(&format!("http://{addr_slow}/x"), 0, 3, 4, None, &slow_cfg)
        .is_err());
    stop_slow.store(true, Ordering::Relaxed);
    assert!(t_slow.elapsed() < Duration::from_secs(2));
    let _ = h_slow.join();

    // R2-14b: Keep-alive discards connection when server appends prequeued unsolicited bytes!
    let l_smug = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_smug = l_smug.local_addr().unwrap();
    let h_smug = std::thread::spawn(move || {
        for _ in 0..2 {
            if let Ok((mut s, _)) = l_smug.accept() {
                let mut req = [0u8; 1024];
                let _ = s.read(&mut req);
                let resp = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-3/4\r\nContent-Length: 4\r\nETag: \"v1\"\r\nConnection: keep-alive\r\n\r\nABCDEXTRA_PREQUEUED";
                let _ = s.write_all(resp.as_bytes());
                let _ = s.flush();
            }
        }
    });
    let cli_smug = HttpMirrorClient::new();
    let _ = cli_smug
        .fetch_range(&format!("http://{addr_smug}/x"), 0, 3, 4, None, &pc)
        .unwrap();
    let _ = cli_smug
        .fetch_range(&format!("http://{addr_smug}/x"), 0, 3, 4, None, &pc)
        .unwrap();
    assert_eq!(
        cli_smug.connections_opened(),
        2,
        "connection with prequeued unsolicited bytes must NOT be pooled/reused"
    );
    let _ = h_smug.join();

    // R2-14c: SSRF IP blocks 192.0.0.0/24 and 192.88.99.0/24 + cross-origin redirect rejects pinned ETag!
    assert!(!is_public_unicast_ip("192.0.0.1".parse().unwrap()));
    assert!(!is_public_unicast_ip("192.88.99.1".parse().unwrap()));
    let l_xorig2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_xorig2 = l_xorig2.local_addr().unwrap();
    let l_xorig1 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_xorig1 = l_xorig1.local_addr().unwrap();
    let h_xorig1 = std::thread::spawn(move || {
        if let Ok((mut s, _)) = l_xorig1.accept() {
            let mut req = [0u8; 1024];
            let _ = s.read(&mut req);
            let r = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://{addr_xorig2}/target\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            let _ = s.write_all(r.as_bytes());
        }
    });
    let xorig_err = cli
        .fetch_range(
            &format!("http://{addr_xorig1}/start"),
            0,
            3,
            4,
            Some("\"pinned-etag\""),
            &pc,
        )
        .unwrap_err();
    assert!(matches!(xorig_err, P2pError::EtagPreconditionFailed(_)));
    let _ = h_xorig1.join();
    drop(l_xorig2);

    // R2-15: ck-p2p role-aware CycloneDX 1.6 SBOM validation rejects GPL-3.0-only!
    let sbom_dir = tdir("r2_sbom");
    let gpl_sbom = br#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"component":{"name":"ck-app","licenses":[{"expression":"Apache-2.0"}]}},"components":[{"name":"bad-pkg","licenses":[{"expression":"GPL-3.0-only"}]}]}"#;
    let gpl_path = sbom_dir.join("sbom.json");
    fs::write(&gpl_path, gpl_sbom).unwrap();
    let gpl_entry = BundleFileEntry {
        relative_path: "sbom.json".into(),
        role: "sbom_cyclonedx".into(),
        media_type: "application/vnd.cyclonedx+json".into(),
        byte_length: gpl_sbom.len() as u64,
        sha256: "0".repeat(64),
        blake3: "0".repeat(64),
        pieces_root: None,
    };
    assert!(verify_artifact_file_streaming(&gpl_path, &gpl_entry).is_err());

    let ok_sbom = br#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"component":{"name":"ck-app","licenses":[{"expression":"Apache-2.0"}]}},"components":[{"name":"good-pkg","licenses":[{"expression":"Apache-2.0"}]}]}"#;
    let ok_path = sbom_dir.join("ok.json");
    fs::write(&ok_path, ok_sbom).unwrap();
    let ok_entry = BundleFileEntry {
        relative_path: "ok.json".into(),
        role: "sbom_cyclonedx".into(),
        media_type: "application/vnd.cyclonedx+json".into(),
        byte_length: ok_sbom.len() as u64,
        sha256: "0".repeat(64),
        blake3: "0".repeat(64),
        pieces_root: None,
    };
    verify_artifact_file_streaming(&ok_path, &ok_entry).unwrap();

    let _ = bt;
    for d in [src, dry, st_hang, st_seed, st_resume, sbom_dir] {
        let _ = fs::remove_dir_all(d);
    }
}

#[test]
fn round3_pooled_accounting_control_body_caps_chunked_redirect_and_seed_worker_quarantine() {
    use std::io::{Read as _, Write as _};
    use std::net::TcpListener;
    use std::time::Duration;

    let pc = pcfg(None);

    // R3-5a: Failed pooled read with wb > 0 MUST NOT swallow partial wire bytes and retry on a fresh socket!
    let l_pool = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_pool = l_pool.local_addr().unwrap();
    let h_pool = std::thread::spawn(move || {
        if let Ok((mut s, _)) = l_pool.accept() {
            let mut req = [0u8; 1024];
            let _ = s.read(&mut req);
            let r1 = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-3/8\r\nContent-Length: 4\r\nETag: \"v1\"\r\nConnection: keep-alive\r\n\r\nABCD";
            let _ = s.write_all(r1.as_bytes());
            let _ = s.flush();
            // Second request on SAME pooled socket returns truncated body (wb > 0 then EOF)!
            let _ = s.read(&mut req);
            let r2 = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 4-7/8\r\nContent-Length: 4\r\nETag: \"v1\"\r\n\r\nXY";
            let _ = s.write_all(r2.as_bytes());
            let _ = s.flush();
        }
    });
    let cli_pool = HttpMirrorClient::new();
    let (b1, _) = cli_pool
        .fetch_range(&format!("http://{addr_pool}/f"), 0, 3, 8, None, &pc)
        .unwrap();
    assert_eq!(b1, b"ABCD");
    let e2 = cli_pool
        .fetch_range(
            &format!("http://{addr_pool}/f"),
            4,
            7,
            8,
            Some("\"v1\""),
            &pc,
        )
        .unwrap_err();
    assert!(matches!(e2, P2pError::RangeProtocol(_)));
    assert_eq!(
        cli_pool.connections_opened(),
        1,
        "failed pooled read with wb > 0 must not silently open a retry socket"
    );
    let _ = h_pool.join();

    // R3-5b: Chunked Transfer-Encoding on 302 redirect MUST be rejected immediately (never followed)!
    let l_te = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_te = l_te.local_addr().unwrap();
    let h_te = std::thread::spawn(move || {
        if let Ok((mut s, _)) = l_te.accept() {
            let mut req = [0u8; 1024];
            let _ = s.read(&mut req);
            let r = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://{addr_te}/next\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n0\r\n\r\n"
            );
            let _ = s.write_all(r.as_bytes());
        }
    });
    let cli_te = HttpMirrorClient::new();
    let e_te = cli_te
        .fetch_range(&format!("http://{addr_te}/start"), 0, 3, 4, None, &pc)
        .unwrap_err();
    assert!(
        e_te.to_string().contains("transfer-encoding"),
        "expected transfer-encoding rejection, got: {e_te}"
    );
    assert_eq!(cli_te.requests_attempted(), 1);
    let _ = h_te.join();

    // R3-5c: Control body > 65,536 bytes (with Content-Length AND without Content-Length) fails closed; 206 missing Content-Length fails closed!
    let l_big_cl = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_big_cl = l_big_cl.local_addr().unwrap();
    let h_big_cl = std::thread::spawn(move || {
        if let Ok((mut s, _)) = l_big_cl.accept() {
            let mut req = [0u8; 1024];
            let _ = s.read(&mut req);
            let r = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 100000\r\nConnection: close\r\n\r\n";
            let _ = s.write_all(r.as_bytes());
        }
    });
    let e_big_cl = cli_te
        .fetch_range(&format!("http://{addr_big_cl}/x"), 0, 3, 4, None, &pc)
        .unwrap_err();
    assert!(e_big_cl
        .to_string()
        .contains("oversized control response body"));
    let _ = h_big_cl.join();

    let l_big_nocl = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_big_nocl = l_big_nocl.local_addr().unwrap();
    let h_big_nocl = std::thread::spawn(move || {
        if let Ok((mut s, _)) = l_big_nocl.accept() {
            let mut req = [0u8; 1024];
            let _ = s.read(&mut req);
            let _ = s.write_all(b"HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\n\r\n");
            let chunk = [b'Z'; 8192];
            for _ in 0..12 {
                if s.write_all(&chunk).is_err() {
                    break;
                }
            }
        }
    });
    let e_big_nocl = cli_te
        .fetch_range(&format!("http://{addr_big_nocl}/x"), 0, 3, 4, None, &pc)
        .unwrap_err();
    assert!(e_big_nocl
        .to_string()
        .contains("oversized control response body"));
    let _ = h_big_nocl.join();

    let l_206_nocl = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_206_nocl = l_206_nocl.local_addr().unwrap();
    let h_206_nocl = std::thread::spawn(move || {
        if let Ok((mut s, _)) = l_206_nocl.accept() {
            let mut req = [0u8; 1024];
            let _ = s.read(&mut req);
            let _ = s.write_all(b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-3/4\r\nConnection: close\r\n\r\nABCD");
        }
    });
    let e_206_nocl = cli_te
        .fetch_range(&format!("http://{addr_206_nocl}/x"), 0, 3, 4, None, &pc)
        .unwrap_err();
    assert!(e_206_nocl
        .to_string()
        .contains("206 missing content-length"));
    let _ = h_206_nocl.join();

    // R3-7: Later-cycle revalidation failure MUST immediately kill and reap the live seed worker mid-loop!
    let src = tdir("r3_seed_src");
    fs::write(src.join("meta.json"), br#"{"ok":true}"#).unwrap();
    let pk = pack_directory(
        &src,
        Some(16_384),
        "https://mirror.example.org/b.torrent",
        vec![HttpsMirrorDescriptor {
            base_url: "https://mirror.example.org/".into(),
            bep19_webseed: true,
            supports_range: true,
        }],
    )
    .unwrap();
    let srv =
        LocalRangeMirrorServer::start_bundle_dir(&src, &pk.descriptor.info_name, F::Ok).unwrap();
    let mut d = pk.descriptor.clone();
    d.transports.https_mirrors[0].base_url = srv.base_url();
    let st = tdir("r3_seed_store");
    let vdir = fetch_verified_bundle(&d, Some(&pk.torrent_bytes), &st, &pc, &cli_te).unwrap();
    let tdir_p = tdir("r3_seed_tor");
    fs::write(
        tdir_p.join(format!("{}.torrent", d.bundle_merkle_blake3)),
        &pk.torrent_bytes,
    )
    .unwrap();
    let pid_file = tdir_p.join("worker.pid");
    let mock_seed = tdir_p.join("mock_seed.py");
    fs::write(
        &mock_seed,
        format!(
            "#!/usr/bin/env python3\nimport os, pathlib, time\npathlib.Path({:?}).write_text(str(os.getpid()))\ntime.sleep(30)\n",
            pid_file.to_str().unwrap()
        ),
    )
    .unwrap();

    let mut boot = ck_dht::CkDhtNode::bind(
        "127.0.0.1:0".parse().unwrap(),
        ck_dht::DhtPrivacyConfig::local_testnet(true, false, false),
    )
    .unwrap();
    let boot_addr = boot.local_addr();
    let np_on = NodePrivacyPolicy {
        allow_seeding: true,
        allow_private_ip_mirrors: true,
        ..Default::default()
    };
    let mut reg = SeedingRegistry::default();
    reg.add_bundle(&d, &vdir, 6892, true, &np_on).unwrap();

    // Tamper with vdir/meta.json after cycle 1, then observe worker PID die BEFORE cycle 3 ends!
    let vdir_t = vdir.clone();
    let pid_f2 = pid_file.clone();
    let loop_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let loop_done_c = loop_done.clone();
    let killed_mid_loop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let killed_mid_loop_c = killed_mid_loop.clone();
    let tamper_h = std::thread::spawn(move || {
        let mut pid = None;
        for _ in 0..80 {
            if let Ok(raw) = fs::read_to_string(&pid_f2) {
                if let Ok(parsed) = raw.trim().parse::<u32>() {
                    pid = Some(parsed);
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let pid = pid.expect("mock seed worker did not write its PID");
        std::thread::sleep(Duration::from_millis(60));
        let _ = fs::write(vdir_t.join("meta.json"), br#"{"tampered":true}"#);
        for _ in 0..60 {
            let alive = Command::new("kill")
                .args(["-0", &pid.to_string()])
                .stderr(std::process::Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if !alive && !loop_done_c.load(std::sync::atomic::Ordering::SeqCst) {
                killed_mid_loop_c.store(true, std::sync::atomic::Ordering::SeqCst);
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
    });

    let reps = run_seeding_loop(
        &reg,
        &SeedLoopConfig {
            dht_bind_addr: "127.0.0.1:0".parse().unwrap(),
            dht_bootstrap: vec![boot_addr],
            node_policy: np_on,
            seeding_policy: SeedingPolicy {
                enabled: true,
                acknowledged_ip_exposure: true,
                announce_peer: true,
                ..Default::default()
            },
            announce_interval: Duration::from_millis(150),
            max_cycles: Some(3),
            worker_script: Some(mock_seed),
            torrent_dir: Some(tdir_p.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    loop_done.store(true, std::sync::atomic::Ordering::SeqCst);
    let _ = tamper_h.join();
    boot.shutdown().unwrap();

    assert_eq!(reps.len(), 3);
    assert!(reps[0].announced.contains_key(&d.bundle_merkle_blake3));
    assert!(
        reps.iter()
            .skip(1)
            .any(|r| r.failed.contains_key(&d.bundle_merkle_blake3)),
        "later cycle must detect tampered bundle and quarantine worker"
    );
    assert!(
        killed_mid_loop.load(std::sync::atomic::Ordering::SeqCst),
        "seed worker must be killed and reaped immediately on cycle failure before loop exit"
    );

    for dir in [src, st, tdir_p] {
        let _ = fs::remove_dir_all(dir);
    }
}

#[test]
fn pack_and_fetch_align_jinja_extension_and_place_verified_marker_outside_bundle() {
    use ck_p2p::https_range::verified_marker_path;
    let src = tdir("jinja_src");
    fs::create_dir_all(src.join("config")).unwrap();
    fs::write(
        src.join("config/qwen3-ck-v1-nothink.jinja"),
        b"{%- for m in messages -%}{{ m['content'] }}{%- endfor -%}\n",
    )
    .unwrap();
    fs::write(src.join("meta.json"), br#"{"ok":true}"#).unwrap();

    let pk = pack_directory(&src, Some(16_384), "https://m.example/b.torrent", vec![]).unwrap();
    let je = pk
        .descriptor
        .files
        .iter()
        .find(|f| f.relative_path == "config/qwen3-ck-v1-nothink.jinja")
        .expect("jinja");
    assert_eq!(je.role, "chat_template");
    verify_artifact_file_streaming(&src.join(&je.relative_path), je).unwrap();
    for bad in ["evil.pkl", "weights.pt", "blob.bin", "prog.exe", "raw.dat"] {
        let bdir = tdir(&format!("bad_{bad}"));
        fs::write(bdir.join(bad), b"hello").unwrap();
        assert!(
            pack_directory(&bdir, Some(16_384), "https://m.example/b.torrent", vec![]).is_err()
        );
        let mut be = je.clone();
        (be.relative_path, be.byte_length) = (bad.into(), 5);
        assert!(verify_artifact_file_streaming(&bdir.join(bad), &be).is_err());
        let _ = fs::remove_dir_all(&bdir);
    }

    let srv =
        LocalRangeMirrorServer::start_bundle_dir(&src, &pk.descriptor.info_name, F::Ok).unwrap();
    let mut desc = pk.descriptor.clone();
    desc.transports.https_mirrors = vec![HttpsMirrorDescriptor {
        base_url: srv.base_url(),
        bep19_webseed: true,
        supports_range: true,
    }];
    let (st, cli) = (tdir("jinja_store"), HttpMirrorClient::new());
    let fetch = || fetch_verified_bundle(&desc, Some(&pk.torrent_bytes), &st, &pcfg(None), &cli);
    let vdir = fetch().unwrap();
    let marker = verified_marker_path(&vdir).unwrap();
    assert!(
        !vdir.join("verified.json").exists()
            && marker.is_file()
            && vdir.join(&je.relative_path).is_file()
    );

    let np_on = NodePrivacyPolicy {
        allow_seeding: true,
        allow_private_ip_mirrors: true,
        ..Default::default()
    };
    let mut reg = SeedingRegistry::default();
    reg.add_bundle(&desc, &vdir, 6881, true, &np_on).unwrap();
    let dcfg = ck_dht::DhtPrivacyConfig::local_testnet(true, true, false);
    let mut boot = ck_dht::CkDhtNode::bind("127.0.0.1:0".parse().unwrap(), dcfg).unwrap();
    let mut ann = ck_dht::CkDhtNode::bind("127.0.0.1:0".parse().unwrap(), dcfg).unwrap();
    let bid = &desc.bundle_merkle_blake3;
    assert!(run_seed_announce_once(&reg, &ann, &[boot.local_addr()])
        .unwrap()
        .announced
        .contains_key(bid));
    fs::remove_file(&marker).unwrap();
    assert!(run_seed_announce_once(&reg, &ann, &[boot.local_addr()])
        .unwrap()
        .failed
        .contains_key(bid));
    fetch().unwrap();
    assert!(marker.is_file() && !vdir.join("verified.json").exists());
    // Legacy in-bundle verified.json migrates on cache hit and seed announce; tampered legacy fails closed.
    let marker_bytes = fs::read(&marker).unwrap();
    fs::remove_file(&marker).unwrap();
    fs::write(vdir.join("verified.json"), b"{\"bad\":true}").unwrap();
    assert!(fetch().is_err() && !marker.exists() && vdir.join("verified.json").is_file());
    fs::write(vdir.join("verified.json"), &marker_bytes).unwrap();
    fetch().unwrap();
    assert!(marker.is_file() && !vdir.join("verified.json").exists());
    fs::remove_file(&marker).unwrap();
    fs::write(vdir.join("verified.json"), &marker_bytes).unwrap();
    assert!(run_seed_announce_once(&reg, &ann, &[boot.local_addr()])
        .unwrap()
        .announced
        .contains_key(bid));
    assert!(marker.is_file() && !vdir.join("verified.json").exists());
    reg.remove_bundle(bid, true, Some(&st)).unwrap();
    assert!(!vdir.exists() && !marker.exists());
    let _ = (
        boot.shutdown(),
        ann.shutdown(),
        fs::remove_dir_all(&src),
        fs::remove_dir_all(&st),
    );
}

#[test]
fn cli_trust_anchors_signed_binding_and_unanchored_cache_upgrade() {
    let tmp = tdir("anchors");
    let src = tmp.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("meta.json"), br#"{"ok":true}"#).unwrap();
    let packed = pack_directory(
        &src,
        Some(16_384),
        "https://mirror.example.org/b.torrent",
        vec![],
    )
    .unwrap();
    let mut desc = packed.descriptor;
    let torrent = packed.torrent_bytes;
    let server = LocalRangeMirrorServer::start_bundle_dir(&src, &desc.info_name, F::Ok).unwrap();
    desc.transports.https_mirrors = vec![HttpsMirrorDescriptor {
        base_url: server.base_url(),
        bep19_webseed: true,
        supports_range: true,
    }];
    let desc_p = tmp.join("descriptor.json");
    let torrent_p = tmp.join("bundle.torrent");
    fs::write(&desc_p, serde_json::to_vec_pretty(&desc).unwrap()).unwrap();
    fs::write(&torrent_p, &torrent).unwrap();

    let gv: JsonValue = parse_strict_ijson(
        &fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors/v1/golden-vectors.v1.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let records = gv.get("public_records").unwrap().as_array().unwrap();
    let (coord_sk, delegate_sk) = (
        SigningKey::from_bytes(&[0x11; 32]),
        SigningKey::from_bytes(&[0x22; 32]),
    );
    let coord_pk = z32_encode(&coord_sk.verifying_key().to_bytes());
    let delegate_pk = z32_encode(&delegate_sk.verifying_key().to_bytes());
    let release = anchored_record(&records[10], &desc, &torrent, &coord_sk, false);
    let checkpoint = anchored_record(&records[3], &desc, &torrent, &coord_sk, false);
    let embedded = anchored_record(&records[9], &desc, &torrent, &delegate_sk, false);
    let embedded_checkpoint = anchored_record(&records[5], &desc, &torrent, &delegate_sk, false);
    let external = anchored_record(&records[5], &desc, &torrent, &delegate_sk, true);
    let delegation = records[5].get("publisher_delegation").unwrap();
    for (record, publisher, del) in [
        (&release, &coord_pk, None),
        (&checkpoint, &coord_pk, None),
        (&embedded, &coord_pk, None),
        (&embedded_checkpoint, &coord_pk, None),
        (&external, &coord_pk, Some(delegation)),
    ] {
        verify_signed_bundle_anchor(&desc, record, publisher, del, Some(&torrent)).unwrap();
    }
    assert!(
        verify_signed_bundle_anchor(&desc, &release, &delegate_pk, None, Some(&torrent)).is_err()
    );
    let mut signed_sbom = as_serde(&release);
    signed_sbom["artifacts"][0]["role"] = serde_json::json!("sbom_cyclonedx");
    let signed_sbom = resign_json(signed_sbom, &coord_sk);
    assert!(
        verify_signed_bundle_anchor(&desc, &signed_sbom, &coord_pk, None, Some(&torrent)).is_err()
    );
    assert!(
        verify_signed_bundle_anchor(&desc, &release, &coord_pk, None, None)
            .unwrap()
            .bittorrent_v2_anchored
    );
    for (field, value) in [
        ("torrent_name", serde_json::json!("wrong")),
        (
            "piece_length",
            serde_json::json!(desc.bep52_piece_length * 2),
        ),
        ("torrent_metainfo_sha256", serde_json::json!("0".repeat(64))),
    ] {
        let mut bad = as_serde(&release);
        bad["bundle_locators"][0][field] = value;
        let bad = resign_json(bad, &coord_sk);
        assert!(
            verify_signed_bundle_anchor(&desc, &bad, &coord_pk, None, None).is_err(),
            "{field}"
        );
    }
    let mut no_bt_locator = as_serde(&release);
    no_bt_locator["bundle_locators"] =
        serde_json::json!([no_bt_locator["bundle_locators"][1].clone()]);
    let no_bt_locator = resign_json(no_bt_locator, &coord_sk);
    assert!(
        verify_signed_bundle_anchor(&desc, &no_bt_locator, &coord_pk, None, Some(&torrent))
            .is_err()
    );
    assert!(
        !verify_signed_bundle_anchor(&desc, &no_bt_locator, &coord_pk, None, None)
            .unwrap()
            .bittorrent_v2_anchored
    );

    let created = release.get("created_at").unwrap().as_u64().unwrap();
    let rotated_sk = SigningKey::from_bytes(&[0x33; 32]);
    let rotation = rotation_record(&coord_sk, &rotated_sk, created - 20_000, created);
    let rotated = anchored_record(&records[10], &desc, &torrent, &rotated_sk, false);
    assert!(verify_signed_bundle_anchor_with_keys(
        &desc,
        &release,
        &coord_pk,
        None,
        Some(&torrent),
        std::slice::from_ref(&rotation)
    )
    .is_err());
    assert!(verify_signed_bundle_anchor_with_keys(
        &desc,
        &rotated,
        &coord_pk,
        None,
        Some(&torrent),
        &[rotation]
    )
    .is_ok());
    let revoke_publisher = revocation_record(&coord_sk, created - 10_000, created, None);
    assert!(verify_signed_bundle_anchor_with_keys(
        &desc,
        &release,
        &coord_pk,
        None,
        Some(&torrent),
        &[revoke_publisher]
    )
    .is_err());
    let revoke_delegate = revocation_record(&delegate_sk, created - 10_000, created, None);
    assert!(verify_signed_bundle_anchor_with_keys(
        &desc,
        &external,
        &coord_pk,
        Some(delegation),
        Some(&torrent),
        &[revoke_delegate]
    )
    .is_err());
    let del_id = delegation.get("delegation_id").unwrap().as_str().unwrap();
    let del_b3 = ck_core::crypto::record_canonical_blake3(delegation).unwrap();
    let revoke_delegation = revocation_record(
        &coord_sk,
        created - 10_000,
        created,
        Some((del_id, &del_b3)),
    );
    assert!(verify_signed_bundle_anchor_with_keys(
        &desc,
        &external,
        &coord_pk,
        Some(delegation),
        Some(&torrent),
        &[revoke_delegation]
    )
    .is_err());

    let mut tampered = as_serde(&release);
    tampered["signature"]["sig"] = serde_json::json!("A".repeat(86));
    let tampered = parse_strict_ijson(&jcs_val(&tampered)).unwrap();
    assert!(
        verify_signed_bundle_anchor(&desc, &tampered, &coord_pk, None, Some(&torrent)).is_err()
    );
    for (field, value) in [
        ("bundle_merkle_blake3", "0".repeat(64)),
        ("artifact", "0".repeat(64)),
        ("infohash_v2", "0".repeat(64)),
        ("torrent_metainfo_sha256", "0".repeat(64)),
    ] {
        let mut bad = as_serde(&release);
        match field {
            "artifact" => bad["artifacts"][0]["sha256"] = serde_json::json!(value),
            "bundle_merkle_blake3" => bad["bundle_merkle_blake3"] = serde_json::json!(value),
            _ => bad["bundle_locators"][0][field] = serde_json::json!(value),
        }
        let bad = resign_json(bad, &coord_sk);
        assert!(
            verify_signed_bundle_anchor(&desc, &bad, &coord_pk, None, Some(&torrent)).is_err(),
            "{field}"
        );
    }
    let mut bad_del = as_serde(delegation);
    bad_del["not_before"] =
        serde_json::json!(external.get("created_at").unwrap().as_u64().unwrap() + 1);
    bad_del
        .as_object_mut()
        .unwrap()
        .remove("coordinator_signature");
    let pre = [ck_core::DELEGATION_SIG_DOMAIN, &jcs_val(&bad_del)].concat();
    bad_del["coordinator_signature"] = serde_json::json!({
        "alg": "Ed25519", "signer": coord_pk, "canonicalization": "JCS-RFC8785",
        "sig": URL_SAFE_NO_PAD.encode(coord_sk.sign(&pre).to_bytes())
    });
    let bad_del = parse_strict_ijson(&jcs_val(&bad_del)).unwrap();
    assert!(verify_signed_bundle_anchor(
        &desc,
        &external,
        &coord_pk,
        Some(&bad_del),
        Some(&torrent)
    )
    .is_err());
    let mut direct_bad_del = as_serde(&release);
    direct_bad_del["publisher_delegation"] = as_serde(delegation);
    let direct_bad_del = resign_json(direct_bad_del, &coord_sk);
    assert!(
        verify_signed_bundle_anchor(&desc, &direct_bad_del, &coord_pk, None, Some(&torrent))
            .is_err()
    );

    let cli = |store: &Path, extra: &[String]| {
        Command::new(env!("CARGO_BIN_EXE_ck-p2p"))
            .arg("p2p")
            .arg("fetch")
            .arg(&desc_p)
            .arg("--torrent")
            .arg(&torrent_p)
            .arg("--store")
            .arg(store)
            .arg("--transport")
            .arg("https")
            .arg("--allow-private-mirror")
            .args(extra)
            .output()
            .unwrap()
    };
    let ss = |items: &[&str]| items.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let bid = &desc.bundle_merkle_blake3;
    let record_p = tmp.join("record.json");
    let delegation_p = tmp.join("delegation.json");
    fs::write(&record_p, canonicalize_jcs(&release).unwrap()).unwrap();
    fs::write(&delegation_p, canonicalize_jcs(delegation).unwrap()).unwrap();
    let bad_delegation_p = tmp.join("bad-delegation.json");
    fs::write(&bad_delegation_p, canonicalize_jcs(&bad_del).unwrap()).unwrap();
    let rotation_p = tmp.join("rotation.json");
    let revocation_p = tmp.join("revocation.json");
    fs::write(
        &rotation_p,
        canonicalize_jcs(&rotation_record(
            &coord_sk,
            &rotated_sk,
            created - 20_000,
            created,
        ))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        &revocation_p,
        canonicalize_jcs(&revocation_record(
            &coord_sk,
            created - 10_000,
            created,
            Some((del_id, &del_b3)),
        ))
        .unwrap(),
    )
    .unwrap();
    let before = server.request_count();
    let invalid = vec![
        ss(&[]),
        ss(&["--expect-bundle", bid, "--untrusted-descriptor"]),
        ss(&["--release", record_p.to_str().unwrap()]),
        ss(&["--authorized-publisher", &coord_pk]),
        ss(&["--delegation", delegation_p.to_str().unwrap()]),
        ss(&[
            "--release",
            record_p.to_str().unwrap(),
            "--authorized-publisher",
        ]),
        ss(&["--expect-bundle"]),
        ss(&["--torrent", torrent_p.to_str().unwrap()]),
        ss(&["--expect-bundle", bid, "--expect-bundle", bid]),
        ss(&[
            "--expect-bundle",
            bid,
            "--expect-torrent-sha256",
            &"0".repeat(64),
        ]),
        ss(&[
            "--expect-bundle",
            bid,
            "--expect-torrent-sha256",
            &hex::encode(Sha256::digest(&torrent)),
            "--expect-torrent-sha256",
            &hex::encode(Sha256::digest(&torrent)),
        ]),
    ];
    for args in invalid {
        let out = cli(&tmp.join("invalid-store"), &args);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert_eq!(server.request_count(), before);
    let missing_desc = Command::new(env!("CARGO_BIN_EXE_ck-p2p"))
        .args([
            "p2p",
            "fetch",
            "--expect-bundle",
            bid,
            "--store",
            tmp.join("missing-desc-store").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(missing_desc.status.code(), Some(2));

    let anchored_store = tmp.join("anchored-store");
    let expect = ss(&["--expect-bundle", bid]);
    let out = cli(&anchored_store, &expect);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).starts_with("VERIFIED: "));
    let marker = anchored_store
        .join("bundles")
        .join(format!("{bid}.verified.json"));
    assert!(marker.is_file());
    let stripped: serde_json::Value = serde_json::from_slice(&fs::read(&marker).unwrap()).unwrap();
    assert!(stripped["transports"]["bittorrent_v2"].is_null());
    let torrent_store = tmp.join("torrent-anchored-store");
    let torrent_sha = hex::encode(Sha256::digest(&torrent));
    let torrent_out = cli(
        &torrent_store,
        &ss(&[
            "--expect-bundle",
            bid,
            "--expect-torrent-sha256",
            &torrent_sha,
        ]),
    );
    assert!(
        torrent_out.status.success(),
        "{}",
        String::from_utf8_lossy(&torrent_out.stderr)
    );
    let persisted: serde_json::Value = serde_json::from_slice(
        &fs::read(
            torrent_store
                .join("bundles")
                .join(format!("{bid}.verified.json")),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        persisted["transports"]["bittorrent_v2"]["torrent_sha256"],
        torrent_sha
    );
    let no_torrent = Command::new(env!("CARGO_BIN_EXE_ck-p2p"))
        .arg("p2p")
        .arg("fetch")
        .arg(&desc_p)
        .args([
            "--expect-bundle",
            bid,
            "--expect-torrent-sha256",
            &torrent_sha,
            "--store",
        ])
        .arg(tmp.join("no-torrent-store"))
        .output()
        .unwrap();
    assert_eq!(no_torrent.status.code(), Some(2));
    let mismatch = cli(
        &tmp.join("mismatch-store"),
        &ss(&["--expect-bundle", &"0".repeat(64)]),
    );
    assert_eq!(mismatch.status.code(), Some(2));

    for (record, publisher, external_del) in [
        (&release, &coord_pk, None),
        (&checkpoint, &coord_pk, None),
        (&embedded, &coord_pk, None),
        (&embedded_checkpoint, &coord_pk, None),
        (&external, &coord_pk, Some(&delegation_p)),
        (&embedded_checkpoint, &coord_pk, Some(&delegation_p)),
    ] {
        fs::write(&record_p, canonicalize_jcs(record).unwrap()).unwrap();
        let mut args = ss(&[
            "--release",
            record_p.to_str().unwrap(),
            "--authorized-publisher",
            publisher,
        ]);
        if let Some(del) = external_del {
            args.extend(ss(&["--delegation", del.to_str().unwrap()]));
        }
        let out = cli(&anchored_store, &args);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).starts_with("VERIFIED: "));
    }
    fs::write(&record_p, canonicalize_jcs(&rotated).unwrap()).unwrap();
    let rotated_out = cli(
        &anchored_store,
        &ss(&[
            "--release",
            record_p.to_str().unwrap(),
            "--authorized-publisher",
            &coord_pk,
            "--key-rotation",
            rotation_p.to_str().unwrap(),
        ]),
    );
    assert!(
        rotated_out.status.success(),
        "{}",
        String::from_utf8_lossy(&rotated_out.stderr)
    );
    fs::write(&record_p, canonicalize_jcs(&release).unwrap()).unwrap();
    let superseded = cli(
        &anchored_store,
        &ss(&[
            "--release",
            record_p.to_str().unwrap(),
            "--authorized-publisher",
            &coord_pk,
            "--key-rotation",
            rotation_p.to_str().unwrap(),
        ]),
    );
    assert_eq!(superseded.status.code(), Some(2));
    fs::write(&record_p, canonicalize_jcs(&external).unwrap()).unwrap();
    let revoked = cli(
        &anchored_store,
        &ss(&[
            "--release",
            record_p.to_str().unwrap(),
            "--authorized-publisher",
            &coord_pk,
            "--delegation",
            delegation_p.to_str().unwrap(),
            "--key-revocation",
            revocation_p.to_str().unwrap(),
        ]),
    );
    assert_eq!(revoked.status.code(), Some(2));
    fs::write(&record_p, canonicalize_jcs(&embedded_checkpoint).unwrap()).unwrap();
    let mismatch_del = cli(
        &anchored_store,
        &ss(&[
            "--release",
            record_p.to_str().unwrap(),
            "--authorized-publisher",
            &coord_pk,
            "--delegation",
            bad_delegation_p.to_str().unwrap(),
        ]),
    );
    assert_eq!(mismatch_del.status.code(), Some(2));

    let untrusted_store = tmp.join("untrusted-store");
    let out = cli(&untrusted_store, &ss(&["--untrusted-descriptor"]));
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).starts_with("FETCHED_UNANCHORED: "));
    let unanchored_marker = untrusted_store
        .join("bundles")
        .join(format!("{bid}.verified.json"));
    let unanchored_dir = untrusted_store.join("bundles").join(bid);
    assert!(!unanchored_marker.exists());
    let np = NodePrivacyPolicy {
        allow_seeding: true,
        allow_private_ip_mirrors: true,
        ..Default::default()
    };
    let mut registry = SeedingRegistry::default();
    assert!(registry
        .add_bundle(&desc, &unanchored_dir, 6881, true, &np)
        .is_err());
    registry.acknowledged_ip_exposure = true;
    registry.bundles.insert(
        bid.clone(),
        SeededBundleEntry {
            bundle_merkle_blake3: bid.clone(),
            btih_v2: desc
                .transports
                .bittorrent_v2
                .as_ref()
                .unwrap()
                .btih_v2
                .clone(),
            verified_dir: unanchored_dir.to_string_lossy().into_owned(),
            bt_listen_port: 6881,
        },
    );
    let dcfg = ck_dht::DhtPrivacyConfig::local_testnet(true, true, false);
    let mut boot = ck_dht::CkDhtNode::bind("127.0.0.1:0".parse().unwrap(), dcfg).unwrap();
    let mut ann = ck_dht::CkDhtNode::bind("127.0.0.1:0".parse().unwrap(), dcfg).unwrap();
    let report = run_seed_announce_once(&registry, &ann, &[boot.local_addr()]).unwrap();
    assert!(report.failed.contains_key(bid) && !report.announced.contains_key(bid));

    let upgraded = cli(&untrusted_store, &expect);
    assert!(
        upgraded.status.success(),
        "{}",
        String::from_utf8_lossy(&upgraded.stderr)
    );
    assert!(unanchored_marker.is_file());
    let mut forged = desc.clone();
    forged.files[0].blake3 = "0".repeat(64);
    fs::write(&unanchored_marker, serde_json::to_vec(&forged).unwrap()).unwrap();
    assert!(registry
        .add_bundle(&desc, &unanchored_dir, 6881, true, &np)
        .is_err());
    let forged_report = run_seed_announce_once(&registry, &ann, &[boot.local_addr()]).unwrap();
    assert!(forged_report.failed.contains_key(bid));
    let _ = (boot.shutdown(), ann.shutdown());
    fs::remove_file(&unanchored_marker).unwrap();
    fs::write(unanchored_dir.join("meta.json"), br#"{"tampered":true}"#).unwrap();
    let before = server.request_count();
    let rejected = cli(&untrusted_store, &expect);
    assert_eq!(rejected.status.code(), Some(2));
    assert!(!unanchored_marker.exists() && server.request_count() == before);

    #[cfg(unix)]
    {
        let desc_link = tmp.join("descriptor-link.json");
        let record_link = tmp.join("record-link.json");
        let delegation_link = tmp.join("delegation-link.json");
        std::os::unix::fs::symlink(&desc_p, &desc_link).unwrap();
        std::os::unix::fs::symlink(&record_p, &record_link).unwrap();
        std::os::unix::fs::symlink(&delegation_p, &delegation_link).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_ck-p2p"))
            .args(["p2p", "fetch"])
            .arg(&desc_link)
            .args(["--store"])
            .arg(tmp.join("symlink-store"))
            .args(["--expect-bundle", bid])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        let record_link_fetch = cli(
            &anchored_store,
            &ss(&[
                "--release",
                record_link.to_str().unwrap(),
                "--authorized-publisher",
                &coord_pk,
            ]),
        );
        assert_eq!(record_link_fetch.status.code(), Some(2));
        fs::write(&record_p, canonicalize_jcs(&external).unwrap()).unwrap();
        let delegation_link_fetch = cli(
            &anchored_store,
            &ss(&[
                "--release",
                record_p.to_str().unwrap(),
                "--authorized-publisher",
                &coord_pk,
                "--delegation",
                delegation_link.to_str().unwrap(),
            ]),
        );
        assert_eq!(delegation_link_fetch.status.code(), Some(2));

        let real_store = tmp.join("real-store");
        let real_record = tmp.join("real-record");
        fs::create_dir(&real_store).unwrap();
        fs::create_dir(&real_record).unwrap();
        let linked_store = tmp.join("linked-store");
        let linked_record = tmp.join("linked-record");
        std::os::unix::fs::symlink(&real_store, &linked_store).unwrap();
        std::os::unix::fs::symlink(&real_record, &linked_record).unwrap();
        let ancestor_store = cli(&linked_store.join("store"), &expect);
        assert_eq!(ancestor_store.status.code(), Some(2));
        assert_eq!(fs::read_dir(&real_store).unwrap().count(), 0);
        let signed_record = real_record.join("record.json");
        fs::write(&signed_record, canonicalize_jcs(&release).unwrap()).unwrap();
        let ancestor_record = cli(
            &tmp.join("ancestor-record-store"),
            &ss(&[
                "--release",
                linked_record.join("record.json").to_str().unwrap(),
                "--authorized-publisher",
                &coord_pk,
            ]),
        );
        assert_eq!(ancestor_record.status.code(), Some(2));
        assert_eq!(fs::read_dir(&real_record).unwrap().count(), 1);

        // P1-1: bundle-only anchor without --expect-torrent-sha256 must strip bittorrent_v2
        // BEFORE transport selection (Auto skips BT worker; Bt fails closed pre-network).
        let bt_probe_worker = tmp.join("should-not-run-worker.py");
        let bt_probe_marker = tmp.join("worker-ran.flag");
        fs::write(
            &bt_probe_worker,
            format!(
                "import pathlib, sys\npathlib.Path({:?}).write_text('ran')\nsys.exit(9)\n",
                bt_probe_marker.to_str().unwrap()
            ),
        )
        .unwrap();
        let auto_no_tsha_store = tmp.join("auto-no-tsha-store");
        let auto_no_tsha = Command::new(env!("CARGO_BIN_EXE_ck-p2p"))
            .args([
                "p2p",
                "fetch",
                desc_p.to_str().unwrap(),
                "--expect-bundle",
                bid,
                "--torrent",
                torrent_p.to_str().unwrap(),
                "--store",
                auto_no_tsha_store.to_str().unwrap(),
                "--transport",
                "auto",
                "--peers",
                "127.0.0.1:6881",
                "--worker-script",
                bt_probe_worker.to_str().unwrap(),
                "--allow-private-mirror",
            ])
            .output()
            .unwrap();
        assert!(auto_no_tsha.status.success(), "{auto_no_tsha:?}");
        assert!(
            !bt_probe_marker.exists(),
            "unanchored Auto must not invoke BT worker"
        );
        let auto_marker: TorrentBundleDescriptor = serde_json::from_slice(
            &fs::read(verified_marker_path(&auto_no_tsha_store.join("bundles").join(bid)).unwrap())
                .unwrap(),
        )
        .unwrap();
        assert!(auto_marker.transports.bittorrent_v2.is_none());

        let bt_no_tsha_store = tmp.join("bt-no-tsha-store");
        let bt_no_tsha = Command::new(env!("CARGO_BIN_EXE_ck-p2p"))
            .args([
                "p2p",
                "fetch",
                desc_p.to_str().unwrap(),
                "--expect-bundle",
                bid,
                "--torrent",
                torrent_p.to_str().unwrap(),
                "--store",
                bt_no_tsha_store.to_str().unwrap(),
                "--transport",
                "bt",
                "--peers",
                "127.0.0.1:6881",
                "--worker-script",
                bt_probe_worker.to_str().unwrap(),
                "--allow-private-mirror",
            ])
            .output()
            .unwrap();
        assert!(
            !bt_no_tsha.status.success(),
            "unanchored --transport bt must fail closed"
        );
        assert!(
            !bt_probe_marker.exists(),
            "unanchored Bt must fail pre-network before worker"
        );

        // P1-3: retained VerifiedDir FD resists ancestor-symlink swap TOCTOU and FIFO blocking.
        let orig_root = tmp.join("dirfd-orig");
        let moved_root = tmp.join("dirfd-moved");
        let attacker_root = tmp.join("dirfd-attacker");
        fs::create_dir(&orig_root).unwrap();
        fs::create_dir(&attacker_root).unwrap();
        let anchored_dir =
            ck_dirfd::VerifiedDir::open_ancestors_nofollow(&orig_root, false).unwrap();
        let sub_dir = anchored_dir
            .ensure_subdir_nofollow(Path::new("sub"))
            .unwrap();
        fs::rename(&orig_root, &moved_root).unwrap();
        std::os::unix::fs::symlink(&attacker_root, &orig_root).unwrap();
        let part_c = ck_dirfd::cstr_single_component("payload.part").unwrap();
        let final_c = ck_dirfd::cstr_single_component("payload.bin").unwrap();
        {
            use std::io::Write as _;
            let mut pf = sub_dir.open_or_create_file_rw_nofollow(&part_c).unwrap();
            pf.write_all(b"anchored-bytes").unwrap();
            pf.sync_all().unwrap();
        }
        sub_dir.rename_at(&part_c, &sub_dir, &final_c).unwrap();
        assert_eq!(
            fs::read(moved_root.join("sub/payload.bin")).unwrap(),
            b"anchored-bytes"
        );
        assert_eq!(fs::read_dir(&attacker_root).unwrap().count(), 0);

        let fifo_path = moved_root.join("sub/trap.fifo");
        let mkfifo_out = Command::new("mkfifo").arg(&fifo_path).output().unwrap();
        assert!(mkfifo_out.status.success());
        let fifo_c = ck_dirfd::cstr_single_component("trap.fifo").unwrap();
        assert!(sub_dir.open_or_create_file_rw_nofollow(&fifo_c).is_err());
        assert!(ck_core::validators::open_regular_nofollow(&fifo_path).is_err());
    }
    drop(server);
    let _ = fs::remove_dir_all(&tmp);
}
