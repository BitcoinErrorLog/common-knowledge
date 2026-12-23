// SPDX-License-Identifier: Apache-2.0

//! Integration & security tests for `crates/ck-p2p`.

use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use ck_core::crypto::z32_encode;
use ck_core::jcs::{canonicalize_jcs, parse_strict_ijson, JsonValue};
use ck_core::paths::compute_bep52_merkle;
use ck_p2p::{bep52::*, descriptor::*, https_range::*, seeding::*, P2pError};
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
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)), 443);
    let def = MirrorFetchConfig::default();
    let ca = build_curl_range_args(u, &pu, addr, (0, 16_383), Some("\"e1\""), &def);
    let has_a = |q: &str| ca.iter().any(|a| a == q);
    let reqs = "=https --tlsv1.2 --max-redirs --resolve";
    assert!(reqs.split_whitespace().all(has_a) && has_a("If-Match: \"e1\""));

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
    fs::write(extra.join("rogue.txt"), "x").unwrap();
    assert!(verify_staging_exact_manifest(&extra, &[ent("a.tok16", 2)]).is_err());
    #[cfg(unix)]
    {
        fs::remove_file(extra.join("rogue.txt")).unwrap();
        std::os::unix::fs::symlink(extra.join("a.tok16"), extra.join("sym.txt")).unwrap();
        assert!(verify_staging_exact_manifest(&extra, &[ent("a.tok16", 2)]).is_err());
    }
    use F::{AlwaysFlip, Corrupt0, DropEtag, DupCe, Oversized, Redirect, Status200, WeakEtag};
    let flts = [
        Corrupt0, Status200, DupCe, Oversized, DropEtag, WeakEtag, AlwaysFlip, Redirect,
    ];
    for flt in flts {
        let (s, st) = (srv(flt), tdir("flt"));
        let bad_r = go(&[s.base_url()], &st).is_err();
        assert!(bad_r && fs::read_dir(st.join(".staging")).unwrap().count() == 0);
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
    let (cert, key) = (tls_dir.join("c.pem"), tls_dir.join("k.pem"));
    let py = "import http.server,ssl,subprocess,sys\nc,k=sys.argv[1],sys.argv[2]\nsubprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-days','1','-subj','/CN=localhost','-addext','subjectAltName=DNS:localhost,IP:127.0.0.1','-keyout',k,'-out',c],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\nd=b'hello-tls-range!'\nclass H(http.server.BaseHTTPRequestHandler):\n def log_message(self,*a): pass\n def do_GET(self):\n  if self.path=='/down':\n   self.send_response(302);self.send_header('Location','http://127.0.0.1:1/f');self.send_header('Content-Length','0');self.end_headers();return\n  self.send_response(206);self.send_header('Content-Range',f'bytes 0-{len(d)-1}/{len(d)}')\n  self.send_header('Content-Length',str(len(d)));self.send_header('ETag','\"t1\"')\n  self.end_headers();self.wfile.write(d)\ns=http.server.HTTPServer(('127.0.0.1',0),H);ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)\nctx.load_cert_chain(c,k);s.socket=ctx.wrap_socket(s.socket,server_side=True)\nprint(s.server_address[1],flush=True)\nfor _ in range(6):\n try: s.handle_request()\n except Exception: pass";
    let mut pcmd = Command::new("python3");
    pcmd.args(["-c", py, cert.to_str().unwrap(), key.to_str().unwrap()]);
    pcmd.stdout(Stdio::piped()).stderr(Stdio::null());
    let mut ch = pcmd.spawn().unwrap();
    let mut ps = String::new();
    let _ = BufReader::new(ch.stdout.take().unwrap()).read_line(&mut ps);
    let (port, tc) = (ps.trim(), pcfg(Some(cert)));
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
    reg.add_bundle(d, &bdir, 6881, true, &np_on).unwrap();
    for (dir_p, ok) in [(&out, false), (&bdir, true)] {
        reg.bundles.get_mut(id).unwrap().verified_dir = dir_p.to_string_lossy().into();
        assert_eq!(reg.remove_bundle(id, true, Some(&dir)).is_ok(), ok);
    }
    assert!(out.exists() && !bdir.exists());
    let _ = (fs::remove_dir_all(&dir), fs::remove_dir_all(&out));
}
