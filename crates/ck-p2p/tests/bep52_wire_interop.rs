// SPDX-License-Identifier: Apache-2.0

//! Live zero-mock BEP 52 BitTorrent v2 peer-wire, `ck-dht` -> `ck_bt_worker.py` (`enable_dht=false`),
//! and `rustls` BEP 19 HTTPS Range wire-interop tests.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use ck_core::paths::{compute_bep52_merkle, compute_bundle_merkle_blake3};
use ck_dht::{CkDhtNode, DhtPrivacyConfig};
use ck_p2p::bep52::{
    pack_directory, parse_and_verify_v2_torrent, verify_torrent_matches_descriptor,
    HttpsMirrorDescriptor,
};
use ck_p2p::https_range::{fetch_verified_bundle, HttpMirrorClient, MirrorFetchConfig};
use ck_p2p::seeding::{
    build_libtorrent_config, default_worker_script_path, NodePrivacyPolicy, SeedingPolicy,
};
use sha2::{Digest as _, Sha256};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let d = std::env::temp_dir().join(format!("ck-bep52-interop-{tag}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn make_sample_bundle_dir(dir: &Path) {
    let (n_floats, payload_bytes) = (6_000usize, 24_000usize);
    let hdr = format!(
        r#"{{"__metadata__":{{"format":"pt"}},"w":{{"dtype":"F32","shape":[{n_floats}],"data_offsets":[0,{payload_bytes}]}}}}"#
    );
    let mut st = Vec::with_capacity(8 + hdr.len() + payload_bytes);
    st.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    st.extend_from_slice(hdr.as_bytes());
    for i in 0..n_floats {
        st.extend_from_slice(&((i as f32) * 0.001).to_le_bytes());
    }
    fs::create_dir_all(dir.join("weights")).unwrap();
    fs::write(dir.join("weights/model.safetensors"), &st).unwrap();
    let tok: Vec<u8> = (0..256u16).flat_map(|i| (i % 64).to_le_bytes()).collect();
    fs::write(dir.join("tokens.tok16"), &tok).unwrap();
    fs::write(dir.join("meta.json"), br#"{"bundle":"bep52-interop-v1"}"#).unwrap();
}

fn recv_exact(s: &mut TcpStream, n: usize) -> std::io::Result<Vec<u8>> {
    let mut b = vec![0u8; n];
    s.read_exact(&mut b)?;
    Ok(b)
}

fn spawn_bep52_tcp_seeder(
    ih_trunc: [u8; 20],
    piece_len: usize,
    ordered: Vec<(String, Vec<u8>)>,
    tamper: bool,
) -> (SocketAddr, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        let mut pmap: Vec<(usize, usize)> = Vec::new();
        for (fi, (_, data)) in ordered.iter().enumerate() {
            for k in 0..data.len().div_ceil(piece_len) {
                pmap.push((fi, k * piece_len));
            }
        }
        let Ok((mut c, _)) = listener.accept() else {
            return;
        };
        let _ = (
            c.set_read_timeout(Some(Duration::from_secs(5))),
            c.set_write_timeout(Some(Duration::from_secs(5))),
        );
        let Ok(hs) = recv_exact(&mut c, 68) else {
            return;
        };
        if &hs[..20] != b"\x13BitTorrent protocol" || (hs[27] & 0x10) == 0 || hs[28..48] != ih_trunc
        {
            return;
        }
        let mut rep = Vec::with_capacity(68);
        rep.extend_from_slice(b"\x13BitTorrent protocol\x00\x00\x00\x00\x00\x10\x00\x14");
        rep.extend_from_slice(&ih_trunc);
        rep.extend_from_slice(b"-LT20A0-123456789012");
        if c.write_all(&rep).is_err() {
            return;
        }
        let Ok(lb) = recv_exact(&mut c, 4) else {
            return;
        };
        if recv_exact(&mut c, u32::from_be_bytes(lb.try_into().unwrap()) as usize).is_err() {
            return;
        }
        if c.write_all(&[0, 0, 0, 1, 14, 0, 0, 0, 1, 1]).is_err() {
            return;
        }
        while let Ok(lb) = recv_exact(&mut c, 4) {
            let ln = u32::from_be_bytes(lb.try_into().unwrap()) as usize;
            if ln == 0 {
                continue;
            }
            let Ok(body) = recv_exact(&mut c, ln) else {
                break;
            };
            if body.len() != 13 || body[0] != 6 {
                break;
            }
            let idx = u32::from_be_bytes(body[1..5].try_into().unwrap()) as usize;
            let begin = u32::from_be_bytes(body[5..9].try_into().unwrap()) as usize;
            let rlen = u32::from_be_bytes(body[9..13].try_into().unwrap()) as usize;
            let Some(&(fi, foff)) = pmap.get(idx) else {
                break;
            };
            let data = &ordered[fi].1;
            let mut blk = data[foff + begin..(foff + begin + rlen).min(data.len())].to_vec();
            if tamper && idx == 0 && begin == 0 && !blk.is_empty() {
                blk[0] ^= 0xFF;
            }
            let mut resp = Vec::with_capacity(13 + blk.len());
            resp.extend_from_slice(&((9 + blk.len()) as u32).to_be_bytes());
            resp.push(7);
            resp.extend_from_slice(&(idx as u32).to_be_bytes());
            resp.extend_from_slice(&(begin as u32).to_be_bytes());
            resp.extend_from_slice(&blk);
            if c.write_all(&resp).is_err() {
                break;
            }
        }
    });
    (addr, handle)
}

fn leech_bep52_and_verify(
    peer: SocketAddr,
    ih_trunc: [u8; 20],
    piece_len: usize,
    files: &[(String, u64, String, String, String)],
    expected_bundle_merkle: &str,
) -> Result<(), String> {
    let mut c =
        TcpStream::connect_timeout(&peer, Duration::from_secs(3)).map_err(|e| e.to_string())?;
    let _ = (
        c.set_read_timeout(Some(Duration::from_secs(5))),
        c.set_write_timeout(Some(Duration::from_secs(5))),
    );
    let mut hs = Vec::with_capacity(68);
    hs.extend_from_slice(b"\x13BitTorrent protocol\x00\x00\x00\x00\x00\x10\x00\x10");
    hs.extend_from_slice(&ih_trunc);
    hs.extend_from_slice(b"-CK0100-interopcheck");
    c.write_all(&hs).map_err(|e| e.to_string())?;
    let phs = recv_exact(&mut c, 68).map_err(|e| e.to_string())?;
    if &phs[..20] != b"\x13BitTorrent protocol" || (phs[27] & 0x10) == 0 || phs[28..48] != ih_trunc
    {
        return Err("peer rejected BEP 52 v2 handshake".into());
    }
    c.write_all(&[0, 0, 0, 1, 2]).map_err(|e| e.to_string())?;
    loop {
        let ln = u32::from_be_bytes(
            recv_exact(&mut c, 4)
                .map_err(|e| e.to_string())?
                .try_into()
                .unwrap(),
        ) as usize;
        if ln > 0 && recv_exact(&mut c, ln).map_err(|e| e.to_string())?[0] == 1 {
            break;
        }
    }
    let (mut pidx, mut minputs) = (0usize, Vec::new());
    for (rel, exp_len, exp_root, exp_sha, exp_b3) in files {
        let total = *exp_len as usize;
        let mut rx = Vec::with_capacity(total);
        for k in 0..total.div_ceil(piece_len) {
            let (pbytes, mut off) = ((total - k * piece_len).min(piece_len), 0usize);
            while off < pbytes {
                let blk = (pbytes - off).min(16_384);
                let mut req = Vec::with_capacity(17);
                req.extend_from_slice(&13u32.to_be_bytes());
                req.push(6);
                req.extend_from_slice(&(pidx as u32).to_be_bytes());
                req.extend_from_slice(&(off as u32).to_be_bytes());
                req.extend_from_slice(&(blk as u32).to_be_bytes());
                c.write_all(&req).map_err(|e| e.to_string())?;
                let ln = u32::from_be_bytes(
                    recv_exact(&mut c, 4)
                        .map_err(|e| e.to_string())?
                        .try_into()
                        .unwrap(),
                ) as usize;
                let body = recv_exact(&mut c, ln).map_err(|e| e.to_string())?;
                if body.len() < 9 || body[0] != 7 {
                    return Err("expected Piece (id=7)".into());
                }
                rx.extend_from_slice(&body[9..]);
                off += blk;
            }
            pidx += 1;
        }
        if compute_bep52_merkle(&rx, piece_len)
            .map_err(|e| e.0)?
            .0
            .as_deref()
            != Some(exp_root.as_str())
        {
            return Err(format!("pieces_root mismatch for {rel}"));
        }
        let (sha, b3) = (
            hex::encode(Sha256::digest(&rx)),
            blake3::hash(&rx).to_hex().to_string(),
        );
        if sha != *exp_sha || b3 != *exp_b3 {
            return Err(format!("digest mismatch for {rel}"));
        }
        minputs.push((rel.clone(), *exp_len, sha, b3));
    }
    let refs: Vec<(&str, u64, &str, &str)> = minputs
        .iter()
        .map(|(r, l, s, b)| (r.as_str(), *l, s.as_str(), b.as_str()))
        .collect();
    if compute_bundle_merkle_blake3(&refs).map_err(|e| e.0)? != expected_bundle_merkle {
        return Err("bundle_merkle_blake3 mismatch".into());
    }
    Ok(())
}

fn spawn_https_bep19_server(
    bundle_dir: &Path,
    info_name: &str,
    tls_dir: &Path,
) -> (Child, PathBuf, String) {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let py = "\
import pathlib, sys, time
from tests.integration_3party.homeserver import build_ephemeral_pki, start_tls_bep19_mirror
pki = build_ephemeral_pki(pathlib.Path(sys.argv[1]))
srv, th, url = start_tls_bep19_mirror(pathlib.Path(sys.argv[2]), [sys.argv[3]], pki['srv_cert'], pki['srv_key'], static_etag='\"bep19-v1\"')
print(url, flush=True)
while True: time.sleep(1)
";
    let mut child = Command::new("python3")
        .env("PYTHONPATH", repo_root)
        .args([
            "-c",
            py,
            tls_dir.to_str().unwrap(),
            bundle_dir.to_str().unwrap(),
            info_name,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn HTTPS BEP 19 server");
    let mut url = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut url)
        .unwrap();
    (child, tls_dir.join("ca.pem"), url.trim().to_string())
}

#[test]
fn bep52_peer_wire_ck_dht_handoff_and_rustls_bep19_https_interop() {
    let dir = tmp_dir("bundle");
    let (src, tls_dir, out_https) = (
        dir.join("src_bundle"),
        dir.join("tls"),
        dir.join("out_https"),
    );
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(&tls_dir).unwrap();
    make_sample_bundle_dir(&src);

    let packed = pack_directory(
        &src,
        Some(16_384),
        "https://mirror.example.org/b.torrent",
        vec![],
    )
    .unwrap();
    let bt = packed.descriptor.transports.bittorrent_v2.as_ref().unwrap();
    let parsed =
        parse_and_verify_v2_torrent(&packed.torrent_bytes, Some(&bt.btih_v2), None).unwrap();
    verify_torrent_matches_descriptor(&parsed, &packed.descriptor).unwrap();
    let ih_trunc: [u8; 20] = hex::decode(&bt.btih_v2).unwrap()[..20].try_into().unwrap();

    let mut ordered: Vec<(String, Vec<u8>)> = packed
        .descriptor
        .files
        .iter()
        .map(|f| {
            (
                f.relative_path.clone(),
                fs::read(src.join(&f.relative_path)).unwrap(),
            )
        })
        .collect();
    ordered.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let manifest_files: Vec<(String, u64, String, String, String)> = packed
        .descriptor
        .files
        .iter()
        .map(|f| {
            (
                f.relative_path.clone(),
                f.byte_length,
                f.pieces_root.clone().unwrap(),
                f.sha256.clone(),
                f.blake3.clone(),
            )
        })
        .collect();

    let (seeder_addr, seeder_jh) =
        spawn_bep52_tcp_seeder(ih_trunc, bt.piece_length, ordered.clone(), false);
    let bind = || {
        CkDhtNode::bind(
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
            DhtPrivacyConfig::local_testnet(true, true, true),
        )
        .unwrap()
    };
    let (mut dht_relay, mut dht_seed, mut dht_leech) = (bind(), bind(), bind());
    dht_seed.bootstrap(&[dht_relay.local_addr()]).unwrap();
    dht_leech.bootstrap(&[dht_relay.local_addr()]).unwrap();
    dht_seed
        .announce_peer(&bt.btih_v2, seeder_addr.port(), &[dht_relay.local_addr()])
        .unwrap();
    let discovered_v4: Vec<SocketAddrV4> = dht_leech
        .get_peers(&bt.btih_v2, &[dht_relay.local_addr()])
        .unwrap()
        .into_iter()
        .filter_map(|a| match a {
            SocketAddr::V4(v4) => Some(v4),
            SocketAddr::V6(_) => None,
        })
        .collect();
    assert!(discovered_v4.iter().any(|a| a.port() == seeder_addr.port()));

    let iso = build_libtorrent_config(
        &packed.descriptor,
        &discovered_v4,
        &SeedingPolicy::default(),
        &NodePrivacyPolicy {
            allow_private_ip_mirrors: true,
            ..Default::default()
        },
    )
    .unwrap();
    let (t_path, cfg_path) = (dir.join("bundle.torrent"), dir.join("worker_cfg.json"));
    fs::write(&t_path, &packed.torrent_bytes).unwrap();
    fs::write(&cfg_path, serde_json::to_vec(&iso).unwrap()).unwrap();
    let out = Command::new("python3")
        .args([
            default_worker_script_path().to_str().unwrap(),
            "--torrent",
            t_path.to_str().unwrap(),
            "--dir",
            dir.join("worker_dl").to_str().unwrap(),
            "--config",
            cfg_path.to_str().unwrap(),
            "--enable-dht=false",
            "--zero-upload",
            "--dry-run-config",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let wj: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(wj["ok"], true);
    assert_eq!(wj["settings"]["enable_dht"], false);
    assert!(wj["peer_count"].as_u64().unwrap() >= 1);

    leech_bep52_and_verify(
        seeder_addr,
        ih_trunc,
        bt.piece_length,
        &manifest_files,
        &packed.descriptor.bundle_merkle_blake3,
    )
    .unwrap();
    seeder_jh.join().unwrap();

    let (bad_addr, bad_jh) = spawn_bep52_tcp_seeder(ih_trunc, bt.piece_length, ordered, true);
    assert!(leech_bep52_and_verify(
        bad_addr,
        ih_trunc,
        bt.piece_length,
        &manifest_files,
        &packed.descriptor.bundle_merkle_blake3
    )
    .is_err());
    bad_jh.join().unwrap();

    let (mut srv_child, ca_pem, base_url) =
        spawn_https_bep19_server(&src, &packed.descriptor.info_name, &tls_dir);
    let mut https_desc = packed.descriptor.clone();
    https_desc.transports.https_mirrors = vec![HttpsMirrorDescriptor {
        base_url,
        bep19_webseed: true,
        supports_range: true,
    }];
    assert!(fetch_verified_bundle(
        &https_desc,
        None,
        &dir.join("out_bad"),
        &MirrorFetchConfig {
            allow_private_mirror: true,
            ca_cert_path: None,
            ..Default::default()
        },
        &HttpMirrorClient::new()
    )
    .is_err());

    let cli_ok = HttpMirrorClient::new();
    let verified_dir = fetch_verified_bundle(
        &https_desc,
        Some(&packed.torrent_bytes),
        &out_https,
        &MirrorFetchConfig {
            allow_private_mirror: true,
            ca_cert_path: Some(ca_pem),
            ..Default::default()
        },
        &cli_ok,
    )
    .unwrap();
    assert!(
        verified_dir.join("weights/model.safetensors").is_file()
            && verified_dir.join("tokens.tok16").is_file()
            && cli_ok.requests_attempted() >= 3
    );

    let _ = (
        dht_relay.shutdown(),
        dht_seed.shutdown(),
        dht_leech.shutdown(),
        srv_child.kill(),
        srv_child.wait(),
        fs::remove_dir_all(&dir),
    );
}
