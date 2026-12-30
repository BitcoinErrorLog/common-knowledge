// SPDX-License-Identifier: Apache-2.0

//! Live zero-mock cross-language BEP 52 TCP peer-wire (Rust leecher <-> Python seeder + tamper check),
//! `ck-dht` -> `ck_bt_worker.py` (`enable_dht=false`), and `rustls` BEP 19 HTTPS Range interop.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, SocketAddrV4, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::{thread, time::Duration};

use ck_core::paths::{compute_bep52_merkle, compute_bundle_merkle_blake3};
use ck_dht::{CkDhtNode, DhtPrivacyConfig};
use ck_p2p::bep52::{
    pack_directory, parse_and_verify_v2_torrent, verify_torrent_matches_descriptor,
    BundleFileEntry, HttpsMirrorDescriptor,
};
use ck_p2p::https_range::{fetch_verified_bundle, HttpMirrorClient, MirrorFetchConfig};
use ck_p2p::seeding::{
    build_libtorrent_config, default_worker_script_path, NodePrivacyPolicy, SeedingPolicy,
};
use sha2::{Digest as _, Sha256};

const MAX_FRAME: usize = 65_536;
static SEQ: AtomicU64 = AtomicU64::new(0);

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn u32be(b: &[u8]) -> usize {
    u32::from_be_bytes(b[..4].try_into().unwrap()) as usize
}
fn b4(x: usize) -> [u8; 4] {
    (x as u32).to_be_bytes()
}
fn rx(s: &mut TcpStream, n: usize) -> std::io::Result<Vec<u8>> {
    if n > MAX_FRAME {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "cap"));
    }
    let mut b = vec![0u8; n];
    s.read_exact(&mut b)?;
    Ok(b)
}
fn rx_msg(s: &mut TcpStream) -> std::io::Result<Vec<u8>> {
    let ln = u32be(&rx(s, 4)?);
    if ln == 0 {
        Ok(Vec::new())
    } else {
        rx(s, ln)
    }
}

fn leech_verify(
    peer: SocketAddr,
    ih: [u8; 20],
    plen: usize,
    files: &[BundleFileEntry],
    exp_merkle: &str,
) -> Result<(), String> {
    let mut c =
        TcpStream::connect_timeout(&peer, Duration::from_secs(3)).map_err(|e| e.to_string())?;
    let t = Some(Duration::from_secs(5));
    let _ = (c.set_read_timeout(t), c.set_write_timeout(t));
    let mut hs = [0u8; 68];
    hs[..20].copy_from_slice(b"\x13BitTorrent protocol");
    (hs[25], hs[27]) = (0x10, 0x10);
    hs[28..48].copy_from_slice(&ih);
    hs[48..68].copy_from_slice(b"-CK0100-interopcheck");
    c.write_all(&hs).map_err(|e| e.to_string())?;
    let phs = rx(&mut c, 68).map_err(|e| e.to_string())?;
    if &phs[..20] != b"\x13BitTorrent protocol" || phs[28..48] != ih {
        return Err("bad BEP 52 handshake".into());
    }
    c.write_all(&[0, 0, 0, 1, 2]).map_err(|e| e.to_string())?;
    while rx_msg(&mut c).map_err(|e| e.to_string())?.first().copied() != Some(1) {}
    let (mut pidx, mut minp) = (0usize, Vec::new());
    for f in files {
        let tot = f.byte_length as usize;
        let mut out = Vec::with_capacity(tot);
        for k in 0..tot.div_ceil(plen) {
            let (pb, mut off) = ((tot - k * plen).min(plen), 0usize);
            while off < pb {
                let blk = (pb - off).min(16_384);
                let req = [b4(13).as_slice(), &[6], &b4(pidx), &b4(off), &b4(blk)].concat();
                c.write_all(&req).map_err(|e| e.to_string())?;
                let body = rx_msg(&mut c).map_err(|e| e.to_string())?;
                if body.len() < 9 || body[0] != 7 {
                    return Err("expected Piece".into());
                }
                out.extend_from_slice(&body[9..]);
                off += blk;
            }
            pidx += 1;
        }
        if compute_bep52_merkle(&out, plen).map_err(|e| e.0)?.0 != f.pieces_root {
            return Err("pieces_root mismatch".into());
        }
        let (sha, b3) = (
            hex::encode(Sha256::digest(&out)),
            blake3::hash(&out).to_hex().to_string(),
        );
        if sha != f.sha256 || b3 != f.blake3 {
            return Err("digest mismatch".into());
        }
        minp.push((f.relative_path.as_str(), f.byte_length, sha, b3));
    }
    let refs: Vec<_> = minp
        .iter()
        .map(|(r, l, s, b)| (*r, *l, s.as_str(), b.as_str()))
        .collect();
    if compute_bundle_merkle_blake3(&refs).map_err(|e| e.0)? != exp_merkle {
        return Err("bundle_merkle_blake3 mismatch".into());
    }
    Ok(())
}

fn spawn_wire_servers(
    bundle: &Path,
    manifest_path: &Path,
    name: &str,
    tls: &Path,
    log: &Path,
) -> (ChildGuard, PathBuf, String, u16, u16) {
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let py = "import json,pathlib,sys,time\nfrom tests.integration_3party.homeserver import build_ephemeral_pki,start_bep52_seeder,start_tls_bep19_mirror\npki=build_ephemeral_pki(pathlib.Path(sys.argv[1]));rlog=[]\nbdir=pathlib.Path(sys.argv[2]);m=json.loads(pathlib.Path(sys.argv[3]).read_text())\n_,_,url=start_tls_bep19_mirror(bdir,[sys.argv[4]],pki['srv_cert'],pki['srv_key'],static_etag='\"bep19-v1\"',req_log=rlog)\n_,_,_,p_ok=start_bep52_seeder(bdir,m,tamper_first_byte=False)\n_,_,_,p_bad=start_bep52_seeder(bdir,m,tamper_first_byte=True)\nprint(json.dumps({'url':url,'ok':p_ok,'bad':p_bad}),flush=True)\nwhile True: pathlib.Path(sys.argv[5]).write_text(json.dumps(rlog)); time.sleep(0.05)\n";
    let args = [
        "-c",
        py,
        tls.to_str().unwrap(),
        bundle.to_str().unwrap(),
        manifest_path.to_str().unwrap(),
        name,
        log.to_str().unwrap(),
    ];
    let mut ch = Command::new("python3")
        .env("PYTHONPATH", repo)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut line = String::new();
    let n = BufReader::new(ch.stdout.take().unwrap().take(512))
        .read_line(&mut line)
        .unwrap();
    assert!(n > 0, "wire servers failed to start");
    let j: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
    let (url, p_ok, p_bad) = (
        j["url"].as_str().unwrap().to_owned(),
        j["ok"].as_u64().unwrap() as u16,
        j["bad"].as_u64().unwrap() as u16,
    );
    (ChildGuard(ch), tls.join("ca.pem"), url, p_ok, p_bad)
}

#[test]
fn bep52_peer_wire_ck_dht_handoff_and_rustls_bep19_https_interop() {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("ck-bep52-interop-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let (src, tls, out_h, log, mpath) = (
        dir.join("src"),
        dir.join("tls"),
        dir.join("out"),
        dir.join("log.json"),
        dir.join("m.json"),
    );
    fs::create_dir_all(src.join("weights")).unwrap();
    fs::create_dir_all(&tls).unwrap();
    let hdr = r#"{"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[6000],"data_offsets":[0,24000]}}"#;
    let mut st = (hdr.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(hdr.as_bytes());
    for i in 0..6_000usize {
        st.extend_from_slice(&((i as f32) * 0.001).to_le_bytes());
    }
    fs::write(src.join("weights/model.safetensors"), &st).unwrap();
    let tok: Vec<u8> = (0..256u16).flat_map(|i| (i % 64).to_le_bytes()).collect();
    fs::write(src.join("tokens.tok16"), tok).unwrap();
    fs::write(src.join("meta.json"), br#"{"bundle":"bep52-interop-v1"}"#).unwrap();

    let pk = pack_directory(
        &src,
        Some(16_384),
        "https://mirror.example.org/b.torrent",
        vec![],
    )
    .unwrap();
    let bt = pk.descriptor.transports.bittorrent_v2.as_ref().unwrap();
    let pt = parse_and_verify_v2_torrent(&pk.torrent_bytes, Some(&bt.btih_v2), None).unwrap();
    verify_torrent_matches_descriptor(&pt, &pk.descriptor).unwrap();
    let ih: [u8; 20] = hex::decode(&bt.btih_v2).unwrap()[..20].try_into().unwrap();
    let mut files = pk.descriptor.files.clone();
    files.sort_by(|a, b| a.relative_path.as_bytes().cmp(b.relative_path.as_bytes()));
    let mdoc = serde_json::json!({"bundle_locators":[{"scheme":"btih-v2","infohash_v2":bt.btih_v2,"piece_length":bt.piece_length}],"files":files});
    fs::write(&mpath, serde_json::to_vec(&mdoc).unwrap()).unwrap();

    let (_g, ca, base_url, p_ok, p_bad) =
        spawn_wire_servers(&src, &mpath, &pk.descriptor.info_name, &tls, &log);
    let cfg = DhtPrivacyConfig::local_testnet(true, true, true);
    let lo: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let (mut relay, mut ds, mut dl) = (
        CkDhtNode::bind(lo, cfg).unwrap(),
        CkDhtNode::bind(lo, cfg).unwrap(),
        CkDhtNode::bind(lo, cfg).unwrap(),
    );
    let ra = [relay.local_addr()];
    ds.bootstrap(&ra).unwrap();
    dl.bootstrap(&ra).unwrap();
    ds.announce_peer(&bt.btih_v2, p_ok, &ra).unwrap();
    let peers: Vec<SocketAddrV4> = dl
        .get_peers(&bt.btih_v2, &ra)
        .unwrap()
        .into_iter()
        .filter_map(|a| match a {
            SocketAddr::V4(v) => Some(v),
            _ => None,
        })
        .collect();
    assert!(peers.iter().any(|a| a.port() == p_ok));

    let np = NodePrivacyPolicy {
        allow_private_ip_mirrors: true,
        ..Default::default()
    };
    let iso =
        build_libtorrent_config(&pk.descriptor, &peers, &SeedingPolicy::default(), &np).unwrap();
    let (tp, cp, dp) = (dir.join("b.torrent"), dir.join("cfg.json"), dir.join("dl"));
    fs::write(&tp, &pk.torrent_bytes).unwrap();
    fs::write(&cp, serde_json::to_vec(&iso).unwrap()).unwrap();
    let wsp = default_worker_script_path();
    let wargs = [
        wsp.to_str().unwrap(),
        "--torrent",
        tp.to_str().unwrap(),
        "--dir",
        dp.to_str().unwrap(),
        "--config",
        cp.to_str().unwrap(),
        "--enable-dht=false",
        "--zero-upload",
        "--dry-run-config",
    ];
    let out = Command::new("python3").args(wargs).output().unwrap();
    assert!(out.status.success(), "{out:?}");
    let wj: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(wj["ok"], true);
    assert_eq!(wj["settings"]["enable_dht"], false);
    assert_eq!(wj["settings"]["listen_interfaces"], "0.0.0.0:0");
    assert_eq!(wj["settings"]["upload_rate_limit"], 0);
    assert!(wj["peer_count"].as_u64().unwrap() >= 1);

    let ok_sa: SocketAddr = format!("127.0.0.1:{p_ok}").parse().unwrap();
    let bad_sa: SocketAddr = format!("127.0.0.1:{p_bad}").parse().unwrap();
    leech_verify(
        ok_sa,
        ih,
        bt.piece_length,
        &files,
        &pk.descriptor.bundle_merkle_blake3,
    )
    .unwrap();
    assert!(leech_verify(
        bad_sa,
        ih,
        bt.piece_length,
        &files,
        &pk.descriptor.bundle_merkle_blake3
    )
    .is_err());

    let mut hd = pk.descriptor.clone();
    hd.transports.https_mirrors = vec![HttpsMirrorDescriptor {
        base_url,
        bep19_webseed: true,
        supports_range: true,
    }];
    let bad_cfg = MirrorFetchConfig {
        allow_private_mirror: true,
        ca_cert_path: None,
        write_verified_marker: true,
        persist_bittorrent_v2_marker: true,
        ..Default::default()
    };
    assert!(fetch_verified_bundle(
        &hd,
        None,
        &dir.join("bad"),
        &bad_cfg,
        &HttpMirrorClient::new()
    )
    .is_err());
    let ok_cfg = MirrorFetchConfig {
        allow_private_mirror: true,
        ca_cert_path: Some(ca),
        write_verified_marker: true,
        persist_bittorrent_v2_marker: true,
        ..Default::default()
    };
    let cli = HttpMirrorClient::new();
    let vdir = fetch_verified_bundle(&hd, Some(&pk.torrent_bytes), &out_h, &ok_cfg, &cli).unwrap();
    assert!(
        vdir.join("weights/model.safetensors").is_file()
            && vdir.join("tokens.tok16").is_file()
            && cli.requests_attempted() >= 3
    );
    thread::sleep(Duration::from_millis(120));
    let logged: Vec<serde_json::Value> = serde_json::from_slice(&fs::read(&log).unwrap()).unwrap();
    let is_206 = |e: &&serde_json::Value| {
        e["status"] == 206
            && e["range"].as_str().is_some_and(|r| r.starts_with("bytes="))
            && e["content_range"]
                .as_str()
                .is_some_and(|c| c.starts_with("bytes "))
    };
    assert!(
        logged.iter().filter(is_206).count() >= 3,
        "missing 206 Range: {logged:?}"
    );
    let _ = (
        relay.shutdown(),
        ds.shutdown(),
        dl.shutdown(),
        fs::remove_dir_all(&dir),
    );
}
