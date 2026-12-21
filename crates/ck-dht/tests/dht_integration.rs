// SPDX-License-Identifier: Apache-2.0
//! Loopback UDP integration & security tests for `crates/ck-dht`.

use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, UdpSocket};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use ck_core::crypto::z32_encode;
use ck_dht::bencode::{decode, dict, encode, BVal};
use ck_dht::pkarr::{
    bep44_signable_bytes, bep44_target_id, build_pubky_homeserver_dns, next_monotonic_seq,
    parse_dns_reply, resolve_most_recent_items, MutableItem, RelayRateLimiter, SignedPacket,
    DEFAULT_MAX_TTL, DEFAULT_MIN_TTL, DEFAULT_PUBKY_TTL,
};
use ck_dht::{
    btih_v2_to_dht_id, decode_compact_nodes_v4, decode_compact_nodes_v6, encode_compact_nodes,
    project_dht_topic_id, CkDhtNode, CompactNodeInfo, DhtError, DhtPrivacyConfig,
    LibtorrentDhtBridgeConfig, RoutingTable, DEFAULT_BOOTSTRAP_NODES, KADEMLIA_K,
};
use ed25519_dalek::{Signer as _, SigningKey};

const PROJ_URI: &str = "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json";
const BTIH: &str = "722abd62354de1f3bc45a113af2d1a6d933969d2f8bfda5717d519e2fd16f1c8";

fn lo() -> SocketAddr {
    SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
}
fn cfg(serve_dht: bool, announce_peer: bool, publish_pkarr: bool) -> DhtPrivacyConfig {
    DhtPrivacyConfig {
        serve_dht,
        announce_peer,
        publish_pkarr,
    }
}
fn mk_lim(c: DhtPrivacyConfig, cap: usize, ms: u64) -> CkDhtNode {
    CkDhtNode::bind_with_limits(lo(), c, cap, cap, Duration::from_millis(ms)).unwrap()
}
fn send_raw(sock: &UdpSocket, to: SocketAddr, q: &str, a: BVal) -> BVal {
    let m = encode(&dict([
        ("t", BVal::bytes(b"q1")),
        ("y", BVal::str("q")),
        ("ro", BVal::Int(1)),
        ("q", BVal::str(q)),
        ("a", a),
    ]));
    sock.send_to(&m, to).unwrap();
    let mut b = [0u8; 4096];
    let (n, _) = sock.recv_from(&mut b).unwrap();
    decode(&b[..n]).unwrap()
}
fn spawn_mock(r: BVal, delay_ms: u64, spoof: bool) -> (SocketAddr, JoinHandle<()>) {
    let sock = UdpSocket::bind(lo()).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let addr = sock.local_addr().unwrap();
    let h = thread::spawn(move || {
        let tx_sock = if spoof {
            UdpSocket::bind(lo()).unwrap()
        } else {
            sock.try_clone().unwrap()
        };
        let mut buf = [0u8; 2048];
        if let Ok((n, src)) = sock.recv_from(&mut buf) {
            if delay_ms > 0 {
                thread::sleep(Duration::from_millis(delay_ms));
            }
            if let Ok(req) = decode(&buf[..n]) {
                let tx = req.get_bytes(b"t").unwrap().to_vec();
                let m = dict([("t", BVal::bytes(tx)), ("y", BVal::str("r")), ("r", r)]);
                let _ = tx_sock.send_to(&encode(&m), src);
            }
        }
    });
    (addr, h)
}

#[test]
fn bencode_and_bep5_single_dht_handoff() {
    let bads: &[&[u8]] = &[
        b"i-0e",
        b"i+1e",
        b"i00e",
        b"i01e",
        b"01:a",
        b"d1:bi1e1:ai2ee",
        b"d1:ai1e1:ai2ee",
        b"i1ex",
    ];
    for bad in bads {
        assert!(decode(bad).is_err());
    }
    let ok = decode(b"d1:ai1e1:b2:hie").unwrap();
    assert_eq!(encode(&ok), b"d1:ai1e1:b2:hie");
    let pt = hex::encode(project_dht_topic_id(PROJ_URI));
    assert_eq!(pt, "0e432aa65e38435708d5cf3b4a122a2e75e8580c");
    let bt = hex::encode(btih_v2_to_dht_id(BTIH).unwrap());
    assert_eq!(bt, "722abd62354de1f3bc45a113af2d1a6d933969d2");

    let srv = CkDhtNode::bind(lo(), cfg(true, false, false)).unwrap();
    let seeder = CkDhtNode::bind(lo(), cfg(false, true, false)).unwrap();
    let leech = CkDhtNode::bind(lo(), DhtPrivacyConfig::default()).unwrap();
    let sa = [srv.local_addr()];

    let r_den = leech.announce_peer(BTIH, 51413, &sa);
    assert!(matches!(r_den, Err(DhtError::PolicyDenied(_))));
    let r_inv = seeder.announce_peer(BTIH, 0, &sa);
    assert!(matches!(r_inv, Err(DhtError::InvalidArg(_))));
    assert_eq!(seeder.announce_peer(BTIH, 51413, &sa).unwrap(), 1);
    let lp = leech.get_peers(BTIH, &sa).unwrap();
    let exp_p = vec![SocketAddrV4::new(Ipv4Addr::LOCALHOST, 51413)];
    assert!(lp == exp_p && srv.ro_queries_seen() >= 2);
    let r_to = seeder.get_peers(BTIH, &[leech.local_addr()]);
    assert!(matches!(r_to, Err(DhtError::Timeout)) && leech.inbound_queries_dropped() >= 1);

    let ws = vec!["https://m.org/b/".into()];
    let h = leech
        .build_libtorrent_handoff(BTIH, &sa, ws, "127.0.0.1:0")
        .unwrap();
    let ok_f = !h.enable_dht && !h.enable_upnp && !h.enable_natpmp && !h.enable_lsd;
    assert!(ok_f && h.injected_peers == vec!["127.0.0.1:51413"]);
    let h1 = LibtorrentDhtBridgeConfig {
        enable_dht: true,
        ..h.clone()
    };
    let h2 = LibtorrentDhtBridgeConfig {
        enable_lsd: true,
        ..h
    };
    assert!(h1.validate().is_err() && h2.validate().is_err());
}

#[test]
fn bep44_pkarr_verify_ttl_rollback_cas_cache_and_dns_class_owner() {
    let sk = SigningKey::from_bytes(&[0x11; 32]);
    let z32_s = |s| z32_encode(&SigningKey::from_bytes(&[s; 32]).verifying_key().to_bytes());
    let (u, hs1, hs2) = (
        z32_encode(&sk.verifying_key().to_bytes()),
        z32_s(0x22),
        z32_s(0x33),
    );
    let da = CkDhtNode::bind(lo(), cfg(true, false, false)).unwrap();
    let db = CkDhtNode::bind(lo(), cfg(true, false, false)).unwrap();
    let pub_n = CkDhtNode::bind(lo(), cfg(false, false, true)).unwrap();
    let res_n = CkDhtNode::bind(lo(), DhtPrivacyConfig::default()).unwrap();

    let s1 = next_monotonic_seq(1_797_768_000_000_000, None, None).unwrap();
    let d1 = build_pubky_homeserver_dns(&u, &hs1, DEFAULT_PUBKY_TTL, false).unwrap();
    let p1 = SignedPacket::sign_dns(&sk, s1, d1).unwrap();
    assert_eq!(p1.ttl(DEFAULT_MIN_TTL, DEFAULT_MAX_TTL), 3_600);
    assert_eq!(p1.homeserver_z32().as_deref(), Some(hs1.as_str()));

    let mut bad_class = build_pubky_homeserver_dns(&u, &hs1, 3_600, false).unwrap();
    let rpos = bad_class
        .windows(4)
        .position(|w| w == [0, 65, 0, 1])
        .unwrap();
    bad_class[rpos + 3] = 3;
    let p_bc = SignedPacket::sign_dns(&sk, s1, bad_class).unwrap();
    let d_wd = build_pubky_homeserver_dns(&hs2, &hs1, 3_600, false).unwrap();
    let p_wd = SignedPacket::sign_dns(&sk, s1, d_wd).unwrap();
    assert!(p_bc.homeserver_z32().is_none() && p_wd.homeserver_z32().is_none());

    let mut rel = p1.to_relay_payload();
    assert_eq!(
        SignedPacket::from_relay_payload(&p1.public_key, &rel).unwrap(),
        p1
    );
    rel[10] ^= 1;
    assert!(SignedPacket::from_relay_payload(&p1.public_key, &rel).is_err());

    let (aa, ba) = (da.local_addr(), db.local_addr());
    assert_eq!(pub_n.put_pkarr(&p1, None, &[aa, ba]).unwrap(), 2);
    let g1 = res_n
        .get_pkarr_cached(&u, &[aa], 10_000, false)
        .unwrap()
        .unwrap();
    assert!(g1.timestamp_us == s1 && g1.homeserver_z32().as_deref() == Some(hs1.as_str()));
    assert_eq!(
        res_n.get_pkarr_cached(&u, &[], 20_000, false).unwrap(),
        Some(p1)
    );

    let d_od = build_pubky_homeserver_dns(&u, &hs2, 3_600, false).unwrap();
    let old = SignedPacket::sign_dns(&sk, s1 - 1, d_od).unwrap();
    let e_rb = DhtError::SequenceRollback {
        current: s1,
        offered: s1 - 1,
    };
    assert_eq!(pub_n.put_pkarr(&old, None, &[aa]), Err(e_rb));
    let s2 = next_monotonic_seq(s1 - 500, Some(s1), Some(s1)).unwrap();
    let d2 = build_pubky_homeserver_dns(&u, &hs2, 999_999, true).unwrap();
    let p2 = SignedPacket::sign_dns(&sk, s2, d2).unwrap();
    assert_eq!(p2.ttl(DEFAULT_MIN_TTL, DEFAULT_MAX_TTL), DEFAULT_MAX_TTL);
    let e_cas = DhtError::CasMismatch {
        current: s1,
        expected: s1 - 1,
    };
    assert_eq!(pub_n.put_pkarr(&p2, Some(s1 - 1), &[aa]), Err(e_cas));
    assert_eq!(pub_n.put_pkarr(&p2, Some(s1), &[aa]).unwrap(), 1);
    let g2 = res_n
        .get_pkarr_cached(&u, &[aa, ba], 5_000_000, false)
        .unwrap()
        .unwrap();
    assert!(g2.timestamp_us == s2 && g2.homeserver_z32().as_deref() == Some(hs2.as_str()));

    let s3 = s2 + 1;
    let corrupt = MutableItem::sign(&sk, s3, b"not-dns".to_vec()).unwrap();
    pub_n.put_mutable_item(&corrupt, None, &[ba]).unwrap();
    let er = res_n.get_pkarr_cached(&u, &[aa, ba], 99_999_999, true);
    let lkg = res_n.cached_pkarr_lkg(&u).unwrap();
    assert!(er == Err(DhtError::InvalidSignedPacket { seq: s3 }) && lkg == Some(p2));

    let mut rl = RelayRateLimiter::new(0);
    let ok0 = rl.rps() == 2 && rl.try_acquire(0) && rl.try_acquire(0) && !rl.try_acquire(0);
    assert!(ok0 && rl.try_acquire(500));
    rl.on_http_429(500, 2_000);
    assert!(!rl.try_acquire(1_000) && rl.try_acquire(2_500) && rl.rps() == 1);
}

#[test]
fn security_regressions_csprng_token_spoofed_src_partial_outage_and_caps() {
    let srv = mk_lim(cfg(true, false, false), 2, 200);
    let forged_sec = blake3::hash(format!("ck-tk|{}", srv.local_addr()).as_bytes());
    let mut th = blake3::Hasher::new();
    th.update(forged_sec.as_bytes());
    th.update(&Ipv4Addr::LOCALHOST.octets());
    let forged_tok = th.finalize().as_bytes()[..8].to_vec();

    let raw_sock = UdpSocket::bind(lo()).unwrap();
    raw_sock
        .set_read_timeout(Some(Duration::from_millis(300)))
        .unwrap();
    let ih = btih_v2_to_dht_id(BTIH).unwrap();
    let ann_a = dict([
        ("id", BVal::bytes([9u8; 20])),
        ("info_hash", BVal::bytes(ih)),
        ("implied_port", BVal::Int(0)),
        ("port", BVal::Int(55555)),
        ("token", BVal::bytes(forged_tok)),
    ]);
    let ar = send_raw(&raw_sock, srv.local_addr(), "announce_peer", ann_a);
    assert_eq!(ar.get_str(b"y"), Some("e"));

    let sp_v = BVal::List(vec![BVal::bytes([127, 0, 0, 1, 0x26, 0x94])]);
    let (t_addr, sp_th) = spawn_mock(
        dict([("id", BVal::bytes([7u8; 20])), ("values", sp_v)]),
        0,
        true,
    );
    let victim = mk_lim(DhtPrivacyConfig::default(), 4, 250);
    let vr = victim.get_peers(BTIH, &[t_addr]);
    assert!(matches!(vr, Err(DhtError::Timeout)));
    sp_th.join().unwrap();
    assert!(victim.spoofed_responses_dropped() >= 1);

    let dead = mk_lim(DhtPrivacyConfig::default(), 4, 120);
    let seeder = mk_lim(cfg(false, true, true), 4, 150);
    let mixed = [dead.local_addr(), srv.local_addr()];
    assert_eq!(seeder.announce_peer(BTIH, 51413, &mixed).unwrap(), 1);
    let gp = seeder.get_peers(BTIH, &mixed).unwrap();
    assert_eq!(gp, vec![SocketAddrV4::new(Ipv4Addr::LOCALHOST, 51413)]);

    let sk = SigningKey::from_bytes(&[0x44; 32]);
    let uz = z32_encode(&sk.verifying_key().to_bytes());
    let dns = build_pubky_homeserver_dns(&uz, &uz, 3600, false).unwrap();
    let pkt = SignedPacket::sign_dns(&sk, 100, dns).unwrap();
    assert_eq!(seeder.put_pkarr(&pkt, None, &mixed).unwrap(), 1);
    assert_eq!(seeder.get_pkarr(&uz, &mixed).unwrap(), Some(pkt));

    let sa = [srv.local_addr()];
    for i in 0u8..4 {
        let h = format!("{:02x}{}", i, "a".repeat(62));
        seeder.announce_peer(&h, 50000 + u16::from(i), &sa).unwrap();
        let s = SigningKey::from_bytes(&[0x50 + i; 32]);
        let it = MutableItem::sign(&s, 1, b"v".to_vec()).unwrap();
        seeder.put_mutable_item(&it, None, &sa).unwrap();
    }
    assert!(srv.stored_peer_hashes() <= 2 && srv.stored_mutable_items() <= 2);
}

#[test]
fn multihop_kademlia_oversized_high_seq_rollback_dns_pointers_lru_and_token_rotation() {
    assert_eq!(DEFAULT_BOOTSTRAP_NODES.len(), 4);
    assert!(DEFAULT_BOOTSTRAP_NODES.contains(&"router.bittorrent.com:6881"));
    assert!(DEFAULT_BOOTSTRAP_NODES.contains(&"dht.libtorrent.org:25401"));
    assert!(DEFAULT_BOOTSTRAP_NODES.contains(&"relay.pkarr.org:6881"));
    let a6 = SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 6881, 0, 0));
    let n6 = CompactNodeInfo {
        id: [0xAB; 20],
        addr: a6,
    };
    let (v4b, v6b) = encode_compact_nodes(&[n6]);
    assert!(v4b.is_empty() && v6b.len() == 38 && decode_compact_nodes_v6(&v6b) == vec![n6]);

    let to = Duration::from_millis(250);
    let mk_srv =
        |id| CkDhtNode::bind_with_node_id(lo(), cfg(true, false, false), id, 16, 16, to).unwrap();
    let mk_cli = |a, p| CkDhtNode::bind_with_limits(lo(), cfg(false, a, p), 16, 16, to).unwrap();
    let (nb, nc, nd) = (mk_srv([0x10; 20]), mk_srv([0x20; 20]), mk_srv([0x72; 20]));
    nb.insert_routing_node(CompactNodeInfo {
        id: nc.node_id(),
        addr: nc.local_addr(),
    });
    nc.insert_routing_node(CompactNodeInfo {
        id: nd.node_id(),
        addr: nd.local_addr(),
    });

    let (seeder_d, sk) = (mk_cli(true, true), SigningKey::from_bytes(&[0x66; 32]));
    let pk = sk.verifying_key().to_bytes();
    let uz = z32_encode(&pk);
    let z32_s = |s| z32_encode(&SigningKey::from_bytes(&[s; 32]).verifying_key().to_bytes());
    let (hs1, hs2) = (z32_s(0x77), z32_s(0x88));
    let mk_p = |seq, hs: &str| {
        let dns = build_pubky_homeserver_dns(&uz, hs, 3600, false).unwrap();
        SignedPacket::sign_dns(&sk, seq, dns).unwrap()
    };
    let (pkt1, pkt2) = (mk_p(100, &hs1), mk_p(200, &hs2));
    let (nba, nda) = (nb.local_addr(), nd.local_addr());
    assert_eq!(seeder_d.announce_peer(BTIH, 51413, &[nda]).unwrap(), 1);
    assert_eq!(seeder_d.put_pkarr(&pkt1, None, &[nda]).unwrap(), 1);

    let (na, na2) = (mk_cli(true, true), mk_cli(true, true));
    let gc = |c: &CkDhtNode, a, t| c.get_pkarr_cached(&uz, &[a], t, false);
    let rb = |e, g| {
        Err(DhtError::RollbackDetected {
            expected_min_seq: e,
            got_seq: g,
        })
    };
    let found = na.find_node(nd.node_id(), &[nba]).unwrap();
    assert!(na.routing_table_len() >= 1 && found.iter().any(|n| n.addr == nda));
    assert!(na.bootstrap(&[nba]).unwrap() >= 3);
    let gp = na2.get_peers(BTIH, &[nba]).unwrap();
    assert_eq!(gp, vec![SocketAddrV4::new(Ipv4Addr::LOCALHOST, 51413)]);
    assert_eq!(gc(&na2, nba, 10_000).unwrap(), Some(pkt1));
    assert!(na2.announce_peer(BTIH, 51414, &[nba]).unwrap() >= 3);
    assert!(na2.put_pkarr(&pkt2, None, &[nba]).unwrap() >= 3);
    let check_d = mk_cli(false, false);
    let dp = check_d.get_peers(BTIH, &[nda]).unwrap();
    assert!(dp.contains(&SocketAddrV4::new(Ipv4Addr::LOCALHOST, 51414)));
    assert_eq!(gc(&check_d, nda, 10_000).unwrap(), Some(pkt2.clone()));

    let big_v = vec![b'Z'; 1_001];
    let big_sig = sk.sign(&bep44_signable_bytes(201, &big_v)).to_bytes();
    let big_it = MutableItem {
        public_key: pk,
        signature: big_sig,
        seq: 201,
        value: big_v.clone(),
    };
    let rr = resolve_most_recent_items(&pk, &[pkt2.to_mutable_item(), big_it]);
    assert_eq!(rr, Err(DhtError::InvalidSignedPacket { seq: 201 }));
    let rog_r = dict([
        ("id", BVal::bytes([0x99; 20])),
        ("k", BVal::bytes(pk)),
        ("seq", BVal::Int(201)),
        ("sig", BVal::bytes(big_sig)),
        ("v", BVal::bytes(big_v.clone())),
    ]);
    let (r_addr, rt) = spawn_mock(rog_r, 0, false);
    let r_inv = check_d.get_pkarr_cached(&uz, &[nda, r_addr], 20_000, true);
    assert_eq!(r_inv, Err(DhtError::InvalidSignedPacket { seq: 201 }));
    rt.join().unwrap();
    // R2-DHT-2: Non-clobber LKG preserved, yet fresh cache hit MUST fail closed after InvalidSignedPacket!
    assert_eq!(check_d.cached_pkarr_lkg(&uz).unwrap(), Some(pkt2.clone()));
    assert_eq!(gc(&check_d, nda, 25_000), rb(201, 200));
    assert_eq!(check_d.get_pkarr(&uz, &[nda]), rb(201, 200));

    // R2-DHT-1: Equal-seq lexicographic tie-break return path (network_only=false/true + upgrade + re-fetch).
    let (pa, pb) = (mk_p(200, &hs1), mk_p(200, &hs2));
    let (p_lo, p_hi) = if pa.more_recent_than(&pb) {
        (pb, pa)
    } else {
        (pa, pb)
    };
    let (srv_hi, srv_eq_lo) = (mk_srv([0x31; 20]), mk_srv([0x32; 20]));
    let (sha, sela) = (srv_hi.local_addr(), srv_eq_lo.local_addr());
    assert_eq!(seeder_d.put_pkarr(&p_hi, None, &[sha]).unwrap(), 1);
    assert_eq!(seeder_d.put_pkarr(&p_lo, None, &[sela]).unwrap(), 1);
    let tie_cli = mk_cli(false, false);
    assert_eq!(gc(&tie_cli, sha, 10_000).unwrap(), Some(p_hi.clone()));
    assert_eq!(gc(&tie_cli, sela, 99_999_999).unwrap(), Some(p_hi.clone()));
    assert_eq!(tie_cli.get_pkarr(&uz, &[sela]), rb(200, 200));
    assert_eq!(tie_cli.get_pkarr(&uz, &[sha]).unwrap(), Some(p_hi.clone()));
    let up_cli = mk_cli(false, false);
    assert_eq!(gc(&up_cli, sela, 10_000).unwrap(), Some(p_lo));
    assert_eq!(gc(&up_cli, sha, 99_999_999).unwrap(), Some(p_hi));

    // Compact node trailing-byte rejection, routability filtering, and values peer filtering.
    let push_n = |v: &mut Vec<u8>, id: u8, ip: &[u8], p: u16| {
        v.extend_from_slice(&[id; 20]);
        v.extend_from_slice(ip);
        v.extend_from_slice(&p.to_be_bytes());
    };
    let (mut b4, mut b6) = (Vec::new(), Vec::new());
    let v4s = [
        ([0, 0, 0, 0], 6881),
        ([255, 255, 255, 255], 6881),
        ([224, 0, 0, 1], 6881),
        ([127, 0, 0, 1], 0),
        ([127, 0, 0, 1], 6881),
    ];
    for (ip, p) in v4s {
        push_n(&mut b4, 7, &ip, p);
    }
    let v6s = [
        (Ipv6Addr::UNSPECIFIED, 6881),
        ("ff02::1".parse().unwrap(), 6881),
        (Ipv6Addr::LOCALHOST, 6881),
    ];
    for (ip, p) in v6s {
        push_n(&mut b6, 8, &ip.octets(), p);
    }
    assert!(decode_compact_nodes_v4(&b4).len() == 1 && decode_compact_nodes_v6(&b6).len() == 1);
    b4.push(0);
    b6.push(0);
    assert!(decode_compact_nodes_v4(&b4).is_empty() && decode_compact_nodes_v6(&b6).is_empty());

    let p_vals = BVal::List(vec![
        BVal::bytes([0, 0, 0, 0, 0x1a, 0xe1]),
        BVal::bytes([127, 0, 0, 1, 0, 0]),
        BVal::bytes([224, 0, 0, 1, 0x1a, 0xe1]),
        BVal::bytes([127, 0, 0, 1, 0xc8, 0xd5]),
    ]);
    let pr = dict([("id", BVal::bytes([0x55; 20])), ("values", p_vals)]);
    let (pm_a, pm_t) = spawn_mock(pr, 0, false);
    let vp = mk_cli(false, false).get_peers(BTIH, &[pm_a]).unwrap();
    pm_t.join().unwrap();
    assert_eq!(vp, vec![SocketAddrV4::new(Ipv4Addr::LOCALHOST, 51413)]);

    let mut rtbl = RoutingTable::new([0u8; 20]);
    let syb: SocketAddr = "127.0.0.1:45555".parse().unwrap();
    for bit in 0..160usize {
        let mut id = [0u8; 20];
        id[bit / 8] = 1 << (7 - (bit % 8));
        rtbl.insert(CompactNodeInfo { id, addr: syb });
    }
    assert_eq!(rtbl.len(), 1);
    for h in 1u8..=9 {
        let mut id = [0x80; 20];
        id[19] = h;
        let a = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(203, 0, 113, h), 6881));
        rtbl.insert(CompactNodeInfo { id, addr: a });
    }
    assert_eq!(rtbl.len(), 2);
    let (mut rt2, mut first_id) = (RoutingTable::new([0u8; 20]), [0x80u8; 20]);
    first_id[19] = 1;
    for h in 1u8..=(KADEMLIA_K as u8 + 1) {
        let mut id = [0x80; 20];
        id[19] = h;
        let a = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(198, 51, h, 1), 6881));
        rt2.insert(CompactNodeInfo { id, addr: a });
    }
    assert!(rt2.len() == KADEMLIA_K && rt2.closest(&first_id, 1)[0].id == first_id);
    let (hj_a, hjt) = spawn_mock(dict([("id", BVal::bytes(nd.node_id()))]), 30, false);
    let hj_r = mk_cli(true, false).announce_peer(BTIH, 51419, &[nda, hj_a]);
    assert_eq!(hj_r.unwrap(), 1);
    hjt.join().unwrap();

    let raw = UdpSocket::bind(lo()).unwrap();
    let _ = raw.set_read_timeout(Some(Duration::from_millis(500)));
    let ga = dict([
        ("id", BVal::bytes([1; 20])),
        ("target", BVal::bytes(bep44_target_id(&pk))),
    ]);
    let gr = send_raw(&raw, nda, "get", ga);
    let tok = gr
        .dict_get(b"r")
        .and_then(|d| d.get_bytes(b"token"))
        .unwrap()
        .to_vec();
    let pa = dict([
        ("id", BVal::bytes([1; 20])),
        ("k", BVal::bytes(pk)),
        ("seq", BVal::Int(201)),
        ("sig", BVal::bytes(big_sig)),
        ("v", BVal::bytes(big_v)),
        ("token", BVal::bytes(tok.clone())),
    ]);
    let pe = send_raw(&raw, nda, "put", pa);
    assert_eq!(
        pe.dict_get(b"e").unwrap().as_list().unwrap()[0].as_int(),
        Some(205)
    );

    let srv_lo = mk_srv([0x30; 20]);
    let sla = srv_lo.local_addr();
    assert_eq!(
        seeder_d.put_pkarr(&mk_p(90, &hs1), None, &[sla]).unwrap(),
        1
    );
    let rb_cli = mk_cli(false, false);
    assert_eq!(gc(&rb_cli, nda, 10_000).unwrap(), Some(pkt2.clone()));
    assert_eq!(gc(&rb_cli, sla, 99_999_999).unwrap(), Some(pkt2));
    assert_eq!(rb_cli.get_pkarr(&uz, &[sla]), rb(200, 90));

    let ann_a = dict([
        ("id", BVal::bytes([1; 20])),
        ("info_hash", BVal::bytes(btih_v2_to_dht_id(BTIH).unwrap())),
        ("implied_port", BVal::Int(0)),
        ("port", BVal::Int(55551)),
        ("token", BVal::bytes(tok)),
    ]);
    nd.rotate_token_secret_now();
    let a1 = send_raw(&raw, nda, "announce_peer", ann_a.clone());
    assert_eq!(a1.get_str(b"y"), Some("r"));
    nd.rotate_token_secret_now();
    let a2 = send_raw(&raw, nda, "announce_peer", ann_a);
    assert_eq!(a2.get_str(b"y"), Some("e"));

    let mut ptr_dns = vec![0, 0, 0x84, 0, 0, 1, 0, 1, 0, 0, 0, 0, hs1.len() as u8];
    ptr_dns.extend_from_slice(hs1.as_bytes());
    ptr_dns.extend_from_slice(&[0, 0, 65, 0, 1, 6]);
    ptr_dns.extend_from_slice(b"_pubky");
    ptr_dns.push(uz.len() as u8);
    ptr_dns.extend_from_slice(uz.as_bytes());
    ptr_dns.extend_from_slice(&[0, 0, 65, 0, 1, 0, 0, 0x0E, 0x10, 0, 4, 0, 0, 0xC0, 0x0C]);
    let pd = parse_dns_reply(&ptr_dns).unwrap();
    assert_eq!(pd.homeserver_z32(Some(&uz)).as_deref(), Some(hs1.as_str()));

    let mut bare_dns = vec![0, 0, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0, 6];
    bare_dns.extend_from_slice(b"_pubky");
    bare_dns.extend_from_slice(&[0, 0, 65, 0, 1, 0, 0, 0x0E, 0x10]);
    let mut rd = vec![0, 0, hs1.len() as u8];
    rd.extend_from_slice(hs1.as_bytes());
    rd.push(0);
    bare_dns.extend_from_slice(&(rd.len() as u16).to_be_bytes());
    bare_dns.extend_from_slice(&rd);
    assert_eq!(
        parse_dns_reply(&bare_dns)
            .unwrap()
            .homeserver_z32(Some(&uz)),
        None
    );
    assert!(parse_dns_reply(&[0, 0, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0xC0, 0x0C]).is_err());
    assert!(parse_dns_reply(&[0, 0, 0x84, 0, 0, 0, 0xFF, 0xFF, 0, 0, 0, 0]).is_err());

    let lru_srv = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 2, 2, to).unwrap();
    let lsa = [lru_srv.local_addr()];
    let mk_i =
        |s, v: &[u8]| MutableItem::sign(&SigningKey::from_bytes(&[s; 32]), 1, v.to_vec()).unwrap();
    let (i0, i1, i2) = (mk_i(0xA0, b"v0"), mk_i(0xA1, b"v1"), mk_i(0xA2, b"v2"));
    seeder_d.put_mutable_item(&i0, None, &lsa).unwrap();
    seeder_d.put_mutable_item(&i1, None, &lsa).unwrap();
    let _ = seeder_d.get_pkarr(&z32_s(0xA0), &lsa);
    seeder_d.put_mutable_item(&i2, None, &lsa).unwrap();
    let (h0, h1, h2) = (
        lru_srv.has_stored_mutable_item(&i0.target_id()),
        lru_srv.has_stored_mutable_item(&i1.target_id()),
        lru_srv.has_stored_mutable_item(&i2.target_id()),
    );
    assert!(h0 && !h1 && h2);
}
