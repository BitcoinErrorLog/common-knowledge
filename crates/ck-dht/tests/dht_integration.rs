// SPDX-License-Identifier: Apache-2.0
//! Loopback UDP integration & security tests for `crates/ck-dht`.

use std::fs;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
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
    btih_v2_to_dht_id, decode_compact_nodes_v4, decode_compact_nodes_v4_with_policy,
    decode_compact_nodes_v6, decode_compact_nodes_v6_with_policy, encode_compact_nodes,
    generate_bep42_node_id, is_routable_dht_addr, is_routable_dht_addr_with_policy,
    is_valid_bep42_node_id, project_dht_topic_id, CkDhtNode, CompactNodeInfo, DhtError,
    DhtPrivacyConfig, DhtRateLimits, InsertOutcome, LibtorrentDhtBridgeConfig, PersistedDhtState,
    PersistedNodeEntry, RoutingTable, DEFAULT_BOOTSTRAP_NODES, KADEMLIA_K, MAX_KRPC_TX_BYTES,
    MAX_PERSISTED_NODES_PER_FAMILY, MAX_UDP_RESPONSE_BYTES,
};
use ed25519_dalek::{Signer as _, SigningKey};

const PROJ_URI: &str = "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json";
const BTIH: &str = "722abd62354de1f3bc45a113af2d1a6d933969d2f8bfda5717d519e2fd16f1c8";

fn lo() -> SocketAddr {
    SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
}
fn lo6() -> SocketAddr {
    SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 0, 0, 0))
}
fn cfg(serve_dht: bool, announce_peer: bool, publish_pkarr: bool) -> DhtPrivacyConfig {
    DhtPrivacyConfig::local_testnet(serve_dht, announce_peer, publish_pkarr)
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
    let leech = CkDhtNode::bind(lo(), cfg(false, false, false)).unwrap();
    let sa = [srv.local_addr()];

    let r_den = leech.announce_peer(BTIH, 51413, &sa);
    assert!(matches!(r_den, Err(DhtError::PolicyDenied(_))));
    let r_inv = seeder.announce_peer(BTIH, 0, &sa);
    assert!(matches!(r_inv, Err(DhtError::InvalidArg(_))));
    assert_eq!(seeder.announce_peer(BTIH, 51413, &sa).unwrap(), 1);
    let lp = leech.get_peers(BTIH, &sa).unwrap();
    let exp_p = vec![SocketAddr::V4(SocketAddrV4::new(
        Ipv4Addr::LOCALHOST,
        51413,
    ))];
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
    let res_n = CkDhtNode::bind(lo(), cfg(false, false, false)).unwrap();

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
    let victim = mk_lim(cfg(false, false, false), 4, 250);
    let vr = victim.get_peers(BTIH, &[t_addr]);
    assert!(matches!(vr, Err(DhtError::Timeout)));
    sp_th.join().unwrap();
    assert!(victim.spoofed_responses_dropped() >= 1);

    let dead = mk_lim(cfg(false, false, false), 4, 120);
    let seeder = mk_lim(cfg(false, true, true), 4, 150);
    let mixed = [dead.local_addr(), srv.local_addr()];
    assert_eq!(seeder.announce_peer(BTIH, 51413, &mixed).unwrap(), 1);
    let gp = seeder.get_peers(BTIH, &mixed).unwrap();
    assert_eq!(
        gp,
        vec![SocketAddr::V4(SocketAddrV4::new(
            Ipv4Addr::LOCALHOST,
            51413
        ))]
    );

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
    // Neutral bootstrap defaults must exclude single-operator Synonym relay.pkarr.org.
    assert_eq!(DEFAULT_BOOTSTRAP_NODES.len(), 3);
    assert!(DEFAULT_BOOTSTRAP_NODES.contains(&"router.bittorrent.com:6881"));
    assert!(DEFAULT_BOOTSTRAP_NODES.contains(&"dht.transmissionbt.com:6881"));
    assert!(DEFAULT_BOOTSTRAP_NODES.contains(&"dht.libtorrent.org:25401"));
    assert!(!DEFAULT_BOOTSTRAP_NODES.contains(&"relay.pkarr.org:6881"));

    let a6 = SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 6881, 0, 0));
    let n6 = CompactNodeInfo {
        id: [0xAB; 20],
        addr: a6,
    };
    let (v4b, v6b) = encode_compact_nodes(&[n6]);
    assert!(v4b.is_empty() && v6b.len() == 38);
    assert!(decode_compact_nodes_v6(&v6b).is_empty());
    assert_eq!(decode_compact_nodes_v6_with_policy(&v6b, true), vec![n6]);

    let to = Duration::from_millis(250);
    let mk_srv =
        |id| CkDhtNode::bind_with_node_id(lo(), cfg(true, false, false), id, 16, 16, to).unwrap();
    let mk_cli = |a, p| CkDhtNode::bind_with_limits(lo(), cfg(false, a, p), 16, 16, to).unwrap();
    let (nb, nc, nd) = (mk_srv([0x10; 20]), mk_srv([0x20; 20]), mk_srv([0x72; 20]));
    assert!(nb.insert_routing_node(CompactNodeInfo {
        id: nc.node_id(),
        addr: nc.local_addr(),
    }));
    assert!(nc.insert_routing_node(CompactNodeInfo {
        id: nd.node_id(),
        addr: nd.local_addr(),
    }));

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
    assert_eq!(
        gp,
        vec![SocketAddr::V4(SocketAddrV4::new(
            Ipv4Addr::LOCALHOST,
            51413
        ))]
    );
    assert_eq!(gc(&na2, nba, 10_000).unwrap(), Some(pkt1));
    assert!(na2.announce_peer(BTIH, 51414, &[nba]).unwrap() >= 3);
    assert!(na2.put_pkarr(&pkt2, None, &[nba]).unwrap() >= 3);
    let check_d = mk_cli(false, false);
    let dp = check_d.get_peers(BTIH, &[nda]).unwrap();
    assert!(dp.contains(&SocketAddr::V4(SocketAddrV4::new(
        Ipv4Addr::LOCALHOST,
        51414
    ))));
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
    assert_eq!(check_d.cached_pkarr_lkg(&uz).unwrap(), Some(pkt2.clone()));
    assert_eq!(gc(&check_d, nda, 25_000), rb(201, 200));
    assert_eq!(check_d.get_pkarr(&uz, &[nda]), rb(201, 200));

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
    // Public default rejects loopback; explicit allow_private_addrs=true accepts loopback only.
    assert!(decode_compact_nodes_v4(&b4).is_empty() && decode_compact_nodes_v6(&b6).is_empty());
    assert!(
        decode_compact_nodes_v4_with_policy(&b4, true).len() == 1
            && decode_compact_nodes_v6_with_policy(&b6, true).len() == 1
    );
    b4.push(0);
    b6.push(0);
    assert!(
        decode_compact_nodes_v4_with_policy(&b4, true).is_empty()
            && decode_compact_nodes_v6_with_policy(&b6, true).is_empty()
    );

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
    assert_eq!(
        vp,
        vec![SocketAddr::V4(SocketAddrV4::new(
            Ipv4Addr::LOCALHOST,
            51413
        ))]
    );

    // Sybil single-address, public /24 subnet cap, and full bucket retention.
    let mut rtbl = RoutingTable::new_with_policy([0u8; 20], true, true);
    let syb: SocketAddr = "127.0.0.1:45555".parse().unwrap();
    for bit in 0..160usize {
        let mut id = [0u8; 20];
        id[bit / 8] = 1 << (7 - (bit % 8));
        rtbl.insert(CompactNodeInfo { id, addr: syb });
    }
    assert_eq!(rtbl.len(), 1);
    // 9 hosts in the same public /24 subnet whose valid BEP 42 IDs land in bucket 0 collapse to 1 slot.
    let mut bucket0_added = 0usize;
    for h in 1u8..=254 {
        let ip = IpAddr::V4(Ipv4Addr::new(8, 8, 8, h));
        let mut entropy = [0x80; 20];
        entropy[19] = h;
        let id = generate_bep42_node_id(ip, entropy);
        if (id[0] & 0x80) == 0 {
            continue;
        }
        let a = SocketAddr::new(ip, 6881);
        rtbl.insert(CompactNodeInfo { id, addr: a });
        bucket0_added += 1;
        if bucket0_added == 9 {
            break;
        }
    }
    assert_eq!(bucket0_added, 9);
    assert_eq!(rtbl.len(), 2);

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

#[test]
fn bep42_vectors_and_public_private_address_filtering() {
    for (ip_s, id_hex) in [
        ("124.31.75.21", "5fbfbff10c5d6a4ec8a88e4c6ab4c28b95eee401"),
        ("21.75.31.124", "5a3ce9c14e7a08645677bbd1cfe7d8f956d53256"),
        ("65.23.51.170", "a5d43220bc8f112a3d426c84764f8c2a1150e616"),
        ("84.124.73.14", "1b0321dd1bb1fe518101ceef99462b947a01ff41"),
        ("43.213.53.83", "e56f6cbf5b7c4be0237986d5243b87aa6d51305a"),
    ] {
        let (ip, id): (IpAddr, [u8; 20]) = (
            ip_s.parse().unwrap(),
            hex::decode(id_hex).unwrap().try_into().unwrap(),
        );
        let mut flipped = id;
        flipped[2] ^= 0x08;
        assert!(
            is_valid_bep42_node_id(&id, ip)
                && !is_valid_bep42_node_id(&flipped, ip)
                && generate_bep42_node_id(ip, id) == id
        );
    }
    let ip6: IpAddr = "2606:4700:4700::1111".parse().unwrap();
    let mut bad6 = generate_bep42_node_id(ip6, [0x42; 20]);
    assert!(is_valid_bep42_node_id(&bad6, ip6));
    bad6[0] ^= 0x01;
    assert!(!is_valid_bep42_node_id(&bad6, ip6));

    for blocked in [
        "127.0.0.1:6881",
        "10.0.0.1:6881",
        "172.16.0.1:6881",
        "192.168.1.1:6881",
        "169.254.1.1:6881",
        "100.64.0.1:6881",
        "0.0.0.0:6881",
        "[::1]:6881",
        "[fc00::1]:6881",
        "[fd12:3456::1]:6881",
        "[fe80::1]:6881",
        "[::]:6881",
        "[::ffff:127.0.0.1]:6881",
        "[2001:db8::1]:6881",
        "1.1.1.1:0",
    ] {
        assert!(
            !is_routable_dht_addr(blocked.parse().unwrap()),
            "must reject {blocked}"
        );
    }
    for allowed in [
        "1.1.1.1:6881",
        "8.8.8.8:25401",
        "[2606:4700:4700::1111]:6881",
    ] {
        assert!(
            is_routable_dht_addr(allowed.parse().unwrap()),
            "must allow {allowed}"
        );
    }
    assert!(is_routable_dht_addr_with_policy(
        "127.0.0.1:6881".parse().unwrap(),
        true
    ));
    assert!(!is_routable_dht_addr_with_policy(
        "0.0.0.0:6881".parse().unwrap(),
        true
    ));
    assert!(!is_routable_dht_addr_with_policy(
        "127.0.0.1:0".parse().unwrap(),
        true
    ));

    let mut rt = RoutingTable::new([0u8; 20]);
    let pub_sa: SocketAddr = "1.1.1.1:6881".parse().unwrap();
    let valid_pub_id = generate_bep42_node_id(pub_sa.ip(), [0x80; 20]);
    assert_eq!(
        rt.insert_checked(CompactNodeInfo {
            id: [0x80; 20],
            addr: "127.0.0.1:6881".parse().unwrap()
        }),
        InsertOutcome::Rejected
    );
    assert_eq!(
        rt.insert_checked(CompactNodeInfo {
            id: [0x80; 20],
            addr: pub_sa
        }),
        InsertOutcome::Rejected
    );
    assert_eq!(
        rt.insert_checked(CompactNodeInfo {
            id: valid_pub_id,
            addr: pub_sa
        }),
        InsertOutcome::Inserted
    );

    let pub_node = CkDhtNode::bind(lo(), DhtPrivacyConfig::default()).unwrap();
    let srv = CkDhtNode::bind(lo(), cfg(true, false, false)).unwrap();
    assert!(matches!(
        pub_node.find_node(srv.node_id(), &[srv.local_addr()]),
        Err(DhtError::InvalidArg(_))
    ));
    assert!(matches!(
        pub_node.ping(srv.local_addr()),
        Err(DhtError::PolicyDenied(_))
    ));
}

#[test]
fn ping_before_evict_full_kbucket_live_vs_dead_incumbent() {
    let to = Duration::from_millis(120);
    let b0 = |tail: u8| {
        let mut id = [0x80u8; 20];
        id[19] = tail;
        id
    };
    let mk_n = |serve, id| {
        CkDhtNode::bind_with_node_id(lo(), cfg(serve, false, false), id, 16, 16, to).unwrap()
    };
    let (node, live_inc, dead_inc) = (mk_n(true, [0u8; 20]), mk_n(true, b0(1)), mk_n(false, b0(2)));
    let live_info = CompactNodeInfo {
        id: live_inc.node_id(),
        addr: live_inc.local_addr(),
    };
    let dead_info = CompactNodeInfo {
        id: dead_inc.node_id(),
        addr: dead_inc.local_addr(),
    };
    assert!(node.insert_routing_node(live_info) && node.insert_routing_node(dead_info));
    for i in 3u16..=(KADEMLIA_K as u16) {
        let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 40_000 + i));
        assert!(node.insert_routing_node(CompactNodeInfo {
            id: b0(i as u8),
            addr
        }));
    }
    assert_eq!(node.routing_table_len(), KADEMLIA_K);

    // 1. Live incumbent responds to ping: kept and moved to tail; newcomer rejected.
    let new1 = CompactNodeInfo {
        id: b0(99),
        addr: SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 41_001)),
    };
    assert!(!node.observe_or_insert_node(new1));
    let after_live = node.routing_nodes();
    assert!(
        after_live.len() == KADEMLIA_K
            && after_live.contains(&live_info)
            && !after_live.contains(&new1)
    );

    // 2. Dead incumbent is now LRU head: fails ping and is evicted for newcomer2.
    let new2 = CompactNodeInfo {
        id: b0(100),
        addr: SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 41_002)),
    };
    assert!(node.observe_or_insert_node(new2));
    let after_dead = node.routing_nodes();
    assert!(
        after_dead.len() == KADEMLIA_K
            && after_dead.contains(&live_info)
            && !after_dead.contains(&dead_info)
            && after_dead.contains(&new2)
    );
    assert!(dead_inc.inbound_queries_dropped() >= 1);

    // 3. Actor-native non-blocking eviction on inbound query when LRU head is dead.
    let (node_async, dead_head) = (mk_n(true, [0u8; 20]), mk_n(false, b0(2)));
    let dead_head_info = CompactNodeInfo {
        id: dead_head.node_id(),
        addr: dead_head.local_addr(),
    };
    assert!(node_async.insert_routing_node(dead_head_info));
    for i in 2u16..=(KADEMLIA_K as u16) {
        let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 42_000 + i));
        assert!(node_async.insert_routing_node(CompactNodeInfo {
            id: b0(i as u8),
            addr
        }));
    }
    let inbound_sock = UdpSocket::bind(lo()).unwrap();
    inbound_sock
        .set_read_timeout(Some(Duration::from_millis(500)))
        .unwrap();
    let ping_req = encode(&dict([
        ("t", BVal::bytes(b"p1")),
        ("y", BVal::str("q")),
        ("q", BVal::str("ping")),
        ("a", dict([("id", BVal::bytes(b0(123)))])),
    ]));
    inbound_sock
        .send_to(&ping_req, node_async.local_addr())
        .unwrap();
    let mut rbuf = [0u8; 1024];
    let (rn, _) = inbound_sock.recv_from(&mut rbuf).unwrap();
    assert_eq!(decode(&rbuf[..rn]).unwrap().get_str(b"y"), Some("r"));
    let expected_new = CompactNodeInfo {
        id: b0(123),
        addr: inbound_sock.local_addr().unwrap(),
    };
    let replaced = (0..40).any(|_| {
        let cur = node_async.routing_nodes();
        if cur.contains(&expected_new) && !cur.contains(&dead_head_info) {
            return true;
        }
        thread::sleep(Duration::from_millis(15));
        false
    });
    assert!(replaced);
}

#[test]
fn bep44_put_resilience_against_malicious_301_302_and_equal_seq_refresh() {
    let to = Duration::from_millis(200);
    let h1 = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 16, 2, to).unwrap();
    let h2 = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 16, 16, to).unwrap();
    let pub_n = CkDhtNode::bind_with_limits(lo(), cfg(false, false, true), 16, 16, to).unwrap();
    let sk = SigningKey::from_bytes(&[0x51; 32]);
    let uz = z32_encode(&sk.verifying_key().to_bytes());
    let z32_s = |s| z32_encode(&SigningKey::from_bytes(&[s; 32]).verifying_key().to_bytes());
    let (hs1, hs2) = (z32_s(0x52), z32_s(0x53));
    let mk_p = |seq, hs: &str| {
        SignedPacket::sign_dns(
            &sk,
            seq,
            build_pubky_homeserver_dns(&uz, hs, 3600, false).unwrap(),
        )
        .unwrap()
    };
    let (p1, p2, p3, p4) = (
        mk_p(100, &hs1),
        mk_p(101, &hs2),
        mk_p(102, &hs1),
        mk_p(200, &hs2),
    );

    let spawn_rogue = |code: i64,
                       msg: &'static str,
                       first_it: Option<MutableItem>,
                       next_it: Option<MutableItem>| {
        let sock = UdpSocket::bind(lo()).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let addr = sock.local_addr().unwrap();
        let th = thread::spawn(move || {
            let (mut gets, mut buf) = (0usize, [0u8; 4096]);
            for _ in 0..3 {
                let Ok((n, src)) = sock.recv_from(&mut buf) else {
                    break;
                };
                let Ok(req) = decode(&buf[..n]) else { continue };
                let tx = req.get_bytes(b"t").unwrap().to_vec();
                let wire = match req.get_str(b"q") {
                    Some("get") => {
                        gets += 1;
                        let mut r = std::collections::BTreeMap::from([
                            (b"id".to_vec(), BVal::bytes([0xE1; 20])),
                            (b"token".to_vec(), BVal::bytes(b"roguetok")),
                        ]);
                        if let Some(it) = if gets == 1 {
                            first_it.as_ref()
                        } else {
                            next_it.as_ref().or(first_it.as_ref())
                        } {
                            r.insert(b"k".to_vec(), BVal::bytes(it.public_key));
                            r.insert(b"seq".to_vec(), BVal::Int(it.seq as i64));
                            r.insert(b"sig".to_vec(), BVal::bytes(it.signature));
                            r.insert(b"v".to_vec(), BVal::bytes(it.value.clone()));
                        }
                        encode(&dict([
                            ("t", BVal::bytes(tx)),
                            ("y", BVal::str("r")),
                            ("r", BVal::Dict(r)),
                        ]))
                    }
                    Some("put") => encode(&dict([
                        ("t", BVal::bytes(tx)),
                        ("y", BVal::str("e")),
                        ("e", BVal::List(vec![BVal::Int(code), BVal::str(msg)])),
                    ])),
                    _ => continue,
                };
                let _ = sock.send_to(&wire, src);
            }
        });
        (addr, th)
    };

    let (rog302, t1) = spawn_rogue(302, "seq rollback current_seq=999999999", None, None);
    assert_eq!(
        pub_n
            .put_pkarr(&p1, None, &[h1.local_addr(), h2.local_addr(), rog302])
            .unwrap(),
        2
    );
    t1.join().unwrap();

    let (rog301, t2) = spawn_rogue(301, "CAS mismatch current_seq=999999999", None, None);
    assert_eq!(
        pub_n
            .put_pkarr(&p2, Some(100), &[h1.local_addr(), h2.local_addr(), rog301])
            .unwrap(),
        2
    );
    t2.join().unwrap();

    let mut forged = p2.to_mutable_item();
    (forged.seq, forged.signature[0]) = (999_999, forged.signature[0] ^ 0xff);
    let (rog_forged, t3) = spawn_rogue(302, "seq rollback current_seq=999999", Some(forged), None);
    assert_eq!(
        pub_n
            .put_pkarr(&p3, None, &[h1.local_addr(), rog_forged])
            .unwrap(),
        1
    );
    t3.join().unwrap();

    let (rog_lone, t4) = spawn_rogue(302, "seq rollback current_seq=999999999", None, None);
    assert!(matches!(
        pub_n.put_pkarr(&p3, None, &[rog_lone]),
        Err(DhtError::KrpcError { code: 302, .. })
    ));
    t4.join().unwrap();

    let (honest_race, t5) = spawn_rogue(
        302,
        "seq rollback current_seq=200",
        None,
        Some(p4.to_mutable_item()),
    );
    assert_eq!(
        pub_n.put_pkarr(&p3, None, &[honest_race]),
        Err(DhtError::SequenceRollback {
            current: 200,
            offered: 102
        })
    );
    t5.join().unwrap();

    // Byte-identical equal-seq BEP 44 refresh succeeds and refreshes LRU; conflicting equal-seq fails.
    let other_it =
        MutableItem::sign(&SigningKey::from_bytes(&[0x61; 32]), 1, b"other".to_vec()).unwrap();
    let third_it =
        MutableItem::sign(&SigningKey::from_bytes(&[0x62; 32]), 1, b"third".to_vec()).unwrap();
    assert_eq!(
        pub_n
            .put_mutable_item(&other_it, None, &[h1.local_addr()])
            .unwrap(),
        1
    );
    assert_eq!(pub_n.put_pkarr(&p3, None, &[h1.local_addr()]).unwrap(), 1);
    assert_eq!(
        pub_n.put_pkarr(&p3, Some(102), &[h1.local_addr()]).unwrap(),
        1
    );
    assert_eq!(
        pub_n
            .put_mutable_item(&third_it, None, &[h1.local_addr()])
            .unwrap(),
        1
    );
    assert!(
        h1.has_stored_mutable_item(&p3.to_mutable_item().target_id())
            && !h1.has_stored_mutable_item(&other_it.target_id())
    );
    assert_eq!(
        pub_n.put_pkarr(&mk_p(102, &hs2), None, &[h1.local_addr()]),
        Err(DhtError::SequenceRollback {
            current: 102,
            offered: 102
        })
    );
}

#[test]
fn ipv6_socket_announce_get_peers_and_libtorrent_handoff() {
    let to = Duration::from_millis(250);
    let srv6 = CkDhtNode::bind_with_limits(lo6(), cfg(true, false, false), 16, 16, to).unwrap();
    let seeder6 = CkDhtNode::bind_with_limits(lo6(), cfg(false, true, false), 16, 16, to).unwrap();
    let leech6 = CkDhtNode::bind_with_limits(lo6(), cfg(false, false, false), 16, 16, to).unwrap();
    let sa6 = [srv6.local_addr()];

    assert_eq!(seeder6.announce_peer(BTIH, 51413, &sa6).unwrap(), 1);
    let peers6 = leech6.get_peers(BTIH, &sa6).unwrap();
    let expected6 = SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 51413, 0, 0));
    assert_eq!(peers6, vec![expected6]);

    let handoff = leech6
        .build_libtorrent_handoff(
            BTIH,
            &sa6,
            vec!["https://community.example.net/ck/".into()],
            "[::1]:0",
        )
        .unwrap();
    assert_eq!(handoff.injected_peers, vec!["[::1]:51413"]);

    // Mixed 6-byte IPv4 and 18-byte IPv6 peers returned together in one `values` response.
    let mut v6_bytes = Vec::with_capacity(18);
    v6_bytes.extend_from_slice(&"2606:4700:4700::1111".parse::<Ipv6Addr>().unwrap().octets());
    v6_bytes.extend_from_slice(&6881u16.to_be_bytes());
    let mut v4_bytes = Vec::with_capacity(6);
    v4_bytes.extend_from_slice(&[1, 1, 1, 1]);
    v4_bytes.extend_from_slice(&6882u16.to_be_bytes());
    let mixed_r = dict([
        ("id", BVal::bytes([0x44; 20])),
        (
            "values",
            BVal::List(vec![BVal::bytes(v4_bytes), BVal::bytes(v6_bytes)]),
        ),
    ]);
    let (m_addr, m_th) = spawn_mock(mixed_r, 0, false);
    let cli = CkDhtNode::bind_with_limits(lo(), cfg(false, false, false), 16, 16, to).unwrap();
    let got = cli.get_peers(BTIH, &[m_addr]).unwrap();
    m_th.join().unwrap();
    assert!(got.contains(&"1.1.1.1:6882".parse::<SocketAddr>().unwrap()));
    assert!(got.contains(&"[2606:4700:4700::1111]:6881".parse::<SocketAddr>().unwrap()));
}

#[test]
fn concurrent_alpha3_lookup_no_head_of_line_blocking() {
    let to = Duration::from_millis(600);
    let hop3_reached_before_slow = Arc::new(AtomicBool::new(false));
    let slow_released = Arc::new(AtomicBool::new(false));
    let (rel_tx, rel_rx) = mpsc::channel::<()>();

    // Slow/stalled peer blocks on `rel_rx` until hop3 finishes (or timeout).
    let slow_sock = UdpSocket::bind(lo()).unwrap();
    slow_sock
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let slow_addr = slow_sock.local_addr().unwrap();
    let slow_flag = Arc::clone(&slow_released);
    let slow_th = thread::spawn(move || {
        let mut buf = [0u8; 2048];
        if let Ok((n, src)) = slow_sock.recv_from(&mut buf) {
            let _ = rel_rx.recv_timeout(Duration::from_millis(500));
            slow_flag.store(true, Ordering::SeqCst);
            if let Ok(req) = decode(&buf[..n]) {
                let tx = req.get_bytes(b"t").unwrap().to_vec();
                let m = dict([
                    ("t", BVal::bytes(tx)),
                    ("y", BVal::str("r")),
                    ("r", dict([("id", BVal::bytes([0xFE; 20]))])),
                ]);
                let _ = slow_sock.send_to(&encode(&m), src);
            }
        }
    });

    // Hop 3 answers with the target peer AND records whether slow_peer was still stalled!
    let h3_sock = UdpSocket::bind(lo()).unwrap();
    h3_sock
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let h3_addr = h3_sock.local_addr().unwrap();
    let h3_id = [0x72u8; 20];
    let reached_flag = Arc::clone(&hop3_reached_before_slow);
    let slow_check = Arc::clone(&slow_released);
    let h3_th = thread::spawn(move || {
        let mut buf = [0u8; 2048];
        if let Ok((n, src)) = h3_sock.recv_from(&mut buf) {
            if !slow_check.load(Ordering::SeqCst) {
                reached_flag.store(true, Ordering::SeqCst);
            }
            if let Ok(req) = decode(&buf[..n]) {
                let tx = req.get_bytes(b"t").unwrap().to_vec();
                let m = dict([
                    ("t", BVal::bytes(tx)),
                    ("y", BVal::str("r")),
                    (
                        "r",
                        dict([
                            ("id", BVal::bytes(h3_id)),
                            (
                                "values",
                                BVal::List(vec![BVal::bytes([127, 0, 0, 1, 0xc8, 0xd5])]),
                            ),
                        ]),
                    ),
                ]);
                let _ = h3_sock.send_to(&encode(&m), src);
            }
            let _ = rel_tx.send(());
        }
    });

    // Three-hop lookup chain: h1 references h2, and h2 references h3.
    let h1 = CkDhtNode::bind_with_node_id(lo(), cfg(true, false, false), [0x10; 20], 16, 16, to)
        .unwrap();
    let h2 = CkDhtNode::bind_with_node_id(lo(), cfg(true, false, false), [0x20; 20], 16, 16, to)
        .unwrap();
    assert!(h1.insert_routing_node(CompactNodeInfo {
        id: h2.node_id(),
        addr: h2.local_addr(),
    }));
    assert!(h2.insert_routing_node(CompactNodeInfo {
        id: h3_id,
        addr: h3_addr,
    }));

    let cli = CkDhtNode::bind_with_limits(lo(), cfg(false, false, false), 16, 16, to).unwrap();
    let peers = cli.get_peers(BTIH, &[slow_addr, h1.local_addr()]).unwrap();
    h3_th.join().unwrap();
    slow_th.join().unwrap();
    assert_eq!(
        peers,
        vec![SocketAddr::V4(SocketAddrV4::new(
            Ipv4Addr::LOCALHOST,
            51413
        ))]
    );
    // Proves deterministically that the three-hop chain completed while slow_peer was still in flight.
    assert!(hop3_reached_before_slow.load(Ordering::SeqCst));
}

#[test]
fn persisted_routing_and_highest_seen_survives_restart() {
    let td = std::env::temp_dir().join(format!("ck-dht-persist-{}", std::process::id()));
    let _ = fs::remove_dir_all(&td);
    fs::create_dir_all(&td).unwrap();
    let state_path = td.join("dht_state.json");
    let to = Duration::from_millis(200);

    let srv_hi = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 16, 16, to).unwrap();
    let srv_lo = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 16, 16, to).unwrap();
    let pub_n = CkDhtNode::bind_with_limits(lo(), cfg(false, false, true), 16, 16, to).unwrap();

    let sk = SigningKey::from_bytes(&[0x77; 32]);
    let uz = z32_encode(&sk.verifying_key().to_bytes());
    let hs1 = z32_encode(
        &SigningKey::from_bytes(&[0x78; 32])
            .verifying_key()
            .to_bytes(),
    );
    let hs2 = z32_encode(
        &SigningKey::from_bytes(&[0x79; 32])
            .verifying_key()
            .to_bytes(),
    );
    let pkt_lo = SignedPacket::sign_dns(
        &sk,
        100,
        build_pubky_homeserver_dns(&uz, &hs1, 3600, false).unwrap(),
    )
    .unwrap();
    let pkt_hi = SignedPacket::sign_dns(
        &sk,
        200,
        build_pubky_homeserver_dns(&uz, &hs2, 3600, false).unwrap(),
    )
    .unwrap();
    pub_n
        .put_pkarr(&pkt_hi, None, &[srv_hi.local_addr()])
        .unwrap();
    pub_n
        .put_pkarr(&pkt_lo, None, &[srv_lo.local_addr()])
        .unwrap();

    // Session 1: resolves pkt_hi (seq=200), learns srv_hi in routing table, shuts down (persisting state).
    let saved_id = {
        let n1 =
            CkDhtNode::bind_with_persisted_state(lo(), cfg(false, false, false), &state_path, to)
                .unwrap();
        assert_eq!(
            n1.get_pkarr(&uz, &[srv_hi.local_addr()]).unwrap(),
            Some(pkt_hi)
        );
        assert!(n1.routing_table_len() >= 1);
        n1.node_id()
    };
    assert!(state_path.exists());

    // Session 2: restarts from persisted state with same node_id, warm routing table, and rollback defense at seq=100.
    let n2 = CkDhtNode::bind_with_persisted_state(lo(), cfg(false, false, false), &state_path, to)
        .unwrap();
    assert_eq!(n2.node_id(), saved_id);
    assert!(n2.routing_table_len() >= 1);
    assert_eq!(
        n2.get_pkarr(&uz, &[srv_lo.local_addr()]),
        Err(DhtError::RollbackDetected {
            expected_min_seq: 200,
            got_seq: 100,
        })
    );

    // Public-policy node importing a persisted state containing loopback nodes filters them out fail-closed.
    let ps = CkDhtNode::load_persisted_state(&state_path)
        .unwrap()
        .unwrap();
    let pub_node = CkDhtNode::bind(lo(), DhtPrivacyConfig::default()).unwrap();
    assert_eq!(pub_node.import_persisted_state(&ps).unwrap(), 0);
    assert_eq!(pub_node.routing_table_len(), 0);

    let _ = fs::remove_dir_all(&td);
}

#[test]
fn bep42_and_cand_id_enforced_in_iterative_lookups_and_writes() {
    let to = Duration::from_millis(200);
    let mut strict_cfg = cfg(false, true, true);
    strict_cfg.strict_bep42_on_private = true;
    let cli = CkDhtNode::bind_with_limits(lo(), strict_cfg, 16, 16, to).unwrap();

    // 1. Responder with BEP-42-invalid node ID offering a write token MUST be dropped before any write.
    let mut bad_id = generate_bep42_node_id(IpAddr::V4(Ipv4Addr::LOCALHOST), [0x11; 20]);
    bad_id[0] ^= 0xFF;
    assert!(!is_valid_bep42_node_id(
        &bad_id,
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    ));
    let write_received = Arc::new(AtomicBool::new(false));
    let wr_flag = Arc::clone(&write_received);
    let bad_sock = UdpSocket::bind(lo()).unwrap();
    bad_sock
        .set_read_timeout(Some(Duration::from_millis(500)))
        .unwrap();
    let bad_addr = bad_sock.local_addr().unwrap();
    let bad_th = thread::spawn(move || {
        let mut buf = [0u8; 2048];
        for _ in 0..3 {
            let Ok((n, src)) = bad_sock.recv_from(&mut buf) else {
                break;
            };
            let Ok(req) = decode(&buf[..n]) else {
                continue;
            };
            if matches!(req.get_str(b"q"), Some("announce_peer" | "put")) {
                wr_flag.store(true, Ordering::SeqCst);
            }
            let tx = req.get_bytes(b"t").unwrap().to_vec();
            let m = dict([
                ("t", BVal::bytes(tx)),
                ("y", BVal::str("r")),
                (
                    "r",
                    dict([
                        ("id", BVal::bytes(bad_id)),
                        ("token", BVal::bytes(b"badtok12")),
                    ]),
                ),
            ]);
            let _ = bad_sock.send_to(&encode(&m), src);
        }
    });
    assert!(matches!(
        cli.announce_peer(BTIH, 51413, &[bad_addr]),
        Err(DhtError::PolicyDenied(_))
    ));
    let sk = SigningKey::from_bytes(&[0x91; 32]);
    let item = MutableItem::sign(&sk, 1, b"x".to_vec()).unwrap();
    assert!(matches!(
        cli.put_mutable_item(&item, None, &[bad_addr]),
        Err(DhtError::PolicyDenied(_))
    ));
    bad_th.join().unwrap();
    assert!(!write_received.load(Ordering::SeqCst));
    assert_eq!(cli.routing_table_len(), 0);

    // 2. Responder queried under advertised cand_id X that replies with different valid ID Y != X is rejected.
    let adv_x = generate_bep42_node_id(IpAddr::V4(Ipv4Addr::LOCALHOST), [0x22; 20]);
    let reply_y = generate_bep42_node_id(IpAddr::V4(Ipv4Addr::LOCALHOST), [0x33; 20]);
    assert_ne!(adv_x, reply_y);
    let (spoof_addr, spoof_th) = spawn_mock(dict([("id", BVal::bytes(reply_y))]), 0, false);
    let mut seed_cfg = cfg(true, false, false);
    seed_cfg.strict_bep42_on_private = true;
    let seed_id = generate_bep42_node_id(IpAddr::V4(Ipv4Addr::LOCALHOST), [0x44; 20]);
    let seed = CkDhtNode::bind_with_node_id(lo(), seed_cfg, seed_id, 16, 16, to).unwrap();
    assert!(seed.insert_routing_node(CompactNodeInfo {
        id: adv_x,
        addr: spoof_addr,
    }));
    let found = cli.find_node(adv_x, &[seed.local_addr()]).unwrap();
    spoof_th.join().unwrap();
    assert!(found.iter().any(|n| n.addr == seed.local_addr()));
    assert!(!found.iter().any(|n| n.addr == spoof_addr));
}

#[test]
fn bep44_equal_seq_conflict_without_302_put_readback_confirm_and_combined_301_302_quorum() {
    let to = Duration::from_millis(200);
    let h1 = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 16, 16, to).unwrap();
    let pub_n = CkDhtNode::bind_with_limits(lo(), cfg(false, false, true), 16, 16, to).unwrap();
    let sk = SigningKey::from_bytes(&[0x92; 32]);
    let uz = z32_encode(&sk.verifying_key().to_bytes());
    let z32_s = |s| z32_encode(&SigningKey::from_bytes(&[s; 32]).verifying_key().to_bytes());
    let (hs1, hs2) = (z32_s(0x93), z32_s(0x94));
    let mk_p = |seq, hs: &str| {
        SignedPacket::sign_dns(
            &sk,
            seq,
            build_pubky_homeserver_dns(&uz, hs, 3600, false).unwrap(),
        )
        .unwrap()
    };
    let (pa, pb) = (mk_p(100, &hs1), mk_p(100, &hs2));

    // 1. Peer returns valid conflicting equal-seq item on `get` and would ACK `put`: client MUST fail closed.
    let sock_eq = UdpSocket::bind(lo()).unwrap();
    sock_eq
        .set_read_timeout(Some(Duration::from_millis(600)))
        .unwrap();
    let addr_eq = sock_eq.local_addr().unwrap();
    let pa_it = pa.to_mutable_item();
    let eq_th = thread::spawn(move || {
        let mut buf = [0u8; 4096];
        for _ in 0..3 {
            let Ok((n, src)) = sock_eq.recv_from(&mut buf) else {
                break;
            };
            let Ok(req) = decode(&buf[..n]) else {
                continue;
            };
            let tx = req.get_bytes(b"t").unwrap().to_vec();
            let r = match req.get_str(b"q") {
                Some("get") => dict([
                    ("id", BVal::bytes([0xC1; 20])),
                    ("token", BVal::bytes(b"eqtok123")),
                    ("k", BVal::bytes(pa_it.public_key)),
                    ("seq", BVal::Int(pa_it.seq as i64)),
                    ("sig", BVal::bytes(pa_it.signature)),
                    ("v", BVal::bytes(pa_it.value.clone())),
                ]),
                Some("put") => dict([("id", BVal::bytes([0xC1; 20]))]),
                _ => continue,
            };
            let _ = sock_eq.send_to(
                &encode(&dict([
                    ("t", BVal::bytes(tx)),
                    ("y", BVal::str("r")),
                    ("r", r),
                ])),
                src,
            );
        }
    });
    assert_eq!(
        pub_n.put_pkarr(&pb, None, &[addr_eq]),
        Err(DhtError::SequenceRollback {
            current: 100,
            offered: 100,
        })
    );
    eq_th.join().unwrap();

    // 2. Sybil peer ACKs `put` but omits item on follow-up confirmation `get`: never counted as stored!
    let spawn_blackhole = || {
        let sock = UdpSocket::bind(lo()).unwrap();
        sock.set_read_timeout(Some(Duration::from_millis(800)))
            .unwrap();
        let addr = sock.local_addr().unwrap();
        let th = thread::spawn(move || {
            let mut buf = [0u8; 4096];
            for _ in 0..3 {
                let Ok((n, src)) = sock.recv_from(&mut buf) else {
                    break;
                };
                let Ok(req) = decode(&buf[..n]) else {
                    continue;
                };
                let tx = req.get_bytes(b"t").unwrap().to_vec();
                let r = dict([
                    ("id", BVal::bytes([0xC2; 20])),
                    ("token", BVal::bytes(b"bhtok123")),
                ]);
                let _ = sock.send_to(
                    &encode(&dict([
                        ("t", BVal::bytes(tx)),
                        ("y", BVal::str("r")),
                        ("r", r),
                    ])),
                    src,
                );
            }
        });
        (addr, th)
    };
    let (bh1, bt1) = spawn_blackhole();
    assert!(matches!(
        pub_n.put_pkarr(&pa, None, &[bh1]),
        Err(DhtError::KrpcError { code: 201, .. })
    ));
    bt1.join().unwrap();
    let (bh2, bt2) = spawn_blackhole();
    assert_eq!(
        pub_n.put_pkarr(&pa, None, &[h1.local_addr(), bh2]).unwrap(),
        1
    );
    bt2.join().unwrap();

    // 3. Combined 301 + 302 conflict majority (1 confirmed store vs 1 unverified 301 + 1 unverified 302) fails closed.
    let spawn_err = |code: i64, id_b: u8| {
        let sock = UdpSocket::bind(lo()).unwrap();
        sock.set_read_timeout(Some(Duration::from_millis(800)))
            .unwrap();
        let addr = sock.local_addr().unwrap();
        let th = thread::spawn(move || {
            let mut buf = [0u8; 4096];
            for _ in 0..3 {
                let Ok((n, src)) = sock.recv_from(&mut buf) else {
                    break;
                };
                let Ok(req) = decode(&buf[..n]) else {
                    continue;
                };
                let tx = req.get_bytes(b"t").unwrap().to_vec();
                let wire = match req.get_str(b"q") {
                    Some("get") => encode(&dict([
                        ("t", BVal::bytes(tx)),
                        ("y", BVal::str("r")),
                        (
                            "r",
                            dict([
                                ("id", BVal::bytes([id_b; 20])),
                                ("token", BVal::bytes(b"errtok12")),
                            ]),
                        ),
                    ])),
                    Some("put") => encode(&dict([
                        ("t", BVal::bytes(tx)),
                        ("y", BVal::str("e")),
                        (
                            "e",
                            BVal::List(vec![BVal::Int(code), BVal::str("conflict")]),
                        ),
                    ])),
                    _ => continue,
                };
                let _ = sock.send_to(&wire, src);
            }
        });
        (addr, th)
    };
    let (e301, te1) = spawn_err(301, 0xD1);
    let (e302, te2) = spawn_err(302, 0xD2);
    let p_next = mk_p(105, &hs2);
    assert!(matches!(
        pub_n.put_pkarr(&p_next, Some(100), &[h1.local_addr(), e301, e302]),
        Err(DhtError::KrpcError {
            code: 301 | 302,
            ..
        })
    ));
    te1.join().unwrap();
    te2.join().unwrap();
}

#[test]
fn bep32_family_separation_want_and_udp_amplification_rate_budgets() {
    let to = Duration::from_millis(200);
    let srv = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 16, 16, to).unwrap();
    assert!(srv.insert_routing_node(CompactNodeInfo {
        id: [0x11; 20],
        addr: "127.0.0.1:41001".parse().unwrap(),
    }));
    assert!(srv.insert_routing_node(CompactNodeInfo {
        id: [0x22; 20],
        addr: "[::1]:41002".parse().unwrap(),
    }));

    // 1. BEP 32 want handling: IPv4 without want returns nodes only; want=["n6"] returns nodes6 only; want=["n4","n6"] returns both.
    let raw = UdpSocket::bind(lo()).unwrap();
    raw.set_read_timeout(Some(Duration::from_millis(500)))
        .unwrap();
    let r_default = send_raw(
        &raw,
        srv.local_addr(),
        "find_node",
        dict([
            ("id", BVal::bytes([1; 20])),
            ("target", BVal::bytes([2; 20])),
        ]),
    );
    let rd = r_default.dict_get(b"r").unwrap();
    assert!(rd.get_bytes(b"nodes").is_some() && rd.get_bytes(b"nodes6").is_none());

    let r_n6 = send_raw(
        &raw,
        srv.local_addr(),
        "find_node",
        dict([
            ("id", BVal::bytes([1; 20])),
            ("target", BVal::bytes([2; 20])),
            ("want", BVal::List(vec![BVal::str("n6")])),
        ]),
    );
    let r6 = r_n6.dict_get(b"r").unwrap();
    assert!(r6.get_bytes(b"nodes").is_none() && r6.get_bytes(b"nodes6").is_some());

    let r_both = send_raw(
        &raw,
        srv.local_addr(),
        "find_node",
        dict([
            ("id", BVal::bytes([1; 20])),
            ("target", BVal::bytes([2; 20])),
            ("want", BVal::List(vec![BVal::str("n4"), BVal::str("n6")])),
        ]),
    );
    let rb = r_both.dict_get(b"r").unwrap();
    assert!(rb.get_bytes(b"nodes").is_some() && rb.get_bytes(b"nodes6").is_some());

    // 2. UDP amplification ceiling <= MAX_UDP_RESPONSE_BYTES even with 60 announced IPv6 peers + 20 IPv6 nodes!
    let srv6 = CkDhtNode::bind_with_limits(lo6(), cfg(true, false, false), 16, 16, to).unwrap();
    srv6.set_rate_limits(DhtRateLimits {
        global_query_rps: 5_000,
        global_query_burst: 5_000,
        per_ip_query_rps: 5_000,
        per_ip_query_burst: 5_000,
        ..DhtRateLimits::default()
    });
    for i in 1u16..=20 {
        let mut id = [0x80u8; 20];
        id[19] = i as u8;
        assert!(srv6.insert_routing_node(CompactNodeInfo {
            id,
            addr: SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 43_000 + i, 0, 0)),
        }));
    }
    let raw6 = UdpSocket::bind(lo6()).unwrap();
    raw6.set_read_timeout(Some(Duration::from_millis(500)))
        .unwrap();
    let ih = btih_v2_to_dht_id(BTIH).unwrap();
    let gp_tok = send_raw(
        &raw6,
        srv6.local_addr(),
        "get_peers",
        dict([("id", BVal::bytes([3; 20])), ("info_hash", BVal::bytes(ih))]),
    )
    .dict_get(b"r")
    .unwrap()
    .get_bytes(b"token")
    .unwrap()
    .to_vec();
    for p in 50_000u16..50_060 {
        let ann = send_raw(
            &raw6,
            srv6.local_addr(),
            "announce_peer",
            dict([
                ("id", BVal::bytes([3; 20])),
                ("info_hash", BVal::bytes(ih)),
                ("implied_port", BVal::Int(0)),
                ("port", BVal::Int(i64::from(p))),
                ("token", BVal::bytes(gp_tok.clone())),
            ]),
        );
        assert_eq!(ann.get_str(b"y"), Some("r"));
    }
    let q_wire = encode(&dict([
        ("t", BVal::bytes(b"amp1")),
        ("y", BVal::str("q")),
        ("ro", BVal::Int(1)),
        ("q", BVal::str("get_peers")),
        (
            "a",
            dict([("id", BVal::bytes([3; 20])), ("info_hash", BVal::bytes(ih))]),
        ),
    ]));
    raw6.send_to(&q_wire, srv6.local_addr()).unwrap();
    let mut amp_buf = [0u8; 4096];
    let (amp_len, _) = raw6.recv_from(&mut amp_buf).unwrap();
    assert!(amp_len <= MAX_UDP_RESPONSE_BYTES);
    let amp_resp = decode(&amp_buf[..amp_len]).unwrap();
    let amp_r = amp_resp.dict_get(b"r").unwrap();
    assert!(amp_r.get_bytes(b"nodes").is_none());
    assert!(amp_r
        .dict_get(b"values")
        .and_then(BVal::as_list)
        .is_some_and(|l| !l.is_empty()));

    // 3. Per-IP query rate limiter and separate Ed25519 signature verification budget enforce caps.
    let rl_srv = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 16, 16, to).unwrap();
    rl_srv.set_rate_limits(DhtRateLimits {
        global_query_rps: 100,
        global_query_burst: 100,
        per_ip_query_rps: 1,
        per_ip_query_burst: 3,
        global_sig_rps: 100,
        global_sig_burst: 100,
        per_ip_sig_rps: 1,
        per_ip_sig_burst: 2,
    });
    let rl_sock = UdpSocket::bind(lo()).unwrap();
    rl_sock
        .set_read_timeout(Some(Duration::from_millis(80)))
        .unwrap();
    let ping_w = encode(&dict([
        ("t", BVal::bytes(b"r1")),
        ("y", BVal::str("q")),
        ("q", BVal::str("ping")),
        ("a", dict([("id", BVal::bytes([5; 20]))])),
    ]));
    for _ in 0..8 {
        rl_sock.send_to(&ping_w, rl_srv.local_addr()).unwrap();
    }
    thread::sleep(Duration::from_millis(60));
    assert!(rl_srv.rate_limited_queries_dropped() >= 1);

    let sig_srv = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 16, 16, to).unwrap();
    sig_srv.set_rate_limits(DhtRateLimits {
        global_query_rps: 1_000,
        global_query_burst: 1_000,
        per_ip_query_rps: 1_000,
        per_ip_query_burst: 1_000,
        global_sig_rps: 1,
        global_sig_burst: 1,
        per_ip_sig_rps: 1,
        per_ip_sig_burst: 1,
    });
    let s_sock = UdpSocket::bind(lo()).unwrap();
    s_sock
        .set_read_timeout(Some(Duration::from_millis(300)))
        .unwrap();
    let tok = send_raw(
        &s_sock,
        sig_srv.local_addr(),
        "get",
        dict([
            ("id", BVal::bytes([6; 20])),
            ("target", BVal::bytes([7; 20])),
        ]),
    )
    .dict_get(b"r")
    .unwrap()
    .get_bytes(b"token")
    .unwrap()
    .to_vec();
    let put_bad = dict([
        ("id", BVal::bytes([6; 20])),
        ("k", BVal::bytes([8; 32])),
        ("seq", BVal::Int(1)),
        ("sig", BVal::bytes([9; 64])),
        ("v", BVal::bytes(b"abc")),
        ("token", BVal::bytes(tok)),
    ]);
    for _ in 0..4 {
        let _ = send_raw(&s_sock, sig_srv.local_addr(), "put", put_bad.clone());
    }
    assert!(sig_srv.sig_budget_dropped() >= 1);
}

#[test]
fn crash_durable_high_water_bep42_ip_revalidation_fallible_shutdown_and_symlink_load() {
    let td = std::env::temp_dir().join(format!("ck-dht-durable-{}", std::process::id()));
    let _ = fs::remove_dir_all(&td);
    fs::create_dir_all(&td).unwrap();
    let state_path = td.join("durable_state.json");
    let to = Duration::from_millis(200);

    let srv_hi = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 16, 16, to).unwrap();
    let srv_lo = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 16, 16, to).unwrap();
    let pub_n = CkDhtNode::bind_with_limits(lo(), cfg(false, false, true), 16, 16, to).unwrap();
    let sk = SigningKey::from_bytes(&[0xA5; 32]);
    let uz = z32_encode(&sk.verifying_key().to_bytes());
    let hs1 = z32_encode(
        &SigningKey::from_bytes(&[0xA6; 32])
            .verifying_key()
            .to_bytes(),
    );
    let hs2 = z32_encode(
        &SigningKey::from_bytes(&[0xA7; 32])
            .verifying_key()
            .to_bytes(),
    );
    let pkt_lo = SignedPacket::sign_dns(
        &sk,
        100,
        build_pubky_homeserver_dns(&uz, &hs1, 3600, false).unwrap(),
    )
    .unwrap();
    let pkt_hi = SignedPacket::sign_dns(
        &sk,
        200,
        build_pubky_homeserver_dns(&uz, &hs2, 3600, false).unwrap(),
    )
    .unwrap();
    pub_n
        .put_pkarr(&pkt_hi, None, &[srv_hi.local_addr()])
        .unwrap();
    pub_n
        .put_pkarr(&pkt_lo, None, &[srv_lo.local_addr()])
        .unwrap();

    // 1. Crash-durable high-water mark: persisted synchronously BEFORE shutdown/Drop!
    let n1 = CkDhtNode::bind_with_persisted_state(lo(), cfg(false, false, false), &state_path, to)
        .unwrap();
    assert_eq!(
        n1.get_pkarr(&uz, &[srv_hi.local_addr()]).unwrap(),
        Some(pkt_hi)
    );
    // While n1 is STILL ALIVE (simulating SIGKILL before Drop), n2 loads state_path and blocks seq=100 rollback!
    let n2 = CkDhtNode::bind_with_persisted_state(lo(), cfg(false, false, false), &state_path, to)
        .unwrap();
    assert_eq!(
        n2.get_pkarr(&uz, &[srv_lo.local_addr()]),
        Err(DhtError::RollbackDetected {
            expected_min_seq: 200,
            got_seq: 100,
        })
    );
    drop(n1);
    drop(n2);

    // 2. Public external IP change regenerates a BEP-42-valid node ID on reload.
    let bad_id_path = td.join("bad_id_state.json");
    fs::write(
        &bad_id_path,
        format!(
            r#"{{"version":1,"node_id_hex":"{}","routing_nodes":[],"highest_seen":[]}}"#,
            "00".repeat(20)
        ),
    )
    .unwrap();
    let pub_ip: IpAddr = "1.1.1.1".parse().unwrap();
    let n_reval = CkDhtNode::bind_with_external_ip(
        lo(),
        Some(pub_ip),
        cfg(false, false, false),
        Some(&bad_id_path),
        to,
    )
    .unwrap();
    assert!(is_valid_bep42_node_id(&n_reval.node_id(), pub_ip));
    assert_ne!(n_reval.node_id(), [0u8; 20]);

    // 3. Fallible explicit shutdown surfaces persistence errors (e.g. target path is a directory).
    let dir_target = td.join("dir_as_file");
    let mut n_fail =
        CkDhtNode::bind_with_persisted_state(lo(), cfg(false, false, false), &dir_target, to)
            .unwrap();
    fs::create_dir_all(&dir_target).unwrap();
    assert!(matches!(n_fail.shutdown(), Err(DhtError::Io(_))));

    // 4. Symlink final component and symlink parent directory rejected on load_persisted_state.
    #[cfg(unix)]
    {
        let sym_file = td.join("sym_state.json");
        std::os::unix::fs::symlink(&state_path, &sym_file).unwrap();
        assert!(matches!(
            CkDhtNode::load_persisted_state(&sym_file),
            Err(DhtError::PolicyDenied(_))
        ));
        let real_d = td.join("real_d");
        let sym_d = td.join("sym_d");
        fs::create_dir_all(&real_d).unwrap();
        std::os::unix::fs::symlink(&real_d, &sym_d).unwrap();
        assert!(matches!(
            CkDhtNode::load_persisted_state(&sym_d.join("s.json")),
            Err(DhtError::PolicyDenied(_))
        ));
    }

    let _ = fs::remove_dir_all(&td);
}

#[test]
fn bep32_get_peers_source_family_tx_cap_max_pkarr_cap_dirty_cache_and_dual_family_persist() {
    let to = Duration::from_millis(200);
    let srv = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 16, 16, to).unwrap();
    let seeder = CkDhtNode::bind_with_limits(lo(), cfg(false, true, true), 16, 16, to).unwrap();
    assert!(srv.insert_routing_node(CompactNodeInfo {
        id: [0x11; 20],
        addr: "127.0.0.1:41011".parse().unwrap(),
    }));
    assert!(srv.insert_routing_node(CompactNodeInfo {
        id: [0x22; 20],
        addr: "[::1]:41012".parse().unwrap(),
    }));
    assert_eq!(
        seeder
            .announce_peer(BTIH, 51413, &[srv.local_addr()])
            .unwrap(),
        1
    );

    // B1: IPv4 get_peers with want=["n6"] returns ONLY 6-byte IPv4 values while want controls nodes/nodes6.
    let raw = UdpSocket::bind(lo()).unwrap();
    raw.set_read_timeout(Some(Duration::from_millis(300)))
        .unwrap();
    let ih = btih_v2_to_dht_id(BTIH).unwrap();
    let gp_n6 = send_raw(
        &raw,
        srv.local_addr(),
        "get_peers",
        dict([
            ("id", BVal::bytes([1; 20])),
            ("info_hash", BVal::bytes(ih)),
            ("want", BVal::List(vec![BVal::str("n6")])),
        ]),
    );
    let r_n6 = gp_n6.dict_get(b"r").unwrap();
    assert!(r_n6.get_bytes(b"nodes").is_none() && r_n6.get_bytes(b"nodes6").is_some());
    let vals_n6 = r_n6.dict_get(b"values").unwrap().as_list().unwrap();
    assert!(!vals_n6.is_empty() && vals_n6.iter().all(|v| v.as_bytes().unwrap().len() == 6));

    // B2a: Oversized KRPC tx (> MAX_KRPC_TX_BYTES) dropped at ingress for ping and unknown error paths.
    let before_drop = srv.inbound_queries_dropped();
    for (q, tx_len) in [("ping", MAX_KRPC_TX_BYTES + 1), ("bogus_method", 1_300)] {
        let big_tx = vec![b'T'; tx_len];
        let wire = encode(&dict([
            ("t", BVal::bytes(big_tx)),
            ("y", BVal::str("q")),
            ("q", BVal::str(q)),
            ("a", dict([("id", BVal::bytes([1; 20]))])),
        ]));
        raw.send_to(&wire, srv.local_addr()).unwrap();
        let mut rbuf = [0u8; 2048];
        assert!(raw.recv_from(&mut rbuf).is_err());
    }
    assert!(srv.inbound_queries_dropped() >= before_drop + 2);

    // B2b: 1,000-byte BEP 44 mutable item stored via raw put returns a response strictly <= MAX_UDP_RESPONSE_BYTES on get.
    let sk = SigningKey::from_bytes(&[0xB1; 32]);
    let max_v = vec![b'A'; 1_000];
    let max_it = MutableItem::sign(&sk, 1_797_773_400_000_000, max_v).unwrap();
    let tok = send_raw(
        &raw,
        srv.local_addr(),
        "get",
        dict([
            ("id", BVal::bytes([1; 20])),
            ("target", BVal::bytes(max_it.target_id())),
        ]),
    )
    .dict_get(b"r")
    .unwrap()
    .get_bytes(b"token")
    .unwrap()
    .to_vec();
    let put_r = send_raw(
        &raw,
        srv.local_addr(),
        "put",
        dict([
            ("id", BVal::bytes([1; 20])),
            ("k", BVal::bytes(max_it.public_key)),
            ("seq", BVal::Int(max_it.seq as i64)),
            ("sig", BVal::bytes(max_it.signature)),
            ("v", BVal::bytes(max_it.value.clone())),
            ("token", BVal::bytes(tok)),
        ]),
    );
    assert_eq!(put_r.get_str(b"y"), Some("r"));
    let get_wire = encode(&dict([
        ("t", BVal::bytes(b"12345678")),
        ("y", BVal::str("q")),
        ("q", BVal::str("get")),
        (
            "a",
            dict([
                ("id", BVal::bytes([1; 20])),
                ("target", BVal::bytes(max_it.target_id())),
            ]),
        ),
    ]));
    raw.send_to(&get_wire, srv.local_addr()).unwrap();
    let mut gbuf = [0u8; 4096];
    let (gn, _) = raw.recv_from(&mut gbuf).unwrap();
    assert!(gn <= MAX_UDP_RESPONSE_BYTES);

    // B4: Failed-save dirty-high-water cache fail-closed & recovery, plus concurrent save_state serialization.
    let td = std::env::temp_dir().join(format!("ck-dht-b4-b5-{}", std::process::id()));
    let _ = fs::remove_dir_all(&td);
    fs::create_dir_all(&td).unwrap();
    let state_path = td.join("dirty_state.json");
    let srv_p = CkDhtNode::bind_with_limits(lo(), cfg(true, false, false), 16, 16, to).unwrap();
    let uz = z32_encode(&sk.verifying_key().to_bytes());
    let hs = z32_encode(
        &SigningKey::from_bytes(&[0xB2; 32])
            .verifying_key()
            .to_bytes(),
    );
    let p100 = SignedPacket::sign_dns(
        &sk,
        100,
        build_pubky_homeserver_dns(&uz, &hs, 3600, false).unwrap(),
    )
    .unwrap();
    let p200 = SignedPacket::sign_dns(
        &sk,
        200,
        build_pubky_homeserver_dns(&uz, &hs, 3600, false).unwrap(),
    )
    .unwrap();
    seeder
        .put_pkarr(&p100, None, &[srv_p.local_addr()])
        .unwrap();
    let node =
        CkDhtNode::bind_with_persisted_state(lo(), cfg(false, false, false), &state_path, to)
            .unwrap();
    // Block persistence by placing a directory at state_path.
    fs::create_dir_all(&state_path).unwrap();
    assert!(matches!(
        node.get_pkarr_cached(&uz, &[srv_p.local_addr()], 10_000, false),
        Err(DhtError::Io(_))
    ));
    // Subsequent cached read MUST still fail closed while hw_persisted_gen < hw_gen!
    assert!(matches!(
        node.get_pkarr_cached(&uz, &[srv_p.local_addr()], 10_500, false),
        Err(DhtError::Io(_))
    ));
    // Saving to alternate paths (different filename in same dir, or same filename in another dir)
    // MUST NOT advance hw_persisted_gen or unblock get_pkarr_cached while state_path is still dirty!
    let alt_same_dir = td.join("alt_export.json");
    let alt_other_dir = td.join("other").join("dirty_state.json");
    node.save_state(&alt_same_dir).unwrap();
    node.save_state(&alt_other_dir).unwrap();
    assert!(alt_same_dir.is_file() && alt_other_dir.is_file());
    assert!(matches!(
        node.get_pkarr_cached(&uz, &[srv_p.local_addr()], 10_600, false),
        Err(DhtError::Io(_))
    ));
    // Once storage recovers and configured state_path itself is persisted, dirty clears and
    // cached reads succeed even without hitting the network!
    fs::remove_dir_all(&state_path).unwrap();
    node.save_state(&state_path).unwrap();
    assert!(state_path.is_file());
    assert_eq!(
        node.get_pkarr_cached(&uz, &[], 11_000, false).unwrap(),
        Some(p100)
    );

    // Concurrent save_state while advancing to seq=200 never regresses persisted seq below 200.
    seeder
        .put_pkarr(&p200, None, &[srv_p.local_addr()])
        .unwrap();
    let n_arc = Arc::new(node);
    let mut hs_j = Vec::new();
    for _ in 0..4 {
        let nc = Arc::clone(&n_arc);
        let sp = state_path.clone();
        hs_j.push(thread::spawn(move || {
            for _ in 0..5 {
                let _ = nc.save_state(&sp);
            }
        }));
    }
    assert_eq!(
        n_arc.get_pkarr(&uz, &[srv_p.local_addr()]).unwrap(),
        Some(p200)
    );
    for j in hs_j {
        j.join().unwrap();
    }
    let loaded = CkDhtNode::load_persisted_state(&state_path)
        .unwrap()
        .unwrap();
    assert_eq!(loaded.highest_seen[0].seq, 200);

    // B5: Dual-family routing persistence retains both V4 and V6 nodes and rejects > MAX_PERSISTED_NODES_PER_FAMILY.
    assert!(n_arc.insert_routing_node(CompactNodeInfo {
        id: [0x33; 20],
        addr: "[::1]:45001".parse().unwrap(),
    }));
    n_arc.save_state(&state_path).unwrap();
    let dual = CkDhtNode::load_persisted_state(&state_path)
        .unwrap()
        .unwrap();
    assert!(dual.routing_nodes.iter().any(|n| n.addr.is_ipv4()));
    assert!(dual.routing_nodes.iter().any(|n| n.addr.is_ipv6()));
    let over_v4 = PersistedDhtState {
        version: 1,
        node_id_hex: "11".repeat(20),
        routing_nodes: (0..=MAX_PERSISTED_NODES_PER_FAMILY)
            .map(|i| PersistedNodeEntry {
                id_hex: format!("{:040x}", i + 1),
                addr: "127.0.0.1:6881".parse().unwrap(),
            })
            .collect(),
        highest_seen: Vec::new(),
    };
    assert!(matches!(
        n_arc.import_persisted_state(&over_v4),
        Err(DhtError::PolicyDenied(_))
    ));

    let _ = fs::remove_dir_all(&td);
}
