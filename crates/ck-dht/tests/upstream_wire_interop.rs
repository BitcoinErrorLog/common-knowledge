// SPDX-License-Identifier: Apache-2.0

//! Live UDP wire-interop between `ck-dht` and real upstream `pubky/mainline`, `simple-dns`,
//! and `z32`, plus strict BEP 42 bootstrap router referral enforcement.

use std::collections::BTreeMap;
use std::net::{SocketAddr, UdpSocket};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::{thread, time::Duration};

use ck_core::crypto::z32_encode as ck_z32_encode;
use ck_dht::{
    bencode::{decode as ck_bdecode, encode as ck_bencode, BVal},
    btih_v2_to_dht_id, is_valid_bep42_node_id,
    pkarr::{bep44_target_id, SignedPacket as CkSignedPacket},
    CkDhtNode, DhtError, DhtPrivacyConfig,
};
use ed25519_dalek::SigningKey;
use mainline::{Dht as UpstreamMainlineDht, Id as MainlineId, MutableItem as UpstreamMutableItem};
use simple_dns::rdata::{RData, HTTPS, SVCB};
use simple_dns::{Name, Packet as DnsPacket, ResourceRecord, CLASS};

fn pkarr_dns_wire(host: &str) -> Vec<u8> {
    let mut pkt = DnsPacket::new_reply(0);
    let rdata = RData::HTTPS(HTTPS(SVCB::new(1, Name::new(host).unwrap())));
    pkt.answers.push(ResourceRecord::new(
        Name::new("_pubky").unwrap(),
        CLASS::IN,
        300,
        rdata,
    ));
    pkt.build_bytes_vec_compressed().unwrap()
}
fn local_cfg(strict: bool) -> DhtPrivacyConfig {
    DhtPrivacyConfig {
        serve_dht: true,
        announce_peer: true,
        publish_pkarr: true,
        allow_private_addrs: true,
        strict_bep42_on_private: strict,
    }
}
fn bdict(entries: impl IntoIterator<Item = (&'static str, BVal)>) -> BVal {
    BVal::Dict(
        entries
            .into_iter()
            .map(|(k, v)| (k.as_bytes().to_vec(), v))
            .collect::<BTreeMap<_, _>>(),
    )
}
fn raw_rpc(to: SocketAddr, msg: &BVal) -> BVal {
    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    sock.send_to(&ck_bencode(msg), to).unwrap();
    let mut buf = [0u8; 4096];
    let (n, _) = sock.recv_from(&mut buf).unwrap();
    ck_bdecode(&buf[..n]).unwrap()
}
fn krpc_put_forged(to: SocketAddr, pk: [u8; 32], seq: u64, dns: Vec<u8>) -> BVal {
    let ga = bdict([
        ("id", BVal::bytes([0x99u8; 20])),
        ("target", BVal::bytes(bep44_target_id(&pk))),
    ]);
    let g = raw_rpc(
        to,
        &bdict([
            ("a", ga),
            ("q", BVal::str("get")),
            ("ro", BVal::Int(1)),
            ("t", BVal::bytes(*b"g1")),
            ("y", BVal::str("q")),
        ]),
    );
    let tok = g
        .dict_get(b"r")
        .unwrap()
        .get_bytes(b"token")
        .unwrap()
        .to_vec();
    let pa = bdict([
        ("id", BVal::bytes([0x99u8; 20])),
        ("k", BVal::bytes(pk)),
        ("seq", BVal::Int(seq as i64)),
        ("sig", BVal::bytes([0xAAu8; 64])),
        ("token", BVal::Bytes(tok)),
        ("v", BVal::Bytes(dns)),
    ]);
    raw_rpc(
        to,
        &bdict([
            ("a", pa),
            ("q", BVal::str("put")),
            ("t", BVal::bytes(*b"p1")),
            ("y", BVal::str("q")),
        ]),
    )
}

#[test]
fn upstream_mainline_and_pkarr_live_udp_wire_interop() {
    let lo: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let cfg = local_cfg(false);
    let (ck1, ck2, cli) = (
        CkDhtNode::bind(lo, cfg).unwrap(),
        CkDhtNode::bind(lo, cfg).unwrap(),
        CkDhtNode::bind(lo, cfg).unwrap(),
    );
    let (a1, a2) = (ck1.local_addr(), ck2.local_addr());
    assert_eq!(
        (ck2.bootstrap(&[a1]).unwrap(), ck1.bootstrap(&[a2]).unwrap()),
        (1, 1)
    );
    let mut up = UpstreamMainlineDht::builder()
        .bootstrap(&[a1.to_string(), a2.to_string()])
        .server()
        .request_timeout(Duration::from_millis(600))
        .build()
        .unwrap();
    let up_addr = *up.info().unwrap().local_addr().unwrap();
    let _ = up.find_node(*up.info().unwrap().id());
    let all = [a1, a2, up_addr];

    let btih = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let ml_ih = MainlineId::from_bytes(btih_v2_to_dht_id(btih).unwrap()).unwrap();
    assert!(cli.announce_peer(btih, 44_556, &[a1, a2]).unwrap() >= 1);
    let up_peers: Vec<_> = up.get_peers(ml_ih).unwrap().flatten().collect();
    assert!(up_peers.iter().any(|p| p.port() == 44_556));
    up.announce_peer(ml_ih, Some(44_778)).unwrap();
    assert!(cli
        .get_peers(btih, &all)
        .unwrap()
        .iter()
        .any(|p| p.port() == 44_778));

    let seed = [0x42u8; 32];
    let sk = SigningKey::from_bytes(&seed);
    let pk32 = sk.verifying_key().to_bytes();
    let pk_z32 = z32::encode(&pk32);
    assert_eq!(pk_z32, ck_z32_encode(&pk32));

    let (dns1, seq1) = (
        pkarr_dns_wire("hs1.interop.example"),
        1_797_773_400_000_000i64,
    );
    let item1 = UpstreamMutableItem::new(
        SigningKey::from_bytes(&seed),
        dns1.clone().into(),
        seq1,
        None,
    );
    up.put_mutable(item1).unwrap();
    let rck = cli
        .get_pkarr(&pk_z32, &all)
        .unwrap()
        .expect("resolve upstream PKARR");
    assert_eq!((rck.timestamp_us, &rck.encoded_dns), (seq1 as u64, &dns1));
    assert_eq!(
        DnsPacket::parse(&rck.encoded_dns).unwrap().answers[0]
            .name
            .to_string(),
        "_pubky"
    );

    let (dns2, seq2) = (
        pkarr_dns_wire("hs2.interop.example"),
        (seq1 as u64) + 5_000_000,
    );
    let pkt2 = CkSignedPacket::sign_dns(&sk, seq2, dns2.clone()).unwrap();
    assert!(cli.put_pkarr(&pkt2, None, &all).unwrap() >= 2);
    let got_up = up
        .get_mutable(&pk32, None, None)
        .unwrap()
        .max_by_key(|m| *m.seq())
        .unwrap();
    assert_eq!(
        (*got_up.seq(), got_up.value().as_ref()),
        (seq2 as i64, dns2.as_slice())
    );

    let stale = UpstreamMutableItem::new(
        SigningKey::from_bytes(&seed),
        dns1.clone().into(),
        seq1,
        None,
    );
    assert!(format!("{:?}", up.put_mutable(stale).unwrap_err()).contains("302"));
    assert_eq!(
        cli.get_pkarr(&pk_z32, &all).unwrap().unwrap().timestamp_us,
        seq2
    );

    let bad = krpc_put_forged(a1, pk32, seq2 + 10_000_000, dns1);
    let code = bad.dict_get(b"e").unwrap().as_list().unwrap()[0].as_int();
    assert_eq!((bad.get_str(b"y"), code), (Some("e"), Some(206)));
    assert_eq!(
        cli.get_pkarr(&pk_z32, &all).unwrap().unwrap().timestamp_us,
        seq2
    );
    up.shutdown();
}

fn spawn_non_bep42_router(
    refs: Vec<([u8; 20], SocketAddr)>,
) -> (SocketAddr, Arc<AtomicBool>, thread::JoinHandle<()>) {
    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    sock.set_read_timeout(Some(Duration::from_millis(50)))
        .unwrap();
    let addr = sock.local_addr().unwrap();
    let mut bad_id = [0xEEu8; 20];
    while is_valid_bep42_node_id(&bad_id, addr.ip()) {
        bad_id[0] = bad_id[0].wrapping_add(1);
    }
    let mut nodes = Vec::with_capacity(refs.len() * 26);
    for (nid, sa) in refs {
        if let SocketAddr::V4(v4) = sa {
            nodes.extend_from_slice(&nid);
            nodes.extend_from_slice(&v4.ip().octets());
            nodes.extend_from_slice(&v4.port().to_be_bytes());
        }
    }
    let stop = Arc::new(AtomicBool::new(false));
    let sc = Arc::clone(&stop);
    let h = thread::spawn(move || {
        let mut buf = [0u8; 2048];
        while !sc.load(Ordering::Relaxed) {
            let Ok((n, from)) = sock.recv_from(&mut buf) else {
                continue;
            };
            let Ok(req) = ck_bdecode(&buf[..n]) else {
                continue;
            };
            let Some(tx) = req.get_bytes(b"t") else {
                continue;
            };
            let r = bdict([
                ("id", BVal::bytes(bad_id)),
                ("nodes", BVal::Bytes(nodes.clone())),
            ]);
            let resp = bdict([
                ("r", r),
                ("t", BVal::Bytes(tx.to_vec())),
                ("y", BVal::str("r")),
            ]);
            let _ = sock.send_to(&ck_bencode(&resp), from);
        }
    });
    (addr, stop, h)
}

#[test]
fn bootstrap_non_bep42_router_refers_strict_bep42_swarm_nodes() {
    let lo: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let cfg = local_cfg(true);
    let (swarm, c1, c2) = (
        CkDhtNode::bind(lo, cfg).unwrap(),
        CkDhtNode::bind(lo, cfg).unwrap(),
        CkDhtNode::bind(lo, cfg).unwrap(),
    );
    assert!(is_valid_bep42_node_id(
        &swarm.node_id(),
        swarm.local_addr().ip()
    ));
    let mut spoof = [0x11u8; 20];
    while is_valid_bep42_node_id(&spoof, swarm.local_addr().ip()) {
        spoof[0] = spoof[0].wrapping_add(1);
    }
    let (r1, s1, h1) = spawn_non_bep42_router(vec![
        (spoof, "127.0.0.1:59999".parse().unwrap()),
        (swarm.node_id(), swarm.local_addr()),
    ]);
    let (r2, s2, h2) = spawn_non_bep42_router(vec![(spoof, "127.0.0.1:59998".parse().unwrap())]);
    assert_eq!(c1.bootstrap(&[r1]).unwrap(), 1);
    assert!(matches!(
        c1.find_node(c1.node_id(), &[r1]),
        Err(DhtError::PolicyDenied(_))
    ));
    let btih = "ab".repeat(32);
    assert!(matches!(
        c1.get_peers(&btih, &[r1]),
        Err(DhtError::PolicyDenied(_))
    ));
    assert!(matches!(
        c1.announce_peer(&btih, 51413, &[r1]),
        Err(DhtError::PolicyDenied(_))
    ));
    assert_eq!(c1.announce_peer(&btih, 51413, &[]).unwrap(), 1);
    let handoff = c2
        .build_libtorrent_handoff(&btih, &[r1], vec![], "127.0.0.1:0")
        .unwrap();
    assert_eq!(handoff.injected_peers, vec!["127.0.0.1:51413"]);
    let rnodes = c2.routing_nodes();
    assert!(!rnodes.is_empty());
    assert!(rnodes
        .iter()
        .all(|n| n.addr != r1 && is_valid_bep42_node_id(&n.id, n.addr.ip())));
    assert!(rnodes.iter().any(|n| n.addr == swarm.local_addr()));
    assert!(matches!(
        c2.bootstrap(&[r2]),
        Err(DhtError::PolicyDenied(_))
    ));
    // Stale-route recovery: seed c3 with a dead BEP-42 peer, then verify handoff re-bootstraps via r1.
    let mut dead = CkDhtNode::bind(lo, cfg).unwrap();
    let dead_a = dead.local_addr();
    let c3 = CkDhtNode::bind(lo, cfg).unwrap();
    assert_eq!(c3.bootstrap(&[dead_a]).unwrap(), 1);
    let _ = dead.shutdown();
    let h_stale = c3
        .build_libtorrent_handoff(&btih, &[r1], vec![], "127.0.0.1:0")
        .unwrap();
    assert_eq!(h_stale.injected_peers, vec!["127.0.0.1:51413"]);
    s1.store(true, Ordering::Relaxed);
    s2.store(true, Ordering::Relaxed);
    let _ = (h1.join(), h2.join());
}
