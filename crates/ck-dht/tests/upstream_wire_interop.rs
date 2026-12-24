// SPDX-License-Identifier: Apache-2.0

//! Live UDP wire-interop between `ck-dht` and real upstream `pubky/mainline` (`5.4.0`),
//! `pubky/pkarr` (`3.10.0`), `simple-dns`, and `z32`, plus strict BEP 42 bootstrap router
//! referral enforcement and security regression tests (malformed `put` panic immunity,
//! BEP 44 cross-key `target` slot-poisoning immunity, DNS trailing-byte / header-count DoS
//! rejection, and strict RFC 8032 Ed25519 enforcement).

use std::collections::BTreeMap;
use std::net::{SocketAddr, UdpSocket};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::{thread, time::Duration};

use bytes::Bytes;
use ck_core::crypto::z32_encode as ck_z32_encode;
use ck_dht::{
    bencode::{decode as ck_bdecode, encode as ck_bencode, BVal},
    btih_v2_to_dht_id, is_valid_bep42_node_id,
    pkarr::{
        bep44_signable_bytes, bep44_target_id, build_pubky_homeserver_dns, parse_dns_reply,
        PkarrKeypair, PkarrPublicKey, SignedPacket as CkSignedPacket, UpstreamSignedPacket,
    },
    CkDhtNode, DhtError, DhtPrivacyConfig,
};
use ed25519_dalek::{Signer as _, SigningKey};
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

fn fetch_write_token(sock: &UdpSocket, to: SocketAddr, target: [u8; 20]) -> Vec<u8> {
    let ga = bdict([
        ("id", BVal::bytes([0x99u8; 20])),
        ("target", BVal::bytes(target)),
    ]);
    let req = bdict([
        ("a", ga),
        ("q", BVal::str("get")),
        ("ro", BVal::Int(1)),
        ("t", BVal::bytes(*b"g1")),
        ("y", BVal::str("q")),
    ]);
    sock.send_to(&ck_bencode(&req), to).unwrap();
    let mut buf = [0u8; 4096];
    let (n, _) = sock.recv_from(&mut buf).unwrap();
    let g = ck_bdecode(&buf[..n]).unwrap();
    g.dict_get(b"r")
        .unwrap()
        .get_bytes(b"token")
        .unwrap()
        .to_vec()
}

fn krpc_put_forged(to: SocketAddr, pk: [u8; 32], seq: u64, dns: Vec<u8>) -> BVal {
    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let tok = fetch_write_token(&sock, to, bep44_target_id(&pk));
    let pa = bdict([
        ("id", BVal::bytes([0x99u8; 20])),
        ("k", BVal::bytes(pk)),
        ("seq", BVal::Int(seq as i64)),
        ("sig", BVal::bytes([0xAAu8; 64])),
        ("target", BVal::bytes(bep44_target_id(&pk))),
        ("token", BVal::Bytes(tok)),
        ("v", BVal::Bytes(dns)),
    ]);
    let msg = bdict([
        ("a", pa),
        ("q", BVal::str("put")),
        ("t", BVal::bytes(*b"p1")),
        ("y", BVal::str("q")),
    ]);
    sock.send_to(&ck_bencode(&msg), to).unwrap();
    let mut buf = [0u8; 4096];
    let (n, _) = sock.recv_from(&mut buf).unwrap();
    ck_bdecode(&buf[..n]).unwrap()
}

#[test]
fn upstream_mainline_and_pkarr_live_udp_wire_interop() {
    let lo: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let cfg = local_cfg(false);
    let cli_cfg = DhtPrivacyConfig {
        serve_dht: false,
        announce_peer: true,
        publish_pkarr: true,
        allow_private_addrs: true,
        strict_bep42_on_private: false,
    };
    let (ck1, ck2, cli) = (
        CkDhtNode::bind(lo, cfg).unwrap(),
        CkDhtNode::bind(lo, cfg).unwrap(),
        CkDhtNode::bind(lo, cli_cfg).unwrap(),
    );
    let (a1, a2) = (ck1.local_addr(), ck2.local_addr());
    assert_eq!(
        (ck2.bootstrap(&[a1]).unwrap(), ck1.bootstrap(&[a2]).unwrap()),
        (1, 1)
    );
    let up = UpstreamMainlineDht::builder()
        .bootstrap(&[a1.to_string(), a2.to_string()])
        .server_mode()
        .request_timeout(Duration::from_millis(600))
        .build()
        .unwrap();
    let up_addr = SocketAddr::from(([127, 0, 0, 1], up.info().local_addr().port()));
    let _ = up.find_node(*up.info().id());
    let all = [a1, a2, up_addr];

    let btih = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let ml_ih = MainlineId::from_bytes(btih_v2_to_dht_id(btih).unwrap()).unwrap();
    assert!(cli.announce_peer(btih, 44_556, &[a1, a2]).unwrap() >= 1);
    let up_peers: Vec<_> = up.get_peers(ml_ih).flatten().collect();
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

    let hs1_z32 = ck_z32_encode(
        &SigningKey::from_bytes(&[0x51u8; 32])
            .verifying_key()
            .to_bytes(),
    );
    let hs2_z32 = ck_z32_encode(
        &SigningKey::from_bytes(&[0x52u8; 32])
            .verifying_key()
            .to_bytes(),
    );

    // Upstream pkarr::SignedPacket -> mainline::Dht::put_mutable -> CkDhtNode::get_pkarr
    let seq1 = 1_797_773_400_000_000i64;
    let kp = PkarrKeypair::from_secret_key(&seed);
    let up_pkt1 = UpstreamSignedPacket::builder()
        .https(
            Name::new("_pubky").unwrap(),
            SVCB::new(0, Name::new(&hs1_z32).unwrap()),
            300,
        )
        .timestamp((seq1 as u64).into())
        .sign(&kp)
        .unwrap();
    let dns1 = up_pkt1.encoded_packet().to_vec();
    let item1 = UpstreamMutableItem::new(sk.clone(), &dns1, seq1, None);
    up.put_mutable(item1, None).unwrap();
    let rck = cli
        .get_pkarr(&pk_z32, &all)
        .unwrap()
        .expect("resolve upstream PKARR");
    assert_eq!((rck.timestamp_us, &rck.encoded_dns), (seq1 as u64, &dns1));
    assert_eq!(rck.homeserver_z32().as_deref(), Some(hs1_z32.as_str()));
    assert_eq!(
        DnsPacket::parse(&rck.encoded_dns).unwrap().answers[0]
            .name
            .to_string(),
        format!("_pubky.{pk_z32}")
    );

    // CkDhtNode::put_pkarr (built with upstream pkarr) -> directly stored on mainline 5.4.0 & ck-dht
    let seq2 = (seq1 as u64) + 5_000_000;
    let pkt2 = CkSignedPacket::build_homeserver(&sk, seq2, &hs2_z32, 600, false).unwrap();
    assert!(cli.put_pkarr(&pkt2, None, &all).unwrap() >= 3);
    let got_up = up
        .get_mutable(&pk32, None, None)
        .max_by_key(|m| m.seq())
        .unwrap();
    assert_eq!(
        (got_up.seq(), got_up.value()),
        (seq2 as i64, pkt2.encoded_dns.as_slice())
    );
    let up_pk = PkarrPublicKey::try_from(&pk32[..]).unwrap();
    let verified_up =
        UpstreamSignedPacket::from_relay_payload(&up_pk, &Bytes::from(pkt2.to_relay_payload()))
            .unwrap();
    assert_eq!(verified_up.timestamp().as_u64(), seq2);

    // Direct CkDhtNode -> mainline 5.4.0 server seed write and readback (only mainline in seed list)
    let seq3 = seq2 + 5_000_000;
    let pkt3 = CkSignedPacket::build_homeserver(&sk, seq3, &hs1_z32, 600, true).unwrap();
    assert!(cli.put_pkarr(&pkt3, None, &[up_addr]).unwrap() >= 1);
    let direct_up = cli
        .get_pkarr(&pk_z32, &[up_addr])
        .unwrap()
        .expect("direct readback from mainline 5.4.0");
    assert_eq!(direct_up.timestamp_us, seq3);
    assert_eq!(
        direct_up.homeserver_z32().as_deref(),
        Some(hs1_z32.as_str())
    );
    assert_eq!(
        up.get_mutable(&pk32, None, None)
            .max_by_key(|m| m.seq())
            .unwrap()
            .seq(),
        seq3 as i64
    );

    // Stale rollback rejected with KRPC 302 by both ck-dht and mainline 5.4.0 servers
    let stale_ck = CkSignedPacket::from_upstream(up_pkt1).unwrap();
    assert!(matches!(
        cli.put_pkarr(&stale_ck, None, &all),
        Err(DhtError::SequenceRollback { current, offered })
            if current == seq3 && offered == seq1 as u64
    ));
    let stale = UpstreamMutableItem::new(sk.clone(), &dns1, seq1, None);
    assert!(up.put_mutable(stale, None).is_err());
    assert_eq!(
        cli.get_pkarr(&pk_z32, &all).unwrap().unwrap().timestamp_us,
        seq3
    );

    // Forged signature rejected with KRPC 206
    let bad = krpc_put_forged(a1, pk32, seq3 + 10_000_000, pkarr_dns_wire("evil.example"));
    let code = bad.dict_get(b"e").unwrap().as_list().unwrap()[0].as_int();
    assert_eq!((bad.get_str(b"y"), code), (Some("e"), Some(206)));
    assert_eq!(
        cli.get_pkarr(&pk_z32, &all).unwrap().unwrap().timestamp_us,
        seq3
    );
    drop(up);
}

#[test]
fn malformed_put_missing_seq_or_sig_never_panics_node() {
    let lo: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let srv = CkDhtNode::bind(lo, local_cfg(false)).unwrap();
    let ro_cli = CkDhtNode::bind(
        lo,
        DhtPrivacyConfig {
            serve_dht: false,
            announce_peer: false,
            publish_pkarr: false,
            allow_private_addrs: true,
            strict_bep42_on_private: false,
        },
    )
    .unwrap();
    let (srv_addr, ro_addr) = (srv.local_addr(), ro_cli.local_addr());

    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    sock.set_read_timeout(Some(Duration::from_millis(500)))
        .unwrap();
    let pk = SigningKey::from_bytes(&[0x33u8; 32])
        .verifying_key()
        .to_bytes();
    let tok = fetch_write_token(&sock, srv_addr, bep44_target_id(&pk));
    let dns = pkarr_dns_wire("probe.example");

    let cases: [BVal; 3] = [
        // k present, seq omitted
        bdict([
            ("id", BVal::bytes([0x88u8; 20])),
            ("k", BVal::bytes(pk)),
            ("sig", BVal::bytes([0x11u8; 64])),
            ("target", BVal::bytes(bep44_target_id(&pk))),
            ("token", BVal::Bytes(tok.clone())),
            ("v", BVal::Bytes(dns.clone())),
        ]),
        // k present, sig omitted
        bdict([
            ("id", BVal::bytes([0x88u8; 20])),
            ("k", BVal::bytes(pk)),
            ("seq", BVal::Int(1)),
            ("target", BVal::bytes(bep44_target_id(&pk))),
            ("token", BVal::Bytes(tok.clone())),
            ("v", BVal::Bytes(dns.clone())),
        ]),
        // k present, both seq and sig omitted
        bdict([
            ("id", BVal::bytes([0x88u8; 20])),
            ("k", BVal::bytes(pk)),
            ("target", BVal::bytes(bep44_target_id(&pk))),
            ("token", BVal::Bytes(tok)),
            ("v", BVal::Bytes(dns)),
        ]),
    ];

    for (idx, args) in cases.into_iter().enumerate() {
        let msg = bdict([
            ("a", args),
            ("q", BVal::str("put")),
            ("t", BVal::Bytes(vec![b'm', idx as u8])),
            ("y", BVal::str("q")),
        ]);
        let wire = ck_bencode(&msg);

        // Server returns KRPC 203 cleanly without panicking.
        sock.send_to(&wire, srv_addr).unwrap();
        let mut buf = [0u8; 4096];
        let (n, _) = sock.recv_from(&mut buf).unwrap();
        let resp = ck_bdecode(&buf[..n]).unwrap();
        let code = resp.dict_get(b"e").unwrap().as_list().unwrap()[0].as_int();
        assert_eq!((resp.get_str(b"y"), code), (Some("e"), Some(203)));

        // Read-only client (serve_dht = false) drops inbound query cleanly without panicking.
        sock.send_to(&wire, ro_addr).unwrap();
    }

    // Both nodes remain alive and fully functional after all malformed puts.
    let ping = raw_rpc(
        srv_addr,
        &bdict([
            ("a", bdict([("id", BVal::bytes([0x77u8; 20]))])),
            ("q", BVal::str("ping")),
            ("t", BVal::bytes(*b"ok")),
            ("y", BVal::str("q")),
        ]),
    );
    assert_eq!(ping.get_str(b"y"), Some("r"));
    assert_eq!(ro_cli.bootstrap(&[srv_addr]).unwrap(), 1);
}

#[test]
fn cross_key_put_target_mismatch_cannot_poison_victim_slot() {
    let lo: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let srv = CkDhtNode::bind(lo, local_cfg(false)).unwrap();
    let cli = CkDhtNode::bind(lo, local_cfg(false)).unwrap();
    let srv_addr = srv.local_addr();

    let victim_sk = SigningKey::from_bytes(&[0x61u8; 32]);
    let victim_pk = victim_sk.verifying_key().to_bytes();
    let victim_z32 = ck_z32_encode(&victim_pk);
    let victim_target = bep44_target_id(&victim_pk);

    let attacker_sk = SigningKey::from_bytes(&[0x62u8; 32]);
    let attacker_pk = attacker_sk.verifying_key().to_bytes();
    let attacker_z32 = ck_z32_encode(&attacker_pk);

    let hs_v1 = ck_z32_encode(
        &SigningKey::from_bytes(&[0x71u8; 32])
            .verifying_key()
            .to_bytes(),
    );
    let hs_v2 = ck_z32_encode(
        &SigningKey::from_bytes(&[0x72u8; 32])
            .verifying_key()
            .to_bytes(),
    );
    let hs_evil = ck_z32_encode(
        &SigningKey::from_bytes(&[0x73u8; 32])
            .verifying_key()
            .to_bytes(),
    );

    let seq1 = 1_797_773_500_000_000u64;
    let pkt_v1 = CkSignedPacket::build_homeserver(&victim_sk, seq1, &hs_v1, 600, false).unwrap();
    assert_eq!(cli.put_pkarr(&pkt_v1, None, &[srv_addr]).unwrap(), 1);

    // Attacker signs garbage with attacker_sk at seq = i64::MAX under target = SHA1(victim_pk).
    let attacker_dns = build_pubky_homeserver_dns(&attacker_z32, &hs_evil, 600, false).unwrap();
    let poison_seq = i64::MAX as u64;
    let poison_sig = attacker_sk
        .sign(&bep44_signable_bytes(poison_seq, &attacker_dns))
        .to_bytes();

    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let tok = fetch_write_token(&sock, srv_addr, victim_target);

    let poison_req = bdict([
        (
            "a",
            bdict([
                ("id", BVal::bytes([0x99u8; 20])),
                ("k", BVal::bytes(attacker_pk)),
                ("seq", BVal::Int(i64::MAX)),
                ("sig", BVal::bytes(poison_sig)),
                ("target", BVal::bytes(victim_target)),
                ("token", BVal::Bytes(tok.clone())),
                ("v", BVal::Bytes(attacker_dns.clone())),
            ]),
        ),
        ("q", BVal::str("put")),
        ("t", BVal::bytes(*b"x1")),
        ("y", BVal::str("q")),
    ]);
    sock.send_to(&ck_bencode(&poison_req), srv_addr).unwrap();
    let mut buf = [0u8; 4096];
    let (n, _) = sock.recv_from(&mut buf).unwrap();
    let resp = ck_bdecode(&buf[..n]).unwrap();
    let code = resp.dict_get(b"e").unwrap().as_list().unwrap()[0].as_int();
    assert_eq!((resp.get_str(b"y"), code), (Some("e"), Some(203)));

    // Non-empty salt on put is also rejected fail-closed with KRPC 203.
    let salted_req = bdict([
        (
            "a",
            bdict([
                ("id", BVal::bytes([0x99u8; 20])),
                ("k", BVal::bytes(attacker_pk)),
                ("salt", BVal::str("evil")),
                ("seq", BVal::Int(1)),
                ("sig", BVal::bytes(poison_sig)),
                ("token", BVal::Bytes(tok)),
                ("v", BVal::Bytes(attacker_dns)),
            ]),
        ),
        ("q", BVal::str("put")),
        ("t", BVal::bytes(*b"x2")),
        ("y", BVal::str("q")),
    ]);
    sock.send_to(&ck_bencode(&salted_req), srv_addr).unwrap();
    let (n, _) = sock.recv_from(&mut buf).unwrap();
    let resp_salt = ck_bdecode(&buf[..n]).unwrap();
    let salt_code = resp_salt.dict_get(b"e").unwrap().as_list().unwrap()[0].as_int();
    assert_eq!((resp_salt.get_str(b"y"), salt_code), (Some("e"), Some(203)));

    // Victim's record is completely intact and victim can still publish seq1 + 1 cleanly.
    let got_v1 = cli.get_pkarr(&victim_z32, &[srv_addr]).unwrap().unwrap();
    assert_eq!(got_v1.timestamp_us, seq1);
    assert_eq!(got_v1.homeserver_z32().as_deref(), Some(hs_v1.as_str()));

    let pkt_v2 =
        CkSignedPacket::build_homeserver(&victim_sk, seq1 + 1, &hs_v2, 600, false).unwrap();
    assert_eq!(cli.put_pkarr(&pkt_v2, Some(seq1), &[srv_addr]).unwrap(), 1);
    let got_v2 = cli.get_pkarr(&victim_z32, &[srv_addr]).unwrap().unwrap();
    assert_eq!(got_v2.timestamp_us, seq1 + 1);
    assert_eq!(got_v2.homeserver_z32().as_deref(), Some(hs_v2.as_str()));
}

#[test]
fn pkarr_dns_trailing_bytes_dos_counts_and_small_order_ed25519_rejected() {
    let sk = SigningKey::from_bytes(&[0x44u8; 32]);
    let pk_z32 = ck_z32_encode(&sk.verifying_key().to_bytes());
    let hs_z32 = ck_z32_encode(
        &SigningKey::from_bytes(&[0x45u8; 32])
            .verifying_key()
            .to_bytes(),
    );

    let valid_dns = build_pubky_homeserver_dns(&pk_z32, &hs_z32, 600, false).unwrap();
    assert_eq!(
        parse_dns_reply(&valid_dns)
            .unwrap()
            .homeserver_z32(Some(&pk_z32))
            .as_deref(),
        Some(hs_z32.as_str())
    );

    // Trailing unparsed bytes rejected even though simple-dns::Packet::parse accepts them.
    let mut with_trailing = valid_dns.clone();
    with_trailing.push(0x42);
    assert!(DnsPacket::parse(&with_trailing).is_ok());
    assert!(parse_dns_reply(&with_trailing).is_err());
    assert!(CkSignedPacket::sign_dns(&sk, 100, with_trailing).is_err());

    // QR == 0 (DNS query) rejected even if validly signed.
    let mut query_pkt = valid_dns.clone();
    query_pkt[2] &= 0x7F;
    assert!(parse_dns_reply(&query_pkt).is_err());
    assert!(CkSignedPacket::sign_dns(&sk, 100, query_pkt).is_err());

    // Untrusted header count amplification (QDCOUNT / ANCOUNT = 65535) rejected before allocation.
    assert!(parse_dns_reply(&[0, 0, 0x84, 0, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0]).is_err());
    assert!(parse_dns_reply(&[0, 0, 0x84, 0, 0, 0, 0xFF, 0xFF, 0, 0, 0, 0]).is_err());

    // Small-order RFC 8032 Ed25519 identity point (A = R = identity, S = 0) rejected strictly.
    let mut small_order_pk = [0u8; 32];
    small_order_pk[0] = 1;
    let mut small_order_sig = [0u8; 64];
    small_order_sig[0] = 1;
    let mut relay = Vec::with_capacity(72 + valid_dns.len());
    relay.extend_from_slice(&small_order_sig);
    relay.extend_from_slice(&1u64.to_be_bytes());
    relay.extend_from_slice(&valid_dns);
    assert!(CkSignedPacket::from_relay_payload(&small_order_pk, &relay).is_err());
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
