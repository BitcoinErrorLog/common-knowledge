// SPDX-License-Identifier: Apache-2.0

//! Live zero-mock UDP loopback wire-interop smoke tests between `ck-dht` and independent
//! clean-room upstream `pubky/pkarr` (`SignedPacket` / BEP 44) and `pubky/mainline` KRPC codecs.

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::time::Duration;

use ck_core::crypto::z32_encode;
use ck_dht::bencode::{decode, encode, BVal};
use ck_dht::pkarr::{
    bep44_target_id, build_pubky_homeserver_dns, SignedPacket, DNS_CLASS_IN, DNS_TYPE_HTTPS,
};
use ck_dht::{btih_v2_to_dht_id, CkDhtNode, DhtError, DhtPrivacyConfig};
use ed25519_dalek::{Signer as _, SigningKey};
use sha1::{Digest as _, Sha1};

fn upstream_pkarr_dns_https(owner_z32: &str, hs_z32: &str, ttl: u32) -> Vec<u8> {
    fn labels(name: &str, out: &mut Vec<u8>) {
        for l in name.split('.') {
            out.push(l.len() as u8);
            out.extend_from_slice(l.as_bytes());
        }
        out.push(0);
    }
    let mut pkt = vec![0, 0, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0];
    labels(&format!("_pubky.{owner_z32}"), &mut pkt);
    pkt.extend_from_slice(&DNS_TYPE_HTTPS.to_be_bytes());
    pkt.extend_from_slice(&DNS_CLASS_IN.to_be_bytes());
    pkt.extend_from_slice(&ttl.to_be_bytes());
    let mut rdata = vec![0, 0];
    labels(hs_z32, &mut rdata);
    pkt.extend_from_slice(&(rdata.len() as u16).to_be_bytes());
    pkt.extend_from_slice(&rdata);
    pkt
}

fn upstream_pkarr_build_wire(sk: &SigningKey, ts: u64, hs: &str) -> (Vec<u8>, Vec<u8>, [u8; 64]) {
    let pk = sk.verifying_key().to_bytes();
    let dns = upstream_pkarr_dns_https(&z32_encode(&pk), hs, 3600);
    let mut signable = format!("3:seqi{ts}e1:v{}:", dns.len()).into_bytes();
    signable.extend_from_slice(&dns);
    let sig = sk.sign(&signable).to_bytes();
    let mut wire = Vec::with_capacity(104 + dns.len());
    wire.extend_from_slice(&pk);
    wire.extend_from_slice(&sig);
    wire.extend_from_slice(&ts.to_be_bytes());
    wire.extend_from_slice(&dns);
    (wire, dns, sig)
}

fn krpc(
    sock: &UdpSocket,
    target: SocketAddr,
    tx: &[u8],
    q: &str,
    args: BTreeMap<Vec<u8>, BVal>,
    ro: bool,
) -> BTreeMap<Vec<u8>, BVal> {
    let mut msg = BTreeMap::from([
        (b"t".to_vec(), BVal::bytes(tx)),
        (b"y".to_vec(), BVal::bytes(b"q")),
        (b"q".to_vec(), BVal::bytes(q.as_bytes())),
        (b"a".to_vec(), BVal::Dict(args)),
    ]);
    if ro {
        msg.insert(b"ro".to_vec(), BVal::Int(1));
    }
    sock.send_to(&encode(&BVal::Dict(msg)), target).unwrap();
    let mut buf = [0u8; 2048];
    let (n, from) = sock.recv_from(&mut buf).unwrap();
    assert_eq!(from, target);
    let BVal::Dict(resp) = decode(&buf[..n]).unwrap() else {
        panic!("dict expected")
    };
    assert_eq!(resp.get(b"t".as_slice()), Some(&BVal::bytes(tx)));
    resp
}

fn r_dict(resp: &BTreeMap<Vec<u8>, BVal>) -> &BTreeMap<Vec<u8>, BVal> {
    let BVal::Dict(d) = resp.get(b"r".as_slice()).unwrap() else {
        panic!("r dict expected")
    };
    d
}

fn bind_local(en: bool) -> CkDhtNode {
    CkDhtNode::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        DhtPrivacyConfig::local_testnet(en, en, en),
    )
    .unwrap()
}

#[test]
fn upstream_mainline_bep5_btih_v2_and_bep44_pkarr_udp_wire_interop() {
    let node = bind_local(true);
    let target = node.local_addr();
    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let cid = [0x5Au8; 20];

    // 1. Raw mainline KRPC ping + BEP 43 ro=1
    let ping_r = krpc(
        &sock,
        target,
        b"p1",
        "ping",
        BTreeMap::from([(b"id".to_vec(), BVal::bytes(cid))]),
        true,
    );
    assert_eq!(ping_r.get(b"y".as_slice()), Some(&BVal::bytes(b"r")));
    assert!(node.ro_queries_seen() >= 1);

    // 2. Raw mainline BEP 5 get_peers -> token -> announce_peer -> get_peers on btih_v2[0..20]
    let ih20 = btih_v2_to_dht_id(&"a5".repeat(32)).unwrap();
    let gp1 = krpc(
        &sock,
        target,
        b"g1",
        "get_peers",
        BTreeMap::from([
            (b"id".to_vec(), BVal::bytes(cid)),
            (b"info_hash".to_vec(), BVal::bytes(ih20)),
            (b"want".to_vec(), BVal::List(vec![BVal::bytes(b"n4")])),
        ]),
        false,
    );
    let BVal::Bytes(tok) = r_dict(&gp1).get(b"token".as_slice()).unwrap() else {
        panic!("token")
    };
    assert!(!tok.is_empty());

    let port: u16 = 51413;
    let ann = krpc(
        &sock,
        target,
        b"a1",
        "announce_peer",
        BTreeMap::from([
            (b"id".to_vec(), BVal::bytes(cid)),
            (b"info_hash".to_vec(), BVal::bytes(ih20)),
            (b"implied_port".to_vec(), BVal::Int(0)),
            (b"port".to_vec(), BVal::Int(i64::from(port))),
            (b"token".to_vec(), BVal::Bytes(tok.clone())),
        ]),
        false,
    );
    assert_eq!(ann.get(b"y".as_slice()), Some(&BVal::bytes(b"r")));

    let gp2 = krpc(
        &sock,
        target,
        b"g2",
        "get_peers",
        BTreeMap::from([
            (b"id".to_vec(), BVal::bytes(cid)),
            (b"info_hash".to_vec(), BVal::bytes(ih20)),
        ]),
        false,
    );
    let BVal::List(vals) = r_dict(&gp2).get(b"values".as_slice()).unwrap() else {
        panic!("values")
    };
    assert!(vals.contains(&BVal::bytes([
        127u8,
        0,
        0,
        1,
        (port >> 8) as u8,
        port as u8
    ])));

    // 3. Upstream pubky/pkarr SignedPacket BEP 44 put/get + CAS + rollback 302 + forged-sig rejection
    let owner_sk = SigningKey::from_bytes(&[0x31u8; 32]);
    let owner_pk = owner_sk.verifying_key().to_bytes();
    let owner_z32 = z32_encode(&owner_pk);
    let hs1 = z32_encode(
        &SigningKey::from_bytes(&[0x61u8; 32])
            .verifying_key()
            .to_bytes(),
    );
    let hs2 = z32_encode(
        &SigningKey::from_bytes(&[0x62u8; 32])
            .verifying_key()
            .to_bytes(),
    );
    let (ts1, ts2) = (1_766_188_800_000_000u64, 1_766_188_805_000_000u64);

    let (wire1, dns1, sig1) = upstream_pkarr_build_wire(&owner_sk, ts1, &hs1);
    assert_eq!(
        SignedPacket::from_bytes(&wire1)
            .unwrap()
            .homeserver_z32()
            .as_deref(),
        Some(hs1.as_str())
    );
    assert_eq!(
        SignedPacket::from_relay_payload(&owner_pk, &wire1[32..])
            .unwrap()
            .to_bytes(),
        wire1
    );

    let target_id: [u8; 20] = Sha1::digest(owner_pk).into();
    assert_eq!(target_id, bep44_target_id(&owner_pk));

    let g_tok = krpc(
        &sock,
        target,
        b"m0",
        "get",
        BTreeMap::from([
            (b"id".to_vec(), BVal::bytes(cid)),
            (b"target".to_vec(), BVal::bytes(target_id)),
        ]),
        false,
    );
    let BVal::Bytes(bep44_tok) = r_dict(&g_tok).get(b"token".as_slice()).unwrap() else {
        panic!("tok")
    };

    let mk_put = |seq: u64, sig: [u8; 64], v: Vec<u8>, cas: Option<u64>| {
        let mut a = BTreeMap::from([
            (b"id".to_vec(), BVal::bytes(cid)),
            (b"k".to_vec(), BVal::bytes(owner_pk)),
            (b"seq".to_vec(), BVal::Int(seq as i64)),
            (b"sig".to_vec(), BVal::bytes(sig)),
            (b"token".to_vec(), BVal::Bytes(bep44_tok.clone())),
            (b"v".to_vec(), BVal::Bytes(v)),
        ]);
        if let Some(c) = cas {
            a.insert(b"cas".to_vec(), BVal::Int(c as i64));
        }
        a
    };
    assert_eq!(
        krpc(
            &sock,
            target,
            b"p4",
            "put",
            mk_put(ts1, sig1, dns1.clone(), None),
            false
        )
        .get(b"y".as_slice()),
        Some(&BVal::bytes(b"r"))
    );
    let g1 = krpc(
        &sock,
        target,
        b"m1",
        "get",
        BTreeMap::from([
            (b"id".to_vec(), BVal::bytes(cid)),
            (b"target".to_vec(), BVal::bytes(target_id)),
        ]),
        false,
    );
    assert_eq!(
        r_dict(&g1).get(b"seq".as_slice()),
        Some(&BVal::Int(ts1 as i64))
    );
    assert_eq!(
        r_dict(&g1).get(b"v".as_slice()),
        Some(&BVal::Bytes(dns1.clone()))
    );
    assert_eq!(r_dict(&g1).get(b"sig".as_slice()), Some(&BVal::bytes(sig1)));

    let (_w2, dns2, sig2) = upstream_pkarr_build_wire(&owner_sk, ts2, &hs2);
    assert_eq!(
        krpc(
            &sock,
            target,
            b"p5",
            "put",
            mk_put(ts2, sig2, dns2, Some(ts1)),
            false
        )
        .get(b"y".as_slice()),
        Some(&BVal::bytes(b"r"))
    );

    let rb = krpc(
        &sock,
        target,
        b"p6",
        "put",
        mk_put(ts1, sig1, dns1, None),
        false,
    );
    assert_eq!(rb.get(b"y".as_slice()), Some(&BVal::bytes(b"e")));
    let BVal::List(el) = rb.get(b"e".as_slice()).unwrap() else {
        panic!("err list")
    };
    assert_eq!(el.first(), Some(&BVal::Int(302)));

    let mut forged_sig = sig2;
    forged_sig[0] ^= 0xFF;
    let forged = krpc(
        &sock,
        target,
        b"p7",
        "put",
        mk_put(
            ts2 + 10,
            forged_sig,
            build_pubky_homeserver_dns(&owner_z32, &hs2, 3600, false).unwrap(),
            None,
        ),
        false,
    );
    assert_eq!(forged.get(b"y".as_slice()), Some(&BVal::bytes(b"e")));

    let resolved = bind_local(false)
        .get_pkarr(&owner_z32, &[target])
        .unwrap()
        .unwrap();
    assert_eq!(resolved.homeserver_z32().as_deref(), Some(hs2.as_str()));
    assert_eq!(resolved.timestamp_us, ts2);
}

#[test]
fn three_node_local_testnet_dht_bootstrap_pkarr_and_btih_v2_roundtrip() {
    let (mut n1, mut n2, mut n3) = (bind_local(true), bind_local(true), bind_local(true));
    assert!(n2.bootstrap(&[n1.local_addr()]).unwrap() >= 1);
    assert!(n3.bootstrap(&[n1.local_addr(), n2.local_addr()]).unwrap() >= 2);
    assert!(n1.bootstrap(&[n2.local_addr(), n3.local_addr()]).unwrap() >= 2);

    let sk = SigningKey::from_bytes(&[0x77u8; 32]);
    let owner_z32 = z32_encode(&sk.verifying_key().to_bytes());
    let hs_z32 = z32_encode(
        &SigningKey::from_bytes(&[0x78u8; 32])
            .verifying_key()
            .to_bytes(),
    );
    let dns = build_pubky_homeserver_dns(&owner_z32, &hs_z32, 3600, true).unwrap();
    let pkt = SignedPacket::sign_dns(&sk, 1_780_000_000_000_000, dns.clone()).unwrap();
    assert!(
        n1.put_pkarr(&pkt, None, &[n2.local_addr(), n3.local_addr()])
            .unwrap()
            >= 1
    );
    assert_eq!(
        n3.get_pkarr(&owner_z32, &[n1.local_addr(), n2.local_addr()])
            .unwrap()
            .unwrap()
            .homeserver_z32()
            .as_deref(),
        Some(hs_z32.as_str())
    );

    let btih = "b7".repeat(32);
    assert!(
        n2.announce_peer(&btih, 52020, &[n1.local_addr(), n3.local_addr()])
            .unwrap()
            >= 1
    );
    assert!(n3
        .get_peers(&btih, &[n1.local_addr(), n2.local_addr()])
        .unwrap()
        .iter()
        .any(|p| p.port() == 52020));

    let stale = SignedPacket::sign_dns(&sk, 1_779_999_999_000_000, dns).unwrap();
    let err = n1.put_pkarr(&stale, None, &[n2.local_addr(), n3.local_addr()]);
    assert!(matches!(
        err,
        Err(DhtError::KrpcError { code: 302, .. }) | Err(DhtError::SequenceRollback { .. })
    ));

    let _ = (n1.shutdown(), n2.shutdown(), n3.shutdown());
}
