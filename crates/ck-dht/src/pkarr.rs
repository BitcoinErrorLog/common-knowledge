// SPDX-License-Identifier: Apache-2.0

//! BEP 44 PKARR signed DNS packets (`_pubky.<z32>`), strict RFC 8032 verification,
//! TTL clamping, bounded LRU last-known-good cache, monotonic sequencing, and `2 req/s` relay pacing.

use std::collections::{HashMap, HashSet, VecDeque};

use ck_core::crypto::{ed25519_verify_strict, z32_decode, z32_encode};
use ck_core::paths::is_valid_pubky_id;
use ed25519_dalek::{Signer as _, SigningKey};
use sha1::{Digest as _, Sha1};

use crate::DhtError;

pub const MAX_DNS_PACKET_BYTES: usize = 1_000;
pub const MAX_UDP_MUTABLE_VALUE_BYTES: usize = 16_384;
pub const SIGNED_PACKET_MAX_BYTES: usize = 1_104;
pub const RELAY_PAYLOAD_MAX_BYTES: usize = 1_072;
pub const DEFAULT_MIN_TTL: u32 = 300;
pub const DEFAULT_MAX_TTL: u32 = 86_400;
pub const DEFAULT_PUBKY_TTL: u32 = 3_600;
pub const DEFAULT_CACHE_SIZE: usize = 1_000;
pub const DEFAULT_RELAY_RATE_LIMIT_RPS: u32 = 2;
pub const DNS_CLASS_IN: u16 = 1;
pub const DNS_TYPE_SVCB: u16 = 64;
pub const DNS_TYPE_HTTPS: u16 = 65;

fn de(m: &str) -> DhtError {
    DhtError::Dns(m.into())
}
fn ae(m: &str) -> DhtError {
    DhtError::InvalidArg(m.into())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DnsAnswer {
    pub name: String,
    pub rtype: u16,
    pub rclass: u16,
    pub ttl: u32,
    pub rdata: Vec<u8>,
    pub rdata_offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedDnsReply {
    pub answers: Vec<DnsAnswer>,
    raw_msg: Vec<u8>,
}

impl ParsedDnsReply {
    pub fn clamped_ttl(&self, min_t: u32, max_t: u32) -> u32 {
        self.answers
            .iter()
            .map(|a| a.ttl)
            .min()
            .unwrap_or(min_t)
            .clamp(min_t, max_t)
    }

    /// Extract the first `_pubky` `IN` `HTTPS`/`SVCB` homeserver target matching `owner_z32` (when given),
    /// resolving compression pointers against the full DNS message buffer.
    pub fn homeserver_z32(&self, owner_z32: Option<&str>) -> Option<String> {
        let expected_owner = owner_z32.map(|o| format!("_pubky.{o}"));
        for a in &self.answers {
            let name_ok = match expected_owner.as_deref() {
                Some(exp) => a.name == exp,
                None => a.name == "_pubky" || a.name.starts_with("_pubky."),
            };
            if !name_ok
                || a.rclass != DNS_CLASS_IN
                || !matches!(a.rtype, DNS_TYPE_HTTPS | DNS_TYPE_SVCB)
                || a.rdata.len() < 3
            {
                continue;
            }
            let rdata_end = a.rdata_offset.checked_add(a.rdata.len())?;
            if rdata_end > self.raw_msg.len() {
                continue;
            }
            let mut pos = a.rdata_offset + 2;
            if let Ok(tgt) = read_name(&self.raw_msg, &mut pos) {
                if pos > rdata_end {
                    continue;
                }
                let c = tgt.strip_prefix("_pubky.").unwrap_or(&tgt);
                if is_valid_pubky_id(c) {
                    return Some(c.to_owned());
                }
            }
        }
        None
    }
}

fn push_name(name: &str, out: &mut Vec<u8>) -> Result<(), DhtError> {
    let t = name.trim_end_matches('.');
    if !t.is_empty() {
        for lbl in t.split('.') {
            if lbl.is_empty() || lbl.len() > 63 || !lbl.is_ascii() {
                return Err(de("bad DNS label"));
            }
            out.push(lbl.len() as u8);
            out.extend_from_slice(lbl.as_bytes());
        }
    }
    out.push(0);
    Ok(())
}

fn read_name(p: &[u8], pos: &mut usize) -> Result<String, DhtError> {
    let (mut ls, mut cur, mut jmp, mut seen, mut tot) =
        (Vec::new(), *pos, false, HashSet::new(), 0);
    loop {
        let &b = p.get(cur).ok_or_else(|| de("EOF name"))?;
        if b == 0 {
            if !jmp {
                *pos = cur + 1;
            }
            break;
        }
        if (b & 0xC0) == 0xC0 {
            let &b2 = p.get(cur + 1).ok_or_else(|| de("EOF ptr"))?;
            let ptr = (((b & 0x3F) as usize) << 8) | (b2 as usize);
            if ptr >= p.len() || !seen.insert(ptr) {
                return Err(de("bad DNS ptr"));
            }
            if !jmp {
                *pos = cur + 2;
                jmp = true;
            }
            cur = ptr;
            continue;
        }
        if (b & 0xC0) != 0 {
            return Err(de("bad label"));
        }
        let end = cur + 1 + b as usize;
        let s = std::str::from_utf8(p.get(cur + 1..end).ok_or_else(|| de("EOF lbl"))?)
            .map_err(|_| de("UTF-8"))?;
        tot += b as usize + 1;
        if tot > 255 {
            return Err(de("name > 255"));
        }
        ls.push(s.to_ascii_lowercase());
        cur = end;
    }
    Ok(ls.join("."))
}

pub fn build_pubky_homeserver_dns(
    user: &str,
    hs: &str,
    ttl: u32,
    svcb: bool,
) -> Result<Vec<u8>, DhtError> {
    if !is_valid_pubky_id(user) || !is_valid_pubky_id(hs) {
        return Err(ae("bad z32 pubkey"));
    }
    let mut pkt = vec![0, 0, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0];
    push_name(&format!("_pubky.{user}"), &mut pkt)?;
    let rt = if svcb { DNS_TYPE_SVCB } else { DNS_TYPE_HTTPS };
    pkt.extend_from_slice(&rt.to_be_bytes());
    pkt.extend_from_slice(&DNS_CLASS_IN.to_be_bytes());
    pkt.extend_from_slice(&ttl.to_be_bytes());
    let mut rdata = vec![0, 0];
    push_name(hs, &mut rdata)?;
    pkt.extend_from_slice(&(rdata.len() as u16).to_be_bytes());
    pkt.extend_from_slice(&rdata);
    (pkt.len() <= MAX_DNS_PACKET_BYTES)
        .then_some(pkt)
        .ok_or_else(|| de("DNS > 1000 B"))
}

pub fn parse_dns_reply(b: &[u8]) -> Result<ParsedDnsReply, DhtError> {
    if !(12..=MAX_DNS_PACKET_BYTES).contains(&b.len()) || (b[2] & 0x80) == 0 {
        return Err(de("bad DNS header"));
    }
    let u16be = |i| u16::from_be_bytes([b[i], b[i + 1]]) as usize;
    let (qd, an, ns, ar, mut pos) = (u16be(4), u16be(6), u16be(8), u16be(10), 12);
    for _ in 0..qd {
        read_name(b, &mut pos)?;
        pos += 4;
        if pos > b.len() {
            return Err(de("EOF qd"));
        }
    }
    let mut answers = Vec::with_capacity(an.min(64));
    for idx in 0..(an + ns + ar) {
        let name = read_name(b, &mut pos)?;
        if pos + 10 > b.len() {
            return Err(de("EOF rr"));
        }
        let (rtype, rclass, rdlen) = (u16be(pos) as u16, u16be(pos + 2) as u16, u16be(pos + 8));
        let ttl = u32::from_be_bytes(b[pos + 4..pos + 8].try_into().unwrap());
        pos += 10;
        let rdata_offset = pos;
        if pos + rdlen > b.len() {
            return Err(de("EOF rdata"));
        }
        let rdata = b[pos..pos + rdlen].to_vec();
        pos += rdlen;
        if idx < an {
            answers.push(DnsAnswer {
                name,
                rtype,
                rclass,
                ttl,
                rdata,
                rdata_offset,
            });
        }
    }
    (pos == b.len())
        .then(|| ParsedDnsReply {
            answers,
            raw_msg: b.to_vec(),
        })
        .ok_or_else(|| de("trailing DNS"))
}

pub fn bep44_signable_bytes(seq: u64, v: &[u8]) -> Vec<u8> {
    [format!("3:seqi{seq}e1:v{}:", v.len()).as_bytes(), v].concat()
}
pub fn bep44_target_id(pk: &[u8; 32]) -> [u8; 20] {
    Sha1::digest(pk).into()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MutableItem {
    pub public_key: [u8; 32],
    pub signature: [u8; 64],
    pub seq: u64,
    pub value: Vec<u8>,
}

impl MutableItem {
    pub fn sign(sk: &SigningKey, seq: u64, value: Vec<u8>) -> Result<Self, DhtError> {
        if value.len() > MAX_DNS_PACKET_BYTES {
            return Err(ae("v > 1000 B"));
        }
        let sig = sk.sign(&bep44_signable_bytes(seq, &value)).to_bytes();
        let it = Self {
            public_key: sk.verifying_key().to_bytes(),
            signature: sig,
            seq,
            value,
        };
        it.verify_signature()?;
        Ok(it)
    }
    pub fn target_id(&self) -> [u8; 20] {
        bep44_target_id(&self.public_key)
    }
    pub fn verify_ed25519_only(&self) -> Result<(), DhtError> {
        if self.value.len() > MAX_UDP_MUTABLE_VALUE_BYTES {
            return Err(ae("v exceeds safe UDP cap"));
        }
        let pre = bep44_signable_bytes(self.seq, &self.value);
        ed25519_verify_strict(&self.public_key, &self.signature, &pre)
            .map_err(|e| DhtError::Crypto(e.0))
    }
    pub fn verify_signature(&self) -> Result<(), DhtError> {
        self.verify_ed25519_only()?;
        if self.value.len() > MAX_DNS_PACKET_BYTES {
            return Err(ae("v > 1000 B"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedPacket {
    pub public_key: [u8; 32],
    pub signature: [u8; 64],
    pub timestamp_us: u64,
    pub encoded_dns: Vec<u8>,
    parsed: ParsedDnsReply,
}

impl SignedPacket {
    pub fn sign_dns(sk: &SigningKey, ts: u64, dns: Vec<u8>) -> Result<Self, DhtError> {
        Self::from_mutable_item(&MutableItem::sign(sk, ts, dns)?)
    }
    pub fn from_relay_payload(pk: &[u8; 32], p: &[u8]) -> Result<Self, DhtError> {
        if !(72..=RELAY_PAYLOAD_MAX_BYTES).contains(&p.len()) {
            return Err(ae("bad relay len"));
        }
        Self::from_mutable_item(&MutableItem {
            public_key: *pk,
            signature: p[0..64].try_into().unwrap(),
            seq: u64::from_be_bytes(p[64..72].try_into().unwrap()),
            value: p[72..].to_vec(),
        })
    }
    pub fn from_bytes(b: &[u8]) -> Result<Self, DhtError> {
        if !(104..=SIGNED_PACKET_MAX_BYTES).contains(&b.len()) {
            return Err(ae("bad pkt len"));
        }
        Self::from_relay_payload(&b[0..32].try_into().unwrap(), &b[32..])
    }
    pub fn from_mutable_item(it: &MutableItem) -> Result<Self, DhtError> {
        it.verify_signature()?;
        let parsed = parse_dns_reply(&it.value)?;
        Ok(Self {
            public_key: it.public_key,
            signature: it.signature,
            timestamp_us: it.seq,
            encoded_dns: it.value.clone(),
            parsed,
        })
    }
    pub fn to_mutable_item(&self) -> MutableItem {
        MutableItem {
            public_key: self.public_key,
            signature: self.signature,
            seq: self.timestamp_us,
            value: self.encoded_dns.clone(),
        }
    }
    pub fn to_relay_payload(&self) -> Vec<u8> {
        [
            &self.signature[..],
            &self.timestamp_us.to_be_bytes(),
            &self.encoded_dns,
        ]
        .concat()
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        [&self.public_key[..], &self.to_relay_payload()].concat()
    }
    pub fn public_key_z32(&self) -> String {
        z32_encode(&self.public_key)
    }
    pub fn ttl(&self, min_t: u32, max_t: u32) -> u32 {
        self.parsed.clamped_ttl(min_t, max_t)
    }
    pub fn homeserver_z32(&self) -> Option<String> {
        self.parsed.homeserver_z32(Some(&self.public_key_z32()))
    }
    pub fn more_recent_than(&self, o: &Self) -> bool {
        (self.timestamp_us, self.encoded_dns.as_slice())
            > (o.timestamp_us, o.encoded_dns.as_slice())
    }
}

pub fn next_monotonic_seq(
    now_us: u64,
    obs: Option<u64>,
    pers: Option<u64>,
) -> Result<u64, DhtError> {
    let mut floor = now_us;
    for p in [obs, pers].into_iter().flatten() {
        floor = floor.max(p.checked_add(1).ok_or_else(|| ae("seq overflow"))?);
    }
    Ok(floor)
}

pub fn resolve_most_recent_items(
    pk: &[u8; 32],
    items: &[MutableItem],
) -> Result<Option<SignedPacket>, DhtError> {
    let (mut hi_sig, mut hi_inv, mut best): (Option<u64>, Option<u64>, Option<SignedPacket>) =
        (None, None, None);
    for it in items {
        // Verify Ed25519 BEFORE checking <= 1000 B / DNS validity so an author-signed oversized
        // higher-seq item advances `hi_inv` and invalidates older stale packets fail-closed.
        if &it.public_key != pk || it.verify_ed25519_only().is_err() {
            continue;
        }
        hi_sig = Some(hi_sig.map_or(it.seq, |c| c.max(it.seq)));
        if it.value.len() > MAX_DNS_PACKET_BYTES {
            hi_inv = Some(hi_inv.map_or(it.seq, |c| c.max(it.seq)));
            continue;
        }
        match SignedPacket::from_mutable_item(it) {
            Ok(p) if best.as_ref().is_none_or(|b| p.more_recent_than(b)) => best = Some(p),
            Ok(_) => {}
            Err(_) => hi_inv = Some(hi_inv.map_or(it.seq, |c| c.max(it.seq))),
        }
    }
    if let (Some(hs), Some(hi)) = (hi_sig, hi_inv) {
        if hi == hs && best.as_ref().is_none_or(|b| b.timestamp_us < hs) {
            return Err(DhtError::InvalidSignedPacket { seq: hs });
        }
    }
    Ok(best)
}

/// Bounded LRU last-known-good PKARR cache honoring clamped RR TTLs (`[300, 86_400]`).
/// `InvalidSignedPacket` errors NEVER clobber or delete an existing cached entry.
#[derive(Debug, Clone)]
pub struct PkarrLruCache {
    capacity: usize,
    entries: HashMap<[u8; 32], (SignedPacket, u64, u32)>,
    order: VecDeque<[u8; 32]>,
}

impl PkarrLruCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get_fresh(&mut self, pk: &[u8; 32], now_ms: u64) -> Option<SignedPacket> {
        let (pkt, cached_at, ttl) = self.entries.get(pk)?.clone();
        (now_ms.saturating_sub(cached_at) < u64::from(ttl) * 1_000).then(|| {
            crate::lru_touch(&mut self.order, *pk);
            pkt
        })
    }

    pub fn peek_last_known_good(&self, pk: &[u8; 32]) -> Option<&SignedPacket> {
        self.entries.get(pk).map(|(p, _, _)| p)
    }

    pub fn put(&mut self, pkt: SignedPacket, now_ms: u64) {
        let pk = pkt.public_key;
        if let Some((cur, _, _)) = self.entries.get(&pk) {
            if cur.more_recent_than(&pkt) {
                return;
            }
        }
        let ttl = pkt.ttl(DEFAULT_MIN_TTL, DEFAULT_MAX_TTL);
        if !self.entries.contains_key(&pk) && self.entries.len() >= self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
        self.entries.insert(pk, (pkt, now_ms, ttl));
        crate::lru_touch(&mut self.order, pk);
    }
}

pub fn decode_z32_pubkey(z32: &str) -> Result<[u8; 32], DhtError> {
    if !is_valid_pubky_id(z32) {
        return Err(ae("bad z32"));
    }
    z32_decode(z32, 32)
        .map_err(|e| DhtError::Crypto(e.0))?
        .try_into()
        .map_err(|_| ae("len"))
}

#[derive(Debug, Clone)]
pub struct RelayRateLimiter {
    rps: u32,
    tokens_milli: u64,
    last_ms: u64,
    blocked_until_ms: u64,
}

impl RelayRateLimiter {
    pub fn new(now_ms: u64) -> Self {
        Self::with_rps(DEFAULT_RELAY_RATE_LIMIT_RPS, now_ms)
    }
    pub fn with_rps(rps: u32, now_ms: u64) -> Self {
        let r = rps.max(1);
        Self {
            rps: r,
            tokens_milli: u64::from(r) * 1_000,
            last_ms: now_ms,
            blocked_until_ms: 0,
        }
    }
    pub fn rps(&self) -> u32 {
        self.rps
    }
    pub fn try_acquire(&mut self, now_ms: u64) -> bool {
        if now_ms < self.blocked_until_ms {
            return false;
        }
        let cap = u64::from(self.rps) * 1_000;
        let add = now_ms
            .saturating_sub(self.last_ms)
            .saturating_mul(u64::from(self.rps));
        self.tokens_milli = self.tokens_milli.saturating_add(add).min(cap);
        self.last_ms = now_ms;
        if self.tokens_milli >= 1_000 {
            self.tokens_milli -= 1_000;
            true
        } else {
            false
        }
    }
    pub fn on_http_429(&mut self, now_ms: u64, retry_ms: u64) {
        self.blocked_until_ms = self
            .blocked_until_ms
            .max(now_ms.saturating_add(retry_ms.max(1_000)));
        self.tokens_milli = 0;
        self.rps = (self.rps / 2).max(1);
    }
}
