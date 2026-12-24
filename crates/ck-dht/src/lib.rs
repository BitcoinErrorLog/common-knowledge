// SPDX-License-Identifier: Apache-2.0

//! Sole Mainline DHT owner (`ck-dht`) bridging BEP 5 (`find_node`/`get_peers`/`announce_peer` on
//! `btih_v2[0..20]`), BEP 32 (separate IPv4/IPv6 DHTs and `want`), BEP 42 (node-ID verification),
//! BEP 43 (`ro=1`), and BEP 44 mutable PKARR signed DNS packets on a single UDP socket and actor
//! thread with ping-before-evict Kademlia routing, UDP amplification/rate budgets, and crash-durable
//! persisted state.

#![forbid(unsafe_code)]

pub mod bencode;
pub mod pkarr;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::net::{
    IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, ToSocketAddrs, UdpSocket,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ck_dirfd::{append_cstr_suffix, VerifiedDir};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use subtle::ConstantTimeEq as _;
use zeroize::Zeroizing;

use crate::bencode::{decode, dict, encode, BVal};
use crate::pkarr::{
    bep44_target_id, decode_z32_pubkey, resolve_most_recent_items, MutableItem, PkarrLruCache,
    SignedPacket, DEFAULT_CACHE_SIZE, MAX_DNS_PACKET_BYTES, MAX_UDP_MUTABLE_VALUE_BYTES,
};

pub const PROJECT_DHT_TOPIC_DOMAIN: &[u8] = b"common-knowledge-project-dht-v1\0";
pub const DEFAULT_BOOTSTRAP_NODES: &[&str] = &[
    "router.bittorrent.com:6881",
    "dht.transmissionbt.com:6881",
    "dht.libtorrent.org:25401",
];
pub const DEFAULT_KRPC_TIMEOUT: Duration = Duration::from_secs(2);
pub const TOKEN_ROTATION_INTERVAL: Duration = Duration::from_secs(300);
pub const KADEMLIA_K: usize = 20;
pub const KADEMLIA_ALPHA: usize = 3;
pub const MAX_ITERATIVE_HOPS: usize = 16;
pub const MAX_ITERATIVE_QUERIES: usize = 64;
pub const MAX_CONCURRENT_LOOKUPS: usize = 32;
pub const MAX_PENDING_QUERIES: usize = 4_096;
pub const MAX_EVICTION_PROBES: usize = 64;
pub const MAX_PEER_INFO_HASHES: usize = 1_024;
pub const MAX_PEERS_PER_INFO_HASH: usize = 256;
pub const MAX_RESPONSE_PEERS: usize = 32;
pub const MAX_UDP_RESPONSE_BYTES: usize = 1_200;
pub const MAX_KRPC_TX_BYTES: usize = 32;
pub const MAX_MUTABLE_ITEMS: usize = 1_024;
const MAX_HIGHEST_SEEN_KEYS: usize = 4_096;
pub const MAX_PERSISTED_NODES_PER_FAMILY: usize = 160 * KADEMLIA_K;
const MAX_PERSISTED_NODES: usize = 2 * MAX_PERSISTED_NODES_PER_FAMILY;
const MAX_PERSISTED_STATE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_TRACKED_RATE_IPS: usize = 4_096;
pub const PERSISTED_STATE_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DhtError {
    Bencode(String),
    Dns(String),
    Crypto(String),
    InvalidSignedPacket { seq: u64 },
    RollbackDetected { expected_min_seq: u64, got_seq: u64 },
    SequenceRollback { current: u64, offered: u64 },
    CasMismatch { current: u64, expected: u64 },
    PolicyDenied(String),
    InvalidArg(String),
    KrpcError { code: i64, message: String },
    Timeout,
    Io(String),
}
impl fmt::Display for DhtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for DhtError {}
fn ioe(e: impl fmt::Display) -> DhtError {
    DhtError::Io(e.to_string())
}
fn csprng_bytes<const N: usize>() -> Result<[u8; N], DhtError> {
    let mut b = [0u8; N];
    getrandom::getrandom(&mut b).map_err(|e| DhtError::Crypto(e.to_string()))?;
    Ok(b)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CompactNodeInfo {
    pub id: [u8; 20],
    pub addr: SocketAddr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsertOutcome {
    Inserted,
    Refreshed,
    Rejected,
    BucketFull { incumbent: CompactNodeInfo },
}

pub fn xor_distance(a: &[u8; 20], b: &[u8; 20]) -> [u8; 20] {
    std::array::from_fn(|i| a[i] ^ b[i])
}

pub fn normalize_socket_addr(addr: SocketAddr) -> SocketAddr {
    match addr {
        SocketAddr::V6(v6) => match v6.ip().to_ipv4_mapped() {
            Some(v4) => SocketAddr::V4(SocketAddrV4::new(v4, v6.port())),
            None => SocketAddr::V6(SocketAddrV6::new(*v6.ip(), v6.port(), 0, 0)),
        },
        SocketAddr::V4(_) => addr,
    }
}

pub fn is_public_routable_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let [a, b, c, _] = v4.octets();
            let blocked = matches!(a, 0 | 10 | 127 | 224..=255)
                || (a == 100 && (64..=127).contains(&b))
                || (a == 169 && b == 254)
                || (a == 172 && (16..=31).contains(&b))
                || (a == 192 && (b == 168 || (b == 0 && matches!(c, 0 | 2))))
                || (a == 198 && (matches!(b, 18 | 19) || (b == 51 && c == 100)))
                || (a == 203 && b == 0 && c == 113);
            !blocked
        }
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_public_routable_ip(IpAddr::V4(v4));
            }
            let s = v6.segments();
            let special = (s[0] == 0x2001 && (s[1] < 0x0200 || s[1] == 0x0DB8))
                || s[0] == 0x2002
                || (s[0] == 0x3FFF && s[1] < 0x1000);
            (s[0] & 0xE000) == 0x2000 && !special
        }
    }
}

pub fn is_routable_dht_addr_with_policy(addr: SocketAddr, allow_private_addrs: bool) -> bool {
    let addr = normalize_socket_addr(addr);
    if addr.port() == 0 {
        return false;
    }
    let basic_ok = match addr.ip() {
        IpAddr::V4(ip) => !ip.is_unspecified() && !ip.is_broadcast() && !ip.is_multicast(),
        IpAddr::V6(ip) => !ip.is_unspecified() && !ip.is_multicast(),
    };
    if !basic_ok {
        return false;
    }
    allow_private_addrs || is_public_routable_ip(addr.ip())
}

pub fn is_routable_dht_addr(addr: SocketAddr) -> bool {
    is_routable_dht_addr_with_policy(addr, false)
}

fn same_pub_subnet(a: IpAddr, b: IpAddr) -> bool {
    if !is_public_routable_ip(a) || !is_public_routable_ip(b) {
        return false;
    }
    let na = match a {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(a, IpAddr::V4),
        IpAddr::V4(_) => a,
    };
    let nb = match b {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(b, IpAddr::V4),
        IpAddr::V4(_) => b,
    };
    match (na, nb) {
        (IpAddr::V4(x), IpAddr::V4(y)) => x.octets()[..3] == y.octets()[..3],
        (IpAddr::V6(x), IpAddr::V6(y)) => x.octets()[..6] == y.octets()[..6],
        _ => false,
    }
}

fn crc32c(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    !crc
}

fn bep42_crc(ip: IpAddr, rand_byte: u8) -> u32 {
    const V4_MASK: [u8; 4] = [0x03, 0x0f, 0x3f, 0xff];
    const V6_MASK: [u8; 8] = [0x01, 0x03, 0x07, 0x0f, 0x1f, 0x3f, 0x7f, 0xff];
    let r = rand_byte & 0x07;
    let ip = match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(ip, IpAddr::V4),
        IpAddr::V4(_) => ip,
    };
    match ip {
        IpAddr::V4(v4) => {
            let mut m = v4.octets();
            for i in 0..4 {
                m[i] &= V4_MASK[i];
            }
            m[0] |= r << 5;
            crc32c(&m)
        }
        IpAddr::V6(v6) => {
            let o = v6.octets();
            let mut m = [0u8; 8];
            for i in 0..8 {
                m[i] = o[i] & V6_MASK[i];
            }
            m[0] |= r << 5;
            crc32c(&m)
        }
    }
}

pub fn generate_bep42_node_id(ip: IpAddr, mut entropy: [u8; 20]) -> [u8; 20] {
    let crc = bep42_crc(ip, entropy[19]);
    entropy[0] = ((crc >> 24) & 0xff) as u8;
    entropy[1] = ((crc >> 16) & 0xff) as u8;
    entropy[2] = (((crc >> 8) & 0xf8) as u8) | (entropy[2] & 0x07);
    entropy
}

pub fn is_valid_bep42_node_id(id: &[u8; 20], ip: IpAddr) -> bool {
    let crc = bep42_crc(ip, id[19]);
    id[0] == ((crc >> 24) & 0xff) as u8
        && id[1] == ((crc >> 16) & 0xff) as u8
        && (id[2] & 0xf8) == (((crc >> 8) & 0xf8) as u8)
}

fn responder_id_valid(id: &[u8; 20], addr: SocketAddr, privacy: DhtPrivacyConfig) -> bool {
    let addr = normalize_socket_addr(addr);
    if !is_routable_dht_addr_with_policy(addr, privacy.allow_private_addrs) {
        return false;
    }
    if (is_public_routable_ip(addr.ip()) || privacy.strict_bep42_on_private)
        && !is_valid_bep42_node_id(id, addr.ip())
    {
        return false;
    }
    true
}

pub fn encode_compact_nodes(nodes: &[CompactNodeInfo]) -> (Vec<u8>, Vec<u8>) {
    let (mut v4, mut v6) = (Vec::new(), Vec::new());
    for n in nodes {
        match normalize_socket_addr(n.addr) {
            SocketAddr::V4(a) if a.port() > 0 => {
                v4.extend_from_slice(&n.id);
                v4.extend_from_slice(&a.ip().octets());
                v4.extend_from_slice(&a.port().to_be_bytes());
            }
            SocketAddr::V6(a) if a.port() > 0 => {
                v6.extend_from_slice(&n.id);
                v6.extend_from_slice(&a.ip().octets());
                v6.extend_from_slice(&a.port().to_be_bytes());
            }
            _ => {}
        }
    }
    (v4, v6)
}

pub fn decode_compact_nodes_v4_with_policy(
    raw: &[u8],
    allow_private_addrs: bool,
) -> Vec<CompactNodeInfo> {
    if raw.len() % 26 != 0 {
        return Vec::new();
    }
    raw.chunks_exact(26)
        .filter_map(|c| {
            let addr = SocketAddr::V4(SocketAddrV4::new(
                Ipv4Addr::new(c[20], c[21], c[22], c[23]),
                u16::from_be_bytes([c[24], c[25]]),
            ));
            is_routable_dht_addr_with_policy(addr, allow_private_addrs).then(|| CompactNodeInfo {
                id: c[..20].try_into().unwrap(),
                addr,
            })
        })
        .collect()
}

pub fn decode_compact_nodes_v4(raw: &[u8]) -> Vec<CompactNodeInfo> {
    decode_compact_nodes_v4_with_policy(raw, false)
}

pub fn decode_compact_nodes_v6_with_policy(
    raw: &[u8],
    allow_private_addrs: bool,
) -> Vec<CompactNodeInfo> {
    if raw.len() % 38 != 0 {
        return Vec::new();
    }
    raw.chunks_exact(38)
        .filter_map(|c| {
            let oct: [u8; 16] = c[20..36].try_into().unwrap();
            let p = u16::from_be_bytes([c[36], c[37]]);
            let addr = normalize_socket_addr(SocketAddr::V6(SocketAddrV6::new(
                Ipv6Addr::from(oct),
                p,
                0,
                0,
            )));
            is_routable_dht_addr_with_policy(addr, allow_private_addrs).then(|| CompactNodeInfo {
                id: c[..20].try_into().unwrap(),
                addr,
            })
        })
        .collect()
}

pub fn decode_compact_nodes_v6(raw: &[u8]) -> Vec<CompactNodeInfo> {
    decode_compact_nodes_v6_with_policy(raw, false)
}

fn encode_compact_peer_v4(p: SocketAddrV4) -> Vec<u8> {
    let (o, b) = (p.ip().octets(), p.port().to_be_bytes());
    vec![o[0], o[1], o[2], o[3], b[0], b[1]]
}

fn encode_compact_peer_v6(p: SocketAddrV6) -> Vec<u8> {
    let mut out = Vec::with_capacity(18);
    out.extend_from_slice(&p.ip().octets());
    out.extend_from_slice(&p.port().to_be_bytes());
    out
}

fn decode_compact_peer(raw: &[u8], allow_private_addrs: bool) -> Option<SocketAddr> {
    let addr = match raw.len() {
        6 => SocketAddr::V4(SocketAddrV4::new(
            Ipv4Addr::new(raw[0], raw[1], raw[2], raw[3]),
            u16::from_be_bytes([raw[4], raw[5]]),
        )),
        18 => {
            let oct: [u8; 16] = raw[..16].try_into().ok()?;
            let port = u16::from_be_bytes([raw[16], raw[17]]);
            normalize_socket_addr(SocketAddr::V6(SocketAddrV6::new(
                Ipv6Addr::from(oct),
                port,
                0,
                0,
            )))
        }
        _ => return None,
    };
    is_routable_dht_addr_with_policy(addr, allow_private_addrs).then_some(addr)
}

#[derive(Debug, Clone)]
pub struct RoutingTable {
    self_id: [u8; 20],
    buckets: Vec<VecDeque<CompactNodeInfo>>,
    allow_private_addrs: bool,
    enforce_bep42: bool,
    strict_bep42_on_private: bool,
}
impl RoutingTable {
    pub fn new(self_id: [u8; 20]) -> Self {
        Self::new_with_policy(self_id, false, true)
    }
    pub fn new_with_policy(
        self_id: [u8; 20],
        allow_private_addrs: bool,
        enforce_bep42: bool,
    ) -> Self {
        Self {
            self_id,
            buckets: vec![VecDeque::new(); 160],
            allow_private_addrs,
            enforce_bep42,
            strict_bep42_on_private: false,
        }
    }
    fn new_from_privacy(self_id: [u8; 20], privacy: DhtPrivacyConfig) -> Self {
        Self {
            self_id,
            buckets: vec![VecDeque::new(); 160],
            allow_private_addrs: privacy.allow_private_addrs,
            enforce_bep42: true,
            strict_bep42_on_private: privacy.strict_bep42_on_private,
        }
    }
    fn bucket_idx(&self, id: &[u8; 20]) -> Option<usize> {
        xor_distance(&self.self_id, id)
            .iter()
            .enumerate()
            .find_map(|(i, &b)| (b != 0).then_some(i * 8 + b.leading_zeros() as usize))
    }
    fn node_policy_ok(&self, node: &CompactNodeInfo) -> bool {
        let addr = normalize_socket_addr(node.addr);
        if !is_routable_dht_addr_with_policy(addr, self.allow_private_addrs) {
            return false;
        }
        if self.enforce_bep42
            && (is_public_routable_ip(addr.ip()) || self.strict_bep42_on_private)
            && !is_valid_bep42_node_id(&node.id, addr.ip())
        {
            return false;
        }
        true
    }
    pub fn insert_checked(&mut self, mut node: CompactNodeInfo) -> InsertOutcome {
        node.addr = normalize_socket_addr(node.addr);
        if !self.node_policy_ok(&node) {
            return InsertOutcome::Rejected;
        }
        let Some(bi) = self.bucket_idx(&node.id) else {
            return InsertOutcome::Rejected;
        };
        if let Some(p) = self.buckets[bi]
            .iter()
            .position(|n| n.id == node.id && n.addr == node.addr)
        {
            self.buckets[bi].remove(p);
            self.buckets[bi].push_back(node);
            return InsertOutcome::Refreshed;
        }
        let sub_clash = self.buckets[bi]
            .iter()
            .any(|n| n.addr != node.addr && same_pub_subnet(n.addr.ip(), node.addr.ip()));
        if sub_clash {
            return InsertOutcome::Rejected;
        }
        if self.buckets[bi].len() >= KADEMLIA_K {
            let incumbent = self.buckets[bi][0];
            return InsertOutcome::BucketFull { incumbent };
        }
        for bk in &mut self.buckets {
            bk.retain(|n| n.id != node.id && n.addr != node.addr);
        }
        self.buckets[bi].push_back(node);
        InsertOutcome::Inserted
    }
    pub fn insert(&mut self, node: CompactNodeInfo) -> bool {
        matches!(
            self.insert_checked(node),
            InsertOutcome::Inserted | InsertOutcome::Refreshed
        )
    }
    pub fn keep_incumbent(&mut self, mut incumbent: CompactNodeInfo) {
        incumbent.addr = normalize_socket_addr(incumbent.addr);
        let Some(bi) = self.bucket_idx(&incumbent.id) else {
            return;
        };
        if let Some(p) = self.buckets[bi]
            .iter()
            .position(|n| n.id == incumbent.id && n.addr == incumbent.addr)
        {
            self.buckets[bi].remove(p);
            self.buckets[bi].push_back(incumbent);
        }
    }
    pub fn replace_dead_incumbent(
        &mut self,
        mut dead_incumbent: CompactNodeInfo,
        mut candidate: CompactNodeInfo,
    ) -> bool {
        dead_incumbent.addr = normalize_socket_addr(dead_incumbent.addr);
        candidate.addr = normalize_socket_addr(candidate.addr);
        if !self.node_policy_ok(&candidate) {
            return false;
        }
        let Some(bi) = self.bucket_idx(&dead_incumbent.id) else {
            return false;
        };
        if self.bucket_idx(&candidate.id) != Some(bi) {
            return false;
        }
        let Some(pos) = self.buckets[bi]
            .iter()
            .position(|n| n.id == dead_incumbent.id && n.addr == dead_incumbent.addr)
        else {
            return false;
        };
        if pos != 0 {
            return false;
        }
        let sub_clash = self.buckets[bi].iter().enumerate().any(|(i, n)| {
            i != pos
                && n.addr != candidate.addr
                && same_pub_subnet(n.addr.ip(), candidate.addr.ip())
        });
        if sub_clash {
            return false;
        }
        self.buckets[bi].remove(pos);
        for bk in &mut self.buckets {
            bk.retain(|n| n.id != candidate.id && n.addr != candidate.addr);
        }
        if self.buckets[bi].len() < KADEMLIA_K {
            self.buckets[bi].push_back(candidate);
            true
        } else {
            false
        }
    }
    pub fn closest(&self, target: &[u8; 20], limit: usize) -> Vec<CompactNodeInfo> {
        let mut all: Vec<_> = self
            .buckets
            .iter()
            .flat_map(|b| b.iter().copied())
            .collect();
        all.sort_by_key(|n| (xor_distance(&n.id, target), n.id));
        all.truncate(limit);
        all
    }
    pub fn all_nodes(&self) -> Vec<CompactNodeInfo> {
        self.buckets
            .iter()
            .flat_map(|b| b.iter().copied())
            .collect()
    }
    pub fn len(&self) -> usize {
        self.buckets.iter().map(VecDeque::len).sum()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DhtPrivacyConfig {
    pub serve_dht: bool,
    pub announce_peer: bool,
    pub publish_pkarr: bool,
    #[serde(default)]
    pub allow_private_addrs: bool,
    #[serde(default)]
    pub strict_bep42_on_private: bool,
}
impl DhtPrivacyConfig {
    pub fn public(serve_dht: bool, announce_peer: bool, publish_pkarr: bool) -> Self {
        Self {
            serve_dht,
            announce_peer,
            publish_pkarr,
            allow_private_addrs: false,
            strict_bep42_on_private: false,
        }
    }
    pub fn local_testnet(serve_dht: bool, announce_peer: bool, publish_pkarr: bool) -> Self {
        Self {
            serve_dht,
            announce_peer,
            publish_pkarr,
            allow_private_addrs: true,
            strict_bep42_on_private: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DhtRateLimits {
    pub global_query_rps: u32,
    pub global_query_burst: u32,
    pub per_ip_query_rps: u32,
    pub per_ip_query_burst: u32,
    pub global_sig_rps: u32,
    pub global_sig_burst: u32,
    pub per_ip_sig_rps: u32,
    pub per_ip_sig_burst: u32,
}
impl Default for DhtRateLimits {
    fn default() -> Self {
        Self {
            global_query_rps: 256,
            global_query_burst: 512,
            per_ip_query_rps: 32,
            per_ip_query_burst: 64,
            global_sig_rps: 64,
            global_sig_burst: 128,
            per_ip_sig_rps: 8,
            per_ip_sig_burst: 16,
        }
    }
}

#[derive(Debug, Clone)]
struct TokenBucket {
    tokens_milli: u64,
    last: Instant,
}
impl TokenBucket {
    fn new(burst: u32, now: Instant) -> Self {
        Self {
            tokens_milli: u64::from(burst.max(1)) * 1_000,
            last: now,
        }
    }
    fn take(&mut self, rps: u32, burst: u32, now: Instant) -> bool {
        let cap = u64::from(burst.max(1)) * 1_000;
        let elapsed_ms = now.saturating_duration_since(self.last).as_millis() as u64;
        let add = elapsed_ms.saturating_mul(u64::from(rps.max(1)));
        self.tokens_milli = self.tokens_milli.saturating_add(add).min(cap);
        self.last = now;
        if self.tokens_milli >= 1_000 {
            self.tokens_milli -= 1_000;
            true
        } else {
            false
        }
    }
}

struct InboundRateLimiter {
    limits: DhtRateLimits,
    global_query: TokenBucket,
    per_ip_query: HashMap<IpAddr, TokenBucket>,
    per_ip_query_order: VecDeque<IpAddr>,
    global_sig: TokenBucket,
    per_ip_sig: HashMap<IpAddr, TokenBucket>,
    per_ip_sig_order: VecDeque<IpAddr>,
}
impl InboundRateLimiter {
    fn new(limits: DhtRateLimits) -> Self {
        let now = Instant::now();
        Self {
            limits,
            global_query: TokenBucket::new(limits.global_query_burst, now),
            per_ip_query: HashMap::new(),
            per_ip_query_order: VecDeque::new(),
            global_sig: TokenBucket::new(limits.global_sig_burst, now),
            per_ip_sig: HashMap::new(),
            per_ip_sig_order: VecDeque::new(),
        }
    }
    fn allow_query(&mut self, ip: IpAddr) -> bool {
        let now = Instant::now();
        ActorState::cap_evict(
            &mut self.per_ip_query,
            &mut self.per_ip_query_order,
            MAX_TRACKED_RATE_IPS,
            &ip,
        );
        let burst = self.limits.per_ip_query_burst;
        let rps = self.limits.per_ip_query_rps;
        let b = self.per_ip_query.entry(ip).or_insert_with(|| {
            self.per_ip_query_order.push_back(ip);
            TokenBucket::new(burst, now)
        });
        if !b.take(rps, burst, now) {
            return false;
        }
        self.global_query.take(
            self.limits.global_query_rps,
            self.limits.global_query_burst,
            now,
        )
    }
    fn allow_sig_verify(&mut self, ip: IpAddr) -> bool {
        let now = Instant::now();
        ActorState::cap_evict(
            &mut self.per_ip_sig,
            &mut self.per_ip_sig_order,
            MAX_TRACKED_RATE_IPS,
            &ip,
        );
        let burst = self.limits.per_ip_sig_burst;
        let rps = self.limits.per_ip_sig_rps;
        let b = self.per_ip_sig.entry(ip).or_insert_with(|| {
            self.per_ip_sig_order.push_back(ip);
            TokenBucket::new(burst, now)
        });
        if !b.take(rps, burst, now) {
            return false;
        }
        self.global_sig.take(
            self.limits.global_sig_rps,
            self.limits.global_sig_burst,
            now,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedNodeEntry {
    pub id_hex: String,
    pub addr: SocketAddr,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedHighWater {
    pub pubkey_hex: String,
    pub seq: u64,
    pub encoded_dns_hex: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PersistedDhtState {
    pub version: u32,
    pub node_id_hex: String,
    pub routing_nodes: Vec<PersistedNodeEntry>,
    pub highest_seen: Vec<PersistedHighWater>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibtorrentDhtBridgeConfig {
    pub enable_dht: bool,
    pub enable_upnp: bool,
    pub enable_natpmp: bool,
    pub enable_lsd: bool,
    pub listen_interfaces: String,
    pub dht_info_hash_hex: String,
    pub injected_peers: Vec<String>,
    pub web_seeds: Vec<String>,
}
impl LibtorrentDhtBridgeConfig {
    pub fn new(
        btih: &str,
        listen: impl Into<String>,
        peers: &[SocketAddrV4],
        ws: Vec<String>,
    ) -> Result<Self, DhtError> {
        let addrs: Vec<SocketAddr> = peers.iter().copied().map(SocketAddr::V4).collect();
        Self::new_with_addrs(btih, listen, &addrs, ws)
    }
    pub fn new_with_addrs(
        btih: &str,
        listen: impl Into<String>,
        peers: &[SocketAddr],
        ws: Vec<String>,
    ) -> Result<Self, DhtError> {
        let cfg = Self {
            enable_dht: false,
            enable_upnp: false,
            enable_natpmp: false,
            enable_lsd: false,
            listen_interfaces: listen.into(),
            dht_info_hash_hex: hex::encode(btih_v2_to_dht_id(btih)?),
            injected_peers: peers
                .iter()
                .map(|a| normalize_socket_addr(*a).to_string())
                .collect(),
            web_seeds: ws,
        };
        cfg.validate()?;
        Ok(cfg)
    }
    pub fn validate(&self) -> Result<(), DhtError> {
        if self.enable_dht || self.enable_upnp || self.enable_natpmp || self.enable_lsd {
            return Err(DhtError::PolicyDenied(
                "disable DHT/UPnP/NAT-PMP/LSD".into(),
            ));
        }
        let ok = self.dht_info_hash_hex.len() == 40
            && self
                .dht_info_hash_hex
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        if self.listen_interfaces.trim().is_empty() || !ok {
            return Err(DhtError::InvalidArg("invalid bridge config".into()));
        }
        Ok(())
    }
}

pub fn btih_v2_to_dht_id(h: &str) -> Result<[u8; 20], DhtError> {
    if h.len() != 64 || !h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(DhtError::InvalidArg("btih_v2 must be 64 hex chars".into()));
    }
    Ok(hex::decode(h).unwrap()[..20].try_into().unwrap())
}

pub fn project_dht_topic_id(project_uri: &str) -> [u8; 20] {
    Sha256::new()
        .chain_update(PROJECT_DHT_TOPIC_DOMAIN)
        .chain_update(project_uri.as_bytes())
        .finalize()[..20]
        .try_into()
        .unwrap()
}

type PendingTx = mpsc::Sender<(SocketAddr, BVal)>;
type BatchQuery = (SocketAddr, &'static str, BTreeMap<Vec<u8>, BVal>);
type BatchResp = (SocketAddr, Result<BVal, DhtError>);
type EvictionProbe = (CompactNodeInfo, CompactNodeInfo, Instant);
type EvictionPing = (SocketAddr, Vec<u8>);
type InflightLookup = (Vec<u8>, Option<[u8; 20]>, Instant);

#[derive(Debug, Clone)]
struct HighWater {
    seq: u64,
    encoded_dns: Option<Vec<u8>>,
}

fn effective_hw<'a>(
    hw: Option<&'a HighWater>,
    lkg: Option<&'a SignedPacket>,
) -> Option<(u64, Option<&'a [u8]>)> {
    let a = hw.map(|h| (h.seq, h.encoded_dns.as_deref()));
    let b = lkg.map(|p| (p.timestamp_us, Some(p.encoded_dns.as_slice())));
    a.into_iter().chain(b).max()
}

fn is_older_than_hw(pkt: &SignedPacket, hw: Option<(u64, Option<&[u8]>)>) -> bool {
    hw.is_some_and(|(seq, dns)| {
        pkt.timestamp_us < seq
            || (pkt.timestamp_us == seq && dns.is_some_and(|d| pkt.encoded_dns.as_slice() < d))
    })
}

struct ActorState {
    node_id: [u8; 20],
    routing_v4: RoutingTable,
    routing_v6: RoutingTable,
    token_secret_cur: Zeroizing<[u8; 32]>,
    token_secret_prev: Zeroizing<[u8; 32]>,
    token_rotated_at: Instant,
    privacy: DhtPrivacyConfig,
    rate_limiter: InboundRateLimiter,
    peers_v4: HashMap<[u8; 20], BTreeSet<SocketAddrV4>>,
    peer_order_v4: VecDeque<[u8; 20]>,
    peers_v6: HashMap<[u8; 20], BTreeSet<SocketAddrV6>>,
    peer_order_v6: VecDeque<[u8; 20]>,
    max_peer_hashes: usize,
    mutable_store: HashMap<[u8; 20], MutableItem>,
    mutable_order: VecDeque<[u8; 20]>,
    max_mutable_items: usize,
    pending: HashMap<(Vec<u8>, SocketAddr), PendingTx>,
    eviction_probes: HashMap<(Vec<u8>, SocketAddr), EvictionProbe>,
    probing_incumbents: HashSet<SocketAddr>,
    probe_timeout: Duration,
    pkarr_cache: PkarrLruCache,
    highest_seen: HashMap<[u8; 32], HighWater>,
    highest_seen_order: VecDeque<[u8; 32]>,
    hw_gen: u64,
    hw_persisted_gen: u64,
    ro_seen: u64,
    dropped: u64,
    spoofed_responses_dropped: u64,
    rate_limited_dropped: u64,
    sig_budget_dropped: u64,
}

pub(crate) fn lru_touch<K: Eq>(q: &mut VecDeque<K>, key: K) {
    if let Some(p) = q.iter().position(|k| k == &key) {
        q.remove(p);
    }
    q.push_back(key);
}

impl ActorState {
    fn routing_for(&self, addr: SocketAddr) -> &RoutingTable {
        if normalize_socket_addr(addr).is_ipv4() {
            &self.routing_v4
        } else {
            &self.routing_v6
        }
    }
    fn routing_for_mut(&mut self, addr: SocketAddr) -> &mut RoutingTable {
        if normalize_socket_addr(addr).is_ipv4() {
            &mut self.routing_v4
        } else {
            &mut self.routing_v6
        }
    }
    fn rotate_token_secret_now(&mut self) {
        if let Ok(fresh) = csprng_bytes::<32>() {
            self.token_secret_prev =
                std::mem::replace(&mut self.token_secret_cur, Zeroizing::new(fresh));
            self.token_rotated_at = Instant::now();
        }
    }
    fn maybe_rotate(&mut self) {
        if self.token_rotated_at.elapsed() >= TOKEN_ROTATION_INTERVAL {
            self.rotate_token_secret_now();
        }
    }
    fn compute_token(secret: &[u8; 32], addr: SocketAddr) -> [u8; 8] {
        let mut h = blake3::Hasher::new();
        h.update(secret);
        match normalize_socket_addr(addr).ip() {
            IpAddr::V4(v) => h.update(&v.octets()),
            IpAddr::V6(v) => h.update(&v.octets()),
        };
        h.finalize().as_bytes()[..8].try_into().unwrap()
    }
    fn token_for(&mut self, addr: SocketAddr) -> Vec<u8> {
        self.maybe_rotate();
        Self::compute_token(&self.token_secret_cur, addr).to_vec()
    }
    fn verify_token(&mut self, addr: SocketAddr, offered: &[u8]) -> bool {
        self.maybe_rotate();
        if offered.len() != 8 {
            return false;
        }
        let cur = Self::compute_token(&self.token_secret_cur, addr);
        let prev = Self::compute_token(&self.token_secret_prev, addr);
        bool::from(offered.ct_eq(&cur) | offered.ct_eq(&prev))
    }
    fn cap_evict<K: Eq + std::hash::Hash, V>(
        m: &mut HashMap<K, V>,
        q: &mut VecDeque<K>,
        max: usize,
        k: &K,
    ) {
        if !m.contains_key(k) && m.len() >= max {
            if let Some(old) = q.pop_front() {
                m.remove(&old);
            }
        }
    }
    fn insert_peer(&mut self, ih: [u8; 20], peer: SocketAddr) {
        match normalize_socket_addr(peer) {
            SocketAddr::V4(p4) => {
                Self::cap_evict(
                    &mut self.peers_v4,
                    &mut self.peer_order_v4,
                    self.max_peer_hashes,
                    &ih,
                );
                let set = self.peers_v4.entry(ih).or_insert_with(|| {
                    self.peer_order_v4.push_back(ih);
                    BTreeSet::new()
                });
                if set.len() < MAX_PEERS_PER_INFO_HASH || set.contains(&p4) {
                    set.insert(p4);
                }
            }
            SocketAddr::V6(p6) => {
                Self::cap_evict(
                    &mut self.peers_v6,
                    &mut self.peer_order_v6,
                    self.max_peer_hashes,
                    &ih,
                );
                let set = self.peers_v6.entry(ih).or_insert_with(|| {
                    self.peer_order_v6.push_back(ih);
                    BTreeSet::new()
                });
                if set.len() < MAX_PEERS_PER_INFO_HASH || set.contains(&p6) {
                    set.insert(p6);
                }
            }
        }
    }
    fn get_mutable_lru(&mut self, tgt: &[u8; 20]) -> Option<MutableItem> {
        let it = self.mutable_store.get(tgt)?.clone();
        lru_touch(&mut self.mutable_order, *tgt);
        Some(it)
    }
    fn insert_mutable(&mut self, tgt: [u8; 20], item: MutableItem) {
        Self::cap_evict(
            &mut self.mutable_store,
            &mut self.mutable_order,
            self.max_mutable_items,
            &tgt,
        );
        self.mutable_store.insert(tgt, item);
        lru_touch(&mut self.mutable_order, tgt);
    }
    fn merge_high_water(&mut self, pk: [u8; 32], seq: u64, encoded_dns: Option<Vec<u8>>) -> bool {
        Self::cap_evict(
            &mut self.highest_seen,
            &mut self.highest_seen_order,
            MAX_HIGHEST_SEEN_KEYS,
            &pk,
        );
        let cand = (seq, encoded_dns.as_deref());
        let should_update = self.highest_seen.get(&pk).is_none_or(|c| {
            let cur = (c.seq, c.encoded_dns.as_deref());
            cand.0 > cur.0 || (cand.0 == cur.0 && cand.1 > cur.1)
        });
        if should_update {
            self.highest_seen.insert(pk, HighWater { seq, encoded_dns });
            self.hw_gen = self.hw_gen.saturating_add(1);
        }
        lru_touch(&mut self.highest_seen_order, pk);
        should_update
    }
    fn record_highest_valid(&mut self, pk: [u8; 32], pkt: &SignedPacket) -> bool {
        self.merge_high_water(pk, pkt.timestamp_us, Some(pkt.encoded_dns.clone()))
    }
    fn record_highest_invalid(&mut self, pk: [u8; 32], seq: u64) -> bool {
        Self::cap_evict(
            &mut self.highest_seen,
            &mut self.highest_seen_order,
            MAX_HIGHEST_SEEN_KEYS,
            &pk,
        );
        let changed = self.highest_seen.get(&pk).is_none_or(|c| seq > c.seq);
        if changed {
            self.highest_seen.insert(
                pk,
                HighWater {
                    seq,
                    encoded_dns: None,
                },
            );
            self.hw_gen = self.hw_gen.saturating_add(1);
        }
        lru_touch(&mut self.highest_seen_order, pk);
        changed
    }
    fn prepare_eviction_ping(
        &mut self,
        incumbent: CompactNodeInfo,
        candidate: CompactNodeInfo,
    ) -> Option<(SocketAddr, Vec<u8>)> {
        let inc_addr = normalize_socket_addr(incumbent.addr);
        if self.eviction_probes.len() >= MAX_EVICTION_PROBES
            || !self.probing_incumbents.insert(inc_addr)
        {
            return None;
        }
        let mut tx_vec = Vec::new();
        for _ in 0..16 {
            let Ok(tx) = csprng_bytes::<2>() else {
                self.probing_incumbents.remove(&inc_addr);
                return None;
            };
            let cand = tx.to_vec();
            if !self.eviction_probes.contains_key(&(cand.clone(), inc_addr)) {
                tx_vec = cand;
                break;
            }
        }
        if tx_vec.is_empty() {
            self.probing_incumbents.remove(&inc_addr);
            return None;
        }
        let wire = build_krpc_query(
            &tx_vec,
            self.node_id,
            !self.privacy.serve_dht,
            "ping",
            BTreeMap::new(),
        );
        self.eviction_probes
            .insert((tx_vec, inc_addr), (incumbent, candidate, Instant::now()));
        Some((inc_addr, wire))
    }
    fn reap_expired_eviction_probes(&mut self) {
        let now = Instant::now();
        let expired: Vec<(Vec<u8>, SocketAddr)> = self
            .eviction_probes
            .iter()
            .filter(|(_, (_, _, sent_at))| {
                now.saturating_duration_since(*sent_at) >= self.probe_timeout
            })
            .map(|(k, _)| k.clone())
            .collect();
        for key in expired {
            if let Some((incumbent, candidate, _)) = self.eviction_probes.remove(&key) {
                self.probing_incumbents.remove(&key.1);
                self.routing_for_mut(incumbent.addr)
                    .replace_dead_incumbent(incumbent, candidate);
            }
        }
    }
}

fn build_krpc_query(
    tx: &[u8],
    nid: [u8; 20],
    ro: bool,
    q: &str,
    mut args: BTreeMap<Vec<u8>, BVal>,
) -> Vec<u8> {
    args.insert(b"id".to_vec(), BVal::bytes(nid));
    let mut msg = BTreeMap::from([
        (b"t".to_vec(), BVal::bytes(tx)),
        (b"y".to_vec(), BVal::str("q")),
        (b"q".to_vec(), BVal::str(q)),
        (b"a".to_vec(), BVal::Dict(args)),
    ]);
    if ro {
        msg.insert(b"ro".to_vec(), BVal::Int(1));
    }
    encode(&BVal::Dict(msg))
}

fn parse_krpc_response(resp: BVal) -> Result<BVal, DhtError> {
    if resp.get_str(b"y") == Some("e") {
        let el = resp.dict_get(b"e").and_then(BVal::as_list);
        let code = el
            .and_then(|l| l.first())
            .and_then(BVal::as_int)
            .unwrap_or(201);
        let message = el
            .and_then(|l| l.get(1))
            .and_then(BVal::as_str)
            .unwrap_or("err")
            .into();
        Err(DhtError::KrpcError { code, message })
    } else {
        Ok(resp)
    }
}

fn lock_mutex<'a, T>(
    m: &'a Mutex<T>,
    label: &'static str,
) -> Result<std::sync::MutexGuard<'a, T>, DhtError> {
    m.lock()
        .map_err(|_| ioe(std::io::Error::other(format!("{label} mutex poisoned"))))
}

fn lock_mutex_or_recover<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn schedule_or_insert_node(
    sock: &UdpSocket,
    state: &Arc<Mutex<ActorState>>,
    candidate: CompactNodeInfo,
) {
    let ping_req = {
        let Ok(mut g) = state.lock() else {
            return;
        };
        match g.routing_for_mut(candidate.addr).insert_checked(candidate) {
            InsertOutcome::BucketFull { incumbent } => {
                g.prepare_eviction_ping(incumbent, candidate)
            }
            _ => None,
        }
    };
    if let Some((addr, wire)) = ping_req {
        let _ = sock.send_to(&wire, addr);
    }
}

fn map_dirfd_err(e: std::io::Error) -> DhtError {
    if ck_dirfd::is_policy_error(&e) {
        return DhtError::PolicyDenied(e.to_string());
    }
    DhtError::Io(e.to_string())
}

fn atomic_write_state_file(
    path: &Path,
    bytes: &[u8],
) -> Result<((u64, u64), std::ffi::CString), DhtError> {
    let (dir, name) = VerifiedDir::open_parent_and_name(path, true).map_err(map_dirfd_err)?;
    let tag = hex::encode(csprng_bytes::<16>()?);
    let tmp = append_cstr_suffix(&name, &format!(".{tag}.tmp")).map_err(map_dirfd_err)?;
    dir.atomic_write_synced(&name, &tmp, bytes).map_err(ioe)?;
    let dev_ino = dir.dev_ino().map_err(map_dirfd_err)?;
    Ok((dev_ino, name))
}

struct LookupSlotGuard(Arc<AtomicUsize>);
impl LookupSlotGuard {
    fn acquire(counter: &Arc<AtomicUsize>) -> Result<Self, DhtError> {
        loop {
            let cur = counter.load(Ordering::SeqCst);
            if cur >= MAX_CONCURRENT_LOOKUPS {
                return Err(DhtError::PolicyDenied(
                    "concurrent lookup quota exceeded".into(),
                ));
            }
            if counter
                .compare_exchange(cur, cur + 1, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return Ok(Self(Arc::clone(counter)));
            }
        }
    }
}
impl Drop for LookupSlotGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Clone, Copy)]
enum LookupKind {
    FindNode,
    GetPeers,
    GetMutable,
}

struct LookupResult {
    responded: Vec<(CompactNodeInfo, Option<Vec<u8>>)>,
    peers: BTreeSet<SocketAddr>,
    items: Vec<MutableItem>,
}

pub struct CkDhtNode {
    socket: UdpSocket,
    local_addr: SocketAddr,
    persist_lock: Arc<Mutex<()>>,
    state: Arc<Mutex<ActorState>>,
    running: Arc<AtomicBool>,
    active_lookups: Arc<AtomicUsize>,
    timeout: Duration,
    state_path: Option<PathBuf>,
    actor: Option<JoinHandle<()>>,
}

impl CkDhtNode {
    pub fn bind(bind_addr: SocketAddr, privacy: DhtPrivacyConfig) -> Result<Self, DhtError> {
        Self::bind_with_limits(
            bind_addr,
            privacy,
            MAX_PEER_INFO_HASHES,
            MAX_MUTABLE_ITEMS,
            DEFAULT_KRPC_TIMEOUT,
        )
    }
    pub fn bind_with_limits(
        a: SocketAddr,
        p: DhtPrivacyConfig,
        mp: usize,
        mm: usize,
        to: Duration,
    ) -> Result<Self, DhtError> {
        let raw_id = csprng_bytes::<20>()?;
        let id = if is_public_routable_ip(a.ip()) || p.strict_bep42_on_private {
            generate_bep42_node_id(a.ip(), raw_id)
        } else {
            raw_id
        };
        Self::bind_with_node_id(a, p, id, mp, mm, to)
    }
    pub fn bind_with_node_id(
        a: SocketAddr,
        p: DhtPrivacyConfig,
        id: [u8; 20],
        mp: usize,
        mm: usize,
        timeout: Duration,
    ) -> Result<Self, DhtError> {
        Self::bind_internal(a, p, id, mp, mm, timeout, None)
    }
    pub fn bind_with_persisted_state(
        bind_addr: SocketAddr,
        privacy: DhtPrivacyConfig,
        state_path: &Path,
        timeout: Duration,
    ) -> Result<Self, DhtError> {
        Self::bind_with_external_ip(bind_addr, None, privacy, Some(state_path), timeout)
    }
    pub fn bind_with_external_ip(
        bind_addr: SocketAddr,
        external_ip: Option<IpAddr>,
        privacy: DhtPrivacyConfig,
        state_path: Option<&Path>,
        timeout: Duration,
    ) -> Result<Self, DhtError> {
        let loaded = match state_path {
            Some(p) => Self::load_persisted_state(p)?,
            None => None,
        };
        let effective_ip = external_ip.unwrap_or_else(|| bind_addr.ip());
        let needs_bep42 = is_public_routable_ip(effective_ip) || privacy.strict_bep42_on_private;
        let id = match &loaded {
            Some(ps) => {
                let persisted = decode_hex_fixed::<20>(&ps.node_id_hex)?;
                if needs_bep42 && !is_valid_bep42_node_id(&persisted, effective_ip) {
                    generate_bep42_node_id(effective_ip, csprng_bytes::<20>()?)
                } else {
                    persisted
                }
            }
            None => {
                let raw = csprng_bytes::<20>()?;
                if needs_bep42 {
                    generate_bep42_node_id(effective_ip, raw)
                } else {
                    raw
                }
            }
        };
        let node = Self::bind_internal(
            bind_addr,
            privacy,
            id,
            MAX_PEER_INFO_HASHES,
            MAX_MUTABLE_ITEMS,
            timeout,
            state_path.map(Path::to_path_buf),
        )?;
        if let Some(ps) = loaded {
            node.import_persisted_state(&ps)?;
            let mut g = lock_mutex(&node.state, "dht state")?;
            g.hw_persisted_gen = g.hw_gen;
        }
        Ok(node)
    }
    fn bind_internal(
        a: SocketAddr,
        p: DhtPrivacyConfig,
        id: [u8; 20],
        mp: usize,
        mm: usize,
        timeout: Duration,
        state_path: Option<PathBuf>,
    ) -> Result<Self, DhtError> {
        let socket = UdpSocket::bind(a).map_err(ioe)?;
        let local_addr = normalize_socket_addr(socket.local_addr().map_err(ioe)?);
        socket
            .set_read_timeout(Some(Duration::from_millis(20)))
            .map_err(ioe)?;
        let state = Arc::new(Mutex::new(ActorState {
            node_id: id,
            routing_v4: RoutingTable::new_from_privacy(id, p),
            routing_v6: RoutingTable::new_from_privacy(id, p),
            token_secret_cur: Zeroizing::new(csprng_bytes::<32>()?),
            token_secret_prev: Zeroizing::new(csprng_bytes::<32>()?),
            token_rotated_at: Instant::now(),
            privacy: p,
            rate_limiter: InboundRateLimiter::new(DhtRateLimits::default()),
            peers_v4: HashMap::new(),
            peer_order_v4: VecDeque::new(),
            peers_v6: HashMap::new(),
            peer_order_v6: VecDeque::new(),
            max_peer_hashes: mp.max(1),
            mutable_store: HashMap::new(),
            mutable_order: VecDeque::new(),
            max_mutable_items: mm.max(1),
            pending: HashMap::new(),
            eviction_probes: HashMap::new(),
            probing_incumbents: HashSet::new(),
            probe_timeout: timeout,
            pkarr_cache: PkarrLruCache::new(DEFAULT_CACHE_SIZE),
            highest_seen: HashMap::new(),
            highest_seen_order: VecDeque::new(),
            hw_gen: 0,
            hw_persisted_gen: 0,
            ro_seen: 0,
            dropped: 0,
            spoofed_responses_dropped: 0,
            rate_limited_dropped: 0,
            sig_budget_dropped: 0,
        }));
        let running = Arc::new(AtomicBool::new(true));
        let (s2, st2, r2) = (
            socket.try_clone().map_err(ioe)?,
            Arc::clone(&state),
            Arc::clone(&running),
        );
        let actor = thread::Builder::new()
            .name("ck-dht".into())
            .spawn(move || run_actor(s2, st2, r2))
            .map_err(ioe)?;
        Ok(Self {
            socket,
            local_addr,
            persist_lock: Arc::new(Mutex::new(())),
            state,
            running,
            active_lookups: Arc::new(AtomicUsize::new(0)),
            timeout,
            state_path,
            actor: Some(actor),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }
    pub fn node_id(&self) -> [u8; 20] {
        lock_mutex_or_recover(&self.state).node_id
    }
    pub fn privacy_config(&self) -> DhtPrivacyConfig {
        lock_mutex_or_recover(&self.state).privacy
    }
    pub fn set_rate_limits(&self, limits: DhtRateLimits) {
        lock_mutex_or_recover(&self.state).rate_limiter = InboundRateLimiter::new(limits);
    }
    pub fn routing_table_len(&self) -> usize {
        let g = lock_mutex_or_recover(&self.state);
        g.routing_v4.len() + g.routing_v6.len()
    }
    pub fn routing_nodes(&self) -> Vec<CompactNodeInfo> {
        let g = lock_mutex_or_recover(&self.state);
        let mut all = g.routing_v4.all_nodes();
        all.extend(g.routing_v6.all_nodes());
        all
    }
    pub fn insert_routing_node(&self, node: CompactNodeInfo) -> bool {
        lock_mutex_or_recover(&self.state)
            .routing_for_mut(node.addr)
            .insert(node)
    }
    pub fn observe_or_insert_node(&self, candidate: CompactNodeInfo) -> bool {
        let incumbent = {
            let mut g = lock_mutex_or_recover(&self.state);
            match g.routing_for_mut(candidate.addr).insert_checked(candidate) {
                InsertOutcome::Inserted | InsertOutcome::Refreshed => return true,
                InsertOutcome::Rejected => return false,
                InsertOutcome::BucketFull { incumbent } => {
                    let inc_addr = normalize_socket_addr(incumbent.addr);
                    if g.probing_incumbents.len() >= MAX_EVICTION_PROBES
                        || !g.probing_incumbents.insert(inc_addr)
                    {
                        return false;
                    }
                    incumbent
                }
            }
        };
        let inc_addr = normalize_socket_addr(incumbent.addr);
        let alive = matches!(self.ping(inc_addr), Ok(id) if id == incumbent.id);
        let mut g = lock_mutex_or_recover(&self.state);
        g.probing_incumbents.remove(&inc_addr);
        if alive {
            g.routing_for_mut(incumbent.addr).keep_incumbent(incumbent);
            false
        } else {
            g.routing_for_mut(incumbent.addr)
                .replace_dead_incumbent(incumbent, candidate)
        }
    }
    pub fn ping(&self, addr: SocketAddr) -> Result<[u8; 20], DhtError> {
        let addr = normalize_socket_addr(addr);
        let privacy = self.privacy_config();
        if !is_routable_dht_addr_with_policy(addr, privacy.allow_private_addrs) {
            return Err(DhtError::PolicyDenied("unroutable ping target".into()));
        }
        let res = self.send_batch_queries(vec![(addr, "ping", BTreeMap::new())])?;
        let (_, r) = res.into_iter().next().ok_or(DhtError::Timeout)?;
        let resp = r?;
        let id = resp
            .dict_get(b"r")
            .and_then(|d| id20(d, b"id"))
            .ok_or_else(|| DhtError::Bencode("missing ping id".into()))?;
        if !responder_id_valid(&id, addr, privacy) {
            return Err(DhtError::PolicyDenied("invalid responder node id".into()));
        }
        Ok(id)
    }
    pub fn rotate_token_secret_now(&self) {
        lock_mutex_or_recover(&self.state).rotate_token_secret_now();
    }
    pub fn ro_queries_seen(&self) -> u64 {
        lock_mutex_or_recover(&self.state).ro_seen
    }
    pub fn inbound_queries_dropped(&self) -> u64 {
        lock_mutex_or_recover(&self.state).dropped
    }
    pub fn spoofed_responses_dropped(&self) -> u64 {
        lock_mutex_or_recover(&self.state).spoofed_responses_dropped
    }
    pub fn rate_limited_queries_dropped(&self) -> u64 {
        lock_mutex_or_recover(&self.state).rate_limited_dropped
    }
    pub fn sig_budget_dropped(&self) -> u64 {
        lock_mutex_or_recover(&self.state).sig_budget_dropped
    }
    pub fn stored_peer_hashes(&self) -> usize {
        let g = lock_mutex_or_recover(&self.state);
        let unique: HashSet<&[u8; 20]> = g.peers_v4.keys().chain(g.peers_v6.keys()).collect();
        unique.len()
    }
    pub fn stored_mutable_items(&self) -> usize {
        lock_mutex_or_recover(&self.state).mutable_store.len()
    }
    pub fn has_stored_mutable_item(&self, tgt: &[u8; 20]) -> bool {
        lock_mutex_or_recover(&self.state)
            .mutable_store
            .contains_key(tgt)
    }
    pub fn cached_pkarr_lkg(&self, z32: &str) -> Result<Option<SignedPacket>, DhtError> {
        let pk = decode_z32_pubkey(z32)?;
        let g = lock_mutex(&self.state, "dht state")?;
        Ok(g.pkarr_cache.peek_last_known_good(&pk).cloned())
    }

    fn snapshot_persisted_state(g: &ActorState) -> (PersistedDhtState, u64) {
        let mut routing_nodes = Vec::new();
        for n in g
            .routing_v4
            .all_nodes()
            .into_iter()
            .take(MAX_PERSISTED_NODES_PER_FAMILY)
            .chain(
                g.routing_v6
                    .all_nodes()
                    .into_iter()
                    .take(MAX_PERSISTED_NODES_PER_FAMILY),
            )
        {
            routing_nodes.push(PersistedNodeEntry {
                id_hex: hex::encode(n.id),
                addr: n.addr,
            });
        }
        let mut highest_seen: Vec<PersistedHighWater> = g
            .highest_seen
            .iter()
            .take(MAX_HIGHEST_SEEN_KEYS)
            .map(|(pk, hw)| PersistedHighWater {
                pubkey_hex: hex::encode(pk),
                seq: hw.seq,
                encoded_dns_hex: hw.encoded_dns.as_ref().map(hex::encode),
            })
            .collect();
        highest_seen.sort_by(|a, b| a.pubkey_hex.cmp(&b.pubkey_hex));
        (
            PersistedDhtState {
                version: PERSISTED_STATE_VERSION,
                node_id_hex: hex::encode(g.node_id),
                routing_nodes,
                highest_seen,
            },
            g.hw_gen,
        )
    }
    pub fn export_persisted_state(&self) -> PersistedDhtState {
        let g = lock_mutex_or_recover(&self.state);
        Self::snapshot_persisted_state(&g).0
    }
    fn is_configured_state_target(
        &self,
        written_dev_ino: (u64, u64),
        written_name: &std::ffi::CStr,
    ) -> bool {
        let Some(cfg_path) = self.state_path.as_deref() else {
            return false;
        };
        match VerifiedDir::open_parent_and_name(cfg_path, false) {
            Ok((cfg_dir, cfg_name)) => cfg_dir.dev_ino().is_ok_and(|cfg_di| {
                cfg_di == written_dev_ino && cfg_name.as_c_str() == written_name
            }),
            Err(_) => false,
        }
    }
    pub fn save_state(&self, path: &Path) -> Result<(), DhtError> {
        let _plk = lock_mutex(&self.persist_lock, "dht persist")?;
        let (snap, snap_gen) = {
            let g = lock_mutex(&self.state, "dht state")?;
            Self::snapshot_persisted_state(&g)
        };
        let bytes = serde_json::to_vec(&snap).map_err(ioe)?;
        let (written_dev_ino, written_name) = atomic_write_state_file(path, &bytes)?;
        if self.is_configured_state_target(written_dev_ino, &written_name) {
            let mut g = lock_mutex(&self.state, "dht state")?;
            g.hw_persisted_gen = g.hw_persisted_gen.max(snap_gen);
        }
        Ok(())
    }
    fn validate_persisted_state(ps: &PersistedDhtState) -> Result<(), DhtError> {
        if ps.version != PERSISTED_STATE_VERSION {
            return Err(DhtError::InvalidArg("unsupported state version".into()));
        }
        if ps.routing_nodes.len() > MAX_PERSISTED_NODES
            || ps.highest_seen.len() > MAX_HIGHEST_SEEN_KEYS
        {
            return Err(DhtError::PolicyDenied(
                "persisted state cap exceeded".into(),
            ));
        }
        let _ = decode_hex_fixed::<20>(&ps.node_id_hex)?;
        let (mut v4_count, mut v6_count) = (0usize, 0usize);
        for n in &ps.routing_nodes {
            let _ = decode_hex_fixed::<20>(&n.id_hex)?;
            if normalize_socket_addr(n.addr).is_ipv4() {
                v4_count += 1;
            } else {
                v6_count += 1;
            }
        }
        if v4_count > MAX_PERSISTED_NODES_PER_FAMILY || v6_count > MAX_PERSISTED_NODES_PER_FAMILY {
            return Err(DhtError::PolicyDenied(
                "persisted per-family node cap exceeded".into(),
            ));
        }
        for hw in &ps.highest_seen {
            let _ = decode_hex_fixed::<32>(&hw.pubkey_hex)?;
            if let Some(ref h) = hw.encoded_dns_hex {
                let d = hex::decode(h).map_err(|e| DhtError::InvalidArg(e.to_string()))?;
                if d.len() > MAX_DNS_PACKET_BYTES {
                    return Err(DhtError::InvalidArg("persisted DNS exceeds 1000 B".into()));
                }
            }
        }
        Ok(())
    }
    pub fn load_persisted_state(path: &Path) -> Result<Option<PersistedDhtState>, DhtError> {
        let (dir, name) = match VerifiedDir::open_parent_and_name(path, false) {
            Ok(v) => v,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(map_dirfd_err(e)),
        };
        let Some(raw) = dir
            .read_file_bounded_nofollow_optional(&name, MAX_PERSISTED_STATE_BYTES)
            .map_err(map_dirfd_err)?
        else {
            return Ok(None);
        };
        let ps: PersistedDhtState =
            serde_json::from_slice(&raw).map_err(|e| DhtError::InvalidArg(e.to_string()))?;
        Self::validate_persisted_state(&ps)?;
        Ok(Some(ps))
    }
    pub fn import_persisted_state(&self, ps: &PersistedDhtState) -> Result<usize, DhtError> {
        Self::validate_persisted_state(ps)?;
        let mut g = lock_mutex(&self.state, "dht state")?;
        let mut loaded = 0usize;
        for entry in &ps.routing_nodes {
            let id = decode_hex_fixed::<20>(&entry.id_hex)?;
            if g.routing_for_mut(entry.addr).insert(CompactNodeInfo {
                id,
                addr: entry.addr,
            }) {
                loaded += 1;
            }
        }
        for hw in &ps.highest_seen {
            let pk = decode_hex_fixed::<32>(&hw.pubkey_hex)?;
            let dns = hw
                .encoded_dns_hex
                .as_deref()
                .map(hex::decode)
                .transpose()
                .map_err(|e| DhtError::InvalidArg(e.to_string()))?;
            g.merge_high_water(pk, hw.seq, dns);
        }
        Ok(loaded)
    }

    fn send_batch_queries(&self, batch: Vec<BatchQuery>) -> Result<Vec<BatchResp>, DhtError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let (stx, srx) = mpsc::channel();
        let order: Vec<SocketAddr> = batch
            .iter()
            .map(|(a, _, _)| normalize_socket_addr(*a))
            .collect();
        let (mut inflight, mut out) = (HashMap::new(), HashMap::new());
        for (raw_target, q, args) in batch {
            let target = normalize_socket_addr(raw_target);
            match self.dispatch_single_query(target, q, args, &stx) {
                Ok(tx) => {
                    inflight.insert(target, tx);
                }
                Err(DhtError::PolicyDenied(m)) => {
                    let mut g = lock_mutex(&self.state, "dht state")?;
                    for (t, tx) in inflight {
                        g.pending.remove(&(tx, t));
                    }
                    return Err(DhtError::PolicyDenied(m));
                }
                Err(e) => {
                    out.insert(target, Err(e));
                }
            }
        }
        let dl = Instant::now() + self.timeout;
        while !inflight.is_empty() {
            let Some(rem) = dl.checked_duration_since(Instant::now()) else {
                break;
            };
            let Ok((src, resp)) = srx.recv_timeout(rem) else {
                break;
            };
            let src = normalize_socket_addr(src);
            inflight.remove(&src);
            out.insert(src, parse_krpc_response(resp));
        }
        if !inflight.is_empty() {
            let mut g = lock_mutex(&self.state, "dht state")?;
            for (t, tx) in inflight {
                g.pending.remove(&(tx, t));
                out.entry(t).or_insert(Err(DhtError::Timeout));
            }
        }
        Ok(order
            .into_iter()
            .map(|a| (a, out.remove(&a).unwrap_or(Err(DhtError::Timeout))))
            .collect())
    }

    fn dispatch_single_query(
        &self,
        target: SocketAddr,
        q: &'static str,
        args: BTreeMap<Vec<u8>, BVal>,
        stx: &PendingTx,
    ) -> Result<Vec<u8>, DhtError> {
        let target = normalize_socket_addr(target);
        let (tx, nid, ro) = {
            let mut s = lock_mutex(&self.state, "dht state")?;
            if s.pending.len().saturating_add(1) > MAX_PENDING_QUERIES {
                return Err(DhtError::PolicyDenied("pending query cap exceeded".into()));
            }
            let mut tx = Vec::new();
            for _ in 0..16 {
                let cand = csprng_bytes::<2>()?.to_vec();
                if !s.pending.contains_key(&(cand.clone(), target)) {
                    tx = cand;
                    break;
                }
            }
            if tx.is_empty() {
                return Err(DhtError::PolicyDenied(
                    "pending transaction id space exhausted".into(),
                ));
            }
            s.pending.insert((tx.clone(), target), stx.clone());
            (tx, s.node_id, !s.privacy.serve_dht)
        };
        let wire = build_krpc_query(&tx, nid, ro, q, args);
        if let Err(e) = self.socket.send_to(&wire, target) {
            if let Ok(mut g) = self.state.lock() {
                g.pending.remove(&(tx, target));
            }
            return Err(ioe(e));
        }
        Ok(tx)
    }

    fn iterative_lookup(
        &self,
        target: [u8; 20],
        seeds: &[SocketAddr],
        kind: LookupKind,
        allow_bootstrap_referral: bool,
    ) -> Result<LookupResult, DhtError> {
        let _slot = LookupSlotGuard::acquire(&self.active_lookups)?;
        let privacy = self.privacy_config();
        let allow_priv = privacy.allow_private_addrs;
        let local_is_v4 = self.local_addr.is_ipv4();
        let mut cands: Vec<(Option<[u8; 20]>, SocketAddr)> = Vec::new();
        let mut seen = HashSet::from([self.local_addr]);
        let mut explicit_seeds = HashSet::new();
        if !seeds.is_empty() {
            for &raw_a in seeds {
                let a = normalize_socket_addr(raw_a);
                if a.is_ipv4() == local_is_v4
                    && is_routable_dht_addr_with_policy(a, allow_priv)
                    && seen.insert(a)
                {
                    explicit_seeds.insert(a);
                    cands.push((None, a));
                }
            }
        } else {
            let closest = {
                let g = lock_mutex(&self.state, "dht state")?;
                g.routing_for(self.local_addr).closest(&target, KADEMLIA_K)
            };
            for n in closest {
                let a = normalize_socket_addr(n.addr);
                if a.is_ipv4() == local_is_v4
                    && responder_id_valid(&n.id, a, privacy)
                    && seen.insert(a)
                {
                    cands.push((Some(n.id), a));
                }
            }
        }
        if cands.is_empty() {
            return Err(DhtError::InvalidArg("nodes must not be empty".into()));
        }
        let (stx, srx) = mpsc::channel();
        let (mut queried, mut responded) = (HashSet::new(), BTreeMap::new());
        let (mut peers, mut items) = (BTreeSet::new(), Vec::new());
        let mut inflight: HashMap<SocketAddr, InflightLookup> = HashMap::new();
        let (mut ok_r, mut total_q, mut last_err) = (0usize, 0usize, None);
        let (qname, akey): (&'static str, &[u8]) = match kind {
            LookupKind::FindNode => ("find_node", b"target"),
            LookupKind::GetPeers => ("get_peers", b"info_hash"),
            LookupKind::GetMutable => ("get", b"target"),
        };
        let want_val = BVal::List(vec![BVal::str(if local_is_v4 { "n4" } else { "n6" })]);
        let lookup_deadline =
            Instant::now() + self.timeout.saturating_mul(MAX_ITERATIVE_HOPS as u32);

        loop {
            let now = Instant::now();
            let expired: Vec<(SocketAddr, Vec<u8>)> = inflight
                .iter()
                .filter(|(_, (_, _, sent_at))| {
                    now.saturating_duration_since(*sent_at) >= self.timeout
                })
                .map(|(&a, (tx, _, _))| (a, tx.clone()))
                .collect();
            if !expired.is_empty() {
                let mut g = lock_mutex(&self.state, "dht state")?;
                for (a, tx) in expired {
                    inflight.remove(&a);
                    g.pending.remove(&(tx, a));
                    last_err = Some(DhtError::Timeout);
                }
            }

            let kth_dist = if responded.len() >= KADEMLIA_K {
                let mut d: Vec<_> = responded
                    .values()
                    .map(|(id, _)| xor_distance(id, &target))
                    .collect();
                d.sort();
                Some(d[KADEMLIA_K - 1])
            } else {
                None
            };
            let has_closer_cand = kth_dist.is_none_or(|kth| {
                cands
                    .iter()
                    .any(|(id, _)| id.is_none_or(|i| xor_distance(&i, &target) < kth))
            });

            if has_closer_cand && now < lookup_deadline {
                cands.sort_by_key(|(id, a)| {
                    (
                        id.is_some(),
                        id.map_or([0xFF; 20], |i| xor_distance(&i, &target)),
                        *a,
                    )
                });
                while inflight.len() < KADEMLIA_ALPHA && total_q < MAX_ITERATIVE_QUERIES {
                    let Some(pos) = cands.iter().position(|(_, a)| !queried.contains(a)) else {
                        break;
                    };
                    let (cand_id, addr) = cands.remove(pos);
                    if let Some(kth) = kth_dist {
                        if cand_id.is_some_and(|i| xor_distance(&i, &target) >= kth) {
                            break;
                        }
                    }
                    queried.insert(addr);
                    total_q += 1;
                    let args = BTreeMap::from([
                        (akey.to_vec(), BVal::bytes(target)),
                        (b"want".to_vec(), want_val.clone()),
                    ]);
                    match self.dispatch_single_query(addr, qname, args, &stx) {
                        Ok(tx) => {
                            inflight.insert(addr, (tx, cand_id, Instant::now()));
                        }
                        Err(e) => {
                            last_err = Some(e);
                        }
                    }
                }
            }

            let has_useful_inflight = kth_dist.is_none_or(|kth| {
                inflight
                    .values()
                    .any(|(_, id, _)| id.is_none_or(|i| xor_distance(&i, &target) < kth))
            });
            if inflight.is_empty()
                || (!has_closer_cand && !has_useful_inflight)
                || now >= lookup_deadline
            {
                break;
            }

            let next_expiry = inflight
                .values()
                .map(|(_, _, sent_at)| *sent_at + self.timeout)
                .min()
                .unwrap()
                .min(lookup_deadline);
            let wait = next_expiry.saturating_duration_since(Instant::now());
            match srx.recv_timeout(wait) {
                Ok((raw_src, msg)) => {
                    let src = normalize_socket_addr(raw_src);
                    let Some((_, expected_cand_id, _)) = inflight.remove(&src) else {
                        continue;
                    };
                    let resp = match parse_krpc_response(msg) {
                        Ok(r) => r,
                        Err(e) => {
                            last_err = Some(e);
                            continue;
                        }
                    };
                    let Some(r) = resp.dict_get(b"r") else {
                        continue;
                    };
                    let Some(id) = id20(r, b"id") else {
                        continue;
                    };
                    // Reject responders violating advertised cand_id binding or BEP 42 / routability policy.
                    // Explicitly configured bootstrap routers (e.g., router.bittorrent.com) may use static
                    // non-BEP-42 IDs: read their `nodes`/`nodes6` referrals ONLY (never inserting the router
                    // into the routing table or accepting `values`/`token`/items from it), while enforcing
                    // strict BEP 42 + cand_id binding on every referred swarm peer.
                    let cand_mismatch = expected_cand_id.is_some_and(|exp| exp != id);
                    let id_valid = responder_id_valid(&id, src, privacy);
                    let bootstrap_referral_only = !cand_mismatch
                        && !id_valid
                        && allow_bootstrap_referral
                        && matches!(kind, LookupKind::FindNode)
                        && expected_cand_id.is_none()
                        && explicit_seeds.contains(&src);
                    if cand_mismatch || (!id_valid && !bootstrap_referral_only) {
                        last_err = Some(DhtError::PolicyDenied(
                            "responder failed BEP 42 or cand_id binding".into(),
                        ));
                        continue;
                    }
                    if bootstrap_referral_only {
                        last_err = Some(DhtError::PolicyDenied(
                            "bootstrap router failed BEP 42; no valid BEP 42 referrals responded"
                                .into(),
                        ));
                    } else {
                        ok_r += 1;
                        schedule_or_insert_node(
                            &self.socket,
                            &self.state,
                            CompactNodeInfo { id, addr: src },
                        );
                        let tok = r.get_bytes(b"token").map(ToOwned::to_owned);
                        responded
                            .entry(src)
                            .and_modify(|(eid, etok)| {
                                if *eid == id && tok.is_some() {
                                    *etok = tok.clone();
                                }
                            })
                            .or_insert((id, tok));
                    }
                    let mut found_nodes = r
                        .get_bytes(b"nodes")
                        .map(|raw| decode_compact_nodes_v4_with_policy(raw, allow_priv))
                        .unwrap_or_default();
                    found_nodes.extend(
                        r.get_bytes(b"nodes6")
                            .map(|raw| decode_compact_nodes_v6_with_policy(raw, allow_priv))
                            .unwrap_or_default(),
                    );
                    for n in found_nodes {
                        if n.addr.is_ipv4() == local_is_v4
                            && responder_id_valid(&n.id, n.addr, privacy)
                            && seen.insert(n.addr)
                        {
                            cands.push((Some(n.id), n.addr));
                        }
                    }
                    if bootstrap_referral_only {
                        continue;
                    }
                    if matches!(kind, LookupKind::GetPeers) {
                        if let Some(vs) = r.dict_get(b"values").and_then(BVal::as_list) {
                            for raw in vs.iter().filter_map(BVal::as_bytes) {
                                if peers.len() >= MAX_PEERS_PER_INFO_HASH {
                                    break;
                                }
                                if let Some(sa) = decode_compact_peer(raw, allow_priv) {
                                    peers.insert(sa);
                                }
                            }
                        }
                    }
                    if matches!(kind, LookupKind::GetMutable) {
                        if let Some(it) = parse_item_from_dict(r, MAX_UDP_MUTABLE_VALUE_BYTES) {
                            items.push(it);
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        if !inflight.is_empty() {
            let mut g = lock_mutex(&self.state, "dht state")?;
            for (addr, (tx, _, _)) in inflight {
                g.pending.remove(&(tx, addr));
            }
        }
        if ok_r == 0 {
            return Err(last_err.unwrap_or(DhtError::Timeout));
        }
        let mut list: Vec<_> = responded
            .into_iter()
            .map(|(addr, (id, tok))| (CompactNodeInfo { id, addr }, tok))
            .collect();
        list.sort_by_key(|(n, _)| (xor_distance(&n.id, &target), n.id, n.addr));
        list.truncate(KADEMLIA_K);
        Ok(LookupResult {
            responded: list,
            peers,
            items,
        })
    }

    pub fn find_node(
        &self,
        tgt: [u8; 20],
        seeds: &[SocketAddr],
    ) -> Result<Vec<CompactNodeInfo>, DhtError> {
        let lr = self.iterative_lookup(tgt, seeds, LookupKind::FindNode, false)?;
        Ok(lr.responded.into_iter().map(|(n, _)| n).collect())
    }

    pub fn resolve_bootstrap_hostnames(&self, hosts: &[&str]) -> Vec<SocketAddr> {
        let allow_priv = self.privacy_config().allow_private_addrs;
        let is_v4 = self.local_addr.is_ipv4();
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for h in hosts {
            if let Ok(iter) = h.to_socket_addrs() {
                for raw in iter {
                    let a = normalize_socket_addr(raw);
                    if a.is_ipv4() == is_v4
                        && is_routable_dht_addr_with_policy(a, allow_priv)
                        && seen.insert(a)
                    {
                        out.push(a);
                    }
                }
            }
        }
        out
    }

    pub fn bootstrap_hostnames(&self, hosts: &[&str]) -> Result<usize, DhtError> {
        let addrs = self.resolve_bootstrap_hostnames(hosts);
        if addrs.is_empty() {
            return Err(DhtError::InvalidArg(
                "no bootstrap addresses resolved".into(),
            ));
        }
        self.iterative_lookup(self.node_id(), &addrs, LookupKind::FindNode, true)?;
        Ok(self.routing_table_len())
    }

    pub fn bootstrap(&self, seeds: &[SocketAddr]) -> Result<usize, DhtError> {
        if !seeds.is_empty() {
            self.iterative_lookup(self.node_id(), seeds, LookupKind::FindNode, true)?;
            return Ok(self.routing_table_len());
        }
        self.bootstrap_hostnames(DEFAULT_BOOTSTRAP_NODES)
    }

    pub fn get_peers(&self, btih: &str, nodes: &[SocketAddr]) -> Result<Vec<SocketAddr>, DhtError> {
        let ih = btih_v2_to_dht_id(btih)?;
        Ok(self
            .iterative_lookup(ih, nodes, LookupKind::GetPeers, false)?
            .peers
            .into_iter()
            .collect())
    }

    pub fn announce_peer(
        &self,
        btih: &str,
        port: u16,
        nodes: &[SocketAddr],
    ) -> Result<usize, DhtError> {
        if !self.privacy_config().announce_peer {
            return Err(DhtError::PolicyDenied("announce_peer off".into()));
        }
        if port == 0 {
            return Err(DhtError::InvalidArg("non-zero port required".into()));
        }
        let ih = btih_v2_to_dht_id(btih)?;
        let lr = self.iterative_lookup(ih, nodes, LookupKind::GetPeers, false)?;
        let batch: Vec<_> = lr
            .responded
            .into_iter()
            .filter_map(|(n, tok)| {
                let a = BTreeMap::from([
                    (b"info_hash".to_vec(), BVal::bytes(ih)),
                    (b"implied_port".to_vec(), BVal::Int(0)),
                    (b"port".to_vec(), BVal::Int(i64::from(port))),
                    (b"token".to_vec(), BVal::bytes(tok?)),
                ]);
                Some((n.addr, "announce_peer", a))
            })
            .collect();
        if batch.is_empty() {
            return Err(DhtError::Bencode("no write tokens".into()));
        }
        let (mut stored, mut last) = (0usize, None);
        for (_, r) in self.send_batch_queries(batch)? {
            match r {
                Ok(_) => stored += 1,
                Err(e) => last = Some(e),
            }
        }
        (stored > 0)
            .then_some(stored)
            .ok_or_else(|| last.unwrap_or(DhtError::Timeout))
    }

    pub fn put_mutable_item(
        &self,
        item: &MutableItem,
        cas: Option<u64>,
        nodes: &[SocketAddr],
    ) -> Result<usize, DhtError> {
        if !self.privacy_config().publish_pkarr {
            return Err(DhtError::PolicyDenied("publish_pkarr off".into()));
        }
        item.verify_signature()?;
        let sq =
            i64::try_from(item.seq).map_err(|_| DhtError::InvalidArg("seq > i64::MAX".into()))?;
        let ci = cas
            .map(|c| i64::try_from(c).map_err(|_| DhtError::InvalidArg("cas > i64::MAX".into())))
            .transpose()?;
        let tgt = item.target_id();
        let lr = self.iterative_lookup(tgt, nodes, LookupKind::GetMutable, false)?;

        let mut verified_higher: Option<u64> = None;
        let mut verified_eq_conflict = false;
        let mut verified_best: Option<MutableItem> = None;
        let absorb_verified = |cand: &MutableItem,
                               v_hi: &mut Option<u64>,
                               v_eq: &mut bool,
                               v_best: &mut Option<MutableItem>| {
            if cand.public_key == item.public_key && cand.verify_ed25519_only().is_ok() {
                if cand.seq > item.seq {
                    *v_hi = Some(v_hi.map_or(cand.seq, |c| c.max(cand.seq)));
                } else if cand.seq == item.seq && cand != item {
                    *v_eq = true;
                }
                let newer = v_best
                    .as_ref()
                    .is_none_or(|b| (cand.seq, &cand.value) > (b.seq, &b.value));
                if newer {
                    *v_best = Some(cand.clone());
                }
            }
        };
        for it in &lr.items {
            absorb_verified(
                it,
                &mut verified_higher,
                &mut verified_eq_conflict,
                &mut verified_best,
            );
        }
        // Fail closed immediately on any cryptographically verified higher-seq or equal-seq conflict.
        if let Some(current) = verified_higher {
            return Err(DhtError::SequenceRollback {
                current,
                offered: item.seq,
            });
        }
        if verified_eq_conflict {
            return Err(DhtError::SequenceRollback {
                current: item.seq,
                offered: item.seq,
            });
        }

        let batch: Vec<_> = lr
            .responded
            .into_iter()
            .filter_map(|(n, tok)| {
                let mut a = BTreeMap::from([
                    (b"k".to_vec(), BVal::bytes(item.public_key)),
                    (b"seq".to_vec(), BVal::Int(sq)),
                    (b"sig".to_vec(), BVal::bytes(item.signature)),
                    (b"target".to_vec(), BVal::bytes(tgt)),
                    (b"v".to_vec(), BVal::bytes(item.value.clone())),
                    (b"token".to_vec(), BVal::bytes(tok?)),
                ]);
                if let Some(c) = ci {
                    a.insert(b"cas".to_vec(), BVal::Int(c));
                }
                Some((n.addr, "put", a))
            })
            .collect();
        if batch.is_empty() {
            return Err(DhtError::Bencode("no write tokens".into()));
        }

        let (mut acked_peers, mut rb_peers, mut cm_peers, mut last) =
            (Vec::new(), Vec::new(), Vec::new(), None);
        for (addr, r) in self.send_batch_queries(batch)? {
            match r {
                Ok(_) => acked_peers.push(addr),
                Err(DhtError::KrpcError { code: 302, message }) => {
                    rb_peers.push((addr, message));
                }
                Err(DhtError::KrpcError { code: 301, message }) => {
                    cm_peers.push((addr, message));
                }
                Err(e) => last = Some(e),
            }
        }

        // Probe dissenting peers for authentic signed conflicts AND probe acknowledging peers to
        // verify exact signed readback before counting them toward durable `confirmed_stored`.
        let mut confirmed_stored = 0usize;
        let ack_set: HashSet<SocketAddr> = acked_peers.iter().copied().collect();
        let probe_addrs: Vec<SocketAddr> = acked_peers
            .iter()
            .copied()
            .chain(rb_peers.iter().map(|(a, _)| *a))
            .chain(cm_peers.iter().map(|(a, _)| *a))
            .collect();
        if !probe_addrs.is_empty() {
            let probe_batch: Vec<BatchQuery> = probe_addrs
                .into_iter()
                .map(|a| {
                    (
                        a,
                        "get",
                        BTreeMap::from([(b"target".to_vec(), BVal::bytes(tgt))]),
                    )
                })
                .collect();
            for (addr, pr) in self.send_batch_queries(probe_batch)? {
                if let Ok(resp) = pr {
                    if let Some(it) = resp
                        .dict_get(b"r")
                        .and_then(|d| parse_item_from_dict(d, MAX_UDP_MUTABLE_VALUE_BYTES))
                    {
                        if ack_set.contains(&addr)
                            && it == *item
                            && it.verify_ed25519_only().is_ok()
                        {
                            confirmed_stored += 1;
                        } else {
                            absorb_verified(
                                &it,
                                &mut verified_higher,
                                &mut verified_eq_conflict,
                                &mut verified_best,
                            );
                        }
                    }
                }
            }
        }

        if let Some(current) = verified_higher {
            return Err(DhtError::SequenceRollback {
                current,
                offered: item.seq,
            });
        }
        if verified_eq_conflict {
            return Err(DhtError::SequenceRollback {
                current: item.seq,
                offered: item.seq,
            });
        }
        let total_conflicts = rb_peers.len().saturating_add(cm_peers.len());
        if let Some(exp) = cas {
            if !cm_peers.is_empty() {
                if let Some(ref v) = verified_best {
                    if v.seq > exp
                        || (v.seq != exp
                            && (confirmed_stored == 0 || total_conflicts > confirmed_stored))
                    {
                        return Err(DhtError::CasMismatch {
                            current: v.seq,
                            expected: exp,
                        });
                    }
                }
            }
        }

        // Combined 301 + 302 unverified conflict majority against confirmed_stored fails closed;
        // single-node or minority unverified errors cannot DoS a verified publish.
        if confirmed_stored > 0 {
            if total_conflicts > confirmed_stored && total_conflicts >= 2 {
                if rb_peers.len() >= cm_peers.len() {
                    return Err(DhtError::KrpcError {
                        code: 302,
                        message: rb_peers[0].1.clone(),
                    });
                }
                return Err(DhtError::KrpcError {
                    code: 301,
                    message: cm_peers[0].1.clone(),
                });
            }
            return Ok(confirmed_stored);
        }
        if let Some((_, msg)) = rb_peers.into_iter().next() {
            return Err(DhtError::KrpcError {
                code: 302,
                message: msg,
            });
        }
        if let Some((_, msg)) = cm_peers.into_iter().next() {
            return Err(DhtError::KrpcError {
                code: 301,
                message: msg,
            });
        }
        if !acked_peers.is_empty() {
            return Err(DhtError::KrpcError {
                code: 201,
                message: "put ack unconfirmed by get readback".into(),
            });
        }
        Err(last.unwrap_or(DhtError::Timeout))
    }

    pub fn put_pkarr(
        &self,
        pkt: &SignedPacket,
        cas: Option<u64>,
        nodes: &[SocketAddr],
    ) -> Result<usize, DhtError> {
        self.put_mutable_item(&pkt.to_mutable_item(), cas, nodes)
    }
    pub fn get_pkarr(
        &self,
        z32: &str,
        nodes: &[SocketAddr],
    ) -> Result<Option<SignedPacket>, DhtError> {
        self.get_pkarr_cached(z32, nodes, 0, true)
    }

    pub fn get_pkarr_cached(
        &self,
        z32: &str,
        nodes: &[SocketAddr],
        now_ms: u64,
        network_only: bool,
    ) -> Result<Option<SignedPacket>, DhtError> {
        let pk = decode_z32_pubkey(z32)?;
        if !network_only {
            let (cached_hit, dirty) = {
                let mut g = lock_mutex(&self.state, "dht state")?;
                let hw = effective_hw(
                    g.highest_seen.get(&pk),
                    g.pkarr_cache.peek_last_known_good(&pk),
                );
                let eligible = g
                    .pkarr_cache
                    .peek_last_known_good(&pk)
                    .is_some_and(|p| !is_older_than_hw(p, hw));
                let hit = if eligible {
                    g.pkarr_cache.get_fresh(&pk, now_ms)
                } else {
                    None
                };
                (hit, g.hw_persisted_gen < g.hw_gen)
            };
            if let Some(hit) = cached_hit {
                if dirty {
                    if let Some(ref p) = self.state_path {
                        self.save_state(p)?;
                    }
                }
                return Ok(Some(hit));
            }
        }
        let lr =
            self.iterative_lookup(bep44_target_id(&pk), nodes, LookupKind::GetMutable, false)?;
        let res = match resolve_most_recent_items(&pk, &lr.items) {
            Ok(v) => v,
            Err(DhtError::InvalidSignedPacket { seq }) => {
                let need_save = {
                    let mut g = lock_mutex(&self.state, "dht state")?;
                    let adv = g.record_highest_invalid(pk, seq);
                    adv || g.hw_persisted_gen < g.hw_gen
                };
                if need_save {
                    if let Some(ref p) = self.state_path {
                        self.save_state(p)?;
                    }
                }
                return Err(DhtError::InvalidSignedPacket { seq });
            }
            Err(e) => return Err(e),
        };
        let (pkt, need_save) = {
            let mut g = lock_mutex(&self.state, "dht state")?;
            let lkg = g.pkarr_cache.peek_last_known_good(&pk).cloned();
            let hw = effective_hw(g.highest_seen.get(&pk), lkg.as_ref());
            let Some(pkt) = res else { return Ok(None) };
            if is_older_than_hw(&pkt, hw) {
                if !network_only {
                    if let Some(c) = lkg.as_ref().filter(|p| !is_older_than_hw(p, hw)) {
                        let dirty = g.hw_persisted_gen < g.hw_gen;
                        drop(g);
                        if dirty {
                            if let Some(ref p) = self.state_path {
                                self.save_state(p)?;
                            }
                        }
                        return Ok(Some(c.clone()));
                    }
                }
                return Err(DhtError::RollbackDetected {
                    expected_min_seq: hw.unwrap().0,
                    got_seq: pkt.timestamp_us,
                });
            }
            let adv = g.record_highest_valid(pk, &pkt);
            g.pkarr_cache.put(pkt.clone(), now_ms);
            (pkt, adv || g.hw_persisted_gen < g.hw_gen)
        };
        if need_save {
            if let Some(ref p) = self.state_path {
                self.save_state(p)?;
            }
        }
        Ok(Some(pkt))
    }

    pub fn get_peers_with_bootstrap(
        &self,
        btih: &str,
        bootstrap: &[SocketAddr],
    ) -> Result<Vec<SocketAddr>, DhtError> {
        if !bootstrap.is_empty() && self.routing_table_len() == 0 {
            let _ = self.bootstrap(bootstrap);
        }
        if self.routing_table_len() > 0 {
            let first = self.get_peers(btih, &[]);
            if matches!(&first, Ok(p) if !p.is_empty()) || bootstrap.is_empty() {
                return first;
            }
            let _ = self.bootstrap(bootstrap);
            let retry = if self.routing_table_len() > 0 {
                self.get_peers(btih, &[])
            } else {
                first
            };
            if matches!(&retry, Ok(p) if !p.is_empty()) {
                return retry;
            }
            return match self.get_peers(btih, bootstrap) {
                Ok(p) if !p.is_empty() => Ok(p),
                Ok(empty) => retry.or(Ok(empty)),
                Err(e) => retry.or(Err(e)),
            };
        }
        self.get_peers(btih, bootstrap)
    }

    pub fn announce_peer_with_bootstrap(
        &self,
        btih: &str,
        port: u16,
        bootstrap: &[SocketAddr],
    ) -> Result<usize, DhtError> {
        if !bootstrap.is_empty() && self.routing_table_len() == 0 {
            let _ = self.bootstrap(bootstrap);
        }
        if self.routing_table_len() > 0 {
            let first = self.announce_peer(btih, port, &[]);
            if matches!(first, Ok(n) if n > 0) || bootstrap.is_empty() {
                return first;
            }
            let _ = self.bootstrap(bootstrap);
            let retry = if self.routing_table_len() > 0 {
                self.announce_peer(btih, port, &[])
            } else {
                first
            };
            if matches!(retry, Ok(n) if n > 0) {
                return retry;
            }
            return match self.announce_peer(btih, port, bootstrap) {
                Ok(n) if n > 0 => Ok(n),
                other => retry.or(other),
            };
        }
        self.announce_peer(btih, port, bootstrap)
    }

    pub fn build_libtorrent_handoff(
        &self,
        btih: &str,
        nodes: &[SocketAddr],
        ws: Vec<String>,
        listen: impl Into<String>,
    ) -> Result<LibtorrentDhtBridgeConfig, DhtError> {
        let peers = self.get_peers_with_bootstrap(btih, nodes)?;
        LibtorrentDhtBridgeConfig::new_with_addrs(btih, listen, &peers, ws)
    }

    pub fn shutdown(&mut self) -> Result<(), DhtError> {
        self.running.store(false, Ordering::SeqCst);
        let panicked = self.actor.take().is_some_and(|h| h.join().is_err());
        let save_res = if let Some(ref p) = self.state_path {
            self.save_state(p)
        } else {
            Ok(())
        };
        if panicked {
            return Err(DhtError::Io("DHT actor thread panicked".into()));
        }
        save_res
    }
}
impl Drop for CkDhtNode {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn decode_hex_fixed<const N: usize>(s: &str) -> Result<[u8; N], DhtError> {
    if s.len() != N * 2 {
        return Err(DhtError::InvalidArg("unexpected hex length".into()));
    }
    let raw = hex::decode(s).map_err(|e| DhtError::InvalidArg(e.to_string()))?;
    raw.try_into()
        .map_err(|_| DhtError::InvalidArg("unexpected decoded length".into()))
}

fn id20(v: &BVal, k: &[u8]) -> Option<[u8; 20]> {
    v.get_bytes(k)?.try_into().ok()
}
fn parse_item_from_dict(d: &BVal, max_v: usize) -> Option<MutableItem> {
    let (k, s, sq, v) = (
        d.get_bytes(b"k")?,
        d.get_bytes(b"sig")?,
        d.get_int(b"seq")?,
        d.get_bytes(b"v")?,
    );
    (k.len() == 32 && s.len() == 64 && sq >= 0 && v.len() <= max_v).then(|| MutableItem {
        public_key: k.try_into().unwrap(),
        signature: s.try_into().unwrap(),
        seq: sq as u64,
        value: v.to_vec(),
    })
}
fn parse_bep32_want(a: &BVal, src: SocketAddr) -> (bool, bool) {
    if let Some(list) = a.dict_get(b"want").and_then(BVal::as_list) {
        let mut n4 = false;
        let mut n6 = false;
        for item in list {
            match item.as_str() {
                Some("n4") => n4 = true,
                Some("n6") => n6 = true,
                _ => {}
            }
        }
        if n4 || n6 {
            return (n4, n6);
        }
    }
    (src.is_ipv4(), src.is_ipv6())
}
fn attach_nodes_bounded(
    r: &mut BTreeMap<Vec<u8>, BVal>,
    rt4: &RoutingTable,
    rt6: &RoutingTable,
    tgt: &[u8; 20],
    (want_n4, want_n6): (bool, bool),
    max_per_family: usize,
) {
    if want_n4 && max_per_family > 0 {
        let (v4, _) = encode_compact_nodes(&rt4.closest(tgt, max_per_family));
        if !v4.is_empty() {
            r.insert(b"nodes".to_vec(), BVal::bytes(v4));
        }
    }
    if want_n6 && max_per_family > 0 {
        let (_, v6) = encode_compact_nodes(&rt6.closest(tgt, max_per_family));
        if !v6.is_empty() {
            r.insert(b"nodes6".to_vec(), BVal::bytes(v6));
        }
    }
}
fn kerr_bounded(tx: Vec<u8>, code: i64, m: &str) -> Option<Vec<u8>> {
    let mut end = m.len().min(128);
    while end > 0 && !m.is_char_boundary(end) {
        end -= 1;
    }
    let e = BVal::List(vec![BVal::Int(code), BVal::str(&m[..end])]);
    let w = encode(&dict([
        ("t", BVal::bytes(tx)),
        ("y", BVal::str("e")),
        ("e", e),
    ]));
    (w.len() <= MAX_UDP_RESPONSE_BYTES).then_some(w)
}
fn reply_bounded(tx: Vec<u8>, nid: [u8; 20], mut r: BTreeMap<Vec<u8>, BVal>) -> Option<Vec<u8>> {
    r.insert(b"id".to_vec(), BVal::bytes(nid));
    let build = |rm: &BTreeMap<Vec<u8>, BVal>| {
        encode(&dict([
            ("t", BVal::bytes(tx.clone())),
            ("y", BVal::str("r")),
            ("r", BVal::Dict(rm.clone())),
        ]))
    };
    let mut wire = build(&r);
    if wire.len() <= MAX_UDP_RESPONSE_BYTES {
        return Some(wire);
    }
    // Enforce hard <= MAX_UDP_RESPONSE_BYTES amplification ceiling by shrinking nodes/values cleanly.
    for key in [b"nodes6".as_slice(), b"nodes".as_slice()] {
        if wire.len() <= MAX_UDP_RESPONSE_BYTES {
            return Some(wire);
        }
        let stride = if key == b"nodes6" { 38 } else { 26 };
        while wire.len() > MAX_UDP_RESPONSE_BYTES {
            let Some(BVal::Bytes(b)) = r.get_mut(key) else {
                break;
            };
            if b.len() > stride {
                let new_len = b.len() - stride;
                b.truncate(new_len);
            } else {
                r.remove(key);
            }
            wire = build(&r);
        }
    }
    while wire.len() > MAX_UDP_RESPONSE_BYTES {
        let Some(BVal::List(vs)) = r.get_mut(b"values".as_slice()) else {
            break;
        };
        if vs.pop().is_none() {
            r.remove(b"values".as_slice());
            break;
        }
        if vs.is_empty() {
            r.remove(b"values".as_slice());
        }
        wire = build(&r);
    }
    if wire.len() <= MAX_UDP_RESPONSE_BYTES {
        Some(wire)
    } else {
        kerr_bounded(tx, 205, "response exceeds UDP cap")
    }
}

fn run_actor(sock: UdpSocket, st: Arc<Mutex<ActorState>>, run: Arc<AtomicBool>) {
    let mut buf = [0u8; MAX_UDP_MUTABLE_VALUE_BYTES + 1_024];
    while run.load(Ordering::Relaxed) {
        {
            let Ok(mut g) = st.lock() else { break };
            g.reap_expired_eviction_probes();
        }
        let Ok((n, raw_src)) = sock.recv_from(&mut buf) else {
            continue;
        };
        let src = normalize_socket_addr(raw_src);
        let Ok(msg) = decode(&buf[..n]) else { continue };
        let (Some(tx), Some(y)) = (
            msg.get_bytes(b"t").map(ToOwned::to_owned),
            msg.get_str(b"y"),
        ) else {
            continue;
        };
        if matches!(y, "r" | "e") {
            let Ok(mut g) = st.lock() else { break };
            if let Some(ch) = g.pending.remove(&(tx.clone(), src)) {
                let _ = ch.send((src, msg));
            } else if let Some((incumbent, candidate, _)) = g.eviction_probes.remove(&(tx, src)) {
                g.probing_incumbents.remove(&src);
                let alive = y == "r"
                    && msg
                        .dict_get(b"r")
                        .and_then(|d| id20(d, b"id"))
                        .is_some_and(|id| id == incumbent.id);
                if alive {
                    g.routing_for_mut(incumbent.addr).keep_incumbent(incumbent);
                } else {
                    g.routing_for_mut(incumbent.addr)
                        .replace_dead_incumbent(incumbent, candidate);
                }
            } else {
                g.spoofed_responses_dropped += 1;
            }
        } else if y == "q" {
            let (resp_wire, eviction_ping) = handle_query(&st, tx, src, &msg);
            if let Some(w) = resp_wire {
                if w.len() <= MAX_UDP_RESPONSE_BYTES {
                    let _ = sock.send_to(&w, src);
                }
            }
            if let Some((inc_addr, ping_wire)) = eviction_ping {
                if ping_wire.len() <= MAX_UDP_RESPONSE_BYTES {
                    let _ = sock.send_to(&ping_wire, inc_addr);
                }
            }
        }
    }
}

fn handle_query(
    state: &Arc<Mutex<ActorState>>,
    tx: Vec<u8>,
    src: SocketAddr,
    msg: &BVal,
) -> (Option<Vec<u8>>, Option<EvictionPing>) {
    let Ok(mut st) = state.lock() else {
        return (None, None);
    };
    if tx.is_empty() || tx.len() > MAX_KRPC_TX_BYTES {
        st.dropped += 1;
        return (None, None);
    }
    let is_ro = msg.get_int(b"ro") == Some(1);
    if is_ro {
        st.ro_seen += 1;
    }
    if !st.privacy.serve_dht {
        st.dropped += 1;
        return (None, None);
    }
    if !st.rate_limiter.allow_query(src.ip()) {
        st.rate_limited_dropped += 1;
        return (None, None);
    }
    let (Some(q), Some(a)) = (msg.get_str(b"q"), msg.dict_get(b"a")) else {
        return (None, None);
    };
    let nid = st.node_id;
    let mut eviction_ping = None;
    if !is_ro {
        if let Some(id) = id20(a, b"id") {
            let cand = CompactNodeInfo { id, addr: src };
            if let InsertOutcome::BucketFull { incumbent } =
                st.routing_for_mut(src).insert_checked(cand)
            {
                eviction_ping = st.prepare_eviction_ping(incumbent, cand);
            }
        }
    }
    let resp = match dispatch_query(&mut st, src, q, a) {
        Ok(r) => reply_bounded(tx, nid, r),
        Err((code, m)) => kerr_bounded(tx, code, &m),
    };
    (resp, eviction_ping)
}

fn dispatch_query(
    st: &mut ActorState,
    src: SocketAddr,
    q: &str,
    a: &BVal,
) -> Result<BTreeMap<Vec<u8>, BVal>, (i64, String)> {
    let ke = |c, m: &str| (c, m.to_owned());
    match q {
        "ping" => Ok(BTreeMap::new()),
        "find_node" => {
            let tgt = id20(a, b"target").ok_or_else(|| ke(203, "bad target"))?;
            let want = parse_bep32_want(a, src);
            let mut r = BTreeMap::new();
            attach_nodes_bounded(
                &mut r,
                &st.routing_v4,
                &st.routing_v6,
                &tgt,
                want,
                KADEMLIA_K,
            );
            Ok(r)
        }
        "get_peers" => {
            let ih = id20(a, b"info_hash").ok_or_else(|| ke(203, "bad ih"))?;
            let want = parse_bep32_want(a, src);
            let tok = st.token_for(src);
            let mut r = BTreeMap::from([(b"token".to_vec(), BVal::bytes(tok))]);
            // BEP 32: `values` strictly follows query source address family; `want` controls nodes/nodes6 only.
            let mut vals = Vec::new();
            if src.is_ipv4() {
                if let Some(ps) = st.peers_v4.get(&ih) {
                    vals.extend(
                        ps.iter()
                            .take(MAX_RESPONSE_PEERS)
                            .map(|&p| BVal::bytes(encode_compact_peer_v4(p))),
                    );
                }
            } else if let Some(ps) = st.peers_v6.get(&ih) {
                vals.extend(
                    ps.iter()
                        .take(MAX_RESPONSE_PEERS)
                        .map(|&p| BVal::bytes(encode_compact_peer_v6(p))),
                );
            }
            let node_lim = if vals.is_empty() { KADEMLIA_K } else { 8 };
            if !vals.is_empty() {
                r.insert(b"values".to_vec(), BVal::List(vals));
            }
            attach_nodes_bounded(&mut r, &st.routing_v4, &st.routing_v6, &ih, want, node_lim);
            Ok(r)
        }
        "announce_peer" => {
            if !st.verify_token(src, a.get_bytes(b"token").unwrap_or(&[])) {
                return Err(ke(203, "bad token"));
            }
            let ih = id20(a, b"info_hash").ok_or_else(|| ke(203, "bad ih"))?;
            if a.get_int(b"implied_port") == Some(1) {
                return Err(ke(203, "implied_port=1 forbidden"));
            }
            let port = a
                .get_int(b"port")
                .and_then(|p| u16::try_from(p).ok())
                .filter(|&p| p > 0)
                .ok_or_else(|| ke(203, "bad port"))?;
            let sa = normalize_socket_addr(SocketAddr::new(src.ip(), port));
            if !is_routable_dht_addr_with_policy(sa, st.privacy.allow_private_addrs) {
                return Err(ke(203, "unroutable peer addr"));
            }
            st.insert_peer(ih, sa);
            Ok(BTreeMap::new())
        }
        "get" => {
            let tgt = id20(a, b"target").ok_or_else(|| ke(203, "bad target"))?;
            let want = parse_bep32_want(a, src);
            let tok = st.token_for(src);
            let mut r = BTreeMap::from([(b"token".to_vec(), BVal::bytes(tok))]);
            let mut has_v = false;
            if let Some(it) = st.get_mutable_lru(&tgt) {
                if let Ok(sq) = i64::try_from(it.seq) {
                    r.insert(b"k".to_vec(), BVal::bytes(it.public_key));
                    r.insert(b"seq".to_vec(), BVal::Int(sq));
                    r.insert(b"sig".to_vec(), BVal::bytes(it.signature));
                    if a.get_int(b"seq").is_none_or(|s| sq > s) {
                        has_v = true;
                        r.insert(b"v".to_vec(), BVal::bytes(it.value));
                    }
                }
            }
            let node_lim = if has_v { 8 } else { KADEMLIA_K };
            attach_nodes_bounded(&mut r, &st.routing_v4, &st.routing_v6, &tgt, want, node_lim);
            Ok(r)
        }
        "put" => {
            if !st.verify_token(src, a.get_bytes(b"token").unwrap_or(&[])) {
                return Err(ke(203, "bad token"));
            }
            let v = a.get_bytes(b"v").ok_or_else(|| ke(203, "incomplete put"))?;
            if v.len() > MAX_DNS_PACKET_BYTES {
                return Err(ke(205, "message (v field) too big"));
            }
            if a.get_bytes(b"salt").is_some_and(|s| !s.is_empty()) {
                return Err(ke(203, "unsupported salt"));
            }
            let item = parse_item_from_dict(a, MAX_DNS_PACKET_BYTES)
                .ok_or_else(|| ke(203, "bad k/sig/seq"))?;
            let tgt = item.target_id();
            if a.get_bytes(b"target").is_some_and(|t| t != tgt.as_slice()) {
                return Err(ke(203, "target mismatch"));
            }
            if !st.rate_limiter.allow_sig_verify(src.ip()) {
                st.sig_budget_dropped += 1;
                return Err(ke(201, "signature verification budget exceeded"));
            }
            item.verify_signature().map_err(|_| ke(206, "bad sig"))?;
            if let Some(ex) = st.mutable_store.get(&tgt) {
                let bad_cas = a
                    .get_int(b"cas")
                    .is_some_and(|c| c < 0 || (c as u64) != ex.seq);
                if bad_cas {
                    return Err((301, format!("CAS mismatch current_seq={}", ex.seq)));
                }
                if item.seq < ex.seq {
                    return Err((302, format!("seq rollback current_seq={}", ex.seq)));
                }
                if item.seq == ex.seq && item != *ex {
                    return Err((302, format!("seq conflict current_seq={}", ex.seq)));
                }
            }
            st.insert_mutable(tgt, item);
            Ok(BTreeMap::new())
        }
        _ => Err(ke(204, "unknown method")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_ip_rate_limit_runs_before_global_bucket() {
        let mut rl = InboundRateLimiter::new(DhtRateLimits {
            global_query_rps: 1,
            global_query_burst: 10,
            per_ip_query_rps: 1,
            per_ip_query_burst: 2,
            global_sig_rps: 1,
            global_sig_burst: 10,
            per_ip_sig_rps: 1,
            per_ip_sig_burst: 2,
        });
        let attacker: IpAddr = "1.1.1.1".parse().unwrap();
        let victim: IpAddr = "8.8.8.8".parse().unwrap();
        let mut att_q_ok = 0usize;
        for _ in 0..50 {
            if rl.allow_query(attacker) {
                att_q_ok += 1;
            }
        }
        assert_eq!(att_q_ok, 2);
        assert!(rl.allow_query(victim));
        assert!(rl.allow_query(victim));

        let mut att_s_ok = 0usize;
        for _ in 0..50 {
            if rl.allow_sig_verify(attacker) {
                att_s_ok += 1;
            }
        }
        assert_eq!(att_s_ok, 2);
        assert!(rl.allow_sig_verify(victim));
        assert!(rl.allow_sig_verify(victim));
    }

    #[test]
    fn shutdown_and_save_state_handle_poisoned_mutex_without_double_panic() {
        let td = std::env::temp_dir().join(format!("ck-dht-poison-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&td);
        std::fs::create_dir_all(&td).unwrap();
        let state_path = td.join("poison_state.json");
        let lo: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let privacy = DhtPrivacyConfig {
            serve_dht: false,
            allow_private_addrs: true,
            strict_bep42_on_private: false,
            ..DhtPrivacyConfig::default()
        };
        let mut node = CkDhtNode::bind_with_persisted_state(
            lo,
            privacy,
            &state_path,
            Duration::from_millis(100),
        )
        .unwrap();

        // Replace actor with a panicking thread that poisons `node.state`.
        node.running.store(false, Ordering::SeqCst);
        if let Some(h) = node.actor.take() {
            let _ = h.join();
        }
        let st_clone = Arc::clone(&node.state);
        node.actor = Some(thread::spawn(move || {
            let _guard = st_clone.lock().unwrap();
            panic!("simulated actor panic while holding state lock");
        }));
        // Wait for the simulated actor panic to poison `state`.
        while !node.state.is_poisoned() {
            thread::yield_now();
        }

        // `save_state` must fail closed with an Io error instead of panicking.
        let save_err = node.save_state(&state_path).unwrap_err();
        assert!(
            matches!(&save_err, DhtError::Io(m) if m.contains("poisoned")),
            "expected poisoned Io error, got {save_err:?}"
        );

        // `shutdown` must not double-panic and must propagate the actor join panic.
        let shut_err = node.shutdown().unwrap_err();
        assert!(
            matches!(&shut_err, DhtError::Io(m) if m.contains("panicked")),
            "expected actor panic error, got {shut_err:?}"
        );

        let _ = std::fs::remove_dir_all(&td);
    }
}
