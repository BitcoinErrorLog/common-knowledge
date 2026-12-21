// SPDX-License-Identifier: Apache-2.0

//! Sole Mainline DHT owner (`ck-dht`) bridging BEP 5 (`find_node`/`get_peers`/`announce_peer` on
//! `btih_v2[0..20]`), BEP 32 (`nodes6`), BEP 43 (`ro=1`), and BEP 44 mutable PKARR signed DNS
//! packets on a single UDP socket and actor thread with bounded XOR-distance Kademlia routing.

#![forbid(unsafe_code)]

pub mod bencode;
pub mod pkarr;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::net::{
    IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, ToSocketAddrs, UdpSocket,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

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
    "relay.pkarr.org:6881",
];
pub const DEFAULT_KRPC_TIMEOUT: Duration = Duration::from_secs(2);
pub const TOKEN_ROTATION_INTERVAL: Duration = Duration::from_secs(300);
pub const KADEMLIA_K: usize = 20;
pub const KADEMLIA_ALPHA: usize = 3;
pub const MAX_ITERATIVE_HOPS: usize = 16;
pub const MAX_ITERATIVE_QUERIES: usize = 64;
pub const MAX_PENDING_QUERIES: usize = 4_096;
pub const MAX_PEER_INFO_HASHES: usize = 1_024;
pub const MAX_PEERS_PER_INFO_HASH: usize = 256;
pub const MAX_MUTABLE_ITEMS: usize = 1_024;
const MAX_HIGHEST_SEEN_KEYS: usize = 4_096;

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

pub fn xor_distance(a: &[u8; 20], b: &[u8; 20]) -> [u8; 20] {
    std::array::from_fn(|i| a[i] ^ b[i])
}

pub fn encode_compact_nodes(nodes: &[CompactNodeInfo]) -> (Vec<u8>, Vec<u8>) {
    let (mut v4, mut v6) = (Vec::new(), Vec::new());
    for n in nodes {
        match n.addr {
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

pub fn is_routable_dht_addr(addr: SocketAddr) -> bool {
    if addr.port() == 0 {
        return false;
    }
    match addr.ip() {
        IpAddr::V4(ip) => !ip.is_unspecified() && !ip.is_broadcast() && !ip.is_multicast(),
        IpAddr::V6(ip) => !ip.is_unspecified() && !ip.is_multicast(),
    }
}

fn same_pub_subnet(a: IpAddr, b: IpAddr) -> bool {
    if a.is_loopback() || b.is_loopback() {
        return false;
    }
    match (a, b) {
        (IpAddr::V4(x), IpAddr::V4(y)) => x.octets()[..3] == y.octets()[..3],
        (IpAddr::V6(x), IpAddr::V6(y)) => x.octets()[..6] == y.octets()[..6],
        _ => false,
    }
}

pub fn decode_compact_nodes_v4(raw: &[u8]) -> Vec<CompactNodeInfo> {
    if raw.len() % 26 != 0 {
        return Vec::new();
    }
    raw.chunks_exact(26)
        .filter_map(|c| {
            let addr = SocketAddr::V4(SocketAddrV4::new(
                Ipv4Addr::new(c[20], c[21], c[22], c[23]),
                u16::from_be_bytes([c[24], c[25]]),
            ));
            is_routable_dht_addr(addr).then(|| CompactNodeInfo {
                id: c[..20].try_into().unwrap(),
                addr,
            })
        })
        .collect()
}

pub fn decode_compact_nodes_v6(raw: &[u8]) -> Vec<CompactNodeInfo> {
    if raw.len() % 38 != 0 {
        return Vec::new();
    }
    raw.chunks_exact(38)
        .filter_map(|c| {
            let oct: [u8; 16] = c[20..36].try_into().unwrap();
            let p = u16::from_be_bytes([c[36], c[37]]);
            let addr = SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::from(oct), p, 0, 0));
            is_routable_dht_addr(addr).then(|| CompactNodeInfo {
                id: c[..20].try_into().unwrap(),
                addr,
            })
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct RoutingTable {
    self_id: [u8; 20],
    buckets: Vec<VecDeque<CompactNodeInfo>>,
}
impl RoutingTable {
    pub fn new(self_id: [u8; 20]) -> Self {
        Self {
            self_id,
            buckets: vec![VecDeque::new(); 160],
        }
    }
    fn bucket_idx(&self, id: &[u8; 20]) -> Option<usize> {
        xor_distance(&self.self_id, id)
            .iter()
            .enumerate()
            .find_map(|(i, &b)| (b != 0).then_some(i * 8 + b.leading_zeros() as usize))
    }
    pub fn insert(&mut self, node: CompactNodeInfo) {
        let Some(bi) = is_routable_dht_addr(node.addr)
            .then(|| self.bucket_idx(&node.id))
            .flatten()
        else {
            return;
        };
        if let Some(p) = self.buckets[bi]
            .iter()
            .position(|n| n.id == node.id && n.addr == node.addr)
        {
            self.buckets[bi].remove(p);
            self.buckets[bi].push_back(node);
            return;
        }
        if self.buckets[bi].len() >= KADEMLIA_K {
            return;
        }
        let sub_clash = self.buckets[bi]
            .iter()
            .any(|n| n.addr != node.addr && same_pub_subnet(n.addr.ip(), node.addr.ip()));
        if sub_clash {
            return;
        }
        for bk in &mut self.buckets {
            bk.retain(|n| n.id != node.id && n.addr != node.addr);
        }
        self.buckets[bi].push_back(node);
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
        let cfg = Self {
            enable_dht: false,
            enable_upnp: false,
            enable_natpmp: false,
            enable_lsd: false,
            listen_interfaces: listen.into(),
            dht_info_hash_hex: hex::encode(btih_v2_to_dht_id(btih)?),
            injected_peers: peers.iter().map(ToString::to_string).collect(),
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
    routing: RoutingTable,
    token_secret_cur: [u8; 32],
    token_secret_prev: [u8; 32],
    token_rotated_at: Instant,
    privacy: DhtPrivacyConfig,
    peers: HashMap<[u8; 20], BTreeSet<SocketAddrV4>>,
    peer_order: VecDeque<[u8; 20]>,
    max_peer_hashes: usize,
    mutable_store: HashMap<[u8; 20], MutableItem>,
    mutable_order: VecDeque<[u8; 20]>,
    max_mutable_items: usize,
    pending: HashMap<(Vec<u8>, SocketAddr), PendingTx>,
    pkarr_cache: PkarrLruCache,
    highest_seen: HashMap<[u8; 32], HighWater>,
    highest_seen_order: VecDeque<[u8; 32]>,
    ro_seen: u64,
    dropped: u64,
    spoofed_responses_dropped: u64,
}

pub(crate) fn lru_touch<K: Eq>(q: &mut VecDeque<K>, key: K) {
    if let Some(p) = q.iter().position(|k| k == &key) {
        q.remove(p);
    }
    q.push_back(key);
}

impl ActorState {
    fn rotate_token_secret_now(&mut self) {
        if let Ok(fresh) = csprng_bytes::<32>() {
            self.token_secret_prev = self.token_secret_cur;
            self.token_secret_cur = fresh;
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
        match addr.ip() {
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
        offered == Self::compute_token(&self.token_secret_cur, addr).as_slice()
            || offered == Self::compute_token(&self.token_secret_prev, addr).as_slice()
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
    fn insert_peer(&mut self, ih: [u8; 20], peer: SocketAddrV4) {
        Self::cap_evict(
            &mut self.peers,
            &mut self.peer_order,
            self.max_peer_hashes,
            &ih,
        );
        let set = self.peers.entry(ih).or_insert_with(|| {
            self.peer_order.push_back(ih);
            BTreeSet::new()
        });
        if set.len() < MAX_PEERS_PER_INFO_HASH || set.contains(&peer) {
            set.insert(peer);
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
    fn record_highest_valid(&mut self, pk: [u8; 32], pkt: &SignedPacket) {
        Self::cap_evict(
            &mut self.highest_seen,
            &mut self.highest_seen_order,
            MAX_HIGHEST_SEEN_KEYS,
            &pk,
        );
        let cand = (pkt.timestamp_us, Some(pkt.encoded_dns.as_slice()));
        if self
            .highest_seen
            .get(&pk)
            .is_none_or(|c| cand > (c.seq, c.encoded_dns.as_deref()))
        {
            self.highest_seen.insert(
                pk,
                HighWater {
                    seq: pkt.timestamp_us,
                    encoded_dns: Some(pkt.encoded_dns.clone()),
                },
            );
        }
        lru_touch(&mut self.highest_seen_order, pk);
    }
    fn record_highest_invalid(&mut self, pk: [u8; 32], seq: u64) {
        Self::cap_evict(
            &mut self.highest_seen,
            &mut self.highest_seen_order,
            MAX_HIGHEST_SEEN_KEYS,
            &pk,
        );
        if self.highest_seen.get(&pk).is_none_or(|c| seq > c.seq) {
            self.highest_seen.insert(
                pk,
                HighWater {
                    seq,
                    encoded_dns: None,
                },
            );
        }
        lru_touch(&mut self.highest_seen_order, pk);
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
    peers: BTreeSet<SocketAddrV4>,
    items: Vec<MutableItem>,
}

pub struct CkDhtNode {
    socket: UdpSocket,
    local_addr: SocketAddr,
    state: Arc<Mutex<ActorState>>,
    running: Arc<AtomicBool>,
    timeout: Duration,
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
        Self::bind_with_node_id(a, p, csprng_bytes::<20>()?, mp, mm, to)
    }
    pub fn bind_with_node_id(
        a: SocketAddr,
        p: DhtPrivacyConfig,
        id: [u8; 20],
        mp: usize,
        mm: usize,
        timeout: Duration,
    ) -> Result<Self, DhtError> {
        let socket = UdpSocket::bind(a).map_err(ioe)?;
        let local_addr = socket.local_addr().map_err(ioe)?;
        socket
            .set_read_timeout(Some(Duration::from_millis(20)))
            .map_err(ioe)?;
        let state = Arc::new(Mutex::new(ActorState {
            node_id: id,
            routing: RoutingTable::new(id),
            token_secret_cur: csprng_bytes::<32>()?,
            token_secret_prev: csprng_bytes::<32>()?,
            token_rotated_at: Instant::now(),
            privacy: p,
            peers: HashMap::new(),
            peer_order: VecDeque::new(),
            max_peer_hashes: mp.max(1),
            mutable_store: HashMap::new(),
            mutable_order: VecDeque::new(),
            max_mutable_items: mm.max(1),
            pending: HashMap::new(),
            pkarr_cache: PkarrLruCache::new(DEFAULT_CACHE_SIZE),
            highest_seen: HashMap::new(),
            highest_seen_order: VecDeque::new(),
            ro_seen: 0,
            dropped: 0,
            spoofed_responses_dropped: 0,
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
            state,
            running,
            timeout,
            actor: Some(actor),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }
    pub fn node_id(&self) -> [u8; 20] {
        self.state.lock().unwrap().node_id
    }
    pub fn privacy_config(&self) -> DhtPrivacyConfig {
        self.state.lock().unwrap().privacy
    }
    pub fn routing_table_len(&self) -> usize {
        self.state.lock().unwrap().routing.len()
    }
    pub fn insert_routing_node(&self, node: CompactNodeInfo) {
        self.state.lock().unwrap().routing.insert(node);
    }
    pub fn rotate_token_secret_now(&self) {
        self.state.lock().unwrap().rotate_token_secret_now();
    }
    pub fn ro_queries_seen(&self) -> u64 {
        self.state.lock().unwrap().ro_seen
    }
    pub fn inbound_queries_dropped(&self) -> u64 {
        self.state.lock().unwrap().dropped
    }
    pub fn spoofed_responses_dropped(&self) -> u64 {
        self.state.lock().unwrap().spoofed_responses_dropped
    }
    pub fn stored_peer_hashes(&self) -> usize {
        self.state.lock().unwrap().peers.len()
    }
    pub fn stored_mutable_items(&self) -> usize {
        self.state.lock().unwrap().mutable_store.len()
    }
    pub fn has_stored_mutable_item(&self, tgt: &[u8; 20]) -> bool {
        self.state.lock().unwrap().mutable_store.contains_key(tgt)
    }
    pub fn cached_pkarr_lkg(&self, z32: &str) -> Result<Option<SignedPacket>, DhtError> {
        let pk = decode_z32_pubkey(z32)?;
        let g = self.state.lock().unwrap();
        Ok(g.pkarr_cache.peek_last_known_good(&pk).cloned())
    }

    fn send_batch_queries(&self, batch: Vec<BatchQuery>) -> Result<Vec<BatchResp>, DhtError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let (stx, srx) = mpsc::channel();
        let order: Vec<SocketAddr> = batch.iter().map(|(a, _, _)| *a).collect();
        let mut prep = Vec::with_capacity(batch.len());
        for (target, q, args) in batch {
            prep.push((target, q, args, csprng_bytes::<8>()?.to_vec()));
        }
        let (nid, ro) = {
            let mut s = self.state.lock().unwrap();
            if s.pending.len().saturating_add(prep.len()) > MAX_PENDING_QUERIES {
                return Err(DhtError::PolicyDenied("pending query cap exceeded".into()));
            }
            for (target, _, _, tx) in &prep {
                s.pending.insert((tx.clone(), *target), stx.clone());
            }
            (s.node_id, !s.privacy.serve_dht)
        };
        let (mut inflight, mut out) = (HashMap::new(), HashMap::new());
        for (target, q, mut args, tx) in prep {
            args.insert(b"id".to_vec(), BVal::bytes(nid));
            let mut msg = BTreeMap::from([
                (b"t".to_vec(), BVal::bytes(tx.clone())),
                (b"y".to_vec(), BVal::str("q")),
                (b"q".to_vec(), BVal::str(q)),
                (b"a".to_vec(), BVal::Dict(args)),
            ]);
            if ro {
                msg.insert(b"ro".to_vec(), BVal::Int(1));
            }
            if let Err(e) = self.socket.send_to(&encode(&BVal::Dict(msg)), target) {
                self.state.lock().unwrap().pending.remove(&(tx, target));
                out.insert(target, Err(ioe(e)));
            } else {
                inflight.insert(target, tx);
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
            inflight.remove(&src);
            let res = if resp.get_str(b"y") == Some("e") {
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
            };
            out.insert(src, res);
        }
        if !inflight.is_empty() {
            let mut g = self.state.lock().unwrap();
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

    fn iterative_lookup(
        &self,
        target: [u8; 20],
        seeds: &[SocketAddr],
        kind: LookupKind,
    ) -> Result<LookupResult, DhtError> {
        let mut cands: Vec<(Option<[u8; 20]>, SocketAddr)> = Vec::new();
        let mut seen = HashSet::from([self.local_addr]);
        if !seeds.is_empty() {
            for &a in seeds {
                if is_routable_dht_addr(a) && seen.insert(a) {
                    cands.push((None, a));
                }
            }
        } else {
            for n in self
                .state
                .lock()
                .unwrap()
                .routing
                .closest(&target, KADEMLIA_K)
            {
                if seen.insert(n.addr) {
                    cands.push((Some(n.id), n.addr));
                }
            }
        }
        if cands.is_empty() {
            return Err(DhtError::InvalidArg("nodes must not be empty".into()));
        }
        let (mut queried, mut responded) = (HashSet::new(), BTreeMap::new());
        let (mut peers, mut items) = (BTreeSet::new(), Vec::new());
        let (mut ok_r, mut total_q, mut hops, mut last_err) = (0usize, 0usize, 0usize, None);
        let (qname, akey): (&'static str, &[u8]) = match kind {
            LookupKind::FindNode => ("find_node", b"target"),
            LookupKind::GetPeers => ("get_peers", b"info_hash"),
            LookupKind::GetMutable => ("get", b"target"),
        };

        while hops < MAX_ITERATIVE_HOPS && total_q < MAX_ITERATIVE_QUERIES {
            cands.sort_by_key(|(id, a)| {
                (
                    id.is_some(),
                    id.map_or([0xFF; 20], |i| xor_distance(&i, &target)),
                    *a,
                )
            });
            let mut batch = Vec::new();
            for &(_, a) in &cands {
                if batch.len() >= KADEMLIA_ALPHA || total_q + batch.len() >= MAX_ITERATIVE_QUERIES {
                    break;
                }
                if queried.insert(a) {
                    batch.push((
                        a,
                        qname,
                        BTreeMap::from([(akey.to_vec(), BVal::bytes(target))]),
                    ));
                }
            }
            if batch.is_empty() {
                break;
            }
            total_q += batch.len();
            hops += 1;
            for (src, res) in self.send_batch_queries(batch)? {
                let Ok(resp) = res else {
                    last_err = res.err();
                    continue;
                };
                ok_r += 1;
                let Some(r) = resp.dict_get(b"r") else {
                    continue;
                };
                if let Some(id) = id20(r, b"id") {
                    self.state
                        .lock()
                        .unwrap()
                        .routing
                        .insert(CompactNodeInfo { id, addr: src });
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
                    .map(decode_compact_nodes_v4)
                    .unwrap_or_default();
                found_nodes.extend(
                    r.get_bytes(b"nodes6")
                        .map(decode_compact_nodes_v6)
                        .unwrap_or_default(),
                );
                for n in found_nodes {
                    if seen.insert(n.addr) {
                        cands.push((Some(n.id), n.addr));
                    }
                }
                if matches!(kind, LookupKind::GetPeers) {
                    if let Some(vs) = r.dict_get(b"values").and_then(BVal::as_list) {
                        for b in vs
                            .iter()
                            .filter_map(BVal::as_bytes)
                            .filter(|b| b.len() == 6)
                        {
                            let ip = Ipv4Addr::new(b[0], b[1], b[2], b[3]);
                            let sa = SocketAddrV4::new(ip, u16::from_be_bytes([b[4], b[5]]));
                            if is_routable_dht_addr(SocketAddr::V4(sa)) {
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
            cands.retain(|(_, a)| !queried.contains(a));
            if responded.len() >= KADEMLIA_K {
                let mut d: Vec<_> = responded
                    .values()
                    .map(|(id, _)| xor_distance(id, &target))
                    .collect();
                d.sort();
                if !cands
                    .iter()
                    .any(|(id, _)| id.is_none_or(|i| xor_distance(&i, &target) < d[KADEMLIA_K - 1]))
                {
                    break;
                }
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
        let lr = self.iterative_lookup(tgt, seeds, LookupKind::FindNode)?;
        Ok(lr.responded.into_iter().map(|(n, _)| n).collect())
    }

    pub fn bootstrap(&self, seeds: &[SocketAddr]) -> Result<usize, DhtError> {
        let addrs: Vec<SocketAddr> = if !seeds.is_empty() {
            seeds.to_vec()
        } else {
            DEFAULT_BOOTSTRAP_NODES
                .iter()
                .flat_map(|h| h.to_socket_addrs().into_iter().flatten())
                .collect()
        };
        if addrs.is_empty() {
            return Err(DhtError::InvalidArg(
                "no bootstrap addresses resolved".into(),
            ));
        }
        self.find_node(self.node_id(), &addrs)?;
        Ok(self.routing_table_len())
    }

    pub fn get_peers(
        &self,
        btih: &str,
        nodes: &[SocketAddr],
    ) -> Result<Vec<SocketAddrV4>, DhtError> {
        let ih = btih_v2_to_dht_id(btih)?;
        Ok(self
            .iterative_lookup(ih, nodes, LookupKind::GetPeers)?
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
        let lr = self.iterative_lookup(ih, nodes, LookupKind::GetPeers)?;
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
        let lr = self.iterative_lookup(item.target_id(), nodes, LookupKind::GetMutable)?;
        let batch: Vec<_> = lr
            .responded
            .into_iter()
            .filter_map(|(n, tok)| {
                let mut a = BTreeMap::from([
                    (b"k".to_vec(), BVal::bytes(item.public_key)),
                    (b"seq".to_vec(), BVal::Int(sq)),
                    (b"sig".to_vec(), BVal::bytes(item.signature)),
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
        let (mut stored, mut rb, mut cm, mut last) = (0usize, None::<u64>, None::<u64>, None);
        for (_, r) in self.send_batch_queries(batch)? {
            match r {
                Ok(_) => stored += 1,
                Err(DhtError::KrpcError { code: 302, message }) => {
                    let c = parse_current_seq(&message).unwrap_or(item.seq);
                    rb = Some(rb.map_or(c, |x| x.max(c)));
                }
                Err(DhtError::KrpcError { code: 301, message }) => {
                    let c = parse_current_seq(&message).unwrap_or(0);
                    cm = Some(cm.map_or(c, |x| x.max(c)));
                }
                Err(e) => last = Some(e),
            }
        }
        if let Some(current) = rb {
            return Err(DhtError::SequenceRollback {
                current,
                offered: item.seq,
            });
        }
        if let Some(current) = cm {
            return Err(DhtError::CasMismatch {
                current,
                expected: cas.unwrap_or(0),
            });
        }
        (stored > 0)
            .then_some(stored)
            .ok_or_else(|| last.unwrap_or(DhtError::Timeout))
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
            let mut g = self.state.lock().unwrap();
            let hw = effective_hw(
                g.highest_seen.get(&pk),
                g.pkarr_cache.peek_last_known_good(&pk),
            );
            let eligible = g
                .pkarr_cache
                .peek_last_known_good(&pk)
                .is_some_and(|p| !is_older_than_hw(p, hw));
            if eligible {
                if let Some(hit) = g.pkarr_cache.get_fresh(&pk, now_ms) {
                    return Ok(Some(hit));
                }
            }
        }
        let lr = self.iterative_lookup(bep44_target_id(&pk), nodes, LookupKind::GetMutable)?;
        let res = match resolve_most_recent_items(&pk, &lr.items) {
            Ok(v) => v,
            Err(DhtError::InvalidSignedPacket { seq }) => {
                self.state.lock().unwrap().record_highest_invalid(pk, seq);
                return Err(DhtError::InvalidSignedPacket { seq });
            }
            Err(e) => return Err(e),
        };
        let mut g = self.state.lock().unwrap();
        let lkg = g.pkarr_cache.peek_last_known_good(&pk).cloned();
        let hw = effective_hw(g.highest_seen.get(&pk), lkg.as_ref());
        let Some(pkt) = res else { return Ok(None) };
        if is_older_than_hw(&pkt, hw) {
            if !network_only {
                if let Some(c) = lkg.as_ref().filter(|p| !is_older_than_hw(p, hw)) {
                    return Ok(Some(c.clone()));
                }
            }
            return Err(DhtError::RollbackDetected {
                expected_min_seq: hw.unwrap().0,
                got_seq: pkt.timestamp_us,
            });
        }
        g.record_highest_valid(pk, &pkt);
        g.pkarr_cache.put(pkt.clone(), now_ms);
        Ok(Some(pkt))
    }

    pub fn build_libtorrent_handoff(
        &self,
        btih: &str,
        nodes: &[SocketAddr],
        ws: Vec<String>,
        listen: impl Into<String>,
    ) -> Result<LibtorrentDhtBridgeConfig, DhtError> {
        LibtorrentDhtBridgeConfig::new(btih, listen, &self.get_peers(btih, nodes)?, ws)
    }

    pub fn shutdown(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        if let Some(h) = self.actor.take() {
            let _ = h.join();
        }
    }
}
impl Drop for CkDhtNode {
    fn drop(&mut self) {
        self.shutdown();
    }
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
fn parse_current_seq(msg: &str) -> Option<u64> {
    msg.split("current_seq=")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}
fn attach_nodes(r: &mut BTreeMap<Vec<u8>, BVal>, rt: &RoutingTable, tgt: &[u8; 20]) {
    let (v4, v6) = encode_compact_nodes(&rt.closest(tgt, KADEMLIA_K));
    if !v4.is_empty() {
        r.insert(b"nodes".to_vec(), BVal::bytes(v4));
    }
    if !v6.is_empty() {
        r.insert(b"nodes6".to_vec(), BVal::bytes(v6));
    }
}
fn reply(tx: Vec<u8>, nid: [u8; 20], mut r: BTreeMap<Vec<u8>, BVal>) -> Vec<u8> {
    r.insert(b"id".to_vec(), BVal::bytes(nid));
    encode(&dict([
        ("t", BVal::bytes(tx)),
        ("y", BVal::str("r")),
        ("r", BVal::Dict(r)),
    ]))
}
fn kerr(tx: Vec<u8>, code: i64, m: &str) -> Vec<u8> {
    let e = BVal::List(vec![BVal::Int(code), BVal::str(m)]);
    encode(&dict([
        ("t", BVal::bytes(tx)),
        ("y", BVal::str("e")),
        ("e", e),
    ]))
}

fn run_actor(sock: UdpSocket, st: Arc<Mutex<ActorState>>, run: Arc<AtomicBool>) {
    let mut buf = [0u8; MAX_UDP_MUTABLE_VALUE_BYTES + 1_024];
    while run.load(Ordering::Relaxed) {
        let Ok((n, src)) = sock.recv_from(&mut buf) else {
            continue;
        };
        let Ok(msg) = decode(&buf[..n]) else { continue };
        let (Some(tx), Some(y)) = (
            msg.get_bytes(b"t").map(ToOwned::to_owned),
            msg.get_str(b"y"),
        ) else {
            continue;
        };
        if matches!(y, "r" | "e") {
            let mut g = st.lock().unwrap();
            if let Some(ch) = g.pending.remove(&(tx, src)) {
                let _ = ch.send((src, msg));
            } else {
                g.spoofed_responses_dropped += 1;
            }
        } else if y == "q" {
            if let Some(w) = handle_query(&st, tx, src, &msg) {
                let _ = sock.send_to(&w, src);
            }
        }
    }
}

fn handle_query(
    state: &Arc<Mutex<ActorState>>,
    tx: Vec<u8>,
    src: SocketAddr,
    msg: &BVal,
) -> Option<Vec<u8>> {
    let mut st = state.lock().unwrap();
    let is_ro = msg.get_int(b"ro") == Some(1);
    if is_ro {
        st.ro_seen += 1;
    }
    if !st.privacy.serve_dht {
        st.dropped += 1;
        return None;
    }
    let (q, a, nid) = (msg.get_str(b"q")?, msg.dict_get(b"a")?, st.node_id);
    if !is_ro {
        if let Some(id) = id20(a, b"id") {
            st.routing.insert(CompactNodeInfo { id, addr: src });
        }
    }
    match dispatch_query(&mut st, src, q, a) {
        Ok(r) => Some(reply(tx, nid, r)),
        Err((code, m)) => Some(kerr(tx, code, &m)),
    }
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
            let mut r = BTreeMap::new();
            attach_nodes(&mut r, &st.routing, &tgt);
            Ok(r)
        }
        "get_peers" => {
            let ih = id20(a, b"info_hash").ok_or_else(|| ke(203, "bad ih"))?;
            let tok = st.token_for(src);
            let mut r = BTreeMap::from([(b"token".to_vec(), BVal::bytes(tok))]);
            if let Some(ps) = st.peers.get(&ih) {
                let vals = ps
                    .iter()
                    .map(|p| {
                        let (o, b) = (p.ip().octets(), p.port().to_be_bytes());
                        BVal::bytes([o[0], o[1], o[2], o[3], b[0], b[1]])
                    })
                    .collect();
                r.insert(b"values".to_vec(), BVal::List(vals));
            }
            attach_nodes(&mut r, &st.routing, &ih);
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
            if let IpAddr::V4(v4) = src.ip() {
                let sa = SocketAddrV4::new(v4, port);
                if is_routable_dht_addr(SocketAddr::V4(sa)) {
                    st.insert_peer(ih, sa);
                }
            }
            Ok(BTreeMap::new())
        }
        "get" => {
            let tgt = id20(a, b"target").ok_or_else(|| ke(203, "bad target"))?;
            let tok = st.token_for(src);
            let mut r = BTreeMap::from([(b"token".to_vec(), BVal::bytes(tok))]);
            if let Some(it) = st.get_mutable_lru(&tgt) {
                if let Ok(sq) = i64::try_from(it.seq) {
                    r.insert(b"k".to_vec(), BVal::bytes(it.public_key));
                    r.insert(b"seq".to_vec(), BVal::Int(sq));
                    r.insert(b"sig".to_vec(), BVal::bytes(it.signature));
                    if a.get_int(b"seq").is_none_or(|s| sq > s) {
                        r.insert(b"v".to_vec(), BVal::bytes(it.value));
                    }
                }
            }
            attach_nodes(&mut r, &st.routing, &tgt);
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
            let item = parse_item_from_dict(a, MAX_DNS_PACKET_BYTES)
                .ok_or_else(|| ke(203, "bad k/sig/seq"))?;
            item.verify_signature().map_err(|_| ke(206, "bad sig"))?;
            let tgt = item.target_id();
            if let Some(ex) = st.mutable_store.get(&tgt) {
                let bad_cas = a
                    .get_int(b"cas")
                    .is_some_and(|c| c < 0 || (c as u64) != ex.seq);
                if bad_cas {
                    return Err((301, format!("CAS mismatch current_seq={}", ex.seq)));
                }
                if item.seq <= ex.seq {
                    return Err((302, format!("seq rollback current_seq={}", ex.seq)));
                }
            }
            st.insert_mutable(tgt, item);
            Ok(BTreeMap::new())
        }
        _ => Err(ke(204, "unknown method")),
    }
}
