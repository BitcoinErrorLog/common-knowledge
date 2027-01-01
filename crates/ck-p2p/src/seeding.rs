// SPDX-License-Identifier: Apache-2.0

//! Opt-in seeding privacy, exit code `24`, canonical store-root purge, and `libtorrent` isolation.

use std::collections::BTreeMap;
use std::fs;
use std::net::{IpAddr, SocketAddr, SocketAddrV4};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use ck_core::paths::compute_bundle_merkle_blake3;
use ck_dht::{CkDhtNode, DhtPrivacyConfig, LibtorrentDhtBridgeConfig};
use serde::{Deserialize, Serialize};

use crate::bep52::{
    parse_and_verify_v2_torrent, verify_torrent_matches_descriptor, TorrentBundleDescriptor,
};
use crate::https_range::{
    create_dir_0700, ensure_verified_marker_at, fetch_verified_bundle, finalize_staging_to_target,
    is_public_unicast_ip, migrate_legacy_verified_marker, parse_and_validate_url, preflight_desc,
    reject_symlink, safe_join, verified_marker_path, verify_existing_bundle_dir, HttpMirrorClient,
    MirrorFetchConfig,
};
use crate::{
    ok_e, some_e, P2pError, P2pError::Bep52 as B, P2pError::Integrity as I, P2pError::Policy as P,
    P2pError::RangeProtocol as R, P2pError::SeedingUnavailable as SU, P2pError::Ssrf as S,
};

pub const EXIT_CODE_SEEDING_UNAVAILABLE: u8 = 24;
pub const DEFAULT_BT_DOWNLOAD_TIMEOUT_SECS: u64 = 300;
const WORKER_OUTPUT_CAP_BYTES: usize = 65_536;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodePrivacyPolicy {
    pub allow_seeding: bool,
    pub allow_private_ip_mirrors: bool,
    pub max_upload_kbps: u64,
}
impl Default for NodePrivacyPolicy {
    fn default() -> Self {
        Self {
            allow_seeding: false,
            allow_private_ip_mirrors: false,
            max_upload_kbps: 20_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedingPolicy {
    pub enabled: bool,
    pub acknowledged_ip_exposure: bool,
    pub serve_dht: bool,
    pub announce_peer: bool,
    pub publish_pkarr: bool,
    pub max_upload_kib_s: u32,
    pub max_seed_peers: u16,
    pub prefer_utp_ledbat: bool,
    pub bind_interface: Option<String>,
    pub bt_listen_port: Option<u16>,
}
impl Default for SeedingPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            acknowledged_ip_exposure: false,
            serve_dht: false,
            announce_peer: false,
            publish_pkarr: false,
            max_upload_kib_s: 2_048,
            max_seed_peers: 32,
            prefer_utp_ledbat: true,
            bind_interface: None,
            bt_listen_port: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedingRegistry {
    pub acknowledged_ip_exposure: bool,
    pub bundles: BTreeMap<String, SeededBundleEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeededBundleEntry {
    pub bundle_merkle_blake3: String,
    pub btih_v2: String,
    pub verified_dir: String,
    pub bt_listen_port: u16,
}

impl SeedingRegistry {
    pub fn load(path: &Path) -> Result<Self, P2pError> {
        const MAX_REGISTRY_BYTES: u64 = 1_048_576;
        let (dir, name) = match ck_dirfd::VerifiedDir::open_parent_and_name(path, false) {
            Ok(v) => v,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(P(e.to_string())),
        };
        let Some(raw) = dir
            .read_file_bounded_nofollow_optional(&name, MAX_REGISTRY_BYTES)
            .map_err(|e| P(e.to_string()))?
        else {
            return Ok(Self::default());
        };
        ck_core::jcs::parse_strict_ijson_safe(&raw).map_err(|e| P(e.0))?;
        serde_json::from_slice(&raw).map_err(|e| P(e.to_string()))
    }
    pub fn save(&self, path: &Path) -> Result<(), P2pError> {
        let (dir, name) = ck_dirfd::VerifiedDir::open_parent_and_name(path, true)
            .map_err(|e| P(e.to_string()))?;
        let payload = serde_json::to_vec_pretty(self).map_err(|e| P(e.to_string()))?;
        for _ in 0..4 {
            let tmp = ck_dirfd::append_cstr_suffix(&name, &format!(".{}.tmp", rand_hex16()?))
                .map_err(|e| P(e.to_string()))?;
            match dir.atomic_write_synced(&name, &tmp, &payload) {
                Ok(()) => return Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e.into()),
            }
        }
        Err(P("registry temporary name retries exhausted".into()))
    }
    pub fn add_bundle(
        &mut self,
        b: &TorrentBundleDescriptor,
        vdir: &Path,
        port: u16,
        ack: bool,
        node: &NodePrivacyPolicy,
    ) -> Result<SeededBundleEntry, P2pError> {
        let bto = b.transports.bittorrent_v2.as_ref();
        let bt = some_e(bto, SU, "CK_SEEDING_UNAVAILABLE")?;
        let ok = node.allow_seeding && (ack || self.acknowledged_ip_exposure) && port > 0;
        ok_e(ok, P, "seeding policy/ack/port failed")?;
        let e = SeededBundleEntry {
            bundle_merkle_blake3: b.bundle_merkle_blake3.clone(),
            btih_v2: bt.btih_v2.clone(),
            verified_dir: vdir.to_string_lossy().into_owned(),
            bt_listen_port: port,
        };
        let revalidated = revalidate_seeded_bundle(&b.bundle_merkle_blake3, &e)?;
        ok_e(
            revalidated.bundle_merkle_blake3 == b.bundle_merkle_blake3
                && revalidated.files == b.files,
            I,
            "seed descriptor differs from verified marker",
        )?;
        self.acknowledged_ip_exposure = true;
        let k = e.bundle_merkle_blake3.clone();
        self.bundles.insert(k, e.clone());
        Ok(e)
    }
    pub fn remove_bundle(
        &mut self,
        id: &str,
        purge: bool,
        sr: Option<&Path>,
    ) -> Result<Option<SeededBundleEntry>, P2pError> {
        if let Some(entry) = purge.then(|| self.bundles.get(id)).flatten() {
            let root = some_e(sr, P, "--store-root required")?;
            let p = PathBuf::from(&entry.verified_dir);
            if p.exists() {
                let is_sym = fs::symlink_metadata(&p)?.file_type().is_symlink();
                ok_e(!is_sym, P, "symlink")?;
                let (cr, cp) = (fs::canonicalize(root)?, fs::canonicalize(&p)?);
                ok_e(cp.starts_with(&cr) && cp != cr, P, "outside store_root")?;
                fs::remove_dir_all(&cp)?;
                if let Ok(mp) = verified_marker_path(&cp) {
                    if let Ok(mm) = fs::symlink_metadata(&mp) {
                        ok_e(!mm.file_type().is_symlink(), P, "symlink")?;
                        let mp_parent = some_e(mp.parent(), P, "marker parent")?;
                        let mp_name = some_e(mp.file_name(), P, "marker name")?;
                        let cmp = fs::canonicalize(mp_parent)?.join(mp_name);
                        ok_e(cmp.starts_with(&cr) && cmp != cr, P, "outside store_root")?;
                        fs::remove_file(&cmp)?;
                    }
                }
            }
        }
        Ok(self.bundles.remove(id))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibtorrentIsolationConfig {
    #[serde(flatten)]
    pub bridge: LibtorrentDhtBridgeConfig,
    pub anonymous_mode: bool,
    pub prefer_utp_ledbat: bool,
    pub unchoke_slots_limit: u16,
    pub seed_choking_algorithm: String,
    pub seed_mode: bool,
    pub upload_mode: bool,
    pub share_mode: bool,
    pub reject_peer_requests: bool,
    pub max_upload_kib_s: u32,
    pub max_connections: u16,
    pub btih_v2: String,
    pub allow_private_web_seeds: bool,
}

fn validate_web_seed_url_policy(url: &str, allow_private: bool) -> Result<String, P2pError> {
    let parsed = parse_and_validate_url(url, allow_private)?;
    if !allow_private {
        if let Ok(ip) = IpAddr::from_str(&parsed.host) {
            ok_e(is_public_unicast_ip(ip), S, "private web_seed IP rejected")?;
        } else {
            let low = parsed.host.to_ascii_lowercase();
            ok_e(
                low != "localhost" && low != "localhost.localdomain",
                S,
                "private web_seed host rejected",
            )?;
        }
    }
    Ok(url.to_owned())
}

pub fn build_libtorrent_config(
    b: &TorrentBundleDescriptor,
    peers: &[SocketAddrV4],
    pol: &SeedingPolicy,
    node: &NodePrivacyPolicy,
) -> Result<LibtorrentIsolationConfig, P2pError> {
    let bt_opt = b.transports.bittorrent_v2.as_ref();
    if pol.enabled {
        ok_e(bt_opt.is_some(), SU, "CK_SEEDING_UNAVAILABLE")?;
        let pok = node.allow_seeding && pol.acknowledged_ip_exposure;
        ok_e(pok, P, "policy/ack")?;
    }
    let en = pol.enabled && node.allow_seeding;
    let bt = some_e(bt_opt, P2pError::Bep52, "no bt")?;
    let listen = if en {
        let port = some_e(pol.bt_listen_port.filter(|&p| p > 0), P, "port")?;
        let iface = pol.bind_interface.as_deref().unwrap_or("0.0.0.0");
        format!("{iface}:{port}")
    } else {
        "127.0.0.1:0".into()
    };
    let cap = u32::try_from(node.max_upload_kbps / 8).unwrap_or(u32::MAX);
    // Validate mirror SSRF policy fail-closed, but keep libtorrent web_seeds empty so
    // BEP 19 HTTPS retrieval stays exclusively in hardened Rust HttpMirrorClient.
    for m in b
        .transports
        .https_mirrors
        .iter()
        .filter(|m| m.bep19_webseed)
    {
        let _ = validate_web_seed_url_policy(&m.base_url, node.allow_private_ip_mirrors)?;
    }
    let bridge = LibtorrentDhtBridgeConfig::new(&bt.btih_v2, listen, peers, Vec::new())
        .map_err(|e| P(e.to_string()))?;
    Ok(LibtorrentIsolationConfig {
        bridge,
        anonymous_mode: true,
        prefer_utp_ledbat: pol.prefer_utp_ledbat,
        unchoke_slots_limit: if en { 8 } else { 0 },
        seed_choking_algorithm: "fastest_upload".into(),
        seed_mode: false,
        upload_mode: false,
        share_mode: false,
        reject_peer_requests: !en,
        max_upload_kib_s: if en { pol.max_upload_kib_s.min(cap) } else { 0 },
        max_connections: pol.max_seed_peers,
        btih_v2: bt.btih_v2.clone(),
        allow_private_web_seeds: node.allow_private_ip_mirrors,
    })
}

pub fn build_libtorrent_worker_command(
    w: &Path,
    t: &Path,
    d: &Path,
    c: &Path,
    seed: bool,
) -> Vec<String> {
    let m = if seed { "--seed" } else { "--zero-upload" };
    let (w, t, d, c) = (w.display(), t.display(), d.display(), c.display());
    let s =
        format!("python3\0{w}\0--torrent\0{t}\0--dir\0{d}\0--config\0{c}\0--enable-dht=false\0{m}");
    s.split('\0').map(String::from).collect()
}

pub fn default_worker_script_path() -> PathBuf {
    let from_manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("ck_bt_worker.py");
    if from_manifest.is_file() {
        return from_manifest;
    }
    PathBuf::from("crates/ck-p2p/scripts/ck_bt_worker.py")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchTransport {
    Bt,
    Https,
    Auto,
}

impl FromStr for FetchTransport {
    type Err = P2pError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bt" => Ok(Self::Bt),
            "https" => Ok(Self::Https),
            "auto" => Ok(Self::Auto),
            _ => Err(P(format!(
                "invalid --transport '{s}' (expected bt|https|auto)"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BtFetchOptions {
    pub dht_bootstrap: Vec<SocketAddr>,
    pub explicit_peers: Vec<SocketAddrV4>,
    pub worker_script: Option<PathBuf>,
    pub python_bin: String,
    pub bt_download_timeout: Duration,
    pub node_policy: NodePrivacyPolicy,
    pub seeding_policy: SeedingPolicy,
}

impl Default for BtFetchOptions {
    fn default() -> Self {
        Self {
            dht_bootstrap: Vec::new(),
            explicit_peers: Vec::new(),
            worker_script: None,
            python_bin: "python3".into(),
            bt_download_timeout: Duration::from_secs(DEFAULT_BT_DOWNLOAD_TIMEOUT_SECS),
            node_policy: NodePrivacyPolicy::default(),
            seeding_policy: SeedingPolicy::default(),
        }
    }
}

struct TempDirGuard(PathBuf, bool);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if self.1 {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

struct ChildGuard(BTreeMap<String, Child>);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        for ch in self.0.values_mut() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
    }
}

struct SingleChildGuard(Option<Child>);
impl Drop for SingleChildGuard {
    fn drop(&mut self) {
        if let Some(mut ch) = self.0.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
    }
}

pub fn fetch_verified_bundle_with_transport(
    desc: &TorrentBundleDescriptor,
    tb: Option<&[u8]>,
    store_root: &Path,
    transport: FetchTransport,
    mirror_cfg: &MirrorFetchConfig,
    bt_opts: &BtFetchOptions,
    cli: &HttpMirrorClient,
) -> Result<PathBuf, P2pError> {
    match transport {
        FetchTransport::Https => fetch_verified_bundle(desc, tb, store_root, mirror_cfg, cli),
        FetchTransport::Bt => fetch_verified_bundle_bt(desc, tb, store_root, mirror_cfg, bt_opts),
        FetchTransport::Auto => {
            let worker = bt_opts
                .worker_script
                .clone()
                .unwrap_or_else(default_worker_script_path);
            let bt_ready = tb.is_some()
                && desc.transports.bittorrent_v2.is_some()
                && worker.is_file()
                && (!bt_opts.explicit_peers.is_empty() || !bt_opts.dht_bootstrap.is_empty());
            if bt_ready {
                match fetch_verified_bundle_bt(desc, tb, store_root, mirror_cfg, bt_opts) {
                    Ok(path) => return Ok(path),
                    Err(
                        P2pError::SeedingUnavailable(_)
                        | P2pError::RangeProtocol(_)
                        | P2pError::Io(_),
                    ) if !desc.transports.https_mirrors.is_empty() => {}
                    Err(e) => return Err(e),
                }
            }
            fetch_verified_bundle(desc, tb, store_root, mirror_cfg, cli)
        }
    }
}

fn check_worker_script(p: &Path) -> Result<(), P2pError> {
    let ok = fs::symlink_metadata(p).is_ok_and(|m| !m.file_type().is_symlink() && m.is_file());
    ok_e(ok, SU, "libtorrent worker script missing or symlink")
}

pub(crate) fn rand_hex16() -> Result<String, P2pError> {
    let mut rnd = [0u8; 16];
    getrandom::getrandom(&mut rnd).map_err(|e| P2pError::Io(e.to_string()))?;
    Ok(hex::encode(rnd))
}

fn drain_bounded<R: std::io::Read + Send + 'static>(
    mut r: R,
    cap: usize,
) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut out = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match r.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let rem = cap.saturating_sub(out.len());
                    if rem > 0 {
                        out.extend_from_slice(&buf[..n.min(rem)]);
                    }
                }
            }
        }
        out
    })
}

fn run_worker_with_deadline(
    cmd: &mut Command,
    timeout: Duration,
    output_cap: usize,
) -> Result<(ExitStatus, Vec<u8>, Vec<u8>), P2pError> {
    let mut guard = SingleChildGuard(Some(
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| SU(format!("worker spawn: {e}")))?,
    ));
    let out_h = guard
        .0
        .as_mut()
        .and_then(|c| c.stdout.take())
        .map(|r| drain_bounded(r, output_cap));
    let err_h = guard
        .0
        .as_mut()
        .and_then(|c| c.stderr.take())
        .map(|r| drain_bounded(r, output_cap));
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = guard.0.as_mut().expect("child guard active").try_wait()? {
            guard.0 = None;
            let stdout = out_h.and_then(|h| h.join().ok()).unwrap_or_default();
            let stderr = err_h.and_then(|h| h.join().ok()).unwrap_or_default();
            return Ok((status, stdout, stderr));
        }
        if Instant::now() >= deadline {
            drop(guard);
            // Detach pipe drainers on timeout so an inherited-pipe grandchild cannot hang kill/reap.
            drop(out_h);
            drop(err_h);
            return Err(R(format!(
                "bt worker exceeded {}ms deadline and was killed",
                timeout.as_millis()
            )));
        }
        let sleep_for =
            Duration::from_millis(20).min(deadline.saturating_duration_since(Instant::now()));
        thread::sleep(sleep_for);
    }
}

fn fetch_verified_bundle_bt(
    desc: &TorrentBundleDescriptor,
    tb: Option<&[u8]>,
    store_root: &Path,
    mirror_cfg: &MirrorFetchConfig,
    bt_opts: &BtFetchOptions,
) -> Result<PathBuf, P2pError> {
    let raw_torrent = some_e(tb, B, "--torrent is required for --transport bt")?;
    let bt = some_e(
        desc.transports.bittorrent_v2.as_ref(),
        B,
        "missing bittorrent_v2",
    )?;
    preflight_desc(desc, Some(raw_torrent), mirror_cfg, false)?;
    let store_dir = ck_dirfd::VerifiedDir::open_ancestors_nofollow(store_root, true)
        .map_err(|e| I(e.to_string()))?;
    let sroot_dir = store_dir
        .ensure_subdir_nofollow(Path::new(".staging"))
        .map_err(|e| I(e.to_string()))?;
    let broot_dir = store_dir
        .ensure_subdir_nofollow(Path::new("bundles"))
        .map_err(|e| I(e.to_string()))?;
    let (sroot, broot) = (store_root.join(".staging"), store_root.join("bundles"));
    let bid = &desc.bundle_merkle_blake3;
    let bid_c = ck_dirfd::cstr_single_component(bid).map_err(|e| I(e.to_string()))?;
    let target = broot.join(bid);
    if broot_dir
        .is_dir_nofollow(&bid_c)
        .map_err(|e| I(e.to_string()))?
    {
        if mirror_cfg.write_verified_marker {
            let _ = migrate_legacy_verified_marker(
                &target,
                bid,
                Some(&bt.btih_v2),
                mirror_cfg.persist_bittorrent_v2_marker,
            )?;
        }
        verify_existing_bundle_dir(&target, &desc.files)?;
        if mirror_cfg.write_verified_marker {
            ensure_verified_marker_at(
                &broot_dir,
                bid,
                desc,
                mirror_cfg.persist_bittorrent_v2_marker,
            )?;
        }
        return Ok(target);
    }

    let mut eff_node = bt_opts.node_policy.clone();
    eff_node.allow_private_ip_mirrors |= mirror_cfg.allow_private_mirror;

    let mut peers = bt_opts.explicit_peers.clone();
    if !bt_opts.dht_bootstrap.is_empty() {
        let dht = CkDhtNode::bind(
            "0.0.0.0:0".parse().unwrap(),
            DhtPrivacyConfig {
                allow_private_addrs: eff_node.allow_private_ip_mirrors,
                ..DhtPrivacyConfig::default()
            },
        )
        .map_err(|e| R(format!("ck-dht bind: {e}")))?;
        for p in dht
            .get_peers_with_bootstrap(&bt.btih_v2, &bt_opts.dht_bootstrap)
            .map_err(|e| R(format!("ck-dht get_peers: {e}")))?
        {
            if let SocketAddr::V4(v4) = p {
                if !peers.contains(&v4) {
                    peers.push(v4);
                }
            }
        }
    }
    let iso = build_libtorrent_config(desc, &peers, &bt_opts.seeding_policy, &eff_node)?;

    let tag = rand_hex16()?;
    let (work_name, staging_name) = (format!("{bid}-bt-{tag}"), format!("{bid}-st-{tag}"));
    let staging_c = ck_dirfd::cstr_single_component(&staging_name).map_err(|e| I(e.to_string()))?;
    let (work, staging) = (sroot.join(&work_name), sroot.join(&staging_name));
    let work_dir = sroot_dir
        .ensure_subdir_nofollow(Path::new(&work_name))
        .map_err(|e| I(e.to_string()))?;
    let staging_dir = sroot_dir
        .ensure_subdir_nofollow(Path::new(&staging_name))
        .map_err(|e| I(e.to_string()))?;
    let _work_guard = TempDirGuard(work.clone(), true);
    let mut stage_guard = TempDirGuard(staging.clone(), true);

    let (t_path, c_path, dl_dir) = (
        work.join("b.torrent"),
        work.join("cfg.json"),
        work.join("dl"),
    );
    work_dir
        .ensure_subdir_nofollow(Path::new("dl"))
        .map_err(|e| I(e.to_string()))?;
    let (t_name, t_tmp) = (
        ck_dirfd::cstr_single_component("b.torrent").map_err(|e| I(e.to_string()))?,
        ck_dirfd::cstr_single_component("b.torrent.tmp").map_err(|e| I(e.to_string()))?,
    );
    let (c_name, c_tmp) = (
        ck_dirfd::cstr_single_component("cfg.json").map_err(|e| I(e.to_string()))?,
        ck_dirfd::cstr_single_component("cfg.json.tmp").map_err(|e| I(e.to_string()))?,
    );
    work_dir
        .atomic_write_synced(&t_name, &t_tmp, raw_torrent)
        .map_err(|e| I(e.to_string()))?;
    work_dir
        .atomic_write_synced(
            &c_name,
            &c_tmp,
            serde_json::to_string(&iso).unwrap().as_bytes(),
        )
        .map_err(|e| I(e.to_string()))?;

    let worker = bt_opts
        .worker_script
        .clone()
        .unwrap_or_else(default_worker_script_path);
    check_worker_script(&worker)?;
    let seed = bt_opts.seeding_policy.enabled && eff_node.allow_seeding;
    let argv = build_libtorrent_worker_command(&worker, &t_path, &dl_dir, &c_path, seed);
    let mut cmd = Command::new(&bt_opts.python_bin);
    cmd.args(&argv[1..])
        .arg("--timeout-secs")
        .arg(bt_opts.bt_download_timeout.as_secs().max(1).to_string());
    let (status, _stdout, stderr) = run_worker_with_deadline(
        &mut cmd,
        bt_opts.bt_download_timeout,
        WORKER_OUTPUT_CAP_BYTES,
    )?;
    if !status.success() {
        let code = status.code().unwrap_or(1);
        let msg = String::from_utf8_lossy(&stderr).trim().to_owned();
        if code == i32::from(EXIT_CODE_SEEDING_UNAVAILABLE) {
            return Err(SU(if msg.is_empty() {
                "CK_SEEDING_UNAVAILABLE".into()
            } else {
                msg
            }));
        }
        return Err(R(format!("bt worker failed (exit {code}): {msg}")));
    }

    let payload_root = if dl_dir.join(&desc.info_name).is_dir() {
        dl_dir.join(&desc.info_name)
    } else {
        dl_dir
    };
    reject_symlink(&payload_root)?;
    for f in &desc.files {
        let src = safe_join(&payload_root, &f.relative_path)?;
        let rel_p = Path::new(&f.relative_path);
        let parent_rel = rel_p.parent().unwrap_or_else(|| Path::new(""));
        let leaf = some_e(
            rel_p.file_name().and_then(|s| s.to_str()),
            I,
            "missing filename",
        )?;
        let leaf_c = ck_dirfd::cstr_single_component(leaf).map_err(|e| I(e.to_string()))?;
        let file_dir = staging_dir
            .ensure_subdir_nofollow(parent_rel)
            .map_err(|e| I(e.to_string()))?;
        let (mut sf, _) = ck_core::validators::open_regular_nofollow(&src).map_err(|e| I(e.0))?;
        let mut df = file_dir
            .create_new_file_write_nofollow(&leaf_c)
            .map_err(|e| I(e.to_string()))?;
        std::io::copy(&mut sf, &mut df)?;
        df.sync_all()?;
    }
    finalize_staging_to_target(
        &sroot_dir,
        &staging_dir,
        &staging_c,
        &broot_dir,
        &bid_c,
        &staging,
        desc,
        mirror_cfg,
    )?;
    stage_guard.1 = false;
    Ok(target)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedAnnounceReport {
    pub announced: BTreeMap<String, usize>,
    /// Permanent bundle integrity revalidation failures (quarantined and seed worker stopped).
    pub failed: BTreeMap<String, String>,
    /// Transient DHT announce errors (bundle remains verified and active seed worker keeps serving).
    #[serde(default)]
    pub announce_errors: BTreeMap<String, String>,
}

fn revalidate_seeded_bundle(
    bid: &str,
    entry: &SeededBundleEntry,
) -> Result<TorrentBundleDescriptor, P2pError> {
    let vdir = Path::new(&entry.verified_dir);
    let dir_ok =
        fs::symlink_metadata(vdir).is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());
    ok_e(dir_ok, I, "verified_dir missing or symlink")?;
    let _ = migrate_legacy_verified_marker(vdir, bid, Some(&entry.btih_v2), true)?;
    let vpath = verified_marker_path(vdir)?;
    const MAX_MARKER_BYTES: u64 = 4 * 1024 * 1024;
    let (dir, name) =
        ck_dirfd::VerifiedDir::open_parent_and_name(&vpath, false).map_err(|e| I(e.to_string()))?;
    let vraw = dir
        .read_file_bounded_nofollow(&name, MAX_MARKER_BYTES)
        .map_err(|e| I(e.to_string()))?;
    ck_core::jcs::parse_strict_ijson_safe(&vraw).map_err(|e| I(e.0))?;
    let desc: TorrentBundleDescriptor =
        serde_json::from_slice(&vraw).map_err(|e| I(format!("verified.json invalid: {e}")))?;
    let bt_match = desc
        .transports
        .bittorrent_v2
        .as_ref()
        .is_some_and(|b| b.btih_v2 == entry.btih_v2);
    let total = desc
        .files
        .iter()
        .try_fold(0u64, |sum, f| sum.checked_add(f.byte_length));
    ok_e(
        desc.schema == "common-knowledge.torrent-bundle.v1"
            && !desc.files.is_empty()
            && desc.file_count == desc.files.len()
            && desc.bundle_merkle_blake3 == bid
            && total == Some(desc.total_bytes)
            && bt_match,
        I,
        "verified.json descriptor mismatch",
    )?;
    let refs: Vec<_> = desc
        .files
        .iter()
        .map(|f| {
            (
                f.relative_path.as_str(),
                f.byte_length,
                f.sha256.as_str(),
                f.blake3.as_str(),
            )
        })
        .collect();
    ok_e(
        compute_bundle_merkle_blake3(&refs).map_err(|e| I(e.0))? == bid,
        I,
        "verified.json merkle mismatch",
    )?;
    verify_existing_bundle_dir(vdir, &desc.files)?;
    Ok(desc)
}

pub fn run_seed_announce_once(
    reg: &SeedingRegistry,
    dht: &CkDhtNode,
    bootstrap: &[SocketAddr],
) -> Result<SeedAnnounceReport, P2pError> {
    ok_e(
        reg.acknowledged_ip_exposure && !reg.bundles.is_empty(),
        P,
        "seeding registry inactive",
    )?;
    let (mut announced, mut failed, mut announce_errors) =
        (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for (bid, entry) in &reg.bundles {
        if let Err(e) = revalidate_seeded_bundle(bid, entry) {
            failed.insert(bid.clone(), e.to_string());
            continue;
        }
        match dht.announce_peer_with_bootstrap(&entry.btih_v2, entry.bt_listen_port, bootstrap) {
            Ok(n) => {
                announced.insert(bid.clone(), n);
            }
            Err(e) => {
                announce_errors.insert(bid.clone(), e.to_string());
            }
        }
    }
    Ok(SeedAnnounceReport {
        announced,
        failed,
        announce_errors,
    })
}

#[derive(Debug, Clone)]
pub struct SeedLoopConfig {
    pub dht_bind_addr: SocketAddr,
    pub dht_bootstrap: Vec<SocketAddr>,
    pub node_policy: NodePrivacyPolicy,
    pub seeding_policy: SeedingPolicy,
    pub announce_interval: Duration,
    pub max_cycles: Option<usize>,
    pub max_duration: Option<Duration>,
    pub stop_flag: Option<Arc<AtomicBool>>,
    pub worker_script: Option<PathBuf>,
    pub torrent_dir: Option<PathBuf>,
    pub python_bin: String,
}

impl Default for SeedLoopConfig {
    fn default() -> Self {
        Self {
            dht_bind_addr: "0.0.0.0:0".parse().unwrap(),
            dht_bootstrap: Vec::new(),
            node_policy: NodePrivacyPolicy::default(),
            seeding_policy: SeedingPolicy::default(),
            announce_interval: Duration::from_secs(900),
            max_cycles: Some(1),
            max_duration: None,
            stop_flag: None,
            worker_script: None,
            torrent_dir: None,
            python_bin: "python3".into(),
        }
    }
}

pub fn run_seeding_loop(
    reg: &SeedingRegistry,
    cfg: &SeedLoopConfig,
) -> Result<Vec<SeedAnnounceReport>, P2pError> {
    let ok = cfg.node_policy.allow_seeding
        && cfg.seeding_policy.enabled
        && cfg.seeding_policy.acknowledged_ip_exposure
        && cfg.seeding_policy.announce_peer
        && !reg.bundles.is_empty();
    ok_e(
        ok,
        P,
        "seeding loop requires allow_seeding + enabled + ack + announce_peer + bundles",
    )?;

    let privacy = DhtPrivacyConfig {
        serve_dht: cfg.seeding_policy.serve_dht,
        announce_peer: true,
        publish_pkarr: cfg.seeding_policy.publish_pkarr,
        allow_private_addrs: cfg.node_policy.allow_private_ip_mirrors,
        strict_bep42_on_private: false,
    };
    let dht =
        CkDhtNode::bind(cfg.dht_bind_addr, privacy).map_err(|e| R(format!("ck-dht bind: {e}")))?;
    if !cfg.dht_bootstrap.is_empty() {
        let _ = dht.bootstrap(&cfg.dht_bootstrap);
    }

    let mut children = ChildGuard(BTreeMap::new());
    let mut cfg_dir_guard = None;
    if let (Some(worker), Some(tdir)) = (&cfg.worker_script, &cfg.torrent_dir) {
        check_worker_script(worker)?;
        let cdir = std::env::temp_dir().join(format!("ck-seed-{}", rand_hex16()?));
        create_dir_0700(&cdir)?;
        cfg_dir_guard = Some(TempDirGuard(cdir.clone(), true));
        for (bid, entry) in &reg.bundles {
            let Ok(desc) = revalidate_seeded_bundle(bid, entry) else {
                continue;
            };
            let tpath = tdir.join(format!("{bid}.torrent"));
            let Ok(traw) = crate::anchor::read_regular_nofollow_bounded(
                &tpath,
                crate::anchor::MAX_TORRENT_BYTES,
                "seed torrent",
            ) else {
                continue;
            };
            let bt = desc.transports.bittorrent_v2.as_ref();
            let parsed = parse_and_verify_v2_torrent(
                &traw,
                bt.map(|b| b.btih_v2.as_str()),
                bt.map(|b| b.torrent_sha256.as_str()),
            )?;
            verify_torrent_matches_descriptor(&parsed, &desc)?;
            let mut pol = cfg.seeding_policy.clone();
            pol.bt_listen_port = Some(entry.bt_listen_port);
            let iso = build_libtorrent_config(&desc, &[], &pol, &cfg.node_policy)?;
            let cpath = cdir.join(format!("{}.json", &bid[..16.min(bid.len())]));
            let mut cf = fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&cpath)?;
            std::io::Write::write_all(&mut cf, serde_json::to_string(&iso).unwrap().as_bytes())?;
            let argv = build_libtorrent_worker_command(
                worker,
                &tpath,
                Path::new(&entry.verified_dir),
                &cpath,
                true,
            );
            let mut cmd = Command::new(&cfg.python_bin);
            cmd.args(&argv[1..]);
            children.0.insert(
                bid.clone(),
                cmd.stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .map_err(|e| SU(format!("seed worker spawn: {e}")))?,
            );
        }
    }

    let (started, mut reports, mut cycle) = (Instant::now(), Vec::new(), 0usize);
    let stopped = || {
        cfg.stop_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    };
    loop {
        if stopped() {
            break;
        }
        let rep = run_seed_announce_once(reg, &dht, &cfg.dht_bootstrap)?;
        for failed_bid in rep.failed.keys() {
            if let Some(mut ch) = children.0.remove(failed_bid) {
                let _ = ch.kill();
                let _ = ch.wait();
            }
        }
        reports.push(rep);
        cycle += 1;
        if cfg.max_cycles.is_some_and(|m| cycle >= m)
            || cfg.max_duration.is_some_and(|d| started.elapsed() >= d)
            || stopped()
        {
            break;
        }
        let target_wake = Instant::now()
            + cfg.max_duration.map_or(cfg.announce_interval, |d| {
                cfg.announce_interval
                    .min(d.saturating_sub(started.elapsed()))
            });
        while Instant::now() < target_wake {
            if stopped() || cfg.max_duration.is_some_and(|d| started.elapsed() >= d) {
                break;
            }
            let step = Duration::from_millis(50)
                .min(target_wake.saturating_duration_since(Instant::now()));
            if step.is_zero() {
                break;
            }
            thread::sleep(step);
        }
    }
    drop(children);
    drop(cfg_dir_guard);
    Ok(reports)
}
