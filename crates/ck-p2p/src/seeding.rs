// SPDX-License-Identifier: Apache-2.0

//! Opt-in seeding privacy, exit code `24`, canonical store-root purge, and `libtorrent` isolation.

use std::collections::BTreeMap;
use std::fs;
use std::net::{SocketAddr, SocketAddrV4};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::str::FromStr;
use std::thread;
use std::time::{Duration, Instant};

use ck_dht::{CkDhtNode, DhtPrivacyConfig, LibtorrentDhtBridgeConfig};
use serde::{Deserialize, Serialize};

use crate::bep52::TorrentBundleDescriptor;
use crate::https_range::{
    create_dir_0700, create_parent_dirs_safe, fetch_verified_bundle, finalize_staging_to_target,
    preflight_desc, reject_symlink, safe_join, verify_existing_bundle_dir, HttpMirrorClient,
    MirrorFetchConfig,
};
use crate::{
    ok_e, some_e, P2pError, P2pError::Bep52 as B, P2pError::Integrity as I, P2pError::Policy as P,
    P2pError::RangeProtocol as R, P2pError::SeedingUnavailable as SU,
};

pub const EXIT_CODE_SEEDING_UNAVAILABLE: u8 = 24;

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
        if fs::symlink_metadata(path).is_err() {
            return Ok(Self::default());
        }
        let (mut f, _) = ck_core::validators::open_regular_nofollow(path).map_err(|e| P(e.0))?;
        let mut raw = String::new();
        std::io::Read::read_to_string(&mut f, &mut raw)?;
        serde_json::from_str(&raw).map_err(|e| P(e.to_string()))
    }
    pub fn save(&self, path: &Path) -> Result<(), P2pError> {
        reject_symlink(path)?;
        if let Some(p) = path.parent() {
            create_dir_0700(p)?;
        }
        let tmp = path.with_extension(format!("json.{}.tmp", rand_hex16()?));
        let mut f = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp)?;
        std::io::Write::write_all(
            &mut f,
            serde_json::to_string_pretty(self).unwrap().as_bytes(),
        )?;
        f.sync_all()?;
        Ok(fs::rename(&tmp, path)?)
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
        self.acknowledged_ip_exposure = true;
        let e = SeededBundleEntry {
            bundle_merkle_blake3: b.bundle_merkle_blake3.clone(),
            btih_v2: bt.btih_v2.clone(),
            verified_dir: vdir.to_string_lossy().into_owned(),
            bt_listen_port: port,
        };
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
    let ms = &b.transports.https_mirrors;
    let ws = ms
        .iter()
        .filter(|m| m.bep19_webseed)
        .map(|m| m.base_url.clone())
        .collect();
    let bridge = LibtorrentDhtBridgeConfig::new(&bt.btih_v2, listen, peers, ws)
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

struct ChildGuard(Vec<Child>);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        for ch in &mut self.0 {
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

fn rand_hex16() -> Result<String, P2pError> {
    let mut rnd = [0u8; 16];
    getrandom::getrandom(&mut rnd).map_err(|e| P2pError::Io(e.to_string()))?;
    Ok(hex::encode(rnd))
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
    reject_symlink(store_root)?;
    let (sroot, broot) = (store_root.join(".staging"), store_root.join("bundles"));
    create_dir_0700(&sroot)?;
    create_dir_0700(&broot)?;
    let bid = &desc.bundle_merkle_blake3;
    let target = broot.join(bid);
    reject_symlink(&target)?;
    if target.exists() {
        verify_existing_bundle_dir(&target, &desc.files)?;
        return Ok(target);
    }

    let mut peers = bt_opts.explicit_peers.clone();
    if !bt_opts.dht_bootstrap.is_empty() {
        let dht = CkDhtNode::bind("0.0.0.0:0".parse().unwrap(), DhtPrivacyConfig::default())
            .map_err(|e| R(format!("ck-dht bind: {e}")))?;
        for p in dht
            .get_peers(&bt.btih_v2, &bt_opts.dht_bootstrap)
            .map_err(|e| R(format!("ck-dht get_peers: {e}")))?
        {
            if !peers.contains(&p) {
                peers.push(p);
            }
        }
    }
    let iso = build_libtorrent_config(desc, &peers, &bt_opts.seeding_policy, &bt_opts.node_policy)?;

    let tag = rand_hex16()?;
    let (work, staging) = (
        sroot.join(format!("{bid}-bt-{tag}")),
        sroot.join(format!("{bid}-st-{tag}")),
    );
    create_dir_0700(&work)?;
    create_dir_0700(&staging)?;
    let _work_guard = TempDirGuard(work.clone(), true);
    let mut stage_guard = TempDirGuard(staging.clone(), true);

    let (t_path, c_path, dl_dir) = (
        work.join("b.torrent"),
        work.join("cfg.json"),
        work.join("dl"),
    );
    create_dir_0700(&dl_dir)?;
    fs::write(&t_path, raw_torrent)?;
    fs::write(&c_path, serde_json::to_string(&iso).unwrap())?;

    let worker = bt_opts
        .worker_script
        .clone()
        .unwrap_or_else(default_worker_script_path);
    check_worker_script(&worker)?;
    let seed = bt_opts.seeding_policy.enabled && bt_opts.node_policy.allow_seeding;
    let argv = build_libtorrent_worker_command(&worker, &t_path, &dl_dir, &c_path, seed);
    let out = Command::new(&bt_opts.python_bin)
        .args(&argv[1..])
        .arg("--timeout-secs")
        .arg(mirror_cfg.timeout.as_secs().max(5).to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| SU(format!("worker spawn: {e}")))?;
    if !out.status.success() {
        let code = out.status.code().unwrap_or(1);
        let msg = String::from_utf8_lossy(&out.stderr).trim().to_owned();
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
        let (src, dst) = (
            safe_join(&payload_root, &f.relative_path)?,
            safe_join(&staging, &f.relative_path)?,
        );
        if let Some(par) = dst.parent() {
            create_parent_dirs_safe(&staging, par)?;
        }
        let (mut sf, _) = ck_core::validators::open_regular_nofollow(&src).map_err(|e| I(e.0))?;
        let mut df = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&dst)?;
        std::io::copy(&mut sf, &mut df)?;
        df.sync_all()?;
    }
    finalize_staging_to_target(&staging, &target, desc)?;
    stage_guard.1 = false;
    Ok(target)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedAnnounceReport {
    pub announced: BTreeMap<String, usize>,
    pub failed: BTreeMap<String, String>,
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
    let (mut announced, mut failed) = (BTreeMap::new(), BTreeMap::new());
    for (bid, entry) in &reg.bundles {
        let vdir = Path::new(&entry.verified_dir);
        let dir_ok = fs::symlink_metadata(vdir)
            .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
            && fs::symlink_metadata(vdir.join("verified.json"))
                .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file());
        if !dir_ok {
            failed.insert(bid.clone(), "verified_dir missing or symlink".into());
            continue;
        }
        match dht.announce_peer(&entry.btih_v2, entry.bt_listen_port, bootstrap) {
            Ok(n) => {
                announced.insert(bid.clone(), n);
            }
            Err(e) => {
                failed.insert(bid.clone(), e.to_string());
            }
        }
    }
    Ok(SeedAnnounceReport { announced, failed })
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
    };
    let dht =
        CkDhtNode::bind(cfg.dht_bind_addr, privacy).map_err(|e| R(format!("ck-dht bind: {e}")))?;
    if !cfg.dht_bootstrap.is_empty() {
        let _ = dht.bootstrap(&cfg.dht_bootstrap);
    }

    let mut children = ChildGuard(Vec::new());
    let mut cfg_dir_guard = None;
    if let (Some(worker), Some(tdir)) = (&cfg.worker_script, &cfg.torrent_dir) {
        check_worker_script(worker)?;
        let cdir = std::env::temp_dir().join(format!("ck-seed-{}", rand_hex16()?));
        create_dir_0700(&cdir)?;
        cfg_dir_guard = Some(TempDirGuard(cdir.clone(), true));
        for (bid, entry) in &reg.bundles {
            let (tpath, vpath) = (
                tdir.join(format!("{bid}.torrent")),
                Path::new(&entry.verified_dir).join("verified.json"),
            );
            let t_ok = fs::symlink_metadata(&tpath)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file());
            let Ok((mut vf, _)) = ck_core::validators::open_regular_nofollow(&vpath) else {
                continue;
            };
            if !t_ok {
                continue;
            }
            let mut vraw = Vec::new();
            std::io::Read::read_to_end(&mut vf, &mut vraw)?;
            let desc: TorrentBundleDescriptor =
                serde_json::from_slice(&vraw).map_err(|e| P(e.to_string()))?;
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
            children.0.push(
                Command::new(&cfg.python_bin)
                    .args(&argv[1..])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .map_err(|e| SU(format!("seed worker spawn: {e}")))?,
            );
        }
    }

    let (started, mut reports, mut cycle) = (Instant::now(), Vec::new(), 0usize);
    loop {
        reports.push(run_seed_announce_once(reg, &dht, &cfg.dht_bootstrap)?);
        cycle += 1;
        if cfg.max_cycles.is_some_and(|m| cycle >= m)
            || cfg.max_duration.is_some_and(|d| started.elapsed() >= d)
        {
            break;
        }
        let sleep_for = cfg.max_duration.map_or(cfg.announce_interval, |d| {
            cfg.announce_interval
                .min(d.saturating_sub(started.elapsed()))
        });
        if sleep_for.is_zero() {
            break;
        }
        thread::sleep(sleep_for);
    }
    drop(children);
    drop(cfg_dir_guard);
    Ok(reports)
}
