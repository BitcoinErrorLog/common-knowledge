// SPDX-License-Identifier: Apache-2.0

//! Opt-in seeding privacy, exit code `24`, canonical store-root purge, and `libtorrent` isolation.

use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddrV4;
use std::path::{Path, PathBuf};

use ck_dht::LibtorrentDhtBridgeConfig;
use serde::{Deserialize, Serialize};

use crate::bep52::TorrentBundleDescriptor;
use crate::{ok_e, some_e, P2pError, P2pError::Policy as P, P2pError::SeedingUnavailable as SU};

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
        if !path.exists() {
            return Ok(Self::default());
        }
        serde_json::from_str(&fs::read_to_string(path)?).map_err(|e| P(e.to_string()))
    }
    pub fn save(&self, path: &Path) -> Result<(), P2pError> {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p)?;
        }
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, serde_json::to_string_pretty(self).unwrap())?;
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
