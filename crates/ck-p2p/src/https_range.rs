// SPDX-License-Identifier: Apache-2.0

//! BEP 19 HTTPS `Range` WebSeed client (in-process keep-alive `rustls` + `rustls-native-certs`),
//! CSPRNG atomic staging with exact manifest walk, unified `ck-core` format validation,
//! non-destructive resumable retries with `1.5x` byte budget, and local loopback HTTP `Range` server.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ck_core::paths::{compute_bundle_merkle_blake3, validate_relative_path};
use ck_core::validators::{open_regular_nofollow, validate_artifact_file_with_role};
use rustls_pki_types::pem::PemObject as _;
use rustls_pki_types::{CertificateDer, ServerName};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::bep52::{
    compute_single_piece_hash, parse_and_verify_v2_torrent, validate_fileset_paths, validate_name,
    validate_piece_length, verify_torrent_matches_descriptor, BundleFileEntry, ParsedV2Torrent,
    TorrentBundleDescriptor,
};
use crate::{
    hex64, ok_e, some_e, P2pError, P2pError::Bep52 as B, P2pError::EtagPreconditionFailed as E,
    P2pError::Integrity as I, P2pError::RangeProtocol as R, P2pError::Ssrf as S,
};

pub const MAX_URL_LEN: usize = 2_048;
pub const MAX_REDIRECTS: usize = 3;
pub const MIRROR_QUARANTINE_THRESHOLD: usize = 3;
pub const MAX_HTTP_HEADER_BYTES: usize = 16_384;
const MAX_CONTROL_BODY_BYTES: u64 = 65_536;
pub const MAX_BUNDLE_FILES: usize = 4_096;
pub const MAX_HTTPS_MIRRORS: usize = 16;
pub const MAX_CUSTOM_CA_PEM_BYTES: usize = 1_048_576;
pub const DEFAULT_MAX_BUNDLE_BYTES: u64 = 64 * 1024 * 1024 * 1024;
pub const DEFAULT_MAX_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024 * 1024;
const PART_MANIFEST_FILE: &str = ".part.json";
const PART_MANIFEST_SCHEMA: &str = "common-knowledge.part-progress.v1";
const STREAM_BUF: usize = 65_536;
const MAX_POOLED_CONNS: usize = 16;
pub const MAX_LOCAL_MIRROR_CONNS: usize = 32;
const LOCAL_MIRROR_IO_TIMEOUT: Duration = Duration::from_secs(5);
const LOCAL_MIRROR_CONN_DEADLINE: Duration = Duration::from_secs(30);
const UNIQ_HDRS: &str =
    "content-length content-range content-encoding transfer-encoding etag location";

type Res<T> = Result<T, P2pError>;
type HttpResp = (u16, HashMap<String, String>, Vec<u8>, bool, u64);
type PooledResp = Result<(u16, HashMap<String, String>, Vec<u8>, u64), (P2pError, u64)>;
type TrackedRangeResp = Result<(Vec<u8>, Option<String>, u64), (P2pError, u64)>;
type Root = (String, PathBuf);
type PoolKey = (String, String, u16, SocketAddr, Option<PathBuf>);
type DlTgt<'a> = (
    &'a str,
    &'a ck_dirfd::VerifiedDir,
    &'a std::ffi::CStr,
    &'a Path,
    &'a BundleFileEntry,
    Option<&'a [String]>,
);

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PartProgressManifest {
    schema: String,
    bundle_merkle_blake3: String,
    piece_length: usize,
    files: BTreeMap<String, Vec<usize>>,
}

fn strong_etag(et: &str) -> bool {
    let s = et.trim();
    s.len() >= 2 && s.starts_with('"') && s.ends_with('"') && !s.starts_with("W/")
}

pub fn download_byte_budget(expected_bytes: u64, piece_length: usize) -> u64 {
    expected_bytes.saturating_add((expected_bytes / 2).max(piece_length as u64))
}

#[derive(Debug, Clone)]
pub struct MirrorFetchConfig {
    pub allow_private_mirror: bool,
    pub timeout: Duration,
    pub max_bundle_bytes: u64,
    pub max_artifact_bytes: u64,
    pub ca_cert_path: Option<PathBuf>,
    pub write_verified_marker: bool,
    pub persist_bittorrent_v2_marker: bool,
}
impl Default for MirrorFetchConfig {
    fn default() -> Self {
        Self {
            allow_private_mirror: false,
            timeout: Duration::from_secs(10),
            max_bundle_bytes: DEFAULT_MAX_BUNDLE_BYTES,
            max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
            ca_cert_path: None,
            write_verified_marker: false,
            persist_bittorrent_v2_marker: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedUrl {
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub path: String,
}

pub fn is_public_unicast_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let [a, b, c, _] = v4.octets();
            let blk = matches!(a, 0 | 10 | 127 | 224..=255)
                || (a == 100 && (64..=127).contains(&b))
                || (a == 169 && b == 254)
                || (a == 172 && (16..=31).contains(&b))
                || (a == 192
                    && (b == 168 || (b == 0 && matches!(c, 0 | 2)) || (b == 88 && c == 99)))
                || (a == 198 && (matches!(b, 18 | 19) || (b == 51 && c == 100)))
                || (a == 203 && b == 0 && c == 113);
            !blk
        }
        IpAddr::V6(v6) => {
            let s = v6.segments();
            let sp = (s[0] == 0x2001 && (s[1] < 0x0200 || s[1] == 0x0DB8))
                || s[0] == 0x2002
                || (s[0] == 0x3FFF && s[1] < 0x1000);
            (s[0] & 0xE000) == 0x2000 && !sp
        }
    }
}

pub fn parse_and_validate_url(raw: &str, allow_priv: bool) -> Result<ParsedUrl, P2pError> {
    let bad =
        raw.len() > MAX_URL_LEN || raw.contains('#') || raw.bytes().any(|b| b <= 0x20 || b == 0x7F);
    ok_e(!bad, S, "URL")?;
    let (scheme, rest, dp) = match raw.split_once("://") {
        Some(("https", r)) => ("https", r, 443),
        Some(("http", r)) if allow_priv => ("http", r, 80),
        _ => return Err(S("non-https rejected".into())),
    };
    let (auth, path) = rest.find('/').map_or((rest, "/"), |i| rest.split_at(i));
    ok_e(!auth.is_empty() && !auth.contains('@'), S, "authority")?;
    let (host, ps) = if let Some(r6) = auth.strip_prefix('[') {
        let (h, t) = some_e(r6.split_once(']'), S, "IPv6")?;
        let p = (!t.is_empty()).then(|| some_e(t.strip_prefix(':'), S, "port"));
        (h, p.transpose()?)
    } else {
        auth.rsplit_once(':')
            .map_or((auth, None), |(h, p)| (h, Some(p)))
    };
    let port: u16 = ps.map_or(Ok(dp), |s| s.parse().map_err(|_| S("port".into())))?;
    ok_e(!host.is_empty() && port != 0, S, "host/port")?;
    let (scheme, host, path) = (scheme.into(), host.into(), path.into());
    Ok(ParsedUrl {
        scheme,
        host,
        port,
        path,
    })
}

pub fn resolve_and_pin_ip(host: &str, port: u16, allow_priv: bool) -> Res<SocketAddr> {
    let addrs: Vec<_> = (host, port)
        .to_socket_addrs()
        .map_err(|e| S(e.to_string()))?
        .collect();
    let ok =
        !addrs.is_empty() && (allow_priv || addrs.iter().all(|a| is_public_unicast_ip(a.ip())));
    ok_e(ok, S, "SSRF IP")?;
    Ok(addrs[0])
}

pub fn bep19_file_url(base: &str, name: &str, rel: &str, multi: bool) -> Result<String, P2pError> {
    if !multi {
        return Ok(base.into());
    }
    ok_e(base.ends_with('/'), R, "base_url needs '/'")?;
    validate_name(name)?;
    validate_relative_path(rel, true).map_err(|e| R(e.0))?;
    Ok(format!("{base}{name}/{rel}"))
}

enum ConnStream {
    Plain(TcpStream),
    Tls(Box<rustls::StreamOwned<rustls::ClientConnection, TcpStream>>),
}

impl ConnStream {
    fn tcp_ref(&self) -> &TcpStream {
        match self {
            Self::Plain(s) => s,
            Self::Tls(s) => s.get_ref(),
        }
    }
    fn set_timeout(&mut self, timeout: Duration) -> io::Result<()> {
        let tcp = match self {
            Self::Plain(s) => s,
            Self::Tls(s) => s.get_mut(),
        };
        tcp.set_read_timeout(Some(timeout))?;
        tcp.set_write_timeout(Some(timeout))
    }
    fn has_unread_or_closed(&self) -> bool {
        let tcp = self.tcp_ref();
        if tcp.set_nonblocking(true).is_err() {
            return true;
        }
        let mut probe = [0u8; 1];
        let dirty = match tcp.peek(&mut probe) {
            Ok(_) => true, // 0 => EOF closed, >0 => unsolicited prequeued bytes
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => false,
            Err(_) => true,
        };
        if tcp.set_nonblocking(false).is_err() {
            return true;
        }
        dirty
    }
}

impl Read for ConnStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for ConnStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}

fn remaining_deadline(deadline: Instant) -> Res<Duration> {
    let rem = deadline.saturating_duration_since(Instant::now());
    ok_e(!rem.is_zero(), R, "request deadline exceeded")?;
    Ok(rem)
}

fn build_tls_client_config(ca_cert_path: Option<&Path>) -> Res<Arc<rustls::ClientConfig>> {
    let mut roots = rustls::RootCertStore::empty();
    if let Some(ca_path) = ca_cert_path {
        let pem_bytes = crate::anchor::read_regular_nofollow_bounded(
            ca_path,
            MAX_CUSTOM_CA_PEM_BYTES as u64,
            "ca_cert_path",
        )
        .map_err(|e| R(e.to_string()))?;
        let mut added = 0usize;
        for cert in CertificateDer::pem_slice_iter(&pem_bytes) {
            let der = cert.map_err(|e| R(format!("invalid PEM CA cert: {e}")))?;
            roots
                .add(der)
                .map_err(|e| R(format!("invalid CA cert: {e}")))?;
            added += 1;
        }
        ok_e(added > 0, R, "ca_cert_path contained zero PEM certificates")?;
    } else {
        let native = rustls_native_certs::load_native_certs()
            .map_err(|e| R(format!("native OS roots: {e}")))?;
        let (added, _) = roots.add_parsable_certificates(native);
        ok_e(added > 0, R, "no native OS root certificates available")?;
    }
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13, &rustls::version::TLS12])
        .map_err(|e| R(format!("tls protocol versions: {e}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(cfg))
}

#[derive(Default)]
pub struct HttpMirrorClient {
    requests_attempted: AtomicUsize,
    connections_opened: AtomicUsize,
    tls_configs: Mutex<HashMap<Option<PathBuf>, Arc<rustls::ClientConfig>>>,
    pool: Mutex<HashMap<PoolKey, BufReader<ConnStream>>>,
}

impl std::fmt::Debug for HttpMirrorClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpMirrorClient")
            .field("requests_attempted", &self.requests_attempted())
            .field("connections_opened", &self.connections_opened())
            .finish()
    }
}

impl HttpMirrorClient {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn requests_attempted(&self) -> usize {
        self.requests_attempted.load(Ordering::SeqCst)
    }
    pub fn connections_opened(&self) -> usize {
        self.connections_opened.load(Ordering::SeqCst)
    }

    fn tls_config(&self, ca_cert_path: Option<&Path>) -> Res<Arc<rustls::ClientConfig>> {
        let key = ca_cert_path.map(Path::to_path_buf);
        let cached = self.tls_configs.lock().unwrap().get(&key).cloned();
        if let Some(cfg) = cached {
            return Ok(cfg);
        }
        let cfg = build_tls_client_config(ca_cert_path)?;
        self.tls_configs.lock().unwrap().insert(key, cfg.clone());
        Ok(cfg)
    }

    fn open_conn(
        &self,
        p: &ParsedUrl,
        addr: SocketAddr,
        cfg: &MirrorFetchConfig,
        deadline: Instant,
    ) -> Res<BufReader<ConnStream>> {
        let rem = remaining_deadline(deadline)?;
        let tcp = TcpStream::connect_timeout(&addr, rem)?;
        let rem = remaining_deadline(deadline)?;
        tcp.set_read_timeout(Some(rem))?;
        tcp.set_write_timeout(Some(rem))?;
        let _ = tcp.set_nodelay(true);
        let stream = if p.scheme == "https" {
            let tls_cfg = self.tls_config(cfg.ca_cert_path.as_deref())?;
            let sni = ServerName::try_from(p.host.clone())
                .map_err(|_| S("invalid TLS server name".into()))?;
            let conn = rustls::ClientConnection::new(tls_cfg, sni)
                .map_err(|e| R(format!("tls client init: {e}")))?;
            ConnStream::Tls(Box::new(rustls::StreamOwned::new(conn, tcp)))
        } else {
            ConnStream::Plain(tcp)
        };
        self.connections_opened.fetch_add(1, Ordering::SeqCst);
        Ok(BufReader::new(stream))
    }

    #[allow(clippy::too_many_arguments)]
    fn send_req_pooled(
        &self,
        p: &ParsedUrl,
        addr: SocketAddr,
        (s, e, elen): (u64, u64, usize),
        et: Option<&str>,
        cfg: &MirrorFetchConfig,
        deadline: Instant,
        wire_budget: Option<u64>,
    ) -> PooledResp {
        let (lp, rp) = if p.host.contains(':') {
            ("[", "]")
        } else {
            ("", "")
        };
        let default_port =
            (p.scheme == "https" && p.port == 443) || (p.scheme == "http" && p.port == 80);
        let port_sfx = if default_port {
            String::new()
        } else {
            format!(":{}", p.port)
        };
        let im = et.map_or(String::new(), |v| {
            format!("If-Match: {v}\r\nIf-Range: {v}\r\n")
        });
        let req = format!(
            "GET {} HTTP/1.1\r\nHost: {lp}{}{rp}{port_sfx}\r\nAccept-Encoding: identity\r\n\
             Range: bytes={s}-{e}\r\n{im}Connection: keep-alive\r\n\r\n",
            p.path, p.host
        );
        let key: PoolKey = (
            p.scheme.clone(),
            p.host.clone(),
            p.port,
            addr,
            cfg.ca_cert_path.clone(),
        );
        let pooled = self.pool.lock().unwrap().remove(&key);
        if let Some(mut br) = pooled {
            let clean = br.buffer().is_empty() && !br.get_ref().has_unread_or_closed();
            if clean {
                let rem = remaining_deadline(deadline).map_err(|err| (err, 0))?;
                br.get_mut()
                    .set_timeout(rem)
                    .map_err(|err| (P2pError::from(err), 0))?;
                br.get_mut()
                    .write_all(req.as_bytes())
                    .map_err(|err| (P2pError::from(err), 0))?;
                br.get_mut()
                    .flush()
                    .map_err(|err| (P2pError::from(err), 0))?;
                match read_http_resp_deadline(&mut br, elen, deadline, wire_budget) {
                    Ok((st, hdrs, body, reusable, wb)) => {
                        if reusable && br.buffer().is_empty() {
                            self.store_pooled(key, br);
                        }
                        return Ok((st, hdrs, body, wb));
                    }
                    // Reserve transparent fresh-connection retry strictly for read-side clean idle EOF (wb == 0).
                    Err((_, 0)) => {}
                    Err((err, wb)) => return Err((err, wb)),
                }
            }
        }
        let mut br = self
            .open_conn(p, addr, cfg, deadline)
            .map_err(|err| (err, 0))?;
        let rem = remaining_deadline(deadline).map_err(|err| (err, 0))?;
        br.get_mut()
            .set_timeout(rem)
            .map_err(|err| (P2pError::from(err), 0))?;
        br.get_mut()
            .write_all(req.as_bytes())
            .map_err(|err| (P2pError::from(err), 0))?;
        br.get_mut()
            .flush()
            .map_err(|err| (P2pError::from(err), 0))?;
        let (st, hdrs, body, reusable, wb) =
            read_http_resp_deadline(&mut br, elen, deadline, wire_budget)?;
        if reusable && br.buffer().is_empty() {
            self.store_pooled(key, br);
        }
        Ok((st, hdrs, body, wb))
    }

    fn store_pooled(&self, key: PoolKey, br: BufReader<ConnStream>) {
        if !br.buffer().is_empty() || br.get_ref().has_unread_or_closed() {
            return;
        }
        let mut pool = self.pool.lock().unwrap();
        if pool.len() >= MAX_POOLED_CONNS && !pool.contains_key(&key) {
            if let Some(evict) = pool.keys().next().cloned() {
                pool.remove(&evict);
            }
        }
        pool.insert(key, br);
    }

    pub fn fetch_range(
        &self,
        url: &str,
        s: u64,
        e: u64,
        total: u64,
        pin_et: Option<&str>,
        cfg: &MirrorFetchConfig,
    ) -> Result<(Vec<u8>, Option<String>), P2pError> {
        self.fetch_range_tracked(url, s, e, total, pin_et, cfg, None)
            .map(|(body, et, _)| (body, et))
            .map_err(|(err, _)| err)
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_range_tracked(
        &self,
        url: &str,
        s: u64,
        e: u64,
        total: u64,
        pin_et: Option<&str>,
        cfg: &MirrorFetchConfig,
        wire_budget: Option<u64>,
    ) -> TrackedRangeResp {
        let diff = e.checked_sub(s).and_then(|d| d.checked_add(1));
        let elen = some_e(diff.and_then(|n| usize::try_from(n).ok()), R, "range")
            .map_err(|err| (err, 0))?;
        let bad_et =
            pin_et.is_some_and(|et| !strong_etag(et) || et.bytes().any(|b| b < 0x20 || b == 0x7F));
        ok_e(!bad_et, R, "bad ETag").map_err(|err| (err, 0))?;
        let deadline = Instant::now() + cfg.timeout;
        let (mut cur, mut was_https, ap) = (url.to_owned(), false, cfg.allow_private_mirror);
        let mut orig_origin: Option<(String, String, u16)> = None;
        let mut total_wire = 0u64;
        for hop in 0..=MAX_REDIRECTS {
            if let Err(err) = remaining_deadline(deadline) {
                return Err((err, total_wire));
            }
            let p = parse_and_validate_url(&cur, ap).map_err(|err| (err, total_wire))?;
            ok_e(!was_https || p.scheme == "https", S, "https downgrade")
                .map_err(|err| (err, total_wire))?;
            was_https |= p.scheme == "https";
            let cur_origin = (p.scheme.clone(), p.host.clone(), p.port);
            let is_cross_origin = match &orig_origin {
                None => {
                    orig_origin = Some(cur_origin);
                    false
                }
                Some(orig) => orig != &cur_origin,
            };
            if is_cross_origin && pin_et.is_some() {
                return Err((
                    E("cross-origin redirect invalidates pinned ETag".into()),
                    total_wire,
                ));
            }
            let req_et = if is_cross_origin { None } else { pin_et };
            let addr = resolve_and_pin_ip(&p.host, p.port, ap).map_err(|err| (err, total_wire))?;
            self.requests_attempted.fetch_add(1, Ordering::SeqCst);
            let hop_budget = wire_budget.map(|b| b.saturating_sub(total_wire));
            let (st, hdrs, body, wb) = match self.send_req_pooled(
                &p,
                addr,
                (s, e, elen),
                req_et,
                cfg,
                deadline,
                hop_budget,
            ) {
                Ok(v) => v,
                Err((err, wb)) => {
                    total_wire = total_wire.saturating_add(wb);
                    return Err((err, total_wire));
                }
            };
            total_wire = total_wire.saturating_add(wb);
            if let Some(b) = wire_budget {
                if total_wire > b {
                    return Err((R("1.5x download byte budget exceeded".into()), total_wire));
                }
            }
            if matches!(st, 301 | 302 | 303 | 307 | 308) {
                ok_e(hop < MAX_REDIRECTS, R, "redirects").map_err(|err| (err, total_wire))?;
                let loc =
                    some_e(hdrs.get("location"), R, "Location").map_err(|err| (err, total_wire))?;
                let rok = loc.starts_with("https://") || (!was_https && ap);
                ok_e(rok, S, "redir").map_err(|err| (err, total_wire))?;
                cur = loc.clone();
                continue;
            }
            ok_e(st != 412, E, "412").map_err(|err| (err, total_wire))?;
            let ce = hdrs.get("content-encoding");
            let ce_ok = ce.is_none_or(|v| v.eq_ignore_ascii_case("identity"));
            let exp_cr = format!("bytes {s}-{e}/{total}");
            let cr_ok = hdrs.get("content-range").map(String::as_str) == Some(exp_cr.as_str());
            let cl_ok = hdrs.get("content-length").and_then(|v| v.parse().ok()) == Some(elen);
            let ok =
                st == 206 && !hdrs.contains_key("transfer-encoding") && ce_ok && cr_ok && cl_ok;
            ok_e(ok && body.len() == elen, R, "206/headers/body")
                .map_err(|err| (err, total_wire))?;
            let et = hdrs.get("etag").cloned();
            if let Some(pin) = req_et {
                let got =
                    some_e(et.as_deref(), E, "ETag missing").map_err(|err| (err, total_wire))?;
                ok_e(strong_etag(got) && got == pin, E, "ETag changed")
                    .map_err(|err| (err, total_wire))?;
            }
            return Ok((body, et, total_wire));
        }
        Err((R("redirect loop".into()), total_wire))
    }
}

fn read_cap_deadline(
    r: &mut BufReader<ConnStream>,
    d: &[u8],
    cap: usize,
    deadline: Instant,
    out: &mut Vec<u8>,
) -> Result<bool, (P2pError, u64)> {
    out.clear();
    loop {
        let rem = remaining_deadline(deadline).map_err(|e| (e, out.len() as u64))?;
        r.get_mut()
            .set_timeout(rem)
            .map_err(|e| (P2pError::from(e), out.len() as u64))?;
        let av = r
            .fill_buf()
            .map_err(|e| (P2pError::from(e), out.len() as u64))?;
        if av.is_empty() {
            return Ok(!out.is_empty());
        }
        let take = av.len().min((cap + 1).saturating_sub(out.len()));
        let hit = av[..take].iter().position(|&b| {
            out.push(b);
            out.ends_with(d)
        });
        r.consume(hit.map_or(take, |i| i + 1));
        if out.len() > cap {
            let err = if d.len() == 1 {
                I("cap".into())
            } else {
                R("cap".into())
            };
            return Err((err, out.len() as u64));
        }
        if hit.is_some() {
            return Ok(true);
        }
    }
}

fn read_exact_deadline(
    r: &mut BufReader<ConnStream>,
    buf: &mut [u8],
    deadline: Instant,
) -> Result<usize, (P2pError, usize)> {
    let mut got = 0usize;
    while got < buf.len() {
        let rem = remaining_deadline(deadline).map_err(|e| (e, got))?;
        r.get_mut()
            .set_timeout(rem)
            .map_err(|e| (P2pError::from(e), got))?;
        let n = r
            .read(&mut buf[got..])
            .map_err(|e| (P2pError::from(e), got))?;
        if n == 0 {
            return Err((R("unexpected EOF reading response body".into()), got));
        }
        got += n;
    }
    Ok(got)
}

fn read_http_resp_deadline(
    r: &mut BufReader<ConnStream>,
    max_body: usize,
    deadline: Instant,
    wire_budget: Option<u64>,
) -> Result<HttpResp, (P2pError, u64)> {
    let mut hb = Vec::new();
    let got = read_cap_deadline(r, b"\r\n\r\n", MAX_HTTP_HEADER_BYTES, deadline, &mut hb)?;
    let hdr_bytes = hb.len() as u64;
    if let Some(b) = wire_budget {
        if hdr_bytes > b {
            return Err((R("1.5x download byte budget exceeded".into()), hdr_bytes));
        }
    }
    ok_e(got && hb.ends_with(b"\r\n\r\n"), self::R, "hdr EOF").map_err(|e| (e, hdr_bytes))?;
    let txt = std::str::from_utf8(&hb[..hb.len() - 4])
        .map_err(|_| (self::R("UTF-8".into()), hdr_bytes))?;
    let mut ls = txt.split("\r\n");
    let bad_ctl = |s: &str| s.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7F);
    let stl = some_e(ls.next(), self::R, "status").map_err(|e| (e, hdr_bytes))?;
    ok_e(!bad_ctl(stl), self::R, "status CTL").map_err(|e| (e, hdr_bytes))?;
    let mut parts = stl.split_whitespace();
    let ver = some_e(parts.next(), self::R, "http version").map_err(|e| (e, hdr_bytes))?;
    ok_e(ver == "HTTP/1.1" || ver == "HTTP/1.0", self::R, "version").map_err(|e| (e, hdr_bytes))?;
    let status: u16 = some_e(parts.next().and_then(|c| c.parse().ok()), self::R, "status")
        .map_err(|e| (e, hdr_bytes))?;
    let mut hdrs: HashMap<String, String> = HashMap::new();
    for l in ls {
        ok_e(!l.is_empty() && !bad_ctl(l), self::R, "hdr CTL").map_err(|e| (e, hdr_bytes))?;
        let (k, v) = some_e(l.split_once(':'), self::R, "header").map_err(|e| (e, hdr_bytes))?;
        let kl = k.trim().to_ascii_lowercase();
        let dup = UNIQ_HDRS.split_whitespace().any(|u| u == kl) && hdrs.contains_key(&kl);
        ok_e(!kl.is_empty() && !dup, self::R, "dup header").map_err(|e| (e, hdr_bytes))?;
        hdrs.insert(kl, v.trim().into());
    }
    if hdrs.contains_key("transfer-encoding") {
        return Err((self::R("transfer-encoding forbidden".into()), hdr_bytes));
    }
    let wants_close = ver == "HTTP/1.0"
        || hdrs.get("connection").is_some_and(|v| {
            v.split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("close"))
        });
    let rem_budget_u64 = wire_budget.map(|b| b.saturating_sub(hdr_bytes));
    if let Some(cls) = hdrs.get("content-length") {
        let cl: u64 = cls
            .parse()
            .map_err(|_| (self::R("invalid content-length".into()), hdr_bytes))?;
        let is_control_status = status != 206;
        if is_control_status {
            let total_wire = hdr_bytes.saturating_add(cl);
            if wire_budget.is_some_and(|b| total_wire > b) {
                return Err((R("1.5x download byte budget exceeded".into()), total_wire));
            }
            if cl > MAX_CONTROL_BODY_BYTES {
                return Err((R("oversized control response body".into()), total_wire));
            }
            let cl_usize = usize::try_from(cl)
                .map_err(|_| (R("oversized control response body".into()), total_wire))?;
            let mut drained = 0usize;
            let mut scratch = [0u8; 4096];
            while drained < cl_usize {
                let tk = (cl_usize - drained).min(scratch.len());
                match read_exact_deadline(r, &mut scratch[..tk], deadline) {
                    Ok(n) => drained += n,
                    Err((err, partial)) => {
                        return Err((err, hdr_bytes.saturating_add((drained + partial) as u64)));
                    }
                }
            }
            return Ok((
                status,
                hdrs,
                Vec::new(),
                false,
                hdr_bytes.saturating_add(drained as u64),
            ));
        }
        if cl > max_body as u64 {
            let wire = hdr_bytes.saturating_add(cl);
            return Err((self::R("oversized body".into()), wire));
        }
        if let Some(b) = rem_budget_u64 {
            if cl > b {
                return Err((
                    R("1.5x download byte budget exceeded".into()),
                    hdr_bytes.saturating_add(cl),
                ));
            }
        }
        let cl_usize = usize::try_from(cl).map_err(|_| {
            (
                self::R("oversized body".into()),
                hdr_bytes.saturating_add(cl),
            )
        })?;
        let mut body = vec![0u8; cl_usize];
        let got_b = match read_exact_deadline(r, &mut body, deadline) {
            Ok(n) => n,
            Err((err, partial)) => return Err((err, hdr_bytes.saturating_add(partial as u64))),
        };
        let reusable = !wants_close && status == 206 && r.buffer().is_empty();
        return Ok((
            status,
            hdrs,
            body,
            reusable,
            hdr_bytes.saturating_add(got_b as u64),
        ));
    }
    if status == 206 {
        return Err((self::R("206 missing content-length".into()), hdr_bytes));
    }
    let drain_cap =
        rem_budget_u64.map_or(MAX_CONTROL_BODY_BYTES, |b| b.min(MAX_CONTROL_BODY_BYTES));
    let mut drained = 0u64;
    let mut tmp = [0u8; 4096];
    loop {
        let rem =
            remaining_deadline(deadline).map_err(|e| (e, hdr_bytes.saturating_add(drained)))?;
        r.get_mut()
            .set_timeout(rem)
            .map_err(|e| (P2pError::from(e), hdr_bytes.saturating_add(drained)))?;
        let n = r
            .read(&mut tmp)
            .map_err(|e| (P2pError::from(e), hdr_bytes.saturating_add(drained)))?;
        if n == 0 {
            break;
        }
        drained = drained.saturating_add(n as u64);
        if drained > drain_cap {
            let wire = hdr_bytes.saturating_add(drained);
            let err = if rem_budget_u64.is_some_and(|b| drained > b) {
                R("1.5x download byte budget exceeded".into())
            } else {
                R("oversized control response body".into())
            };
            return Err((err, wire));
        }
    }
    Ok((
        status,
        hdrs,
        Vec::new(),
        false,
        hdr_bytes.saturating_add(drained),
    ))
}

fn part_file_path(final_dest: &Path) -> Res<PathBuf> {
    let fname = some_e(
        final_dest.file_name().and_then(|s| s.to_str()),
        I,
        "missing filename",
    )?;
    let p = final_dest.with_file_name(format!("{fname}.part"));
    reject_symlink(&p)?;
    Ok(p)
}

fn load_part_manifest(
    staging_dir: &ck_dirfd::VerifiedDir,
    bid: &str,
    piece_length: usize,
) -> PartProgressManifest {
    let empty = || PartProgressManifest {
        schema: PART_MANIFEST_SCHEMA.into(),
        bundle_merkle_blake3: bid.into(),
        piece_length,
        files: BTreeMap::new(),
    };
    let Ok(name) = ck_dirfd::cstr_single_component(PART_MANIFEST_FILE) else {
        return empty();
    };
    let Ok(Some(raw)) = staging_dir.read_file_bounded_nofollow_optional(&name, 4 * 1024 * 1024)
    else {
        let _ = staging_dir.unlink_file_at(&name);
        return empty();
    };
    if let Ok(m) = serde_json::from_slice::<PartProgressManifest>(&raw) {
        if m.schema == PART_MANIFEST_SCHEMA
            && m.bundle_merkle_blake3 == bid
            && m.piece_length == piece_length
        {
            return m;
        }
    }
    let _ = staging_dir.unlink_file_at(&name);
    empty()
}

fn save_part_manifest(
    staging_dir: &ck_dirfd::VerifiedDir,
    manifest: &PartProgressManifest,
) -> Res<()> {
    let name = ck_dirfd::cstr_single_component(PART_MANIFEST_FILE).map_err(|e| I(e.to_string()))?;
    let payload = serde_json::to_vec_pretty(manifest).map_err(|e| I(e.to_string()))?;
    for _ in 0..4 {
        let tmp =
            ck_dirfd::append_cstr_suffix(&name, &format!(".{}.tmp", crate::seeding::rand_hex16()?))
                .map_err(|e| I(e.to_string()))?;
        match staging_dir.atomic_write_synced(&name, &tmp, &payload) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(I(e.to_string())),
        }
    }
    Err(I("part manifest temporary name retries exhausted".into()))
}

fn verify_single_file_exact_at(
    dir: &ck_dirfd::VerifiedDir,
    name: &std::ffi::CStr,
    p: &Path,
    e: &BundleFileEntry,
) -> Res<()> {
    let mut f = dir
        .open_read_nofollow(name)
        .map_err(|er| I(er.to_string()))?;
    let tot = f.metadata()?.len();
    ok_e(tot == e.byte_length, I, "existing size")?;
    let (mut sha, mut b3) = (Sha256::new(), blake3::Hasher::new());
    stream_chunks(&mut f, (0, tot, 1), |c| {
        sha.update(c);
        b3.update(c);
        Ok(())
    })?;
    let sh = hex::encode(sha.finalize());
    let dok = sh == e.sha256 && b3.finalize().to_hex().as_str() == e.blake3;
    ok_e(dok, I, "digest")?;
    verify_artifact_file_streaming(p, e)
}

fn verify_single_file_exact(p: &Path, e: &BundleFileEntry) -> Res<()> {
    let (dir, name) =
        ck_dirfd::VerifiedDir::open_parent_and_name(p, false).map_err(|er| I(er.to_string()))?;
    verify_single_file_exact_at(&dir, &name, p, e)
}

fn split_rel_parent_leaf(rel: &str) -> Res<(PathBuf, std::ffi::CString)> {
    let p = Path::new(rel);
    let leaf = p
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| I("missing relative filename".into()))?;
    let leaf_c = ck_dirfd::cstr_single_component(leaf).map_err(|e| I(e.to_string()))?;
    let parent = p.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
    Ok((parent, leaf_c))
}

fn has_verified_staging_progress(
    staging_dir: &ck_dirfd::VerifiedDir,
    files: &[BundleFileEntry],
    m: &PartProgressManifest,
) -> bool {
    if m.files.values().any(|ps| !ps.is_empty()) {
        return true;
    }
    files.iter().any(|f| {
        split_rel_parent_leaf(&f.relative_path).is_ok_and(|(parent, leaf)| {
            staging_dir
                .open_subdir_nofollow(&parent)
                .and_then(|d| d.is_regular_nofollow(&leaf))
                .unwrap_or(false)
        })
    })
}

pub fn fetch_verified_bundle(
    desc: &TorrentBundleDescriptor,
    tb: Option<&[u8]>,
    store_root: &Path,
    cfg: &MirrorFetchConfig,
    cli: &HttpMirrorClient,
) -> Result<PathBuf, P2pError> {
    let pt = preflight_desc(desc, tb, cfg, true)?;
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
        if cfg.write_verified_marker {
            let _ = migrate_legacy_verified_marker(
                &target,
                bid,
                desc.transports
                    .bittorrent_v2
                    .as_ref()
                    .map(|b| b.btih_v2.as_str()),
                cfg.persist_bittorrent_v2_marker,
            )?;
        }
        verify_existing_bundle_dir(&target, &desc.files)?;
        if cfg.write_verified_marker {
            ensure_verified_marker_at(&broot_dir, bid, desc, cfg.persist_bittorrent_v2_marker)?;
        }
        return Ok(target);
    }
    // Deterministic per-bundle staging directory so verified completed files and BEP 52 verified
    // `.part` pieces survive transient network/mirror errors and resume on retry.
    let staging = sroot.join(bid);
    let staging_dir = sroot_dir
        .ensure_subdir_nofollow(Path::new(bid))
        .map_err(|e| I(e.to_string()))?;
    let mut manifest = load_part_manifest(&staging_dir, bid, desc.bep52_piece_length);
    let mut fails = vec![0usize; desc.transports.https_mirrors.len()];
    let bundle_budget = download_byte_budget(desc.total_bytes, desc.bep52_piece_length);
    let mut bundle_wire = 0u64;

    let run_res: Res<()> = (|| {
        for f in &desc.files {
            let final_dest = safe_join(&staging, &f.relative_path)?;
            let (parent_rel, leaf_c) = split_rel_parent_leaf(&f.relative_path)?;
            let file_dir = staging_dir
                .ensure_subdir_nofollow(&parent_rel)
                .map_err(|e| I(e.to_string()))?;
            if file_dir
                .is_regular_nofollow(&leaf_c)
                .map_err(|e| I(e.to_string()))?
            {
                if verify_single_file_exact_at(&file_dir, &leaf_c, &final_dest, f).is_ok() {
                    manifest.files.remove(&f.relative_path);
                    continue;
                }
                let _ = file_dir.unlink_file_at(&leaf_c);
            }
            let part_dest = part_file_path(&final_dest)?;
            let part_c =
                ck_dirfd::append_cstr_suffix(&leaf_c, ".part").map_err(|e| I(e.to_string()))?;
            let ls = pt
                .as_ref()
                .and_then(|t| t.piece_layers.get(f.pieces_root.as_deref()?));
            let (_, file_wire) = download_file_resumable_budgeted(
                desc,
                f,
                ls.map(Vec::as_slice),
                &file_dir,
                &part_c,
                &part_dest,
                Some(&mut fails),
                bundle_budget.saturating_sub(bundle_wire),
                Some((&staging_dir, &mut manifest)),
                cfg,
                cli,
            )?;
            bundle_wire = bundle_wire.saturating_add(file_wire);
            ok_e(bundle_wire <= bundle_budget, R, "1.5x bundle byte budget")?;
            file_dir
                .rename_at(&part_c, &file_dir, &leaf_c)
                .map_err(|e| I(e.to_string()))?;
            manifest.files.remove(&f.relative_path);
            save_part_manifest(&staging_dir, &manifest)?;
        }
        finalize_staging_to_target(
            &sroot_dir,
            &staging_dir,
            &bid_c,
            &broot_dir,
            &bid_c,
            &staging,
            desc,
            cfg,
        )
    })();

    if let Err(err) = run_res {
        if !has_verified_staging_progress(&staging_dir, &desc.files, &manifest) {
            let _ = fs::remove_dir_all(&staging);
        }
        return Err(err);
    }
    Ok(target)
}

pub fn verified_marker_path(bundle_dir: &Path) -> Result<PathBuf, P2pError> {
    let parent = some_e(bundle_dir.parent(), I, "bundle dir missing parent")?;
    let name = some_e(
        bundle_dir.file_name().and_then(|s| s.to_str()),
        I,
        "bundle dir missing utf8 name",
    )?;
    ok_e(
        !name.is_empty() && !name.contains(['/', '\\']),
        I,
        "invalid bundle dir name",
    )?;
    Ok(parent.join(format!("{name}.verified.json")))
}

pub(crate) fn ensure_verified_marker_at(
    broot_dir: &ck_dirfd::VerifiedDir,
    bid: &str,
    desc: &TorrentBundleDescriptor,
    persist_bittorrent_v2: bool,
) -> Result<(), P2pError> {
    let name = ck_dirfd::cstr_single_component(&format!("{bid}.verified.json"))
        .map_err(|e| I(e.to_string()))?;
    let mut marker_desc = desc.clone();
    if !persist_bittorrent_v2 {
        marker_desc.transports.bittorrent_v2 = None;
    }
    let payload = serde_json::to_vec_pretty(&marker_desc).map_err(|e| I(e.to_string()))?;
    for _ in 0..4 {
        let tmp =
            ck_dirfd::append_cstr_suffix(&name, &format!(".{}.tmp", crate::seeding::rand_hex16()?))
                .map_err(|e| I(e.to_string()))?;
        match broot_dir.atomic_write_synced(&name, &tmp, &payload) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(I(e.to_string())),
        }
    }
    Err(I("verified marker temporary name retries exhausted".into()))
}

pub(crate) fn ensure_verified_marker(
    target: &Path,
    desc: &TorrentBundleDescriptor,
    persist_bittorrent_v2: bool,
) -> Result<(), P2pError> {
    let vp = verified_marker_path(target)?;
    let (dir, _) =
        ck_dirfd::VerifiedDir::open_parent_and_name(&vp, false).map_err(|e| I(e.to_string()))?;
    let name = some_e(
        target.file_name().and_then(|s| s.to_str()),
        I,
        "bundle dir missing filename",
    )?;
    ensure_verified_marker_at(&dir, name, desc, persist_bittorrent_v2)
}

pub(crate) fn migrate_legacy_verified_marker(
    target: &Path,
    expected_bid: &str,
    expected_btih: Option<&str>,
    persist_bittorrent_v2: bool,
) -> Result<bool, P2pError> {
    let legacy = target.join("verified.json");
    if verified_marker_path(target)?.exists() || fs::symlink_metadata(&legacy).is_err() {
        return Ok(false);
    }
    const MAX_MARKER_BYTES: u64 = 4 * 1024 * 1024;
    let (dir, name) = ck_dirfd::VerifiedDir::open_parent_and_name(&legacy, false)
        .map_err(|e| I(e.to_string()))?;
    let vraw = dir
        .read_file_bounded_nofollow(&name, MAX_MARKER_BYTES)
        .map_err(|e| I(e.to_string()))?;
    ck_core::jcs::parse_strict_ijson_safe(&vraw).map_err(|e| I(e.0))?;
    let desc: TorrentBundleDescriptor =
        serde_json::from_slice(&vraw).map_err(|e| I(format!("legacy verified.json: {e}")))?;
    ok_e(
        desc.schema == "common-knowledge.torrent-bundle.v1"
            && desc.bundle_merkle_blake3 == expected_bid
            && !desc.files.is_empty()
            && desc.file_count == desc.files.len(),
        I,
        "legacy verified.json descriptor mismatch",
    )?;
    if let Some(btih) = expected_btih {
        let bt_ok = desc
            .transports
            .bittorrent_v2
            .as_ref()
            .is_some_and(|b| b.btih_v2 == btih);
        ok_e(bt_ok, I, "legacy verified.json btih_v2 mismatch")?;
    }
    let refs: Vec<(&str, u64, &str, &str)> = desc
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
    let calc = compute_bundle_merkle_blake3(&refs).map_err(|e| I(e.0))?;
    ok_e(
        calc == expected_bid,
        I,
        "legacy verified.json merkle mismatch",
    )?;
    let mut exp: BTreeSet<&str> = desc
        .files
        .iter()
        .map(|f| f.relative_path.as_str())
        .collect();
    exp.insert("verified.json");
    let got = crate::bep52::walk_regular_files(target).map_err(|e| I(e.to_string()))?;
    let gs: BTreeSet<&str> = got.iter().map(|(r, _, _)| r.as_str()).collect();
    ok_e(gs == exp, I, "legacy bundle manifest mismatch")?;
    for f in &desc.files {
        verify_single_file_exact(&safe_join(target, &f.relative_path)?, f)?;
    }
    ensure_verified_marker(target, &desc, persist_bittorrent_v2)?;
    fs::remove_file(&legacy)?;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_staging_to_target(
    sroot_dir: &ck_dirfd::VerifiedDir,
    staging_dir: &ck_dirfd::VerifiedDir,
    staging_name: &std::ffi::CStr,
    broot_dir: &ck_dirfd::VerifiedDir,
    target_name: &std::ffi::CStr,
    staging: &Path,
    desc: &TorrentBundleDescriptor,
    cfg: &MirrorFetchConfig,
) -> Result<(), P2pError> {
    let mp_name =
        ck_dirfd::cstr_single_component(PART_MANIFEST_FILE).map_err(|e| I(e.to_string()))?;
    match staging_dir.unlink_file_at(&mp_name) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(I(e.to_string())),
    }
    verify_existing_bundle_dir(staging, &desc.files)?;
    sroot_dir
        .rename_at(staging_name, broot_dir, target_name)
        .map_err(|e| I(e.to_string()))?;
    if cfg.write_verified_marker {
        ensure_verified_marker_at(
            broot_dir,
            &desc.bundle_merkle_blake3,
            desc,
            cfg.persist_bittorrent_v2_marker,
        )?;
    } else {
        broot_dir.sync_dir().map_err(|e| I(e.to_string()))?;
    }
    Ok(())
}

pub(crate) fn preflight_desc(
    desc: &TorrentBundleDescriptor,
    tb: Option<&[u8]>,
    cfg: &MirrorFetchConfig,
    require_https_mirrors: bool,
) -> Res<Option<ParsedV2Torrent>> {
    let sch_ok = desc.schema == "common-knowledge.torrent-bundle.v1";
    ok_e(sch_ok && hex64(&desc.bundle_merkle_blake3), I, "desc")?;
    validate_name(&desc.info_name)?;
    validate_piece_length(desc.bep52_piece_length)?;
    let cok = !desc.files.is_empty()
        && desc.files.len() <= MAX_BUNDLE_FILES
        && desc.file_count == desc.files.len();
    ok_e(cok && desc.total_bytes <= cfg.max_bundle_bytes, I, "counts")?;
    ok_e(
        desc.transports.https_mirrors.len() <= MAX_HTTPS_MIRRORS,
        R,
        "too many mirrors",
    )?;
    validate_fileset_paths(desc.files.iter().map(|f| f.relative_path.as_str()))?;
    let (pl, mut sum, mut refs) = (desc.bep52_piece_length as u64, 0u64, Vec::new());
    for f in &desc.files {
        let eok = f.byte_length <= cfg.max_artifact_bytes && hex64(&f.sha256) && hex64(&f.blake3);
        let pok = f.byte_length == 0 || f.pieces_root.as_deref().is_some_and(hex64);
        ok_e(eok && pok, I, "entry")?;
        ok_e(tb.is_some() || f.byte_length <= pl, B, "needs --torrent")?;
        sum = some_e(sum.checked_add(f.byte_length), I, "overflow")?;
        let (rp, bl, s2, b3) = (&f.relative_path, f.byte_length, &f.sha256, &f.blake3);
        refs.push((rp.as_str(), bl, s2.as_str(), b3.as_str()));
    }
    ok_e(sum == desc.total_bytes, I, "total_bytes")?;
    let calc = compute_bundle_merkle_blake3(&refs).map_err(|e| I(e.0))?;
    ok_e(calc == desc.bundle_merkle_blake3, I, "merkle")?;
    if require_https_mirrors {
        ok_e(!desc.transports.https_mirrors.is_empty(), R, "no mirrors")?;
    }
    for m in &desc.transports.https_mirrors {
        parse_and_validate_url(&m.base_url, cfg.allow_private_mirror)?;
    }
    let Some(raw) = tb else { return Ok(None) };
    let bt = desc.transports.bittorrent_v2.as_ref();
    let eb = bt.map(|b| b.btih_v2.as_str());
    let es = bt.map(|b| b.torrent_sha256.as_str());
    let pt = parse_and_verify_v2_torrent(raw, eb, es)?;
    verify_torrent_matches_descriptor(&pt, desc)?;
    Ok(Some(pt))
}

pub fn verify_staging_exact_manifest(staging: &Path, fs: &[BundleFileEntry]) -> Res<()> {
    let exp: BTreeSet<&str> = fs.iter().map(|f| f.relative_path.as_str()).collect();
    let got = crate::bep52::walk_regular_files(staging).map_err(|e| I(e.to_string()))?;
    let gs: BTreeSet<&str> = got.iter().map(|(r, _, _)| r.as_str()).collect();
    ok_e(gs == exp, I, "staging manifest mismatch")
}

fn stream_chunks(
    f: &mut File,
    (off, mut rem, step): (u64, u64, usize),
    mut cb: impl FnMut(&[u8]) -> Res<()>,
) -> Res<()> {
    f.seek(SeekFrom::Start(off))?;
    let mut buf = vec![0u8; STREAM_BUF];
    while rem > 0 {
        let tk = ((rem.min(STREAM_BUF as u64) as usize) / step) * step;
        f.read_exact(&mut buf[..tk])?;
        cb(&buf[..tk])?;
        rem -= tk as u64;
    }
    Ok(())
}

pub(crate) fn verify_existing_bundle_dir(
    target: &Path,
    files: &[BundleFileEntry],
) -> Result<(), P2pError> {
    let tm = fs::symlink_metadata(target)?;
    ok_e(
        !tm.file_type().is_symlink() && tm.is_dir(),
        I,
        "existing target not regular dir",
    )?;
    verify_staging_exact_manifest(target, files)?;
    for e in files {
        let p = safe_join(target, &e.relative_path)?;
        verify_single_file_exact(&p, e)?;
    }
    Ok(())
}

pub fn download_file_resumable(
    desc: &TorrentBundleDescriptor,
    entry: &BundleFileEntry,
    layers: Option<&[String]>,
    dest: &Path,
    fails: Option<&mut [usize]>,
    cfg: &MirrorFetchConfig,
    cli: &HttpMirrorClient,
) -> Result<u64, P2pError> {
    let (dest_dir, dest_name) =
        ck_dirfd::VerifiedDir::open_parent_and_name(dest, false).map_err(|e| I(e.to_string()))?;
    let file_budget = download_byte_budget(entry.byte_length, desc.bep52_piece_length);
    download_file_resumable_budgeted(
        desc,
        entry,
        layers,
        &dest_dir,
        &dest_name,
        dest,
        fails,
        file_budget,
        None,
        cfg,
        cli,
    )
    .map(|(payload_bytes, _)| payload_bytes)
}

#[allow(clippy::too_many_arguments)]
fn download_file_resumable_budgeted(
    desc: &TorrentBundleDescriptor,
    entry: &BundleFileEntry,
    layers: Option<&[String]>,
    dest_dir: &ck_dirfd::VerifiedDir,
    dest_name: &std::ffi::CStr,
    dest_path: &Path,
    mut fails: Option<&mut [usize]>,
    max_wire_budget: u64,
    mut progress: Option<(&ck_dirfd::VerifiedDir, &mut PartProgressManifest)>,
    cfg: &MirrorFetchConfig,
    cli: &HttpMirrorClient,
) -> Result<(u64, u64), P2pError> {
    let (pl, blen) = (desc.bep52_piece_length, entry.byte_length);
    validate_piece_length(pl)?;
    let (mp, np) = (blen > pl as u64, blen.div_ceil(pl as u64) as usize);
    ok_e(!mp || layers.is_some_and(|ls| ls.len() == np), I, "layers")?;
    let ms = &desc.transports.https_mirrors;
    let multi = desc.files.len() > 1 || ms.iter().any(|m| m.bep19_webseed);
    let file_budget = download_byte_budget(blen, pl).min(max_wire_budget);
    let (mut payload_bytes, mut wire_bytes) = (0u64, 0u64);
    let mut last_err = R("all mirrors failed".into());
    for (mi, m) in ms.iter().enumerate() {
        if fails
            .as_deref()
            .is_some_and(|fl| fl[mi] >= MIRROR_QUARANTINE_THRESHOLD)
        {
            continue;
        }
        let url = bep19_file_url(&m.base_url, &desc.info_name, &entry.relative_path, multi)?;
        let prog_ref = progress.as_mut().map(|(s, pm)| (*s, &mut **pm));
        match dl_one(
            (&url, dest_dir, dest_name, dest_path, entry, layers),
            (pl, np, mp),
            (&mut payload_bytes, &mut wire_bytes, file_budget),
            prog_ref,
            (cfg, cli),
        ) {
            Ok(()) => return Ok((payload_bytes, wire_bytes)),
            Err(e) => {
                if let Some(fl) = fails.as_deref_mut() {
                    fl[mi] += 1;
                }
                last_err = e;
                // Keep verified partial pieces in `dest` across mirror failover/retries.
                if wire_bytes > file_budget {
                    return Err(R("1.5x download byte budget exceeded".into()));
                }
            }
        }
    }
    Err(last_err)
}

fn record_verified_pieces(
    progress: &mut Option<(&ck_dirfd::VerifiedDir, &mut PartProgressManifest)>,
    rel_path: &str,
    verified_count: usize,
) -> Res<()> {
    if let Some((staging_dir, manifest)) = progress.as_mut() {
        if verified_count == 0 {
            manifest.files.remove(rel_path);
        } else {
            manifest
                .files
                .insert(rel_path.to_owned(), (0..verified_count).collect());
        }
        save_part_manifest(staging_dir, manifest)?;
    }
    Ok(())
}

fn dl_one(
    (url, dest_dir, dest_name, dest, entry, layers): DlTgt<'_>,
    (pl, np, mp): (usize, usize, bool),
    (payload_bytes, wire_bytes, budget): (&mut u64, &mut u64, u64),
    mut progress: Option<(&ck_dirfd::VerifiedDir, &mut PartProgressManifest)>,
    (cfg, cli): (&MirrorFetchConfig, &HttpMirrorClient),
) -> Res<()> {
    let mut f = dest_dir
        .open_or_create_file_rw_nofollow(dest_name)
        .map_err(|e| I(e.to_string()))?;
    let blen = entry.byte_length;
    let exp_p = |i: usize| {
        let lp = layers.and_then(|l| l.get(i)).map(String::as_str);
        let s = if mp { lp } else { entry.pieces_root.as_deref() };
        some_e(s, I, "piece")
    };
    let mut existing = f.metadata()?.len();
    let mut resuming = blen > 0 && existing > 0 && existing <= blen;
    if !resuming && existing > 0 {
        f.set_len(0)?;
        existing = 0;
        record_verified_pieces(&mut progress, &entry.relative_path, 0)?;
    }
    let (mut i, mut sha, mut b3) = (0usize, Sha256::new(), blake3::Hasher::new());
    let (mut pin_et, mut restarted) = (None::<String>, false);
    while i < np {
        let off = i as u64 * pl as u64;
        let len = (blen - off).min(pl as u64);
        if resuming {
            let mut buf = vec![0u8; len as usize];
            f.seek(SeekFrom::Start(off))?;
            let ok = off + len <= existing
                && f.read_exact(&mut buf).is_ok()
                && hex::encode(compute_single_piece_hash(&buf, pl, mp)?) == exp_p(i)?;
            if ok {
                sha.update(&buf);
                b3.update(&buf);
                i += 1;
                continue;
            }
            resuming = false;
            f.set_len(off)?;
            existing = off;
            record_verified_pieces(&mut progress, &entry.relative_path, i)?;
        }
        let rem_budget = budget.saturating_sub(*wire_bytes);
        let step = cli.fetch_range_tracked(
            url,
            off,
            off + len - 1,
            blen,
            pin_et.as_deref(),
            cfg,
            Some(rem_budget),
        );
        let (chunk, et) = match step {
            Ok((body, et, wb)) => {
                *wire_bytes = wire_bytes.saturating_add(wb);
                *payload_bytes = payload_bytes.saturating_add(body.len() as u64);
                ok_e(
                    *wire_bytes <= budget,
                    R,
                    "1.5x download byte budget exceeded",
                )?;
                (body, et)
            }
            Err((P2pError::EtagPreconditionFailed(_), wb)) if !restarted => {
                *wire_bytes = wire_bytes.saturating_add(wb);
                ok_e(
                    *wire_bytes <= budget,
                    R,
                    "1.5x download byte budget exceeded",
                )?;
                // Preserve verified partial pieces 0..i across a single ETag rotation; re-verify from disk.
                restarted = true;
                pin_et = None;
                existing = f.metadata()?.len().min(off);
                f.set_len(existing)?;
                resuming = existing > 0;
                sha = Sha256::new();
                b3 = blake3::Hasher::new();
                i = 0;
                continue;
            }
            Err((e, wb)) => {
                *wire_bytes = wire_bytes.saturating_add(wb);
                if *wire_bytes > budget {
                    return Err(R("1.5x download byte budget exceeded".into()));
                }
                return Err(e);
            }
        };
        if mp {
            let etv = some_e(et, E, "missing ETag")?;
            ok_e(strong_etag(&etv), E, "weak ETag")?;
            pin_et.get_or_insert(etv);
        }
        let ph = hex::encode(compute_single_piece_hash(&chunk, pl, mp)?);
        ok_e(ph == exp_p(i)?, I, "BEP52")?;
        f.seek(SeekFrom::Start(off))?;
        f.write_all(&chunk)?;
        f.flush()?;
        sha.update(&chunk);
        b3.update(&chunk);
        i += 1;
        record_verified_pieces(&mut progress, &entry.relative_path, i)?;
    }
    let sh = hex::encode(sha.finalize());
    let dok = sh == entry.sha256 && b3.finalize().to_hex().as_str() == entry.blake3;
    ok_e(dok, I, "digest")?;
    f.sync_all()?;
    verify_artifact_file_streaming(dest, entry)?;
    Ok(())
}

pub fn verify_artifact_file_streaming(p: &Path, e: &BundleFileEntry) -> Result<(), P2pError> {
    validate_artifact_file_with_role(p, &e.relative_path, e.byte_length, Some(e.role.as_str()))
        .map_err(|er| I(er.0))
}

pub(crate) fn reject_symlink(p: &Path) -> Result<(), P2pError> {
    let is_sym = fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink());
    ok_e(!is_sym, I, "symlink rejected")
}

pub(crate) fn create_dir_0700(p: &Path) -> Result<(), P2pError> {
    reject_symlink(p)?;
    fs::create_dir_all(p)?;
    let meta = fs::symlink_metadata(p)?;
    ok_e(!meta.file_type().is_symlink() && meta.is_dir(), I, "dir")?;
    #[cfg(unix)]
    fs::set_permissions(p, std::os::unix::fs::PermissionsExt::from_mode(0o700))?;
    Ok(())
}

pub(crate) fn safe_join(base: &Path, rel: &str) -> Result<PathBuf, P2pError> {
    reject_symlink(base)?;
    let mut out = base.to_path_buf();
    for c in Path::new(rel).components() {
        let Component::Normal(s) = c else {
            return Err(I("path".into()));
        };
        out.push(s);
        reject_symlink(&out)?;
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirrorFault {
    Ok,
    Corrupt0,
    CorruptPiece1,
    Status200,
    DupCe,
    Oversized,
    Redirect,
    FlipOnce,
    AlwaysFlip,
    DropEtag,
    WeakEtag,
}

struct ConnSlotGuard(Arc<AtomicUsize>);
impl Drop for ConnSlotGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct LocalRangeMirrorServer {
    addr: SocketAddr,
    st: Arc<(AtomicBool, AtomicUsize)>,
    active: Arc<AtomicUsize>,
    handle: Option<JoinHandle<()>>,
}

impl LocalRangeMirrorServer {
    pub fn start_bundle_dir(dir: &Path, nm: &str, fault: MirrorFault) -> Result<Self, P2pError> {
        Self::start_with_deadlines(
            dir,
            nm,
            fault,
            LOCAL_MIRROR_IO_TIMEOUT,
            LOCAL_MIRROR_CONN_DEADLINE,
        )
    }
    #[cfg(test)]
    fn start_bundle_dir_with_deadlines(
        dir: &Path,
        nm: &str,
        fault: MirrorFault,
    ) -> Result<Self, P2pError> {
        Self::start_with_deadlines(
            dir,
            nm,
            fault,
            Duration::from_millis(200),
            Duration::from_secs(1),
        )
    }
    fn start_with_deadlines(
        dir: &Path,
        nm: &str,
        fault: MirrorFault,
        io_timeout: Duration,
        conn_timeout: Duration,
    ) -> Result<Self, P2pError> {
        validate_name(nm)?;
        let l = TcpListener::bind("127.0.0.1:0")?;
        let addr = l.local_addr()?;
        let st = Arc::new((AtomicBool::new(false), AtomicUsize::new(0)));
        let active = Arc::new(AtomicUsize::new(0));
        let (s2, root, active_accept) = (
            st.clone(),
            Arc::new((nm.to_owned(), dir.to_path_buf())),
            active.clone(),
        );
        let handle = Some(thread::Builder::new().spawn(move || {
            for conn in l.incoming().flatten() {
                if s2.0.load(Ordering::Relaxed) {
                    break;
                }
                let mut acquired = false;
                let mut cur = active_accept.load(Ordering::Acquire);
                while cur < MAX_LOCAL_MIRROR_CONNS {
                    match active_accept.compare_exchange_weak(
                        cur,
                        cur + 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            acquired = true;
                            break;
                        }
                        Err(actual) => cur = actual,
                    }
                }
                if !acquired {
                    continue;
                }
                let slot = ConnSlotGuard(active_accept.clone());
                let (st_c, r_c) = (s2.clone(), root.clone());
                let _ = thread::Builder::new().spawn(move || {
                    let _slot = slot;
                    let _ = serve_conn(conn, &r_c, fault, &st_c, io_timeout, conn_timeout);
                });
            }
        })?);
        Ok(Self {
            addr,
            st,
            active,
            handle,
        })
    }
    pub fn base_url(&self) -> String {
        format!("http://{}/", self.addr)
    }
    pub fn request_count(&self) -> usize {
        self.st.1.load(Ordering::SeqCst)
    }
    pub fn active_connections(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }
}
impl Drop for LocalRangeMirrorServer {
    fn drop(&mut self) {
        self.st.0.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        let _ = self.handle.take().map(JoinHandle::join);
    }
}

fn serve_conn(
    mut st: TcpStream,
    root: &Root,
    fault: MirrorFault,
    shared: &(AtomicBool, AtomicUsize),
    io_timeout: Duration,
    conn_timeout: Duration,
) -> io::Result<()> {
    use MirrorFault as M;
    let conn_deadline = Instant::now() + conn_timeout;
    let remaining = |deadline: Instant| -> io::Result<Duration> {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "local mirror deadline",
            ))
        } else {
            Ok(rem)
        }
    };
    loop {
        if shared.0.load(Ordering::Relaxed) {
            return Ok(());
        }
        let header_deadline = (Instant::now() + io_timeout).min(conn_deadline);
        let mut req_buf = Vec::new();
        let mut tmp = [0u8; 4096];
        loop {
            st.set_read_timeout(Some(remaining(header_deadline)?))?;
            st.set_write_timeout(Some(io_timeout.min(remaining(conn_deadline)?)))?;
            let rd = match st.read(&mut tmp) {
                Ok(0) => return Ok(()),
                Ok(n) => n,
                Err(_) => return Ok(()),
            };
            req_buf.extend_from_slice(&tmp[..rd]);
            if req_buf.windows(4).any(|w| w == b"\r\n\r\n") || req_buf.len() > 16_384 {
                break;
            }
        }
        let n = shared.1.fetch_add(1, Ordering::SeqCst);
        let req = String::from_utf8_lossy(&req_buf);
        let path = req
            .split_whitespace()
            .nth(1)
            .unwrap_or("/")
            .trim_start_matches('/');
        let hdr = |name: &str| {
            req.split("\r\n").skip(1).find_map(|l| {
                let (k, v) = l.split_once(':')?;
                k.trim().eq_ignore_ascii_case(name).then(|| v.trim())
            })
        };
        let keep_alive = hdr("connection").is_some_and(|v| v.eq_ignore_ascii_case("keep-alive"))
            && fault == M::Ok;
        let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
        let send0 = |s: &mut TcpStream, head: &str| -> io::Result<()> {
            s.set_write_timeout(Some(io_timeout.min(remaining(conn_deadline)?)))?;
            let r = format!("HTTP/1.1 {head}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            s.write_all(r.as_bytes())
        };
        if fault == M::Redirect {
            return send0(&mut st, "302 Found\r\nLocation: http://127.0.0.1:1/");
        }
        let rel = path.strip_prefix(&root.0).and_then(|s| s.strip_prefix('/'));
        let fp = rel.and_then(|r| safe_join(&root.1, r).ok());
        let Some(p) = fp else {
            return send0(&mut st, "404 Not Found");
        };
        let Ok((mut f, tot)) = open_regular_nofollow(&p) else {
            return send0(&mut st, "404 Not Found");
        };
        let etag = match fault {
            M::FlipOnce if n >= 1 => "\"etag-v2\"".into(),
            M::AlwaysFlip => format!("\"etag-{n}\""),
            M::WeakEtag => "W/\"weak\"".into(),
            _ => format!("\"{}\"", hex::encode(&Sha256::digest(path.as_bytes())[..8])),
        };
        if hdr("if-match").is_some_and(|v| v != etag) {
            return send0(&mut st, "412 Precondition Failed");
        }
        let rh = hdr("range");
        let rng = rh.and_then(|v| v.strip_prefix("bytes=")?.split_once('-'));
        let parsed = rng.and_then(|(x, y)| Some((x.parse::<u64>().ok()?, y.parse::<u64>().ok()?)));
        let is200 = fault == M::Status200;
        let (a, b, len) = if is200 {
            (0, tot.saturating_sub(1), tot)
        } else {
            let def = rh.is_none().then(|| (0, tot.saturating_sub(1)));
            let ok_r = parsed
                .or(def)
                .filter(|&(x, y)| tot > 0 && x <= y && y < tot);
            let Some((x, y)) = ok_r else {
                let h = format!("416 Range Not Satisfiable\r\nContent-Range: bytes */{tot}");
                return send0(&mut st, &h);
            };
            (x, y, y - x + 1)
        };
        let clen = len + if fault == M::Oversized { 32 } else { 0 };
        let code = if is200 {
            "200 OK"
        } else {
            "206 Partial Content"
        };
        let cr = format!("Content-Range: bytes {a}-{b}/{tot}\r\n");
        let mut eh = if is200 { String::new() } else { cr };
        if !(fault == M::DropEtag && n >= 1) {
            eh += &format!("ETag: {etag}\r\n");
        }
        if fault == M::DupCe {
            eh += "Content-Encoding: identity\r\nContent-Encoding: gzip\r\n";
        }
        let h = format!(
            "HTTP/1.1 {code}\r\n{eh}Content-Length: {clen}\r\nConnection: {conn_hdr}\r\n\r\n"
        );
        st.set_write_timeout(Some(io_timeout.min(remaining(conn_deadline)?)))?;
        st.write_all(h.as_bytes())?;
        f.seek(SeekFrom::Start(a))?;
        let flip = (fault == M::Corrupt0 && a == 0 && len > 0)
            || (fault == M::CorruptPiece1 && a > 0 && len > 0);
        if flip {
            let mut b0 = [0u8; 1];
            f.read_exact(&mut b0)?;
            st.write_all(&[b0[0] ^ 0xff])?;
        }
        let mut left = len - u64::from(flip);
        let mut chunk = [0u8; STREAM_BUF];
        while left > 0 {
            st.set_write_timeout(Some(io_timeout.min(remaining(conn_deadline)?)))?;
            let take = left.min(chunk.len() as u64) as usize;
            f.read_exact(&mut chunk[..take])?;
            st.write_all(&chunk[..take])?;
            left -= take as u64;
        }
        if fault == M::Oversized {
            st.set_write_timeout(Some(io_timeout.min(remaining(conn_deadline)?)))?;
            st.write_all(&[0u8; 32])?;
        }
        st.flush()?;
        if !keep_alive {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod local_mirror_tests {
    use super::*;

    #[test]
    fn connection_cap_rejects_excess_and_releases_slots() {
        let server =
            LocalRangeMirrorServer::start_bundle_dir(Path::new("."), "bundle", MirrorFault::Ok)
                .unwrap();
        let addr = server.base_url().replace("http://", "").replace('/', "");
        let mut conns: Vec<TcpStream> = (0..=MAX_LOCAL_MIRROR_CONNS)
            .map(|_| TcpStream::connect(&addr).unwrap())
            .collect();
        for conn in &conns {
            conn.set_nonblocking(true).unwrap();
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut rejected = false;
        while Instant::now() < deadline && !rejected {
            for conn in &mut conns {
                let mut byte = [0u8; 1];
                if matches!(conn.read(&mut byte), Ok(0)) {
                    rejected = true;
                    break;
                }
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(rejected, "excess connection must be closed");
        assert_eq!(server.active_connections(), MAX_LOCAL_MIRROR_CONNS);
        drop(conns);
        let deadline = Instant::now() + Duration::from_secs(2);
        while server.active_connections() != 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(server.active_connections(), 0);
    }

    #[test]
    fn deadlines_release_trickled_and_stalled_writer_slots() {
        let dir = std::env::temp_dir().join(format!(
            "ck-local-mirror-{}",
            crate::seeding::rand_hex16().unwrap()
        ));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("big.json"), vec![b'x'; 32 * 1024 * 1024]).unwrap();
        let server = LocalRangeMirrorServer::start_bundle_dir_with_deadlines(
            &dir,
            "bundle",
            MirrorFault::Ok,
        )
        .unwrap();
        let addr = server.base_url().replace("http://", "").replace('/', "");
        let wait_empty = || {
            let deadline = Instant::now() + Duration::from_secs(2);
            while server.active_connections() != 0 && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(server.active_connections(), 0);
        };
        let mut trickle = TcpStream::connect(&addr).unwrap();
        for _ in 0..6 {
            thread::sleep(Duration::from_millis(50));
            let _ = trickle.write_all(b"G");
        }
        wait_empty();

        let mut stalled = TcpStream::connect(&addr).unwrap();
        stalled
            .write_all(b"GET /bundle/big.json HTTP/1.1\r\nRange: bytes=0-33554431\r\nConnection: close\r\n\r\n")
            .unwrap();
        wait_empty();

        let mut fresh = TcpStream::connect(&addr).unwrap();
        fresh
            .set_read_timeout(Some(Duration::from_secs(1)))
            .unwrap();
        fresh
            .write_all(
                b"GET /bundle/big.json HTTP/1.1\r\nRange: bytes=0-0\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        let mut response = [0u8; 12];
        fresh.read_exact(&mut response).unwrap();
        assert_eq!(&response, b"HTTP/1.1 206");
        drop(server);
        let _ = fs::remove_dir_all(dir);
    }
}
