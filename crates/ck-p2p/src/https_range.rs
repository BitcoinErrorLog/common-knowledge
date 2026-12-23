// SPDX-License-Identifier: Apache-2.0

//! BEP 19 HTTPS `Range` WebSeed client, CSPRNG atomic staging with exact manifest walk,
//! streaming zero-pickle format validators, and local loopback HTTP `Range` mirror server.

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use ck_core::jcs::{parse_strict_ijson, JsonValue};
use ck_core::paths::{compute_bundle_merkle_blake3, validate_relative_path};
use ck_core::spdx::{validate_spdx_expression, LicenseCategory};
use ck_core::validators::reject_banned_magic_and_polyglots;
use ck_core::SAFETENSORS_HEADER_HARD_CAP;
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
pub const DEFAULT_MAX_BUNDLE_BYTES: u64 = 64 * 1024 * 1024 * 1024;
pub const DEFAULT_MAX_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024 * 1024;
const MAX_GGUF_COUNTS: u64 = 65_536;
const MAX_GGUF_META: u64 = 64 * 1024 * 1024;
const MAX_GGUF_STR: u64 = 1_048_576;
const MAX_JSON_FILE: u64 = 33_554_432;
const MAX_JSONL_LINE: usize = 4_194_304;
const STREAM_BUF: usize = 65_536;
const UNIQ_HDRS: &str =
    "content-length content-range content-encoding transfer-encoding etag location";
const GGUF_SCALAR: [u8; 13] = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];

type Res<T> = Result<T, P2pError>;
type HttpResp = (u16, HashMap<String, String>, Vec<u8>);
type Root = (String, PathBuf);
type ReqCtx<'a> = (&'a str, &'a ParsedUrl, SocketAddr);
type DlTgt<'a> = (&'a str, &'a Path, &'a BundleFileEntry, Option<&'a [String]>);

fn strong_etag(et: &str) -> bool {
    let s = et.trim();
    s.len() >= 2 && s.starts_with('"') && s.ends_with('"') && !s.starts_with("W/")
}

#[derive(Debug, Clone)]
pub struct MirrorFetchConfig {
    pub allow_private_mirror: bool,
    pub timeout: Duration,
    pub max_bundle_bytes: u64,
    pub max_artifact_bytes: u64,
    pub ca_cert_path: Option<PathBuf>,
}
impl Default for MirrorFetchConfig {
    fn default() -> Self {
        Self {
            allow_private_mirror: false,
            timeout: Duration::from_secs(10),
            max_bundle_bytes: DEFAULT_MAX_BUNDLE_BYTES,
            max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
            ca_cert_path: None,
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
                || (a == 192 && (b == 168 || (b == 0 && matches!(c, 0 | 2))))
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

pub fn build_curl_range_args(
    url: &str,
    p: &ParsedUrl,
    addr: SocketAddr,
    (s, e): (u64, u64),
    etag: Option<&str>,
    cfg: &MirrorFetchConfig,
) -> Vec<String> {
    let (mt, mf) = (cfg.timeout.as_secs().max(1), e.saturating_sub(s) + 1);
    let fl = format!(
        "-sSi --globoff --noproxy * --proto =https --proto-redir =https --tlsv1.2 \
         --max-redirs 0 --no-compressed --max-time {mt} --max-filesize {mf}"
    );
    let mut a: Vec<String> = fl.split_whitespace().map(String::from).collect();
    let mut add = |k: &str, v: String| a.extend([k.into(), v]);
    add("-H", "Accept-Encoding: identity".into());
    add("-H", format!("Range: bytes={s}-{e}"));
    if p.host.parse::<IpAddr>().is_err() {
        let (lp, rp) = if addr.is_ipv6() { ("[", "]") } else { ("", "") };
        let rs = format!("{}:{}:{lp}{}{rp}", p.host, p.port, addr.ip());
        add("--resolve", rs);
    }
    if let Some(et) = etag {
        add("-H", format!("If-Match: {et}"));
        add("-H", format!("If-Range: {et}"));
    }
    if let Some(cp) = &cfg.ca_cert_path {
        add("--cacert", cp.to_string_lossy().into_owned());
    }
    add("--", url.into());
    a
}

#[derive(Debug, Default)]
pub struct HttpMirrorClient {
    requests_attempted: AtomicUsize,
}

impl HttpMirrorClient {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn requests_attempted(&self) -> usize {
        self.requests_attempted.load(Ordering::SeqCst)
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
        let diff = e.checked_sub(s).and_then(|d| d.checked_add(1));
        let elen = some_e(diff.and_then(|n| usize::try_from(n).ok()), R, "range")?;
        let bad_et =
            pin_et.is_some_and(|et| !strong_etag(et) || et.bytes().any(|b| b < 0x20 || b == 0x7F));
        ok_e(!bad_et, R, "bad ETag")?;
        let (mut cur, mut was_https, ap) = (url.to_owned(), false, cfg.allow_private_mirror);
        for hop in 0..=MAX_REDIRECTS {
            let p = parse_and_validate_url(&cur, ap)?;
            ok_e(!was_https || p.scheme == "https", S, "https downgrade")?;
            was_https |= p.scheme == "https";
            let addr = resolve_and_pin_ip(&p.host, p.port, ap)?;
            self.requests_attempted.fetch_add(1, Ordering::SeqCst);
            let (st, hdrs, body) = send_req((&cur, &p, addr), (s, e, elen), pin_et, cfg)?;
            if matches!(st, 301 | 302 | 303 | 307 | 308) {
                ok_e(hop < MAX_REDIRECTS, R, "redirects")?;
                let loc = some_e(hdrs.get("location"), R, "Location")?;
                let rok = loc.starts_with("https://") || (!was_https && ap);
                ok_e(rok, S, "redir")?;
                cur = loc.clone();
                continue;
            }
            ok_e(st != 412, E, "412")?;
            let ce = hdrs.get("content-encoding");
            let ce_ok = ce.is_none_or(|v| v.eq_ignore_ascii_case("identity"));
            let exp_cr = format!("bytes {s}-{e}/{total}");
            let cr_ok = hdrs.get("content-range").map(String::as_str) == Some(exp_cr.as_str());
            let cl_ok = hdrs.get("content-length").and_then(|v| v.parse().ok()) == Some(elen);
            let ok =
                st == 206 && !hdrs.contains_key("transfer-encoding") && ce_ok && cr_ok && cl_ok;
            ok_e(ok && body.len() == elen, R, "206/headers/body")?;
            let et = hdrs.get("etag").cloned();
            if let Some(pin) = pin_et {
                let got = some_e(et.as_deref(), E, "ETag missing")?;
                ok_e(strong_etag(got) && got == pin, E, "ETag changed")?;
            }
            return Ok((body, et));
        }
        Err(R("redirect loop".into()))
    }
}

fn send_req(
    (url, p, addr): ReqCtx<'_>,
    (s, e, elen): (u64, u64, usize),
    et: Option<&str>,
    cfg: &MirrorFetchConfig,
) -> Res<HttpResp> {
    if p.scheme == "https" {
        let args = build_curl_range_args(url, p, addr, (s, e), et, cfg);
        let mut cmd = Command::new("curl");
        cmd.args(&args).stdin(Stdio::null());
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut ch = cmd.spawn().map_err(|er| R(format!("curl: {er}")))?;
        let res = read_http_resp(BufReader::new(ch.stdout.take().unwrap()), elen);
        let _ = res.as_ref().err().map(|_| ch.kill());
        let ex = ch.wait()?;
        let v = res?;
        ok_e(ex.success(), self::R, &format!("curl {ex}"))?;
        return Ok(v);
    }
    let mut st = TcpStream::connect_timeout(&addr, cfg.timeout)?;
    st.set_read_timeout(Some(cfg.timeout))?;
    st.set_write_timeout(Some(cfg.timeout))?;
    let (lp, rp) = if p.host.contains(':') {
        ("[", "]")
    } else {
        ("", "")
    };
    let im = et.map_or(String::new(), |v| {
        format!("If-Match: {v}\r\nIf-Range: {v}\r\n")
    });
    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {lp}{}{rp}:{}\r\nAccept-Encoding: identity\r\n\
         Range: bytes={s}-{e}\r\n{im}Connection: close\r\n\r\n",
        p.path, p.host, p.port
    );
    st.write_all(req.as_bytes())?;
    read_http_resp(BufReader::new(st), elen)
}

fn read_cap<R: Read>(r: &mut BufReader<R>, d: &[u8], cap: usize, out: &mut Vec<u8>) -> Res<bool> {
    out.clear();
    loop {
        let av = r.fill_buf()?;
        if av.is_empty() {
            return Ok(!out.is_empty());
        }
        let take = av.len().min((cap + 1).saturating_sub(out.len()));
        let hit = av[..take].iter().position(|&b| {
            out.push(b);
            out.ends_with(d)
        });
        r.consume(hit.map_or(take, |i| i + 1));
        ok_e(
            out.len() <= cap,
            if d.len() == 1 { I } else { self::R },
            "cap",
        )?;
        if hit.is_some() {
            return Ok(true);
        }
    }
}

fn read_http_resp<R: Read>(mut r: BufReader<R>, max_body: usize) -> Result<HttpResp, P2pError> {
    let mut hb = Vec::new();
    let got = read_cap(&mut r, b"\r\n\r\n", MAX_HTTP_HEADER_BYTES, &mut hb)?;
    ok_e(got && hb.ends_with(b"\r\n\r\n"), self::R, "hdr EOF")?;
    let txt = std::str::from_utf8(&hb[..hb.len() - 4]).map_err(|_| self::R("UTF-8".into()))?;
    let mut ls = txt.split("\r\n");
    let bad_ctl = |s: &str| s.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7F);
    let stl = some_e(ls.next(), self::R, "status")?;
    ok_e(!bad_ctl(stl), self::R, "status CTL")?;
    let st_s = stl.split_whitespace().nth(1).and_then(|c| c.parse().ok());
    let status: u16 = some_e(st_s, self::R, "status")?;
    let mut hdrs = HashMap::new();
    for l in ls {
        ok_e(!l.is_empty() && !bad_ctl(l), self::R, "hdr CTL")?;
        let (k, v) = some_e(l.split_once(':'), self::R, "header")?;
        let kl = k.trim().to_ascii_lowercase();
        let dup = UNIQ_HDRS.split_whitespace().any(|u| u == kl) && hdrs.contains_key(&kl);
        ok_e(!kl.is_empty() && !dup, self::R, "dup header")?;
        hdrs.insert(kl, v.trim().into());
    }
    let mut body = Vec::new();
    r.take(max_body as u64 + 1).read_to_end(&mut body)?;
    ok_e(body.len() <= max_body, self::R, "oversized body")?;
    Ok((status, hdrs, body))
}

struct StagingGuard(PathBuf, bool);
impl Drop for StagingGuard {
    fn drop(&mut self) {
        let _ = self.1.then(|| fs::remove_dir_all(&self.0));
    }
}

pub fn fetch_verified_bundle(
    desc: &TorrentBundleDescriptor,
    tb: Option<&[u8]>,
    store_root: &Path,
    cfg: &MirrorFetchConfig,
    cli: &HttpMirrorClient,
) -> Result<PathBuf, P2pError> {
    let pt = preflight_desc(desc, tb, cfg)?;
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
    let mut rnd = [0u8; 16];
    getrandom::getrandom(&mut rnd).map_err(|e| P2pError::Io(e.to_string()))?;
    let staging = sroot.join(format!("{bid}-{}", hex::encode(rnd)));
    create_dir_0700(&staging)?;
    let mut guard = StagingGuard(staging.clone(), true);
    let mut fails = vec![0usize; desc.transports.https_mirrors.len()];
    for f in &desc.files {
        let dest = safe_join(&staging, &f.relative_path)?;
        fs::create_dir_all(dest.parent().unwrap())?;
        let ls = pt
            .as_ref()
            .and_then(|t| t.piece_layers.get(f.pieces_root.as_deref()?));
        download_file_resumable(
            desc,
            f,
            ls.map(Vec::as_slice),
            &dest,
            Some(&mut fails),
            cfg,
            cli,
        )?;
    }
    let vp = staging.join("verified.json");
    let mut vf = OpenOptions::new().create_new(true).write(true).open(vp)?;
    vf.write_all(serde_json::to_string_pretty(desc).unwrap().as_bytes())?;
    vf.sync_all()?;
    verify_staging_exact_manifest(&staging, &desc.files)?;
    fs::rename(&staging, &target)?;
    guard.1 = false;
    Ok(target)
}

fn preflight_desc(
    desc: &TorrentBundleDescriptor,
    tb: Option<&[u8]>,
    cfg: &MirrorFetchConfig,
) -> Res<Option<ParsedV2Torrent>> {
    let sch_ok = desc.schema == "common-knowledge.torrent-bundle.v1";
    ok_e(sch_ok && hex64(&desc.bundle_merkle_blake3), I, "desc")?;
    validate_name(&desc.info_name)?;
    validate_piece_length(desc.bep52_piece_length)?;
    let cok = !desc.files.is_empty() && desc.file_count == desc.files.len();
    ok_e(cok && desc.total_bytes <= cfg.max_bundle_bytes, I, "counts")?;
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
    ok_e(!desc.transports.https_mirrors.is_empty(), R, "no mirrors")?;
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
    let mut exp: BTreeSet<&str> = fs.iter().map(|f| f.relative_path.as_str()).collect();
    exp.insert("verified.json");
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

fn verify_existing_bundle_dir(target: &Path, files: &[BundleFileEntry]) -> Result<(), P2pError> {
    ok_e(target.is_dir(), I, "existing target not dir")?;
    verify_staging_exact_manifest(target, files)?;
    for e in files {
        let p = safe_join(target, &e.relative_path)?;
        let mut f = File::open(&p)?;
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
        verify_artifact_file_streaming(&p, e)?;
    }
    Ok(())
}

pub fn download_file_resumable(
    desc: &TorrentBundleDescriptor,
    entry: &BundleFileEntry,
    layers: Option<&[String]>,
    dest: &Path,
    mut fails: Option<&mut [usize]>,
    cfg: &MirrorFetchConfig,
    cli: &HttpMirrorClient,
) -> Result<u64, P2pError> {
    let (pl, blen) = (desc.bep52_piece_length, entry.byte_length);
    validate_piece_length(pl)?;
    let (mp, np) = (blen > pl as u64, blen.div_ceil(pl as u64) as usize);
    ok_e(!mp || layers.is_some_and(|ls| ls.len() == np), I, "layers")?;
    let ms = &desc.transports.https_mirrors;
    let multi = desc.files.len() > 1 || ms.iter().any(|m| m.bep19_webseed);
    let mut last_err = R("all mirrors failed".into());
    for (mi, m) in ms.iter().enumerate() {
        if fails
            .as_deref()
            .is_some_and(|fl| fl[mi] >= MIRROR_QUARANTINE_THRESHOLD)
        {
            continue;
        }
        let url = bep19_file_url(&m.base_url, &desc.info_name, &entry.relative_path, multi)?;
        match dl_one((&url, dest, entry, layers), (pl, np, mp), (cfg, cli)) {
            Ok(dl) => return Ok(dl),
            Err(e) => {
                if let Some(fl) = fails.as_deref_mut() {
                    fl[mi] += 1;
                }
                last_err = e;
                let _ = fs::remove_file(dest);
            }
        }
    }
    Err(last_err)
}

fn dl_one(
    (url, dest, entry, layers): DlTgt<'_>,
    (pl, np, mp): (usize, usize, bool),
    (cfg, cli): (&MirrorFetchConfig, &HttpMirrorClient),
) -> Res<u64> {
    let mut oo = OpenOptions::new();
    oo.create(true).truncate(false).read(true).write(true);
    let mut f = oo.open(dest)?;
    let blen = entry.byte_length;
    let exp_p = |i: usize| {
        let lp = layers.and_then(|l| l.get(i)).map(String::as_str);
        let s = if mp { lp } else { entry.pieces_root.as_deref() };
        some_e(s, I, "piece")
    };
    let existing = f.metadata()?.len();
    let mut resuming = blen > 0 && existing > 0 && existing <= blen;
    if !resuming {
        f.set_len(0)?;
    }
    let (mut i, mut sha, mut b3) = (0usize, Sha256::new(), blake3::Hasher::new());
    let (mut pin_et, mut restarted, mut dl) = (None::<String>, false, 0u64);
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
        }
        let step = cli.fetch_range(url, off, off + len - 1, blen, pin_et.as_deref(), cfg);
        let (chunk, et) = match step {
            Ok(v) => v,
            Err(P2pError::EtagPreconditionFailed(_)) if !restarted => {
                (restarted, pin_et, sha, b3, i) =
                    (true, None, Sha256::new(), blake3::Hasher::new(), 0);
                f.set_len(0)?;
                continue;
            }
            Err(e) => return Err(e),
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
        sha.update(&chunk);
        b3.update(&chunk);
        dl = dl.saturating_add(chunk.len() as u64);
        i += 1;
    }
    let sh = hex::encode(sha.finalize());
    let dok = sh == entry.sha256 && b3.finalize().to_hex().as_str() == entry.blake3;
    ok_e(dok, I, "digest")?;
    f.sync_all()?;
    verify_artifact_file_streaming(dest, entry)?;
    Ok(dl)
}

pub fn verify_artifact_file_streaming(p: &Path, e: &BundleFileEntry) -> Result<(), P2pError> {
    let mut f = File::open(p)?;
    let tot = f.metadata()?.len();
    ok_e(tot == e.byte_length, I, "file size")?;
    let mut sample = vec![0u8; (tot as usize).min(STREAM_BUF)];
    f.read_exact(&mut sample)?;
    if tot as usize > sample.len() {
        let tlen = (tot as usize - sample.len()).min(65_557);
        f.seek(SeekFrom::End(-(tlen as i64)))?;
        let mut tail = vec![0u8; tlen];
        f.read_exact(&mut tail)?;
        sample.extend_from_slice(&tail);
    }
    reject_banned_magic_and_polyglots(&sample).map_err(|er| I(er.0))?;
    let ep = Path::new(&e.relative_path).extension();
    let ext = ep.and_then(|s| s.to_str()).unwrap_or("");
    match ext.to_ascii_lowercase().as_str() {
        "safetensors" => validate_safetensors_file(&mut f, tot, &sample),
        "gguf" => validate_gguf_file(f, tot),
        "tok16" => ok_e(tot > 0 && tot % 2 == 0, I, "tok16"),
        "parquet" => validate_parquet_file(&mut f, tot, &sample),
        "json" => {
            ok_e(tot <= MAX_JSON_FILE, I, "JSON > 32 MiB")?;
            parse_strict_ijson(&fs::read(p)?).map_err(|er| I(er.0))?;
            Ok(())
        }
        "jsonl" | "txt" | "md" | "py" | "rs" | "toml" => {
            let is_jl = ext.eq_ignore_ascii_case("jsonl");
            f.seek(SeekFrom::Start(0))?;
            let (mut br, mut line) = (BufReader::with_capacity(STREAM_BUF, f), Vec::new());
            while read_cap(&mut br, b"\n", MAX_JSONL_LINE, &mut line)? {
                ok_e(!line.contains(&0), I, "text NUL")?;
                let s = std::str::from_utf8(&line).map_err(|_| I("UTF-8".into()))?;
                if is_jl && !s.trim().is_empty() {
                    parse_strict_ijson(s.trim().as_bytes()).map_err(|e| I(e.0))?;
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn validate_parquet_file(f: &mut File, tot: u64, head: &[u8]) -> Result<(), P2pError> {
    ok_e(tot >= 12 && &head[..4] == b"PAR1", I, "parquet")?;
    let mut tail = [0u8; 8];
    f.seek(SeekFrom::End(-8))?;
    f.read_exact(&mut tail)?;
    let flen = u32::from_le_bytes(tail[..4].try_into().unwrap()) as u64;
    let ok = &tail[4..] == b"PAR1" && flen > 0 && flen <= MAX_GGUF_META && flen + 12 <= tot;
    ok_e(ok, I, "PAR1/footer")?;
    let mut prev = Vec::<u8>::new();
    stream_chunks(f, (tot - 8 - flen, flen, 1), |c| {
        prev.extend(c.iter().map(u8::to_ascii_lowercase));
        for bad in [b"pandas".as_slice(), b"pickle", b"__reduce__"] {
            let ok_m = !prev.windows(bad.len()).any(|w| w == bad);
            ok_e(ok_m, I, "parquet meta")?;
        }
        prev.drain(..prev.len().saturating_sub(16));
        Ok(())
    })
}

fn validate_safetensors_file(f: &mut File, tot: u64, sample: &[u8]) -> Result<(), P2pError> {
    ok_e(tot >= 8, I, "truncated safetensors")?;
    let hlen = u64::from_le_bytes(sample[..8].try_into().unwrap());
    let hok = hlen > 0 && hlen <= SAFETENSORS_HEADER_HARD_CAP as u64 && hlen <= tot - 8;
    ok_e(hok, I, "header_len")?;
    let mut hb = vec![0u8; hlen as usize];
    f.seek(SeekFrom::Start(8))?;
    f.read_exact(&mut hb)?;
    let v = parse_strict_ijson(&hb).map_err(|e| I(e.0))?;
    ok_e(v.max_depth() <= 4, I, "depth")?;
    let mut spans = Vec::new();
    for (k, tv) in some_e(v.as_object(), I, "obj")? {
        if k == "__metadata__" {
            let mm = some_e(tv.as_object(), I, "meta")?;
            ok_e(mm.iter().all(|(_, mv)| mv.as_str().is_some()), I, "meta")?;
            continue;
        }
        let dt = some_e(tv.get("dtype").and_then(JsonValue::as_str), I, "dtype")?;
        let eb: u64 = match dt {
            "F64" | "I64" | "U64" => 8,
            "F32" | "I32" | "U32" => 4,
            "F16" | "BF16" | "I16" | "U16" => 2,
            "I8" | "U8" | "BOOL" | "F8_E5M2" | "F8_E4M3" => 1,
            _ => return Err(I("dtype".into())),
        };
        let sh = some_e(tv.get("shape").and_then(JsonValue::as_array), I, "shape")?;
        let ne = sh.iter().try_fold(1u64, |a, d| a.checked_mul(d.as_u64()?));
        let ne = some_e(ne, I, "shape")?;
        let oa = tv.get("data_offsets").and_then(JsonValue::as_array);
        let off = some_e(oa.filter(|x| x.len() == 2), I, "off")?;
        let a = some_e(off[0].as_u64(), I, "o0")?;
        let b = some_e(off[1].as_u64(), I, "o1")?;
        ok_e(b >= a && b - a == ne.saturating_mul(eb), I, "span")?;
        spans.push((a, b, dt));
    }
    spans.sort_by_key(|x| x.0);
    let mut cur = 0u64;
    for &(a, b, dt) in &spans {
        ok_e(a == cur, I, "gap/overlap")?;
        cur = b;
        check_finite_range(f, 8 + hlen + a, b - a, dt)?;
    }
    ok_e(8 + hlen + cur == tot, I, "trailing")
}

fn check_finite_range(f: &mut File, off: u64, len: u64, dt: &str) -> Result<(), P2pError> {
    let w = match dt {
        "F32" => 4,
        "F64" => 8,
        "F16" | "BF16" => 2,
        _ => return Ok(()),
    };
    let m = if dt == "F16" { 0x7c00 } else { 0x7f80 };
    stream_chunks(f, (off, len, w), |buf| {
        for c in buf.chunks_exact(w) {
            let ok = match dt {
                "F32" => f32::from_le_bytes(c.try_into().unwrap()).is_finite(),
                "F64" => f64::from_le_bytes(c.try_into().unwrap()).is_finite(),
                _ => (u16::from_le_bytes([c[0], c[1]]) & m) != m,
            };
            ok_e(ok, I, "NaN/Inf")?;
        }
        Ok(())
    })
}

fn ru(r: &mut BufReader<File>, n: usize) -> Result<u64, P2pError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b[..n])?;
    Ok(u64::from_le_bytes(b))
}
fn r_gstr(r: &mut BufReader<File>) -> Result<String, P2pError> {
    let n = ru(r, 8)?;
    ok_e(n <= MAX_GGUF_STR, I, "GGUF str")?;
    let mut b = vec![0u8; n as usize];
    r.read_exact(&mut b)?;
    String::from_utf8(b).map_err(|_| I("GGUF UTF-8".into()))
}
fn skip_gval(r: &mut BufReader<File>, vt: u64, d: usize, cap: u64) -> Result<(), P2pError> {
    ok_e(d <= 4 && r.stream_position()? <= cap, I, "GGUF meta")?;
    let sc = |t: u64| GGUF_SCALAR.get(t as usize).copied().unwrap_or(0) as u64;
    let n = match vt {
        _ if sc(vt) > 0 => sc(vt),
        8 => ru(r, 8)?,
        9 => {
            let (et, cnt) = (ru(r, 4)?, ru(r, 8)?);
            ok_e(cnt <= 1_000_000, I, "arr")?;
            if sc(et) == 0 {
                for _ in 0..cnt {
                    skip_gval(r, et, d + 1, cap)?;
                }
                return Ok(());
            }
            cnt.saturating_mul(sc(et))
        }
        _ => return Err(I("GGUF vt".into())),
    };
    let nxt = some_e(r.stream_position()?.checked_add(n), I, "GGUF overflow")?;
    ok_e(n <= MAX_GGUF_META && nxt <= cap, I, "GGUF meta")?;
    Ok(r.seek_relative(n as i64)?)
}

fn validate_gguf_file(file: File, tot: u64) -> Result<(), P2pError> {
    let mut r = BufReader::with_capacity(STREAM_BUF, file);
    r.seek(SeekFrom::Start(0))?;
    let mut h = [0u8; 24];
    r.read_exact(&mut h)?;
    let ver = u32::from_le_bytes(h[4..8].try_into().unwrap());
    let tc = u64::from_le_bytes(h[8..16].try_into().unwrap());
    let kvc = u64::from_le_bytes(h[16..24].try_into().unwrap());
    let hok = &h[..4] == b"GGUF" && matches!(ver, 2 | 3) && tc > 0 && tc <= MAX_GGUF_COUNTS;
    ok_e(hok && kvc <= MAX_GGUF_COUNTS, I, "GGUF hdr")?;
    let (mut align, mut req, mut file_type, mut keys) = (32u64, 0u8, None, BTreeSet::new());
    let gcat = LicenseCategory::DatasetAndBaseWeights;
    for _ in 0..kvc {
        ok_e(r.stream_position()? <= MAX_GGUF_META, I, "GGUF meta")?;
        let k = r_gstr(&mut r)?;
        ok_e(keys.insert(k.clone()), I, "dup key")?;
        let vt = ru(&mut r, 4)?;
        match (k.as_str(), vt) {
            ("general.architecture", 8) => {
                ok_e(!r_gstr(&mut r)?.is_empty(), I, "GGUF arch empty")?;
                req |= 1;
            }
            ("general.architecture", _) => return Err(I("GGUF arch type".into())),
            ("general.file_type", 4) => {
                file_type = Some(ru(&mut r, 4)?);
                req |= 2;
            }
            ("general.file_type", _) => return Err(I("GGUF file_type type".into())),
            ("general.license", 8) => {
                validate_spdx_expression(&r_gstr(&mut r)?, gcat).map_err(|e| I(e.message))?;
                req |= 4;
            }
            ("general.license", _) => return Err(I("GGUF license type".into())),
            ("general.alignment", 4) => {
                align = ru(&mut r, 4)?;
                let aok = (32..=4096).contains(&align) && align.is_power_of_two();
                ok_e(aok, I, "align")?;
            }
            ("general.alignment", _) => return Err(I("GGUF align type".into())),
            _ => skip_gval(&mut r, vt, 0, MAX_GGUF_META.min(tot))?,
        }
    }
    let end_ok = (req & 3) == 3 && r.stream_position()? <= MAX_GGUF_META;
    ok_e(end_ok, I, "GGUF meta")?;
    let ft = some_e(file_type, I, "GGUF file_type")?;
    let (primary, allowed_dts) = some_e(
        ck_core::validators::gguf_file_type_profile(ft),
        I,
        "GGUF file_type",
    )?;
    let is_mixed_k = (10..=17).contains(&ft);
    let (mut spans, mut tnames) = (Vec::with_capacity(tc as usize), BTreeSet::new());
    let (mut w2d_total, mut w2d_primary) = (0usize, 0usize);
    for _ in 0..tc {
        let (nm, nd) = (r_gstr(&mut r)?, ru(&mut r, 4)?);
        let tok =
            !nm.is_empty() && nm.len() <= 64 && tnames.insert(nm.clone()) && (1..=4).contains(&nd);
        ok_e(tok, I, "tensor")?;
        let (mut ne, mut d0) = (1u64, 0u64);
        for dim_i in 0..nd {
            let d = ru(&mut r, 8)?;
            if dim_i == 0 {
                d0 = d;
            }
            ne = some_e((d > 0).then(|| ne.checked_mul(d)).flatten(), I, "dim")?;
        }
        let (dt, off) = (ru(&mut r, 4)?, ru(&mut r, 8)?);
        let gt = u32::try_from(dt).map_err(|_| I("GGML type".into()))?;
        let nd_u32 = u32::try_from(nd).map_err(|_| I("tensor".into()))?;
        ok_e(allowed_dts.contains(&gt), I, "GGUF ggml_type compat")?;
        let low = nm.to_ascii_lowercase();
        if !ck_core::validators::is_gguf_utility(&low, nd_u32, gt) {
            w2d_total += 1;
            if gt == primary {
                w2d_primary += 1;
            } else if is_mixed_k {
                ok_e(
                    ck_core::validators::is_gguf_fallback_role(&low),
                    I,
                    "GGUF fallback quant on core weight",
                )?;
            } else {
                let eo = low.split('.').any(|s| matches!(s, "token_embd" | "output"));
                ok_e(matches!(gt, 0 | 1 | 30) && eo, I, "GGUF pure needs primary")?;
            }
        }
        let (bs, bb, fdt) = match dt {
            0 => (1, 4, "F32"),
            1 => (1, 2, "F16"),
            28 => (1, 8, "F64"),
            30 => (1, 2, "BF16"),
            24..=27 => (1, [1, 2, 4, 8][dt as usize - 24], ""),
            2 | 3 | 6..=9 => (32, [18, 20, 0, 0, 22, 24, 34, 36][dt as usize - 2], ""),
            10..=15 => (256, [84, 110, 144, 176, 210, 292][dt as usize - 10], ""),
            34 | 35 => (256, if dt == 34 { 54 } else { 66 }, ""),
            _ => return Err(I("GGML type".into())),
        };
        ok_e(off % align == 0 && d0 % bs == 0, I, "align/block")?;
        let sz = some_e((ne / bs).checked_mul(bb), I, "size")?;
        spans.push((off, some_e(off.checked_add(sz), I, "end")?, fdt));
    }
    if is_mixed_k && w2d_total > 0 {
        ok_e(
            w2d_primary.saturating_mul(2) >= w2d_total,
            I,
            "GGUF mixed <50% primary",
        )?;
    }
    let needs_primary = w2d_total > 0 || (tc > 0 && !matches!(primary, 0 | 1 | 30));
    ok_e(
        !needs_primary || w2d_primary > 0,
        I,
        "GGUF needs >=1 primary core weight",
    )?;
    let pos = r.stream_position()?;
    let ds = some_e(pos.div_ceil(align).checked_mul(align), I, "ds")?;
    ok_e(ds <= tot, I, "GGUF EOF")?;
    let mut f = r.into_inner();
    let zchk = |c: &[u8]| ok_e(c.iter().all(|&b| b == 0), I, "GGUF pad");
    stream_chunks(&mut f, (pos, ds - pos, 1), zchk)?;
    spans.sort_by_key(|x| x.0);
    let mut prev = 0u64;
    for (a, b, fdt) in spans {
        ok_e(a >= prev && ds.saturating_add(b) <= tot, I, "GGUF span")?;
        stream_chunks(&mut f, (ds + prev, a - prev, 1), zchk)?;
        prev = b;
        check_finite_range(&mut f, ds + a, b - a, fdt)?;
    }
    ok_e(ds.checked_add(prev) == Some(tot), I, "GGUF trailing")
}

fn reject_symlink(p: &Path) -> Result<(), P2pError> {
    let is_sym = fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink());
    ok_e(!is_sym, I, "sym")
}
fn create_dir_0700(p: &Path) -> Result<(), P2pError> {
    reject_symlink(p)?;
    fs::create_dir_all(p)?;
    #[cfg(unix)]
    fs::set_permissions(p, std::os::unix::fs::PermissionsExt::from_mode(0o700))?;
    Ok(())
}
fn safe_join(base: &Path, rel: &str) -> Result<PathBuf, P2pError> {
    let mut out = base.to_path_buf();
    for c in Path::new(rel).components() {
        let Component::Normal(s) = c else {
            return Err(I("path".into()));
        };
        out.push(s);
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirrorFault {
    Ok,
    Corrupt0,
    Status200,
    DupCe,
    Oversized,
    Redirect,
    FlipOnce,
    AlwaysFlip,
    DropEtag,
    WeakEtag,
}

pub struct LocalRangeMirrorServer {
    addr: SocketAddr,
    st: Arc<(AtomicBool, AtomicUsize)>,
    handle: Option<JoinHandle<()>>,
}

impl LocalRangeMirrorServer {
    pub fn start_bundle_dir(dir: &Path, nm: &str, fault: MirrorFault) -> Result<Self, P2pError> {
        validate_name(nm)?;
        let l = TcpListener::bind("127.0.0.1:0")?;
        let addr = l.local_addr()?;
        let st = Arc::new((AtomicBool::new(false), AtomicUsize::new(0)));
        let (s2, root) = (st.clone(), (nm.to_owned(), dir.to_path_buf()));
        let handle = Some(thread::spawn(move || {
            for conn in l.incoming().flatten() {
                if s2.0.load(Ordering::Relaxed) {
                    break;
                }
                let _ = serve_conn(conn, &root, fault, s2.1.fetch_add(1, Ordering::SeqCst));
            }
        }));
        Ok(Self { addr, st, handle })
    }
    pub fn base_url(&self) -> String {
        format!("http://{}/", self.addr)
    }
    pub fn request_count(&self) -> usize {
        self.st.1.load(Ordering::SeqCst)
    }
}
impl Drop for LocalRangeMirrorServer {
    fn drop(&mut self) {
        self.st.0.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        let _ = self.handle.take().map(JoinHandle::join);
    }
}

fn serve_conn(mut st: TcpStream, root: &Root, fault: MirrorFault, n: usize) -> io::Result<()> {
    use MirrorFault as M;
    st.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut buf = [0u8; 8192];
    let rd = st.read(&mut buf)?;
    if rd == 0 {
        return Ok(());
    }
    let req = String::from_utf8_lossy(&buf[..rd]);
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
    let send0 = |s: &mut TcpStream, head: &str| {
        let r = format!("HTTP/1.1 {head}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        s.write_all(r.as_bytes())
    };
    if fault == M::Redirect {
        return send0(&mut st, "302 Found\r\nLocation: http://127.0.0.1:1/");
    }
    let rel = path.strip_prefix(&root.0).and_then(|s| s.strip_prefix('/'));
    let fp = rel.and_then(|r| safe_join(&root.1, r).ok());
    let Some(p) = fp.filter(|p| p.is_file()) else {
        return send0(&mut st, "404 Not Found");
    };
    let tot = p.metadata()?.len();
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
    let h = format!("HTTP/1.1 {code}\r\n{eh}Content-Length: {clen}\r\nConnection: close\r\n\r\n");
    st.write_all(h.as_bytes())?;
    let mut f = File::open(&p)?;
    f.seek(SeekFrom::Start(a))?;
    let flip = fault == M::Corrupt0 && a == 0 && len > 0;
    if flip {
        let mut b0 = [0u8; 1];
        f.read_exact(&mut b0)?;
        st.write_all(&[b0[0] ^ 0xff])?;
    }
    io::copy(&mut f.take(len - u64::from(flip)), &mut st)?;
    if fault == M::Oversized {
        st.write_all(&[0u8; 32])?;
    }
    Ok(())
}
