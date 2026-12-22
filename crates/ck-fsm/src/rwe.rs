// SPDX-License-Identifier: Apache-2.0

//! `:rwe` HKDF keys, `ck-priv-v1\0` AEAD, `NonceCounterStore`, `IndexSealer`,
//! RFC 9180 HPKE Base `signedApprovalV1`, and durable Bearer grant sessions.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::{fmt, io::Write as _, thread, time::Duration};

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD as B64, Engine as _};
use ck_core::crypto::{ed25519_verify_strict, z32_decode, z32_encode};
use ck_core::jcs::{parse_strict_ijson, JsonValue as Jv};
use ck_core::paths::{is_valid_pubky_id as is_pk, is_valid_slug_id as is_slug};
use curve25519_dalek::{constants::X25519_BASEPOINT, montgomery::MontgomeryPoint};
use ed25519_dalek::{Signer as _, SigningKey};
use hkdf::Hkdf;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use subtle::ConstantTimeEq as _;

use crate::FsmError::{self, *};
use crate::{closed, ga, hex_s, js, ju, validate_schema_v1};

type Res<T> = Result<T, FsmError>;
type K32 = [u8; 32];
type CapsOut = (Vec<String>, Vec<(String, String)>, Vec<String>);

pub const PRIV_HEADER: &[u8] = b"ck-priv-v1\0";
pub const HPKE_WIRE_PREFIX: &[u8] = b"pubky-hpke-v1\0";
pub const HPKE_GRANT_INFO: &[u8] = b"pubky-grant-approval-hpke-v1";
pub const PRIV_ENC_VERSION: &str = "common-knowledge-priv-aes256gcm/v1";
pub const MAX_NONCE_WRITE_COUNTER: u32 = u32::MAX;
pub const INDEXER_EXEMPT_PREFIX: &str = "/priv/common-knowledge/v1/index/8/";
pub const HPKE_RELAY_MAX_BYTES: usize = 2_048;
pub const MAX_BEARER_TTL_SEC: u64 = 3_600;
pub const STANDARD_5_SCOPE_GRANT: &str = "/pub/common-knowledge/v1/:rw,/priv/common-knowledge/v1/:rwe,/pub/social/v1/tags/:rw,/pub/social/v1/posts/:rw,/priv/social/v1/mutes/:rwe";
const QR: [usize; 32] = [
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 5, 10, 15, 1, 6, 11, 12, 2, 7, 8, 13,
    3, 4, 9, 14,
];

fn rnd<const N: usize>() -> Res<[u8; N]> {
    let mut b = [0u8; N];
    getrandom::getrandom(&mut b).map_err(|e| Crypto(e.to_string()))?;
    Ok(b)
}
fn ioe(e: impl fmt::Display) -> FsmError {
    Io(e.to_string())
}
fn ge(m: &str) -> FsmError {
    GrantPreflight(m.into())
}
fn b64d(s: &str) -> Res<Vec<u8>> {
    B64.decode(s).map_err(|_| ge("b64"))
}
fn priv_oo() -> OpenOptions {
    let mut oo = OpenOptions::new();
    oo.create_new(true).write(true);
    #[cfg(unix)]
    oo.mode(0o600);
    oo
}
fn prep_dir(target: &Path) -> Res<&Path> {
    let dir = parent_sync_dir(target);
    if dir != Path::new(".") {
        fs::create_dir_all(dir).map_err(ioe)?;
    }
    Ok(dir)
}

pub fn validate_storage_path(p: &str, dir: bool) -> Res<Vec<&str>> {
    let b1 = !p.starts_with('/') || p.len() > 972 || p.contains("//") || p.contains('\\');
    let b2 = p.bytes().any(|b| b < 0x20 || b == 0x7F) || p.ends_with(char::is_whitespace);
    chk!(
        !b1 && !b2 && (dir || !p.ends_with('/')),
        InvalidPath(p.into())
    );
    let tr = p.trim_start_matches('/').trim_end_matches('/');
    if tr.is_empty() {
        return dir.then(Vec::new).ok_or(InvalidPath("root".into()));
    }
    let segs: Vec<&str> = tr.split('/').collect();
    let ok = |s: &&str| !s.is_empty() && !matches!(*s, "." | "..") && s.len() <= 255;
    chk!(segs.iter().all(ok), InvalidPath(p.into()));
    Ok(segs)
}

fn hkdf32(prk: &K32, pfx: &[u8], seg: &str) -> K32 {
    let (mut out, info) = ([0u8; 32], [pfx, b"\0", seg.as_bytes()].concat());
    Hkdf::<Sha256>::from_prk(prk)
        .unwrap()
        .expand(&info, &mut out)
        .unwrap();
    out
}

#[derive(Clone)]
pub struct ScopedEncryptionKeyBundle {
    scopes: BTreeMap<String, K32>,
}
impl fmt::Debug for ScopedEncryptionKeyBundle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ks: Vec<&str> = self.scopes.keys().map(String::as_str).collect();
        write!(f, "ScopedEncryptionKeyBundle({ks:?})")
    }
}
impl ScopedEncryptionKeyBundle {
    pub fn from_identity_secret(sec: &K32, es: &[&str]) -> Res<Self> {
        let (mut root, hk) = ([0u8; 32], Hkdf::<Sha256>::new(None, sec));
        hk.expand(b"pubky/hierarchical-keys/v1/root", &mut root)
            .unwrap();
        let (mut scopes, dp) = (BTreeMap::new(), b"pubky/hierarchical-keys/v1/directory");
        for &sc in es {
            let sg = validate_storage_path(sc, true)?;
            scopes.insert(
                sc.into(),
                sg.into_iter().fold(root, |a, s| hkdf32(&a, dp, s)),
            );
        }
        Self::from_scope_seeds(scopes)
    }
    pub fn from_scope_seeds(scopes: BTreeMap<String, K32>) -> Res<Self> {
        for sc in scopes.keys() {
            chk!(sc.ends_with('/') && sc != "/", ScopeDenied(sc.into()));
            validate_storage_path(sc, true)?;
        }
        Ok(Self { scopes })
    }
    pub fn derive_for_path(&self, p: &str) -> Res<K32> {
        let segs = validate_storage_path(p, false)?;
        let hit = self
            .scopes
            .iter()
            .filter(|(s, _)| p.starts_with(s.as_str()));
        let (sc, &sr) = hit
            .max_by_key(|(s, _)| s.len())
            .ok_or(ScopeDenied("out".into()))?;
        let n = validate_storage_path(sc, true)?.len();
        let (fseg, dirs) = segs[n..].split_last().ok_or(InvalidPath("dir".into()))?;
        let dp = b"pubky/hierarchical-keys/v1/directory";
        let fp = b"pubky/hierarchical-keys/v1/file-content";
        let dk = dirs.iter().fold(sr, |a, d| hkdf32(&a, dp, d));
        Ok(hkdf32(&dk, fp, fseg))
    }
}

pub fn build_priv_aad(ow: &str, p: &str) -> Res<Vec<u8>> {
    let ok = !p.starts_with(INDEXER_EXEMPT_PREFIX);
    chk!(ok, IndexSealerBoundary("idx".into()));
    chk!(is_pk(ow), Crypto("owner".into()));
    validate_storage_path(p, false)?;
    Ok(format!("{PRIV_ENC_VERSION}|{ow}|{p}").into_bytes())
}
pub fn parent_sync_dir(target: &Path) -> &Path {
    let p = target.parent().filter(|p| !p.as_os_str().is_empty());
    p.unwrap_or(Path::new("."))
}
pub struct FileLockGuard(PathBuf);
impl Drop for FileLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
pub fn acquire_file_lock(target: &Path) -> Res<FileLockGuard> {
    prep_dir(target)?;
    let lp = PathBuf::from(format!("{}.lock", target.display()));
    let oo = priv_oo();
    for _ in 0..400 {
        match oo.open(&lp) {
            Ok(_) => return Ok(FileLockGuard(lp)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                thread::sleep(Duration::from_millis(5))
            }
            Err(e) => return Err(ioe(e)),
        }
    }
    Err(ioe("lock"))
}
pub fn atomic_write_synced(target: &Path, bytes: &[u8]) -> Res<()> {
    let (dir, tag) = (prep_dir(target)?, hex::encode(rnd::<16>()?));
    let tmp = PathBuf::from(format!("{}.{tag}.tmp", target.display()));
    let r = (|| -> Res<()> {
        let mut f = priv_oo().open(&tmp).map_err(ioe)?;
        #[cfg(unix)]
        f.set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(ioe)?;
        f.write_all(bytes).map_err(ioe)?;
        f.sync_all().map_err(ioe)?;
        fs::rename(&tmp, target).map_err(ioe)?;
        File::open(dir).map_err(ioe)?.sync_all().map_err(ioe)
    })();
    if r.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    r
}

pub struct NonceCounterStore(pub PathBuf);
impl NonceCounterStore {
    pub fn advance(&self, ow: &str, p: &str, min_p: u32) -> Res<u32> {
        let _lk = acquire_file_lock(&self.0)?;
        let mut m: BTreeMap<String, u32> = if self.0.exists() {
            serde_json::from_str(&fs::read_to_string(&self.0).map_err(ioe)?).map_err(ioe)?
        } else {
            BTreeMap::new()
        };
        let k = format!("{ow}|{p}");
        let cur = m.get(&k).copied().unwrap_or(0).max(min_p);
        let nx = cur
            .checked_add(1)
            .ok_or(NonceCeilingExceeded("max".into()))?;
        m.insert(k, nx);
        atomic_write_synced(&self.0, &serde_json::to_vec(&m).map_err(ioe)?)?;
        Ok(nx)
    }
}

fn gcm(enc: bool, k: &K32, n: &[u8], msg: &[u8], aad: &[u8]) -> Res<Vec<u8>> {
    let (c, no) = (Aes256Gcm::new(k.into()), Nonce::from_slice(n));
    let p = Payload { msg, aad };
    let r = if enc {
        c.encrypt(no, p)
    } else {
        c.decrypt(no, p)
    };
    r.map_err(|_| Crypto("gcm".into()))
}
pub fn seal_private_binary(k: &K32, ow: &str, p: &str, pt: &[u8], ctr: u32) -> Res<(Vec<u8>, u32)> {
    let (aad, nb) = (build_priv_aad(ow, p)?, rnd::<12>()?);
    let nx = ctr
        .checked_add(1)
        .ok_or(NonceCeilingExceeded("max".into()))?;
    let ct = gcm(true, k, &nb, pt, &aad)?;
    Ok(([PRIV_HEADER, &nb[..], &ct].concat(), nx))
}
pub fn seal_fsm_state_persisted(
    k: &K32,
    ow: &str,
    p: &str,
    s: &mut PrivateFsmState,
    st: &NonceCounterStore,
) -> Res<Vec<u8>> {
    s.nonce_write_counter = st.advance(ow, p, s.nonce_write_counter)?;
    s.validate()?;
    let pt = serde_json::to_vec(s).map_err(ioe)?;
    Ok(seal_private_binary(k, ow, p, &pt, s.nonce_write_counter - 1)?.0)
}
pub fn open_private_binary(k: &K32, ow: &str, p: &str, w: &[u8]) -> Res<Vec<u8>> {
    let aad = build_priv_aad(ow, p)?;
    let ok = w.len() >= 39 && w.starts_with(PRIV_HEADER);
    chk!(ok, Crypto("hdr".into()));
    gcm(false, k, &w[11..23], &w[23..], &aad)
}

pub struct IndexSealer;
impl IndexSealer {
    fn rel(p: &str) -> Res<&[u8]> {
        let s = p.strip_prefix(INDEXER_EXEMPT_PREFIX);
        s.map(str::as_bytes).ok_or(IndexSealerBoundary("p".into()))
    }
    pub fn seal(b: &ScopedEncryptionKeyBundle, p: &str, pt: &[u8]) -> Res<Vec<u8>> {
        let (rel, k, nb) = (Self::rel(p)?, b.derive_for_path(p)?, rnd::<12>()?);
        Ok([&nb[..], &gcm(true, &k, &nb, pt, rel)?].concat())
    }
    pub fn open(b: &ScopedEncryptionKeyBundle, p: &str, w: &[u8]) -> Res<Vec<u8>> {
        let rel = Self::rel(p)?;
        let ok = w.len() >= 28 && !w.starts_with(PRIV_HEADER);
        chk!(ok, IndexSealerBoundary("blob".into()));
        gcm(false, &b.derive_for_path(p)?, &w[..12], &w[12..], rel)
    }
}

fn cc_blk(k: &K32, ctr: u32, n: &[u8; 12]) -> [u8; 64] {
    let u4 = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
    let mut s = [0u32; 16];
    s[0..4].copy_from_slice(&[0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574]);
    k.chunks_exact(4)
        .enumerate()
        .for_each(|(i, c)| s[4 + i] = u4(c));
    s[12] = ctr;
    n.chunks_exact(4)
        .enumerate()
        .for_each(|(i, c)| s[13 + i] = u4(c));
    let mut w = s;
    for _ in 0..10 {
        for q in QR.chunks_exact(4) {
            for (r1, r2) in [(16, 12), (8, 7)] {
                w[q[0]] = w[q[0]].wrapping_add(w[q[1]]);
                w[q[3]] = (w[q[3]] ^ w[q[0]]).rotate_left(r1);
                w[q[2]] = w[q[2]].wrapping_add(w[q[3]]);
                w[q[1]] = (w[q[1]] ^ w[q[2]]).rotate_left(r2);
            }
        }
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        out[i * 4..i * 4 + 4].copy_from_slice(&w[i].wrapping_add(s[i]).to_le_bytes());
    }
    out
}
fn p1305(otk: &K32, msg: &[u8]) -> [u8; 16] {
    const M44: u128 = (1 << 44) - 1;
    const M42: u128 = (1 << 42) - 1;
    let u16l = |b: &[u8]| u128::from_le_bytes(b.try_into().unwrap());
    let rv = u16l(&otk[..16]) & 0x0fff_fffc_0fff_fffc_0fff_fffc_0fff_ffff;
    let (r0, r1, r2) = (rv & M44, (rv >> 44) & M44, (rv >> 88) & M42);
    let (s1, s2, mut h0, mut h1, mut h2) = (r1 * 20, r2 * 20, 0u128, 0u128, 0u128);
    for ch in msg.chunks(16) {
        let mut b = [0u8; 17];
        b[..ch.len()].copy_from_slice(ch);
        b[ch.len()] = 1;
        let lo = u16l(&b[..16]);
        (h0, h1) = (h0 + (lo & M44), h1 + ((lo >> 44) & M44));
        h2 += (lo >> 88) + (u128::from(b[16]) << 40);
        let d0 = h0 * r0 + h1 * s2 + h2 * s1;
        let d1 = h0 * r1 + h1 * r0 + h2 * s2 + (d0 >> 44);
        let d2 = h0 * r2 + h1 * r1 + h2 * r0 + (d1 >> 44);
        let t0 = (d0 & M44) + (d2 >> 42) * 5;
        (h0, h1, h2) = (t0 & M44, (d1 & M44) + (t0 >> 44), d2 & M42);
    }
    let t1 = h2 + (h1 >> 44);
    let t0 = h0 + (t1 >> 42) * 5;
    let (h0, h1, h2) = (t0 & M44, (h1 & M44) + (t0 >> 44), t1 & M42);
    let (g0, g1) = (h0 + 5, h1 + ((h0 + 5) >> 44));
    let g2 = h2 + (g1 >> 44);
    let hi = (g0 & M44) | ((g1 & M44) << 44) | (g2.wrapping_sub(1 << 42) << 88);
    let a = if g2 >= (1 << 42) {
        hi
    } else {
        h0 | (h1 << 44) | (h2 << 88)
    };
    a.wrapping_add(u16l(&otk[16..32])).to_le_bytes()
}
fn cc_aead(seal: bool, k: &K32, n: &[u8; 12], aad: &[u8], data: &[u8]) -> Res<Vec<u8>> {
    let xor = |src: &[u8]| {
        let mut o = src.to_vec();
        for (i, ch) in o.chunks_mut(64).enumerate() {
            let blk = cc_blk(k, i as u32 + 1, n);
            ch.iter_mut().zip(blk).for_each(|(a, b)| *a ^= b);
        }
        o
    };
    let tag = |ct: &[u8]| {
        let otk: K32 = cc_blk(k, 0, n)[..32].try_into().unwrap();
        let mut m = Vec::with_capacity(aad.len() + ct.len() + 48);
        for s in [aad, ct] {
            m.extend_from_slice(s);
            m.resize(m.len() + (16 - s.len() % 16) % 16, 0);
        }
        m.extend_from_slice(&(aad.len() as u64).to_le_bytes());
        m.extend_from_slice(&(ct.len() as u64).to_le_bytes());
        p1305(&otk, &m)
    };
    if seal {
        let mut ct = xor(data);
        ct.extend_from_slice(&tag(&ct));
        return Ok(ct);
    }
    chk!(data.len() >= 16, Crypto("ct".into()));
    let (ct, tg) = data.split_at(data.len() - 16);
    chk!(bool::from(tag(ct).ct_eq(tg)), Crypto("aead".into()));
    Ok(xor(ct))
}
pub fn chacha20poly1305_seal(k: &K32, n: &[u8; 12], aad: &[u8], pt: &[u8]) -> Vec<u8> {
    cc_aead(true, k, n, aad, pt).unwrap()
}
pub fn chacha20poly1305_open(k: &K32, n: &[u8; 12], aad: &[u8], ctt: &[u8]) -> Res<Vec<u8>> {
    cc_aead(false, k, n, aad, ctt)
}

fn hex_ex(su: &[u8], slt: &[u8], lb: &[u8], ikm: &[u8]) -> K32 {
    let m = [b"HPKE-v1".as_slice(), su, lb, ikm].concat();
    Hkdf::<Sha256>::extract(Some(slt), &m).0.into()
}
fn hex_xp<const L: usize>(su: &[u8], prk: &K32, lb: &[u8], inf: &[u8]) -> [u8; L] {
    let (b2, mut out) = ((L as u16).to_be_bytes(), [0u8; L]);
    let li = [&b2[..], b"HPKE-v1", su, lb, inf].concat();
    let hk = Hkdf::<Sha256>::from_prk(prk).unwrap();
    hk.expand(&li, &mut out).unwrap();
    out
}
pub fn hpke_derive_keypair(ikm: &[u8]) -> (K32, K32) {
    let ks = b"KEM\x00\x20";
    let sk: K32 = hex_xp(ks, &hex_ex(ks, b"", b"dkp_prk", ikm), b"sk", b"");
    (sk, X25519_BASEPOINT.mul_clamped(sk).to_bytes())
}
fn hpke_ks(sk: &K32, pk: &K32, enc: &K32, pkr: &K32, inf: &[u8]) -> Res<(K32, [u8; 12])> {
    let (ks, hs) = (b"KEM\x00\x20", b"HPKE\x00\x20\x00\x01\x00\x03");
    let dh = MontgomeryPoint(*pk).mul_clamped(*sk).to_bytes();
    chk!(!bool::from(dh.ct_eq(&[0u8; 32])), Crypto("x25519".into()));
    let prk = hex_ex(ks, b"", b"eae_prk", &dh);
    let ss: K32 = hex_xp(ks, &prk, b"shared_secret", &[&enc[..], &pkr[..]].concat());
    let ph = hex_ex(hs, b"", b"psk_id_hash", b"");
    let ih = hex_ex(hs, b"", b"info_hash", inf);
    let ctx = [&[0u8][..], &ph, &ih].concat();
    let sec = hex_ex(hs, &ss, b"secret", b"");
    let k = hex_xp(hs, &sec, b"key", &ctx);
    Ok((k, hex_xp(hs, &sec, b"base_nonce", &ctx)))
}
pub fn hpke_seal_base_with_ephemeral(
    pkr: &K32,
    inf: &[u8],
    aad: &[u8],
    pt: &[u8],
    ske: &K32,
) -> Res<(K32, Vec<u8>)> {
    let enc = X25519_BASEPOINT.mul_clamped(*ske).to_bytes();
    let (k, n) = hpke_ks(ske, pkr, &enc, pkr, inf)?;
    Ok((enc, cc_aead(true, &k, &n, aad, pt)?))
}
pub fn hpke_open_base(enc: &K32, skr: &K32, inf: &[u8], aad: &[u8], ct: &[u8]) -> Res<Vec<u8>> {
    let pkr = X25519_BASEPOINT.mul_clamped(*skr).to_bytes();
    let (k, n) = hpke_ks(skr, enc, enc, &pkr, inf)?;
    cc_aead(false, &k, &n, aad, ct)
}

pub fn fsm_state_path(slug: &str, dev: &str) -> Res<String> {
    chk!(is_slug(slug) && hex_s(dev, 16, 64), InvalidPath("s".into()));
    let p = format!("/priv/common-knowledge/v1/state/{slug}/{dev}.json.enc");
    Ok(p)
}
pub fn validate_private_record_json(kind: &str, raw: &[u8]) -> Res<Jv> {
    let v = parse_strict_ijson(raw).map_err(|e| Schema(e.0))?;
    let ok = matches!(kind, "node_policy" | "sponsor_allowances");
    chk!(ok, Schema(kind.into()));
    validate_schema_v1(kind, &v).map_err(Schema)?;
    Ok(v)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrivateFsmState {
    pub schema_version: String,
    pub device_id: String,
    pub project_slug: String,
    pub project_uri: String,
    pub experiment_uri: String,
    pub state_seq: u64,
    pub prev_state_blake3: Option<String>,
    pub updated_at: u64,
    pub fsm_state: String,
    pub hard_violation_locked: bool,
    #[serde(default)]
    pub hard_violation_evidence_blake3: Option<String>,
    pub local_connectivity: String,
    pub local_checkpoint_seq: u64,
    pub local_step: u64,
    pub last_verified_checkpoint_uri: String,
    pub last_verified_checkpoint_blake3: String,
    pub last_verified_bundle_merkle_blake3: String,
    pub warning_deadline_unix_ms: Option<u64>,
    pub pause_started_unix_ms: Option<u64>,
    pub allowance_end_deadline_unix_ms: Option<u64>,
    pub healthy_since_unix_ms: Option<u64>,
    #[serde(default)]
    pub fork_target_uri: Option<String>,
    pub nonce_write_counter: u32,
}
impl PrivateFsmState {
    pub fn validate(&self) -> Res<()> {
        let jv =
            parse_strict_ijson(&serde_json::to_vec(self).map_err(ioe)?).map_err(|e| Schema(e.0))?;
        validate_schema_v1("fsm_state", &jv).map_err(Schema)?;
        let st = self.fsm_state.as_str();
        let clr = self.warning_deadline_unix_ms.is_none() && self.healthy_since_unix_ms.is_none();
        let ev = self.hard_violation_evidence_blake3.is_some();
        let lk = !self.hard_violation_locked || (ev && matches!(st, "PAUSED" | "FORKED") && clr);
        let fk = ((st == "FORKED") == self.fork_target_uri.is_some()) && (st != "FORKED" || clr);
        let sq = self.state_seq == 1 || self.prev_state_blake3.is_some();
        chk!(lk && fk && sq, Schema("PrivateFsmState".into()));
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrantPreflightReport {
    pub hpke_wire_bytes: usize,
    pub headroom_bytes: usize,
}
#[derive(Debug, Clone)]
pub struct VerifiedGrantApproval {
    pub grant_jws: String,
    pub jti: String,
    pub keys: ScopedEncryptionKeyBundle,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrantSession {
    pub bearer_token: String,
    pub owner_z32: String,
    pub grant_jti: String,
    pub scopes: Vec<(String, String)>,
    pub expires_at_sec: u64,
}
impl fmt::Debug for GrantSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (o, j, e) = (&self.owner_z32, &self.grant_jti, self.expires_at_sec);
        write!(f, "GrantSession(owner={o}, jti={j}, exp={e})")
    }
}

fn sign_jws(sk: &SigningKey, typ: &str, pay: &[u8]) -> String {
    let hdr = format!(r#"{{"alg":"EdDSA","typ":"{typ}"}}"#);
    let si = format!("{}.{}", B64.encode(hdr.as_bytes()), B64.encode(pay));
    format!("{si}.{}", B64.encode(sk.sign(si.as_bytes()).to_bytes()))
}
fn verify_jws(jws: &str, typ: &str, spk: &str) -> Res<Jv> {
    let p: Vec<&str> = jws.split('.').collect();
    chk!(p.len() == 3, ge("jws"));
    let hv = parse_strict_ijson(&b64d(p[0])?).map_err(|_| ge("hdr"))?;
    let a = closed(&hv, "alg typ") && js(&hv, "alg") == Some("EdDSA");
    chk!(a && js(&hv, "typ") == Some(typ), ge("hdr"));
    let dpk = z32_decode(spk, 32).map_err(|_| ge("pk"))?;
    let pk: K32 = dpk.try_into().map_err(|_| ge("pk"))?;
    let sig: [u8; 64] = b64d(p[2])?.try_into().map_err(|_| ge("sig"))?;
    let si = format!("{}.{}", p[0], p[1]);
    ed25519_verify_strict(&pk, &sig, si.as_bytes()).map_err(|_| ge("sig"))?;
    parse_strict_ijson(&b64d(p[1])?).map_err(|_| ge("pay"))
}
fn parse_caps(csv: &str, s5: bool) -> Res<CapsOut> {
    chk!(!csv.is_empty() && csv.len() <= 4096, ge("caps"));
    let parts: Vec<String> = csv.split(',').map(ToOwned::to_owned).collect();
    chk!(!parts.iter().any(String::is_empty), ge("empty"));
    let (mut scs, mut es, mut seen) = (Vec::new(), Vec::new(), HashSet::new());
    for part in &parts {
        let (sc, ra) = part.rsplit_once(':').ok_or(ge("cap"))?;
        let pf = sc.starts_with("/pub/") || sc.starts_with("/priv/");
        let sok = pf && validate_storage_path(sc, true)?.len() >= 2 && seen.insert(sc);
        chk!(sok, ge("scope"));
        let uq = ra.bytes().collect::<HashSet<_>>().len() == ra.len();
        let rw = ra.bytes().all(|b| matches!(b, b'r' | b'w' | b'e'));
        chk!((1..=3).contains(&ra.len()) && uq && rw, ge("act"));
        let act: String = ['r', 'w', 'e']
            .into_iter()
            .filter(|&c| ra.contains(c))
            .collect();
        if act.contains('e') {
            let eok = sc.ends_with('/') && (act.contains('r') || act.contains('w'));
            chk!(eok, ge(":e"));
            es.push(sc.into());
        }
        scs.push((sc.into(), act));
    }
    if s5 {
        chk!(scs.len() == 5, ge("s5"));
        for req in STANDARD_5_SCOPE_GRANT.split(',') {
            let (rs, ra) = req.rsplit_once(':').unwrap();
            chk!(scs.iter().any(|(gs, ga)| gs == rs && ga == ra), ge("s5"));
        }
    }
    Ok((parts, scs, es))
}
fn caps_csv(c: &Jv) -> Res<String> {
    let a = ga(c, "caps").ok_or(ge("caps"))?;
    let v: Result<Vec<&str>, _> = a.iter().map(|x| x.as_str().ok_or(ge("cap"))).collect();
    Ok(v?.join(","))
}
fn verify_grant_jws(gjws: &str, iss: Option<&str>, now: u64, rev: &HashSet<String>) -> Res<Jv> {
    let spk = match iss {
        Some(i) => i.to_owned(),
        None => {
            let gp: Vec<&str> = gjws.split('.').collect();
            chk!(gp.len() == 3, ge("grant"));
            let v = parse_strict_ijson(&b64d(gp[1])?).map_err(|_| ge("pay"))?;
            js(&v, "iss").ok_or(ge("iss"))?.into()
        }
    };
    let c = verify_jws(gjws, "pubky-grant", &spk)?;
    let iat = ju(&c, "iat").unwrap_or(u64::MAX);
    let exp = ju(&c, "exp").unwrap_or(0);
    let jti = js(&c, "jti").unwrap_or("");
    let cid = js(&c, "client_id").is_some_and(|s| !s.is_empty() && s.len() <= 253 && s.is_ascii());
    let g1 = closed(&c, "iss client_id caps cnf jti iat exp") && js(&c, "iss") == Some(&spk);
    let g2 = js(&c, "cnf").is_some_and(is_pk) && cid && (1..=22).contains(&jti.len());
    let g3 = !rev.contains(jti) && iat <= now && now < exp && exp.saturating_sub(iat) <= 86_400;
    chk!(g1 && g2 && g3, ge("claims"));
    Ok(c)
}

pub fn seal_grant_approval_v1(
    usk: &SigningKey,
    cnf: &str,
    rx_pk: &K32,
    (csv, cid): (&str, &str),
    (now, ttl, s5): (u64, u64, bool),
) -> Res<Vec<u8>> {
    let cok = !cid.is_empty() && cid.len() <= 253 && cid.is_ascii();
    let pok = cok && is_pk(cnf) && (1..=86_400).contains(&ttl);
    chk!(pok, ge("params"));
    let (parts, _, es) = parse_caps(csv, s5)?;
    let iss = z32_encode(&usk.verifying_key().to_bytes());
    let jti = B64.encode(rnd::<16>()?);
    let cl = serde_json::json!({"iss": iss, "client_id": cid, "caps": parts, "cnf": cnf, "jti": jti, "iat": now, "exp": now + ttl});
    let gjws = sign_jws(usk, "pubky-grant", cl.to_string().as_bytes());
    let er: Vec<&str> = es.iter().map(String::as_str).collect();
    let bun = ScopedEncryptionKeyBundle::from_identity_secret(&usk.to_bytes(), &er)?;
    let fk = |s: &String| serde_json::json!({"scope": s, "secret": B64.encode(bun.scopes[s])});
    let ks: Vec<_> = es.iter().map(fk).collect();
    let env = serde_json::json!({"version": "v1", "grant": gjws, "encryption_keys": {"version": "v1", "keys": ks}});
    let out = sign_jws(usk, "pubky-grant-approval", env.to_string().as_bytes());
    let ske = rnd::<32>()?;
    let (enc, ct) =
        hpke_seal_base_with_ephemeral(rx_pk, HPKE_GRANT_INFO, b"", out.as_bytes(), &ske)?;
    let w = [HPKE_WIRE_PREFIX, &enc[..], &ct].concat();
    chk!(w.len() <= HPKE_RELAY_MAX_BYTES, ge("hpke>2048"));
    Ok(w)
}
pub fn sign_grant_pop(csk: &SigningKey, gjws: &str, aud: &str, now: u64) -> Res<String> {
    let cnf = z32_encode(&csk.verifying_key().to_bytes());
    let gh = B64.encode(Sha256::digest(gjws.as_bytes()));
    let jti = B64.encode(rnd::<16>()?);
    let pop = serde_json::json!({"cnf": cnf, "aud": aud, "grant_hash": gh, "jti": jti, "iat": now});
    Ok(sign_jws(csk, "pubky-pop", pop.to_string().as_bytes()))
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrantAuthRuntime {
    seen_approvals: HashSet<String>,
    revoked: HashSet<String>,
    pop_jtis: HashSet<String>,
    sessions: HashMap<String, GrantSession>,
}
impl GrantAuthRuntime {
    fn validate_state(&self) -> Res<()> {
        let s_ok = |(sc, a): &(String, String)| {
            let p = (sc.starts_with("/pub/") || sc.starts_with("/priv/"))
                && validate_storage_path(sc, true).is_ok_and(|s| s.len() >= 2);
            p && !a.is_empty() && a.bytes().all(|b| matches!(b, b'r' | b'w' | b'e'))
        };
        let ok = self.sessions.iter().all(|(k, s)| {
            let b1 = !k.is_empty() && s.bearer_token == *k && is_pk(&s.owner_z32);
            let b2 = !s.grant_jti.is_empty() && !self.revoked.contains(&s.grant_jti);
            b1 && b2 && s.scopes.iter().all(s_ok)
        });
        chk!(ok, Schema("grant state".into()));
        Ok(())
    }
    pub fn with_state_file<T>(
        path: &Path,
        create: bool,
        f: impl FnOnce(&mut Self) -> Res<T>,
    ) -> Res<T> {
        let _lk = acquire_file_lock(path)?;
        let mut rt = if path.exists() {
            let r: Self = serde_json::from_slice(&fs::read(path).map_err(ioe)?).map_err(ioe)?;
            r.validate_state()?;
            r
        } else {
            chk!(create, ioe("missing grant state"));
            Self::default()
        };
        let out = f(&mut rt)?;
        atomic_write_synced(path, &serde_json::to_vec(&rt).map_err(ioe)?)?;
        Ok(out)
    }
    pub fn open_approval(
        &mut self,
        w: &[u8],
        rx_sk: &K32,
        (iss, cid, cnf): (&str, &str, &str),
        (now, s5): (u64, bool),
    ) -> Res<VerifiedGrantApproval> {
        chk!(w.len() >= 62 && w.starts_with(HPKE_WIRE_PREFIX), ge("hpke"));
        let enc: K32 = w[14..46].try_into().unwrap();
        let ob = hpke_open_base(&enc, rx_sk, HPKE_GRANT_INFO, b"", &w[46..])?;
        let os = std::str::from_utf8(&ob).map_err(|_| ge("utf8"))?;
        let ev = verify_jws(os, "pubky-grant-approval", iss)?;
        let ek = ev.get("encryption_keys").ok_or(ge("ek"))?;
        let e1 = closed(&ev, "version grant encryption_keys") && js(&ev, "version") == Some("v1");
        let e2 = closed(ek, "version keys") && js(ek, "version") == Some("v1");
        chk!(e1 && e2, ge("env"));
        let gjws = js(&ev, "grant").ok_or(ge("grant"))?;
        let c = verify_grant_jws(gjws, Some(iss), now, &self.revoked)?;
        let jti = js(&c, "jti").unwrap().to_owned();
        let cok = js(&c, "client_id") == Some(cid) && js(&c, "cnf") == Some(cnf);
        chk!(cok && self.seen_approvals.insert(jti.clone()), ge("claims"));
        let (_, _, es) = parse_caps(&caps_csv(&c)?, s5)?;
        let exp_e: HashSet<&str> = es.iter().map(String::as_str).collect();
        let mut seeds = BTreeMap::new();
        for it in ga(ek, "keys").ok_or(ge("keys"))? {
            let sc = js(it, "scope").ok_or(ge("sc"))?;
            let sec = js(it, "secret").ok_or(ge("sec"))?;
            let raw: K32 = b64d(sec)?.try_into().map_err(|_| ge("len"))?;
            let ok = closed(it, "scope secret") && exp_e.contains(sc);
            chk!(ok && seeds.insert(sc.into(), raw).is_none(), ge("ks"));
        }
        chk!(seeds.len() == exp_e.len(), ge("missing"));
        let keys = ScopedEncryptionKeyBundle::from_scope_seeds(seeds)?;
        let grant_jws = gjws.into();
        Ok(VerifiedGrantApproval {
            grant_jws,
            jti,
            keys,
        })
    }
    pub fn exchange_session(
        &mut self,
        gjws: &str,
        pop: &str,
        aud: &str,
        now: u64,
    ) -> Res<GrantSession> {
        let c = verify_grant_jws(gjws, None, now, &self.revoked)?;
        let cnf = js(&c, "cnf").unwrap();
        let pv = verify_jws(pop, "pubky-pop", cnf)?;
        let gh = B64.encode(Sha256::digest(gjws.as_bytes()));
        let (jti, iat) = (js(&pv, "jti").unwrap_or(""), ju(&pv, "iat").unwrap_or(0));
        let p1 = closed(&pv, "cnf aud grant_hash jti iat") && js(&pv, "cnf") == Some(cnf);
        let p2 = js(&pv, "aud") == Some(aud) && js(&pv, "grant_hash") == Some(&gh);
        let p3 = now.abs_diff(iat) <= 300 && !jti.is_empty();
        chk!(
            p1 && p2 && p3 && self.pop_jtis.insert(jti.into()),
            ge("pop")
        );
        let (_, scopes, _) = parse_caps(&caps_csv(&c)?, false)?;
        let tok = B64.encode(rnd::<32>()?);
        let exp = now
            .saturating_add(MAX_BEARER_TTL_SEC)
            .min(ju(&c, "exp").unwrap());
        let s = GrantSession {
            bearer_token: tok.clone(),
            owner_z32: js(&c, "iss").unwrap().into(),
            grant_jti: js(&c, "jti").unwrap().into(),
            scopes,
            expires_at_sec: exp,
        };
        self.sessions.insert(tok, s.clone());
        Ok(s)
    }
    pub fn revoke_grant(&mut self, jti: &str) {
        self.revoked.insert(jti.into());
        self.sessions.retain(|_, s| s.grant_jti != jti);
    }
    pub fn authorize_request(&self, br: &str, m: &str, ow: &str, p: &str, now: u64) -> Res<()> {
        let req = match m {
            "GET" | "HEAD" => 'r',
            "PUT" | "DELETE" => 'w',
            _ => return Err(ScopeDenied("method".into())),
        };
        validate_storage_path(p, false)?;
        let s = self.sessions.get(br).ok_or(ScopeDenied("bearer".into()))?;
        let ok =
            !self.revoked.contains(&s.grant_jti) && now < s.expires_at_sec && s.owner_z32 == ow;
        chk!(ok, ScopeDenied("session".into()));
        let hit = |(sc, act): &(String, String)| {
            act.contains(req) && (p == sc || (sc.ends_with('/') && p.starts_with(sc.as_str())))
        };
        chk!(s.scopes.iter().any(hit), ScopeDenied("scope".into()));
        Ok(())
    }
}

pub fn validate_rwe_grant_profile(csv: &str, cid: &str, s5: bool) -> Res<GrantPreflightReport> {
    parse_caps(csv, s5)?;
    let sk = SigningKey::from_bytes(&[0x11; 32]);
    let iss = z32_encode(&sk.verifying_key().to_bytes());
    let (rsk, rpk) = hpke_derive_keypair(&[0x22; 32]);
    let w = seal_grant_approval_v1(&sk, &iss, &rpk, (csv, cid), (1_797_768_000, 3_600, s5))?;
    GrantAuthRuntime::default().open_approval(&w, &rsk, (&iss, cid, &iss), (1_797_768_100, s5))?;
    let (hpke_wire_bytes, headroom_bytes) = (w.len(), HPKE_RELAY_MAX_BYTES - w.len());
    Ok(GrantPreflightReport {
        hpke_wire_bytes,
        headroom_bytes,
    })
}
