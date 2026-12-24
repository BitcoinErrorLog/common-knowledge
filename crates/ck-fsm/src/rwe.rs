// SPDX-License-Identifier: Apache-2.0

//! `:rwe` HKDF keys, `ck-priv-v1\0` AEAD, `NonceCounterStore`, `IndexSealer`,
//! RFC 9180 HPKE Base `signedApprovalV1`, and durable Bearer grant sessions.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::CStr;
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD as B64, Engine as _};
use chacha20poly1305::{ChaCha20Poly1305, Nonce as ChaChaNonce};
use ck_core::crypto::{ed25519_verify_strict, z32_decode, z32_encode};
use ck_core::jcs::{parse_strict_ijson, JsonValue as Jv};
use ck_core::paths::{is_valid_pubky_id as is_pk, is_valid_slug_id as is_slug};
use ck_dirfd::{append_cstr_suffix, VerifiedDir};
use ed25519_dalek::{Signer as _, SigningKey};
use fs2::FileExt;
use hkdf::Hkdf;
use hpke::aead::ChaCha20Poly1305 as HpkeChaCha;
use hpke::kdf::HkdfSha256;
use hpke::kem::X25519HkdfSha256;
use hpke::{Deserializable as _, Kem as _, OpModeR, OpModeS, Serializable as _};
use rand_core::{CryptoRng, RngCore};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use x25519_dalek::{PublicKey as X25519PublicKey, StaticSecret as X25519StaticSecret};
use zeroize::{Zeroize as _, Zeroizing};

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
pub const MAX_GRANT_TRACKED: usize = 4_096;
pub const MAX_STATE_FILE_BYTES: u64 = 8 * 1024 * 1024;
pub const STANDARD_5_SCOPE_GRANT: &str = "/pub/common-knowledge/v1/:rw,/priv/common-knowledge/v1/:rwe,/pub/social/v1/tags/:rw,/pub/social/v1/posts/:rw,/priv/social/v1/mutes/:rwe";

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
pub fn acquire_dir_lock(dir: &VerifiedDir, base_name: &CStr) -> Res<FileLockGuard> {
    let lock_name = append_cstr_suffix(base_name, ".lock").map_err(ioe)?;
    let file = dir.open_lock_nofollow(&lock_name).map_err(ioe)?;
    FileExt::lock_exclusive(&file).map_err(ioe)?;
    Ok(FileLockGuard(file))
}
pub fn atomic_write_in_dir(dir: &VerifiedDir, target_name: &CStr, bytes: &[u8]) -> Res<()> {
    let tag = hex::encode(rnd::<16>()?);
    let tmp_name = append_cstr_suffix(target_name, &format!(".{tag}.tmp")).map_err(ioe)?;
    dir.atomic_write_synced(target_name, &tmp_name, bytes)
        .map_err(ioe)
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

fn hkdf32(prk: &K32, pfx: &[u8], seg: &str) -> Zeroizing<K32> {
    let mut out = Zeroizing::new([0u8; 32]);
    let info = [pfx, b"\0", seg.as_bytes()].concat();
    Hkdf::<Sha256>::from_prk(prk)
        .unwrap()
        .expand(&info, &mut *out)
        .unwrap();
    out
}

#[derive(Clone)]
pub struct ScopedEncryptionKeyBundle {
    scopes: BTreeMap<String, Zeroizing<K32>>,
}
impl fmt::Debug for ScopedEncryptionKeyBundle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ks: Vec<&str> = self.scopes.keys().map(String::as_str).collect();
        write!(f, "ScopedEncryptionKeyBundle({ks:?})")
    }
}
impl ScopedEncryptionKeyBundle {
    pub fn from_identity_secret(sec: &K32, es: &[&str]) -> Res<Self> {
        let mut root = Zeroizing::new([0u8; 32]);
        let hk = Hkdf::<Sha256>::new(None, sec);
        hk.expand(b"pubky/hierarchical-keys/v1/root", &mut *root)
            .unwrap();
        let (mut scopes, dp) = (BTreeMap::new(), b"pubky/hierarchical-keys/v1/directory");
        for &sc in es {
            let sg = validate_storage_path(sc, true)?;
            let derived = sg.into_iter().fold(root.clone(), |a, s| hkdf32(&a, dp, s));
            scopes.insert(sc.into(), derived);
        }
        Self::from_zeroizing_scope_seeds(scopes)
    }
    pub fn from_zeroizing_scope_seeds(scopes: BTreeMap<String, Zeroizing<K32>>) -> Res<Self> {
        for sc in scopes.keys() {
            chk!(sc.ends_with('/') && sc != "/", ScopeDenied(sc.clone()));
            validate_storage_path(sc, true)?;
        }
        Ok(Self { scopes })
    }
    pub fn from_scope_seeds(scopes: BTreeMap<String, K32>) -> Res<Self> {
        let mut wrapped = BTreeMap::new();
        for (sc, mut raw) in scopes {
            let z = Zeroizing::new(raw);
            raw.zeroize();
            wrapped.insert(sc, z);
        }
        Self::from_zeroizing_scope_seeds(wrapped)
    }
    pub fn derive_for_path(&self, p: &str) -> Res<K32> {
        let segs = validate_storage_path(p, false)?;
        let hit = self
            .scopes
            .iter()
            .filter(|(s, _)| p.starts_with(s.as_str()));
        let (sc, sr) = hit
            .max_by_key(|(s, _)| s.len())
            .ok_or(ScopeDenied("out".into()))?;
        let n = validate_storage_path(sc, true)?.len();
        let (fseg, dirs) = segs[n..].split_last().ok_or(InvalidPath("dir".into()))?;
        let dp = b"pubky/hierarchical-keys/v1/directory";
        let fp = b"pubky/hierarchical-keys/v1/file-content";
        let dk = dirs.iter().fold(sr.clone(), |a, d| hkdf32(&a, dp, d));
        Ok(*hkdf32(&dk, fp, fseg))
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
pub struct FileLockGuard(File);
impl Drop for FileLockGuard {
    fn drop(&mut self) {
        let _ = FileExt::unlock(&self.0);
    }
}
pub fn acquire_file_lock(target: &Path) -> Res<FileLockGuard> {
    let (dir, name) = VerifiedDir::open_parent_and_name(target, true).map_err(ioe)?;
    acquire_dir_lock(&dir, &name)
}
pub fn atomic_write_synced(target: &Path, bytes: &[u8]) -> Res<()> {
    let (dir, name) = VerifiedDir::open_parent_and_name(target, true).map_err(ioe)?;
    atomic_write_in_dir(&dir, &name, bytes)
}

pub struct NonceCounterStore(pub PathBuf);
impl NonceCounterStore {
    pub fn advance(&self, ow: &str, p: &str, min_p: u32) -> Res<u32> {
        let (dir, name) = VerifiedDir::open_parent_and_name(&self.0, true).map_err(ioe)?;
        let _lk = acquire_dir_lock(&dir, &name)?;
        let mut m: BTreeMap<String, u32> = match dir
            .read_file_bounded_nofollow_optional(&name, MAX_STATE_FILE_BYTES)
            .map_err(ioe)?
        {
            Some(raw) => serde_json::from_slice(&raw).map_err(ioe)?,
            None => BTreeMap::new(),
        };
        let k = format!("{ow}|{p}");
        let cur = m.get(&k).copied().unwrap_or(0).max(min_p);
        let nx = cur
            .checked_add(1)
            .ok_or(NonceCeilingExceeded("max".into()))?;
        m.insert(k, nx);
        atomic_write_in_dir(&dir, &name, &serde_json::to_vec(&m).map_err(ioe)?)?;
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
        let rel = Self::rel(p)?;
        let k = Zeroizing::new(b.derive_for_path(p)?);
        let nb = rnd::<12>()?;
        Ok([&nb[..], &gcm(true, &k, &nb, pt, rel)?].concat())
    }
    pub fn open(b: &ScopedEncryptionKeyBundle, p: &str, w: &[u8]) -> Res<Vec<u8>> {
        let rel = Self::rel(p)?;
        let ok = w.len() >= 28 && !w.starts_with(PRIV_HEADER);
        chk!(ok, IndexSealerBoundary("blob".into()));
        let k = Zeroizing::new(b.derive_for_path(p)?);
        gcm(false, &k, &w[..12], &w[12..], rel)
    }
}

pub fn chacha20poly1305_seal(k: &K32, n: &[u8; 12], aad: &[u8], pt: &[u8]) -> Vec<u8> {
    ChaCha20Poly1305::new(k.into())
        .encrypt(ChaChaNonce::from_slice(n), Payload { msg: pt, aad })
        .expect("chacha20poly1305 seal")
}
pub fn chacha20poly1305_open(k: &K32, n: &[u8; 12], aad: &[u8], ctt: &[u8]) -> Res<Vec<u8>> {
    chk!(ctt.len() >= 16, Crypto("ct".into()));
    ChaCha20Poly1305::new(k.into())
        .decrypt(ChaChaNonce::from_slice(n), Payload { msg: ctt, aad })
        .map_err(|_| Crypto("aead".into()))
}

struct OneShotIkmRng {
    seed: Zeroizing<K32>,
    offset: usize,
}
impl OneShotIkmRng {
    fn new(seed: K32) -> Self {
        Self {
            seed: Zeroizing::new(seed),
            offset: 0,
        }
    }
}
impl RngCore for OneShotIkmRng {
    fn next_u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.fill_bytes(&mut b);
        u32::from_le_bytes(b)
    }
    fn next_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.fill_bytes(&mut b);
        u64::from_le_bytes(b)
    }
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        let end = self
            .offset
            .checked_add(dst.len())
            .expect("OneShotIkmRng overflow");
        assert!(end <= self.seed.len(), "OneShotIkmRng exhausted");
        dst.copy_from_slice(&self.seed[self.offset..end]);
        self.offset = end;
    }
}
impl CryptoRng for OneShotIkmRng {}

pub fn hpke_derive_keypair(ikm: &[u8]) -> (K32, K32) {
    let (sk, pk) = X25519HkdfSha256::derive_keypair(ikm);
    let mut sk_raw = sk.to_bytes();
    let sk_arr: K32 = sk_raw.as_slice().try_into().unwrap();
    sk_raw.as_mut_slice().zeroize();
    let pk_arr: K32 = pk.to_bytes().as_slice().try_into().unwrap();
    (sk_arr, pk_arr)
}
pub fn hpke_seal_base(pkr: &K32, inf: &[u8], aad: &[u8], pt: &[u8]) -> Res<(K32, Vec<u8>)> {
    let ikm = Zeroizing::new(rnd::<32>()?);
    hpke_seal_base_with_ikm(pkr, inf, aad, pt, &ikm)
}
pub fn hpke_seal_base_with_ikm(
    pkr: &K32,
    inf: &[u8],
    aad: &[u8],
    pt: &[u8],
    ikm_e: &K32,
) -> Res<(K32, Vec<u8>)> {
    let pk_r = <X25519HkdfSha256 as hpke::Kem>::PublicKey::from_bytes(pkr)
        .map_err(|_| Crypto("hpke pk".into()))?;
    let mut rng = OneShotIkmRng::new(*ikm_e);
    let (enc, ct) = hpke::single_shot_seal::<HpkeChaCha, HkdfSha256, X25519HkdfSha256, _>(
        &OpModeS::Base,
        &pk_r,
        inf,
        pt,
        aad,
        &mut rng,
    )
    .map_err(|_| Crypto("hpke seal".into()))?;
    let enc_arr: K32 = enc
        .to_bytes()
        .as_slice()
        .try_into()
        .map_err(|_| Crypto("hpke enc".into()))?;
    Ok((enc_arr, ct))
}
fn hpke_labeled_extract(su: &[u8], slt: &[u8], lb: &[u8], ikm: &[u8]) -> Zeroizing<K32> {
    let m = Zeroizing::new([b"HPKE-v1".as_slice(), su, lb, ikm].concat());
    let (prk, _) = Hkdf::<Sha256>::extract(Some(slt), &m);
    Zeroizing::new(prk.into())
}
fn hpke_labeled_expand<const L: usize>(
    su: &[u8],
    prk: &K32,
    lb: &[u8],
    inf: &[u8],
) -> Zeroizing<[u8; L]> {
    let b2 = (L as u16).to_be_bytes();
    let mut out = Zeroizing::new([0u8; L]);
    let li = [&b2[..], b"HPKE-v1", su, lb, inf].concat();
    let hk = Hkdf::<Sha256>::from_prk(prk).unwrap();
    hk.expand(&li, &mut *out).unwrap();
    out
}
pub fn hpke_seal_base_with_ephemeral(
    pkr: &K32,
    inf: &[u8],
    aad: &[u8],
    pt: &[u8],
    ske: &K32,
) -> Res<(K32, Vec<u8>)> {
    let eph_sk = X25519StaticSecret::from(*ske);
    let enc = X25519PublicKey::from(&eph_sk).to_bytes();
    let dh = eph_sk.diffie_hellman(&X25519PublicKey::from(*pkr));
    chk!(dh.was_contributory(), Crypto("x25519".into()));
    let (ks, hs) = (b"KEM\x00\x20", b"HPKE\x00\x20\x00\x01\x00\x03");
    let prk = hpke_labeled_extract(ks, b"", b"eae_prk", dh.as_bytes());
    let ss: Zeroizing<K32> =
        hpke_labeled_expand(ks, &prk, b"shared_secret", &[&enc[..], &pkr[..]].concat());
    let ph = hpke_labeled_extract(hs, b"", b"psk_id_hash", b"");
    let ih = hpke_labeled_extract(hs, b"", b"info_hash", inf);
    let ctx = [&[0u8][..], &ph[..], &ih[..]].concat();
    let sec = hpke_labeled_extract(hs, &ss[..], b"secret", b"");
    let key: Zeroizing<K32> = hpke_labeled_expand(hs, &sec, b"key", &ctx);
    let nonce: Zeroizing<[u8; 12]> = hpke_labeled_expand(hs, &sec, b"base_nonce", &ctx);
    Ok((enc, chacha20poly1305_seal(&key, &nonce, aad, pt)))
}
pub fn hpke_open_base(enc: &K32, skr: &K32, inf: &[u8], aad: &[u8], ct: &[u8]) -> Res<Vec<u8>> {
    let sk_r = <X25519HkdfSha256 as hpke::Kem>::PrivateKey::from_bytes(skr)
        .map_err(|_| Crypto("hpke sk".into()))?;
    let enc_k = <X25519HkdfSha256 as hpke::Kem>::EncappedKey::from_bytes(enc)
        .map_err(|_| Crypto("hpke enc".into()))?;
    hpke::single_shot_open::<HpkeChaCha, HkdfSha256, X25519HkdfSha256>(
        &OpModeR::Base,
        &sk_r,
        &enc_k,
        inf,
        ct,
        aad,
    )
    .map_err(|_| Crypto("hpke open".into()))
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
impl Drop for GrantSession {
    fn drop(&mut self) {
        self.bearer_token.zeroize();
    }
}
impl fmt::Debug for GrantSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (o, j, e) = (&self.owner_z32, &self.grant_jti, self.expires_at_sec);
        write!(f, "GrantSession(owner={o}, jti={j}, exp={e})")
    }
}

fn sign_jws_zeroizing(sk: &SigningKey, typ: &str, pay: &[u8]) -> Zeroizing<String> {
    let hdr = format!(r#"{{"alg":"EdDSA","typ":"{typ}"}}"#);
    let hdr_b64 = B64.encode(hdr.as_bytes());
    let pay_b64 = Zeroizing::new(B64.encode(pay));
    let mut si = Zeroizing::new(String::with_capacity(hdr_b64.len() + 1 + pay_b64.len()));
    si.push_str(&hdr_b64);
    si.push('.');
    si.push_str(&pay_b64);
    let sig_b64 = B64.encode(sk.sign(si.as_bytes()).to_bytes());
    let mut out = Zeroizing::new(String::with_capacity(si.len() + 1 + sig_b64.len()));
    out.push_str(&si);
    out.push('.');
    out.push_str(&sig_b64);
    out
}
fn sign_jws(sk: &SigningKey, typ: &str, pay: &[u8]) -> String {
    sign_jws_zeroizing(sk, typ, pay).as_str().to_owned()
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
    let mut si = Zeroizing::new(String::with_capacity(p[0].len() + 1 + p[1].len()));
    si.push_str(p[0]);
    si.push('.');
    si.push_str(p[1]);
    ed25519_verify_strict(&pk, &sig, si.as_bytes()).map_err(|_| ge("sig"))?;
    let pay = Zeroizing::new(b64d(p[1])?);
    parse_strict_ijson(&pay).map_err(|_| ge("pay"))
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

fn zeroize_jv_strings(v: &mut Jv) {
    match v {
        Jv::String(s) => s.zeroize(),
        Jv::Array(arr) => arr.iter_mut().for_each(zeroize_jv_strings),
        Jv::Object(entries) => {
            for (_, val) in entries {
                zeroize_jv_strings(val);
            }
        }
        _ => {}
    }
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
    let exp = now.checked_add(ttl).ok_or_else(|| ge("exp"))?;
    let (parts, _, es) = parse_caps(csv, s5)?;
    let iss = z32_encode(&usk.verifying_key().to_bytes());
    let jti = B64.encode(rnd::<16>()?);
    let cl = serde_json::json!({"iss": iss, "client_id": cid, "caps": parts, "cnf": cnf, "jti": jti, "iat": now, "exp": exp});
    let gjws = sign_jws(usk, "pubky-grant", cl.to_string().as_bytes());
    let er: Vec<&str> = es.iter().map(String::as_str).collect();
    let usk_bytes = Zeroizing::new(usk.to_bytes());
    let bun = ScopedEncryptionKeyBundle::from_identity_secret(&usk_bytes, &er)?;
    let g_json = serde_json::to_string(&gjws).map_err(|_| ge("grant"))?;
    let sc_jsons: Vec<String> = es
        .iter()
        .map(|s| serde_json::to_string(s).map_err(|_| ge("scope")))
        .collect::<Res<Vec<_>>>()?;
    let prefix = r#"{"encryption_keys":{"keys":["#;
    let mid = r#"],"version":"v1"},"grant":"#;
    let suffix = r#","version":"v1"}"#;
    let mut exact_cap = prefix.len() + mid.len() + g_json.len() + suffix.len();
    for (i, sc_j) in sc_jsons.iter().enumerate() {
        if i > 0 {
            exact_cap += 1;
        }
        exact_cap +=
            r#"{"scope":"#.len() + sc_j.len() + r#","secret":""#.len() + 43 + r#""}"#.len();
    }
    let mut env_str = Zeroizing::new(String::with_capacity(exact_cap));
    env_str.push_str(prefix);
    for (i, (s, sc_json)) in es.iter().zip(&sc_jsons).enumerate() {
        if i > 0 {
            env_str.push(',');
        }
        let sec_b64 = Zeroizing::new(B64.encode(*bun.scopes[s]));
        env_str.push_str(r#"{"scope":"#);
        env_str.push_str(sc_json);
        env_str.push_str(r#","secret":""#);
        env_str.push_str(&sec_b64);
        env_str.push_str(r#""}"#);
    }
    env_str.push_str(mid);
    env_str.push_str(&g_json);
    env_str.push_str(suffix);
    debug_assert_eq!(env_str.len(), exact_cap);
    let out = sign_jws_zeroizing(usk, "pubky-grant-approval", env_str.as_bytes());
    let (enc, ct) = hpke_seal_base(rx_pk, HPKE_GRANT_INFO, b"", out.as_bytes())?;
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

fn deserialize_tracked_id_map<'de, D>(de: D) -> Result<HashMap<String, u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct TrackedIdMapVisitor;
    impl<'de> serde::de::Visitor<'de> for TrackedIdMapVisitor {
        type Value = HashMap<String, u64>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a map of id to unix timestamp or a legacy array of id strings")
        }
        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut out =
                HashMap::with_capacity(seq.size_hint().unwrap_or(0).min(MAX_GRANT_TRACKED));
            let mut count = 0usize;
            while let Some(id) = seq.next_element::<String>()? {
                count += 1;
                if count > MAX_GRANT_TRACKED {
                    return Err(serde::de::Error::custom("tracked grant cap exceeded"));
                }
                out.insert(id, u64::MAX);
            }
            Ok(out)
        }
        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut out =
                HashMap::with_capacity(map.size_hint().unwrap_or(0).min(MAX_GRANT_TRACKED));
            let mut count = 0usize;
            while let Some((id, ts)) = map.next_entry::<String, u64>()? {
                count += 1;
                if count > MAX_GRANT_TRACKED {
                    return Err(serde::de::Error::custom("tracked grant cap exceeded"));
                }
                out.insert(id, ts);
            }
            Ok(out)
        }
    }
    de.deserialize_any(TrackedIdMapVisitor)
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrantAuthRuntime {
    #[serde(deserialize_with = "deserialize_tracked_id_map")]
    seen_approvals: HashMap<String, u64>,
    revoked: HashSet<String>,
    #[serde(deserialize_with = "deserialize_tracked_id_map")]
    pop_jtis: HashMap<String, u64>,
    sessions: HashMap<String, GrantSession>,
}
impl Drop for GrantAuthRuntime {
    fn drop(&mut self) {
        for (mut k, _s) in self.sessions.drain() {
            k.zeroize();
        }
    }
}
impl GrantAuthRuntime {
    fn prune_expired_sessions(&mut self, now: u64) {
        let expired: Vec<String> = self
            .sessions
            .iter()
            .filter(|(_, s)| now >= s.expires_at_sec || self.revoked.contains(&s.grant_jti))
            .map(|(k, _)| k.clone())
            .collect();
        for mut k in expired {
            if let Some((mut mk, _)) = self.sessions.remove_entry(&k) {
                mk.zeroize();
            }
            k.zeroize();
        }
    }
    fn validate_state(&self) -> Res<()> {
        let s_ok = |(sc, a): &(String, String)| {
            let p = (sc.starts_with("/pub/") || sc.starts_with("/priv/"))
                && validate_storage_path(sc, true).is_ok_and(|s| s.len() >= 2);
            p && !a.is_empty() && a.bytes().all(|b| matches!(b, b'r' | b'w' | b'e'))
        };
        let cap_ok = self.seen_approvals.len() <= MAX_GRANT_TRACKED
            && self.revoked.len() <= MAX_GRANT_TRACKED
            && self.pop_jtis.len() <= MAX_GRANT_TRACKED
            && self.sessions.len() <= MAX_GRANT_TRACKED;
        let ok = cap_ok
            && self.sessions.iter().all(|(k, s)| {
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
        let (dir, name) = VerifiedDir::open_parent_and_name(path, create).map_err(ioe)?;
        let _lk = acquire_dir_lock(&dir, &name)?;
        let mut rt = match dir
            .read_file_bounded_nofollow_optional(&name, MAX_STATE_FILE_BYTES)
            .map_err(ioe)?
        {
            Some(raw_vec) => {
                let raw = Zeroizing::new(raw_vec);
                let r: Self = serde_json::from_slice(&raw).map_err(ioe)?;
                r.validate_state()?;
                r
            }
            None => {
                chk!(create, ioe("missing grant state"));
                Self::default()
            }
        };
        let out = f(&mut rt)?;
        let serialized = Zeroizing::new(serde_json::to_vec(&rt).map_err(ioe)?);
        atomic_write_in_dir(&dir, &name, &serialized)?;
        Ok(out)
    }
    pub fn open_approval(
        &mut self,
        w: &[u8],
        rx_sk: &K32,
        (iss, cid, cnf): (&str, &str, &str),
        (now, s5): (u64, bool),
    ) -> Res<VerifiedGrantApproval> {
        chk!(
            (62..=HPKE_RELAY_MAX_BYTES).contains(&w.len()) && w.starts_with(HPKE_WIRE_PREFIX),
            ge("hpke")
        );
        self.seen_approvals.retain(|_, &mut exp| now < exp);
        chk!(self.seen_approvals.len() < MAX_GRANT_TRACKED, ge("cap"));
        let enc: K32 = w[14..46].try_into().unwrap();
        let ob = Zeroizing::new(hpke_open_base(&enc, rx_sk, HPKE_GRANT_INFO, b"", &w[46..])?);
        let os = std::str::from_utf8(&ob).map_err(|_| ge("utf8"))?;
        let mut ev = verify_jws(os, "pubky-grant-approval", iss)?;
        let res = (|| -> Res<VerifiedGrantApproval> {
            let ek = ev.get("encryption_keys").ok_or(ge("ek"))?;
            let e1 =
                closed(&ev, "version grant encryption_keys") && js(&ev, "version") == Some("v1");
            let e2 = closed(ek, "version keys") && js(ek, "version") == Some("v1");
            chk!(e1 && e2, ge("env"));
            let gjws = js(&ev, "grant").ok_or(ge("grant"))?;
            let c = verify_grant_jws(gjws, Some(iss), now, &self.revoked)?;
            let jti = js(&c, "jti").unwrap().to_owned();
            let exp = ju(&c, "exp").unwrap_or(0);
            let cok = js(&c, "client_id") == Some(cid) && js(&c, "cnf") == Some(cnf);
            chk!(cok && !self.seen_approvals.contains_key(&jti), ge("claims"));
            let (_, _, es) = parse_caps(&caps_csv(&c)?, s5)?;
            let exp_e: HashSet<&str> = es.iter().map(String::as_str).collect();
            let mut seeds: BTreeMap<String, Zeroizing<K32>> = BTreeMap::new();
            for it in ga(ek, "keys").ok_or(ge("keys"))? {
                let sc = js(it, "scope").ok_or(ge("sc"))?;
                let sec = js(it, "secret").ok_or(ge("sec"))?;
                let raw_vec = Zeroizing::new(b64d(sec)?);
                let raw = Zeroizing::new(K32::try_from(raw_vec.as_slice()).map_err(|_| ge("len"))?);
                let ok = closed(it, "scope secret") && exp_e.contains(sc);
                chk!(ok && seeds.insert(sc.into(), raw).is_none(), ge("ks"));
            }
            chk!(seeds.len() == exp_e.len(), ge("missing"));
            let keys = ScopedEncryptionKeyBundle::from_zeroizing_scope_seeds(seeds)?;
            self.seen_approvals.insert(jti.clone(), exp);
            Ok(VerifiedGrantApproval {
                grant_jws: gjws.into(),
                jti,
                keys,
            })
        })();
        zeroize_jv_strings(&mut ev);
        res
    }
    pub fn exchange_session(
        &mut self,
        gjws: &str,
        pop: &str,
        aud: &str,
        now: u64,
    ) -> Res<GrantSession> {
        self.prune_expired_sessions(now);
        self.pop_jtis
            .retain(|_, &mut iat| now <= iat.saturating_add(300));
        chk!(
            self.pop_jtis.len() < MAX_GRANT_TRACKED && self.sessions.len() < MAX_GRANT_TRACKED,
            ge("cap")
        );
        let c = verify_grant_jws(gjws, None, now, &self.revoked)?;
        let cnf = js(&c, "cnf").unwrap();
        let pv = verify_jws(pop, "pubky-pop", cnf)?;
        let gh = B64.encode(Sha256::digest(gjws.as_bytes()));
        let (jti, iat) = (js(&pv, "jti").unwrap_or(""), ju(&pv, "iat").unwrap_or(0));
        let p1 = closed(&pv, "cnf aud grant_hash jti iat") && js(&pv, "cnf") == Some(cnf);
        let p2 = js(&pv, "aud") == Some(aud) && js(&pv, "grant_hash") == Some(&gh);
        let p3 = now.abs_diff(iat) <= 300 && !jti.is_empty();
        chk!(
            p1 && p2 && p3 && !self.pop_jtis.contains_key(jti),
            ge("pop")
        );
        self.pop_jtis.insert(jti.into(), iat);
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
    pub fn revoke_grant(&mut self, jti: &str) -> Res<()> {
        chk!(!jti.is_empty(), ge("empty jti"));
        if !self.revoked.contains(jti) {
            chk!(self.revoked.len() < MAX_GRANT_TRACKED, ge("revocation cap"));
            self.revoked.insert(jti.into());
        }
        let matching: Vec<String> = self
            .sessions
            .iter()
            .filter(|(_, s)| s.grant_jti == jti)
            .map(|(k, _)| k.clone())
            .collect();
        for mut k in matching {
            if let Some((mut mk, _)) = self.sessions.remove_entry(&k) {
                mk.zeroize();
            }
            k.zeroize();
        }
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_array_and_map_deserialization_for_grant_runtime() {
        // Legacy JSON arrays deserialize cleanly with sticky u64::MAX retention.
        let legacy_json = serde_json::json!({
            "seen_approvals": ["legacy-approval-1", "legacy-approval-2"],
            "revoked": ["rev-1"],
            "pop_jtis": ["legacy-pop-1"],
            "sessions": {}
        });
        let rt: GrantAuthRuntime = serde_json::from_value(legacy_json).unwrap();
        rt.validate_state().unwrap();
        assert_eq!(rt.seen_approvals.get("legacy-approval-1"), Some(&u64::MAX));
        assert_eq!(rt.seen_approvals.get("legacy-approval-2"), Some(&u64::MAX));
        assert_eq!(rt.pop_jtis.get("legacy-pop-1"), Some(&u64::MAX));

        // Re-serialization emits the modern map format and round-trips identically.
        let roundtrip_json = serde_json::to_value(&rt).unwrap();
        assert!(roundtrip_json["seen_approvals"].is_object());
        assert!(roundtrip_json["pop_jtis"].is_object());
        let rt2: GrantAuthRuntime = serde_json::from_value(roundtrip_json).unwrap();
        assert_eq!(rt2.seen_approvals, rt.seen_approvals);
        assert_eq!(rt2.pop_jtis, rt.pop_jtis);

        // Modern map format alongside empty legacy array also works.
        let mixed_json = serde_json::json!({
            "seen_approvals": {"app-a": 1_800_000_000u64},
            "revoked": [],
            "pop_jtis": [],
            "sessions": {}
        });
        let rt3: GrantAuthRuntime = serde_json::from_value(mixed_json).unwrap();
        assert_eq!(rt3.seen_approvals.get("app-a"), Some(&1_800_000_000u64));
        assert!(rt3.pop_jtis.is_empty());

        // Legacy array or map exceeding MAX_GRANT_TRACKED fails closed during deserialization.
        let over_arr: Vec<String> = (0..=MAX_GRANT_TRACKED).map(|i| format!("id-{i}")).collect();
        let over_json = serde_json::json!({
            "seen_approvals": over_arr,
            "revoked": [],
            "pop_jtis": {},
            "sessions": {}
        });
        assert!(serde_json::from_value::<GrantAuthRuntime>(over_json).is_err());

        let over_map: serde_json::Map<String, serde_json::Value> = (0..=MAX_GRANT_TRACKED)
            .map(|i| (format!("id-{i}"), serde_json::Value::from(1_800_000_000u64)))
            .collect();
        let over_map_json = serde_json::json!({
            "seen_approvals": {},
            "revoked": [],
            "pop_jtis": over_map,
            "sessions": {}
        });
        assert!(serde_json::from_value::<GrantAuthRuntime>(over_map_json).is_err());

        // Non-array / non-map value fails closed.
        let bad_type = serde_json::json!({
            "seen_approvals": "not-an-array-or-map",
            "revoked": [],
            "pop_jtis": {},
            "sessions": {}
        });
        assert!(serde_json::from_value::<GrantAuthRuntime>(bad_type).is_err());
    }
}
