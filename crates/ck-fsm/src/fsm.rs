// SPDX-License-Identifier: Apache-2.0

//! Credible-Exit 4-state FSM, Stage-1/2 authority & Draft 2020-12 schema checks,
//! 3-axis mirrors, authenticated WoT quorum & fork verification, locked WAL, and CRDT merge.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::{cmp::Reverse, net::IpAddr, path::Path, path::PathBuf};

use ck_core::crypto::{
    decode_canonical_ed25519_sig as dec_sig, ed25519_verify_strict,
    record_canonical_blake3 as rec_b3, verify_mirror_challenge_proof,
    verify_public_record_signature as vsig, verify_publisher_authorization as vauth,
    verify_publisher_delegation as vdel, z32_decode, ParentAuthContext,
};
use ck_core::jcs::{parse_strict_ijson, parse_strict_ijson_safe, JsonValue as Jv};
use ck_core::paths::{
    compute_bundle_merkle_blake3, is_valid_pubky_id as is_pk, parse_common_knowledge_uri as puri,
};
use ck_core::spdx::{
    evaluate_spdx_no_denied_leaves, evaluate_spdx_no_denied_leaves_with_provenance,
    LicenseCategory as LC,
};
use ck_dirfd::VerifiedDir;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::rwe::{acquire_dir_lock, atomic_write_in_dir, PrivateFsmState, MAX_STATE_FILE_BYTES};
use crate::FsmError::{self, *};
use crate::{ga, gb, hex_s, jf_val, js as gs, ju as gu, validate_schema_v1};

type Res<T> = Result<T, FsmError>;
type SRes<T> = Result<T, String>;
pub type FsmActions = (ComputeAction, PaykitAction, SeedingAction);

pub const EMERGENCY_ALLOWANCE_END_MS: u64 = 300_000;
pub const MAX_MIRROR_REFRESH_AGE_SEC: u64 = 86_400;
pub const MAX_CLOCK_FUTURE_SKEW_SEC: u64 = 300;
pub const PARITY_DENOM_GUARD: f64 = 1e-8;
const PARITY_LIM: [[f64; 6]; 2] = [
    [1e-5, 5e-5, 1e-4, 5e-4, 5e-4, 2e-3],
    [2e-3, 1e-2, 5e-3, 2e-2, 1e-2, 4e-2],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeAction {
    Continue,
    FinishStepHaltPublish,
    Halt,
    SwitchToFork,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaykitAction {
    ExecuteWithinBounds,
    Defer,
    Suspend,
    EmitAllowanceEnd,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeedingAction {
    SeedVerified,
    SeedExitAndFork,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareParityClass {
    SameArchDeterministic,
    HeterogeneousAccel,
}

fn ruri(r: &Jv) -> Option<String> {
    let p = gs(r.get("signature")?, "canonical_storage_path")?;
    Some(format!("pubky://{}{p}", gs(r, "author_pubkey")?))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IngestOutcome {
    DroppedUnauthorized(String),
    AcceptedAuthorized {
        record_blake3: String,
        checkpoint_seq: Option<u64>,
        global_step: Option<u64>,
    },
    AuthorizedHardViolation {
        evidence_blake3: String,
        reason: String,
    },
}
type CkptKey = (u64, u64, String, String);
#[derive(Debug, Clone, Default)]
pub struct CheckpointHistoryIndex {
    pub by_seq: HashMap<u64, CkptKey>,
    pub by_step: HashMap<u64, CkptKey>,
}
impl CheckpointHistoryIndex {
    pub fn insert_record(&mut self, r: &Jv) -> Res<()> {
        let b3 = rec_b3(r).map_err(|e| Crypto(e.0))?;
        let q = gu(r, "checkpoint_seq").ok_or(Schema("seq".into()))?;
        let t = gu(r, "global_step").ok_or(Schema("step".into()))?;
        let b = gs(r, "bundle_merkle_blake3").ok_or(Schema("b".into()))?;
        let e = (q, t, b.into(), b3);
        self.by_seq.insert(q, e.clone());
        self.by_step.insert(t, e);
        Ok(())
    }
    fn conflict(&self, q: u64, t: u64, bmk: &str, b3: &str) -> SRes<bool> {
        let sm = |e: &CkptKey| e.0 == q && e.1 == t && e.2 == bmk && e.3 == b3;
        chk!(self.by_seq.get(&q).is_none_or(sm), "seq".into());
        chk!(self.by_step.get(&t).is_none_or(sm), "step".into());
        Ok(self.by_seq.contains_key(&q) || self.by_step.contains_key(&t))
    }
}

fn bound_p(r: &Jv, p: &Jv, now: Option<u64>) -> Option<String> {
    let (pb, pu) = (vsig(p, None, now).ok()?, ruri(p)?);
    let b = gs(r, "project_uri") == Some(&pu) && gs(r, "project_record_blake3") == Some(&pb);
    (b && gs(r, "author_pubkey") == gs(p, "author_pubkey")).then_some(pb)
}
fn auth_ckpt(ck: &Jv, p: &Jv, exp: Option<&Jv>, now: Option<u64>) -> Option<()> {
    let e = exp?;
    let (pb, eb) = (bound_p(e, p, now)?, vsig(e, None, now).ok()?);
    let (pu, eu) = (ruri(p)?, ruri(e)?);
    let (co, au) = (gs(e, "coordinator_pubkey")?, gs(ck, "author_pubkey")?);
    let eq = |v, k, x: &str| gs(v, k) == Some(x);
    let s1 = eq(p, "schema_version", "common-knowledge.project.v1");
    let s2 = eq(e, "schema_version", "common-knowledge.experiment.v1");
    let b1 = eq(ck, "project_uri", &pu) && eq(ck, "project_record_blake3", &pb);
    let b2 = eq(ck, "experiment_uri", &eu) && eq(ck, "experiment_record_blake3", &eb);
    let del = ck
        .get("publisher_delegation")
        .filter(|v| !matches!(v, Jv::Null));
    let dok =
        (au == co && del.is_none()) || del.is_some_and(|d| vdel(d, co, ck, "checkpoint").is_ok());
    (s1 && s2 && b1 && b2 && dok).then_some(())
}
fn ckpt_prog(
    rec: &Jv,
    b3: String,
    h: &CheckpointHistoryIndex,
    (ls, lt, full): (u64, u64, bool),
    sbom: Option<&[&str]>,
) -> IngestOutcome {
    use IngestOutcome::*;
    let hv = |b, r: &str| AuthorizedHardViolation {
        evidence_blake3: b,
        reason: r.into(),
    };
    let ac = |b, q, t| AcceptedAuthorized {
        record_blake3: b,
        checkpoint_seq: q,
        global_step: t,
    };
    let (Some(q), Some(t)) = (gu(rec, "checkpoint_seq"), gu(rec, "global_step")) else {
        return DroppedUnauthorized("f".into());
    };
    let Some(bmk) = gs(rec, "bundle_merkle_blake3") else {
        return DroppedUnauthorized("f".into());
    };
    match h.conflict(q, t, bmk, &b3) {
        Err(r) => hv(b3, &r),
        Ok(true) if full || stage2_validate_authorized_content(rec, sbom).is_ok() => {
            ac(b3, Some(q), Some(t))
        }
        Ok(true) => hv(b3, "stage2"),
        Ok(false) => {
            let g0 = (q == 0 && t == 0) || (q == 1 && t > 0);
            let gen = ls == 0 && lt == 0 && h.by_seq.is_empty() && g0;
            let inv = (q <= ls && t > lt) || (q > ls && t <= lt);
            if !gen && inv && (ls > 0 || lt > 0) {
                hv(b3, "inv")
            } else if full && (gen || (q == ls.saturating_add(1) && t > lt)) {
                ac(b3, Some(q), Some(t))
            } else {
                DroppedUnauthorized("order".into())
            }
        }
    }
}

pub fn ingest_authorized_record(
    raw: &[u8],
    uri: Option<&str>,
    (p, exp, par): (&Jv, Option<&Jv>, Option<&Jv>),
    h: &CheckpointHistoryIndex,
    (ls, lt, now): (u64, u64, Option<u64>),
    sbom: Option<&[&str]>,
) -> IngestOutcome {
    use IngestOutcome::*;
    let Ok(r) = parse_strict_ijson_safe(raw) else {
        return DroppedUnauthorized("ijson".into());
    };
    let Ok(b3) = vsig(&r, uri, now) else {
        return DroppedUnauthorized("sig".into());
    };
    let sv = gs(&r, "schema_version").unwrap_or("");
    let is_ck = sv == "common-knowledge.checkpoint.v1";
    let pck = is_ck.then_some(par).flatten();
    let ok = match sv {
        "common-knowledge.project.v1" => ruri(&r) == ruri(p),
        "common-knowledge.experiment.v1" => bound_p(&r, p, now).is_some(),
        "common-knowledge.dataset.v1" => exp.is_some_and(|e| {
            let dref = e.get("dataset_manifest_ref");
            let dm = dref.and_then(|x| gs(x, "manifest_uri"));
            let db = dref.and_then(|x| gs(x, "record_blake3"));
            let b = vsig(e, None, now).is_ok() && bound_p(e, p, now).is_some();
            b && dm == ruri(&r).as_deref()
                && db == Some(b3.as_str())
                && gs(&r, "author_pubkey") == gs(p, "author_pubkey")
        }),
        _ => vauth(&r, p, exp, pck, false, now, ParentAuthContext::default()).is_ok(),
    };
    if !ok {
        return if is_ck && auth_ckpt(&r, p, exp, now).is_some() {
            ckpt_prog(&r, b3, h, (ls, lt, false), sbom)
        } else {
            DroppedUnauthorized("auth".into())
        };
    }
    if let Err(reason) = stage2_validate_authorized_content(&r, sbom) {
        return AuthorizedHardViolation {
            evidence_blake3: b3,
            reason,
        };
    }
    if is_ck {
        ckpt_prog(&r, b3, h, (ls, lt, true), sbom)
    } else {
        AcceptedAuthorized {
            record_blake3: b3,
            checkpoint_seq: None,
            global_step: None,
        }
    }
}

fn chk_fork_lineage(v: &Jv) -> SRes<Vec<(&str, &str)>> {
    let a = ga(v, "fork_lineage").ok_or("lin")?;
    let (mut out, mut su, mut sb) = (Vec::with_capacity(a.len()), HashSet::new(), HashSet::new());
    for it in a {
        let fu = gs(it, "fork_uri").ok_or("lin")?;
        let fb = gs(it, "fork_record_blake3").ok_or("lin")?;
        let uok = puri(fu).is_ok_and(|(_, p)| p.schema_version == "common-knowledge.fork.v1");
        let ok = uok && hex_s(fb, 64, 64) && su.insert(fu) && sb.insert(fb);
        chk!(ok, "lin".into());
        out.push((fu, fb));
    }
    Ok(out)
}

const PARITY_MATCH_TOL: f64 = 1e-9;

fn recompute_parity_metrics(lref: &[f64], lrep: &[f64]) -> Option<[f64; 6]> {
    if lref.is_empty() || lref.len() != lrep.len() {
        return None;
    }
    let (mut s1r, mut s1a) = (0.0f64, 0.0f64);
    let (mut sr, mut sa, mut mxr, mut mxa) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (i, (&rf, &rp)) in lref.iter().zip(lrep).enumerate() {
        if !rf.is_finite() || !rp.is_finite() || rf <= 0.0 || rp <= 0.0 {
            return None;
        }
        let ad = (rp - rf).abs();
        let rd = ad / rf.abs().max(PARITY_DENOM_GUARD);
        if i == 0 {
            (s1r, s1a) = (rd, ad);
        }
        (sr, sa, mxr, mxa) = (sr + rd, sa + ad, mxr.max(rd), mxa.max(ad));
    }
    let n = lref.len() as f64;
    Some([s1r, s1a, sr / n, sa / n, mxr, mxa])
}

fn parse_continuation_parity(
    r: &Jv,
) -> Option<(HardwareParityClass, u64, u64, f64, f64, [f64; 6])> {
    use HardwareParityClass::*;
    let ct = r.get("checks")?.get("continuation_test")?;
    let ms = match gs(ct, "test_profile") {
        Some("launch_gate") => 20u64,
        Some("smoke") => 1,
        _ => return None,
    };
    let cls = match gs(ct, "hardware_parity_profile") {
        Some("same_arch_deterministic") => SameArchDeterministic,
        Some("heterogeneous_accel") => HeterogeneousAccel,
        _ => return None,
    };
    let jf = |k| ct.get(k).and_then(jf_val);
    let (rep, repro) = (jf("reported_loss")?, jf("reproduced_loss")?);
    let steps = gu(ct, "resumed_steps")?;
    let h1 = gb(ct, "executed") == Some(true) && gb(ct, "passed") == Some(true);
    if !(h1 && steps >= ms && rep > 0.0 && repro > 0.0) {
        return None;
    }
    let ks = "step1_rel_loss_delta step1_abs_loss_delta mean_rel_loss_delta mean_abs_loss_delta max_rel_loss_delta max_abs_loss_delta";
    let (lim, mut dv) = (PARITY_LIM[cls as usize], [0.0f64; 6]);
    for (i, k) in ks.split_whitespace().enumerate() {
        let x = jf(k).filter(|x| (0.0..=lim[i]).contains(x))?;
        dv[i] = x;
    }
    let s1a = (repro - rep).abs();
    let s1r = s1a / rep.abs().max(PARITY_DENOM_GUARD);
    let s1_ok = s1r <= lim[0]
        && s1a <= lim[1]
        && (dv[0] - s1r).abs() <= PARITY_MATCH_TOL
        && (dv[1] - s1a).abs() <= PARITY_MATCH_TOL;
    let ord_ok = dv[4] >= dv[2].max(dv[0]) && dv[5] >= dv[3].max(dv[1]);
    (s1_ok && ord_ok).then_some((cls, ms, steps, rep, repro, dv))
}

fn attestation_record_parity_ok(r: &Jv) -> bool {
    parse_continuation_parity(r).is_some()
}

pub fn attestation_parity_ok(r: &Jv, lr: Option<&[f64]>, lp: Option<&[f64]>) -> bool {
    let Some((cls, ms, steps, rep, repro, dv)) = parse_continuation_parity(r) else {
        return false;
    };
    let (Some(a), Some(b)) = (lr, lp) else {
        return false;
    };
    if a.len() != b.len() || (a.len() as u64) < ms || (a.len() as u64) != steps {
        return false;
    }
    if (a[0] - rep).abs() > PARITY_MATCH_TOL || (b[0] - repro).abs() > PARITY_MATCH_TOL {
        return false;
    }
    let Some(got) = recompute_parity_metrics(a, b) else {
        return false;
    };
    let lim = PARITY_LIM[cls as usize];
    (0..6).all(|i| got[i] <= lim[i] && (got[i] - dv[i]).abs() <= PARITY_MATCH_TOL)
}

pub fn stage2_validate_authorized_content(rec: &Jv, sbom: Option<&[&str]>) -> SRes<()> {
    let sv = gs(rec, "schema_version").ok_or("schema")?;
    validate_schema_v1(sv, rec)?;
    if sv == "common-knowledge.dataset.v1" {
        for sh in ga(rec, "shards").unwrap() {
            let pv = sh.get("provenance").unwrap();
            let l = gs(pv, "license_spdx").unwrap();
            let pd = gs(pv, "public_domain_provenance");
            let expr = gs(pv, "license_expression");
            let leaves = ga(pv, "license_spdx_leaves");
            let ok = match (expr, leaves) {
                (Some(ex), Some(lvs)) => {
                    let lvec: Vec<&str> = lvs.iter().filter_map(|v| v.as_str()).collect();
                    let canonical = !lvec.is_empty()
                        && lvec.len() == lvs.len()
                        && lvec.windows(2).all(|w| w[0] < w[1])
                        && lvec.contains(&l)
                        && ex == lvec.join(" AND ");
                    if !canonical {
                        false
                    } else if let Ok((_, parsed)) = evaluate_spdx_no_denied_leaves_with_provenance(
                        ex,
                        LC::DatasetAndBaseWeights,
                        pd,
                    ) {
                        let decl: std::collections::HashSet<String> =
                            lvec.iter().map(|s| (*s).to_string()).collect();
                        let attr_need = parsed.iter().any(|x| {
                            matches!(x.as_str(), "CC-BY-3.0" | "CC-BY-4.0" | "ODC-By-1.0")
                        });
                        let pd_need = parsed
                            .iter()
                            .any(|x| matches!(x.as_str(), "CC0-1.0" | "PDM-1.0" | "Unlicense"));
                        parsed == decl
                            && (!attr_need
                                || (gs(pv, "attribution_file_path").is_some()
                                    && gs(pv, "copyright_notice").is_some()))
                            && (!pd_need || pd.is_some())
                    } else {
                        false
                    }
                }
                (None, None) => {
                    evaluate_spdx_no_denied_leaves_with_provenance(l, LC::DatasetAndBaseWeights, pd)
                        .is_ok()
                }
                _ => false,
            };
            chk!(ok, "prov".into());
        }
    } else if sv == "common-knowledge.fork.v1" {
        chk_fork_lineage(rec)?;
    } else if sv == "common-knowledge.attestation.v1" {
        let ct = rec.get("checks").unwrap().get("continuation_test").unwrap();
        let pok = gb(ct, "passed") != Some(true) || attestation_record_parity_ok(rec);
        let lok = gs(rec, "verdict") != Some("pass") || has_reachable_verified_locators(rec);
        chk!(pok && lok, "att".into());
    }
    for &l in sbom.unwrap_or(&[]) {
        let ok = evaluate_spdx_no_denied_leaves(l, LC::ThirdPartyCode).is_ok();
        chk!(ok, "sbom".into());
    }
    Ok(())
}

fn is_public_unicast_ip(ip: IpAddr) -> bool {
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

fn parse_https_authority(url: &str) -> Option<(String, Option<u16>, bool, bool)> {
    if url.bytes().any(|b| b <= 0x20 || b == 0x7F) {
        return None;
    }
    let auth = url
        .strip_prefix("https://")?
        .split(['/', '?', '#'])
        .next()?;
    if auth.is_empty() || auth.contains('@') {
        return None;
    }
    let (raw_host, port_str, bracketed) = if let Some(r6) = auth.strip_prefix('[') {
        let (h, tail) = r6.split_once(']')?;
        let p = if tail.is_empty() {
            None
        } else {
            Some(tail.strip_prefix(':')?)
        };
        (h, p, true)
    } else {
        if auth.contains(['[', ']']) {
            return None;
        }
        let (h, p) = auth
            .split_once(':')
            .map_or((auth, None), |(a, b)| (a, Some(b)));
        (h, p, false)
    };
    let port = match port_str {
        None => None,
        Some(p) => {
            if p.is_empty() || p.starts_with('0') || !p.bytes().all(|c| c.is_ascii_digit()) {
                return None;
            }
            let n: u16 = p.parse().ok()?;
            Some((n > 0).then_some(n)?)
        }
    };
    if raw_host.ends_with("..") {
        return None;
    }
    let trailing_dot = raw_host.ends_with('.');
    let host = raw_host.trim_end_matches('.').to_ascii_lowercase();
    if host.is_empty() {
        return None;
    }
    Some((host, port, bracketed, trailing_dot))
}

fn canonical_https_origin(url: &str, exact_origin: bool) -> Option<String> {
    let target = if exact_origin {
        let trimmed = url.trim_end_matches('/');
        let rest = trimmed.strip_prefix("https://")?;
        if rest.contains(['/', '?', '#']) {
            return None;
        }
        trimmed
    } else {
        url
    };
    let (host, port, bracketed, _) = parse_https_authority(target)?;
    let hp = if bracketed { format!("[{host}]") } else { host };
    match port {
        None | Some(443) => Some(format!("https://{hp}")),
        Some(p) => Some(format!("https://{hp}:{p}")),
    }
}

pub fn is_non_synonym_https_host(url: &str) -> bool {
    let Some((host, _, bracketed, trailing_dot)) = parse_https_authority(url) else {
        return false;
    };
    const BLK: &[&str] = &[
        "synonym.to",
        "pubky.app",
        "pubky.org",
        "localhost",
        "local",
        "internal",
        "invalid",
        "test",
        "example",
        "onion",
    ];
    if BLK
        .iter()
        .any(|&d| host == d || host.ends_with(&format!(".{d}")))
    {
        return false;
    }
    if bracketed {
        return matches!(host.parse::<IpAddr>(), Ok(IpAddr::V6(v6)) if is_public_unicast_ip(IpAddr::V6(v6)));
    }
    match host.parse::<IpAddr>() {
        Ok(ip) => !trailing_dot && is_public_unicast_ip(ip),
        Err(_) => {
            if !host.contains('.') || host.len() > 253 {
                return false;
            }
            let labels: Vec<&str> = host.split('.').collect();
            let valid_label = |l: &&str| {
                (1..=63).contains(&l.len())
                    && !l.starts_with('-')
                    && !l.ends_with('-')
                    && l.bytes()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
            };
            if !labels.iter().all(valid_label) {
                return false;
            }
            let tld = *labels.last().unwrap();
            let alpha_tld = tld.len() >= 2 && tld.bytes().all(|c| c.is_ascii_lowercase());
            let puny_tld = tld.len() >= 5 && tld.starts_with("xn--");
            alpha_tld || puny_tld
        }
    }
}
fn has_independent_bep52_bep19(locs: &[Jv]) -> bool {
    let bt = |l: &Jv| {
        gs(l, "scheme") == Some("btih-v2") && gs(l, "infohash_v2").is_some_and(|h| hex_s(h, 64, 64))
    };
    let hs = |l: &Jv| {
        let r = gb(l, "supports_range") == Some(true) && gb(l, "bep19_webseed") == Some(true);
        gs(l, "scheme") == Some("https") && r && gs(l, "url").is_some_and(is_non_synonym_https_host)
    };
    locs.iter().any(bt) && locs.iter().any(hs)
}
fn has_reachable_verified_locators(att: &Jv) -> bool {
    let Some(lv) = att.get("checks").and_then(|c| ga(c, "locators_verified")) else {
        return false;
    };
    let ok = |l: &Jv, sc| {
        let r = gb(l, "reachable") == Some(true) && gu(l, "bytes_verified").unwrap_or(0) >= 1;
        gs(l, "scheme") == Some(sc) && r
    };
    let all = lv.iter().all(|l| gb(l, "reachable") == Some(true));
    all && lv.iter().any(|l| ok(l, "btih-v2")) && lv.iter().any(|l| ok(l, "https"))
}

#[derive(Debug, Clone)]
pub struct MirrorObservation<'a> {
    pub receipt_record: &'a Jv,
    pub resolved_ip: IpAddr,
    pub https_origin: String,
    pub last_full_retrieval_unix_sec: u64,
}
pub fn network_prefix_key(ip: IpAddr) -> String {
    match ip {
        IpAddr::V4(v) => format!("v4:{}.{}.{}", v.octets()[0], v.octets()[1], v.octets()[2]),
        IpAddr::V6(v) => match v.to_ipv4_mapped() {
            Some(v4) => network_prefix_key(IpAddr::V4(v4)),
            None => {
                let s = v.segments();
                format!("v6:{:x}:{:x}:{:x}", s[0], s[1], s[2])
            }
        },
    }
}
pub fn count_independent_mirrors(
    obs: &[MirrorObservation<'_>],
    self_ops: &HashSet<&str>,
    muted: &HashSet<&str>,
    tb3: &str,
    now: u64,
) -> usize {
    let (mut ops, mut pfxs, mut origs) = (HashSet::new(), HashSet::new(), HashSet::new());
    for o in obs {
        let (r, t) = (o.receipt_record, o.last_full_retrieval_unix_sec);
        let tok = t <= now.saturating_add(MAX_CLOCK_FUTURE_SKEW_SEC)
            && now.saturating_sub(t) <= MAX_MIRROR_REFRESH_AGE_SEC;
        let Some(op) = gs(r, "mirror_operator") else {
            continue;
        };
        let Some(orig) = canonical_https_origin(&o.https_origin, true) else {
            continue;
        };
        let ob = ga(r, "served_locators").is_some_and(|ls| {
            ls.iter().any(|l| {
                let hm = gs(l, "url")
                    .and_then(|u| canonical_https_origin(u, false))
                    .as_deref()
                    == Some(orig.as_str());
                gs(l, "scheme") == Some("https") && hm
            })
        });
        let sig = vsig(r, None, Some(now.saturating_mul(1_000_000))).is_ok();
        let a = tok && ob && !self_ops.contains(op) && !muted.contains(op);
        let b = gs(r, "target_record_blake3") == Some(tb3)
            && sig
            && verify_mirror_challenge_proof(r).is_ok();
        let pfx = network_prefix_key(o.resolved_ip);
        let fresh = !ops.contains(op) && !pfxs.contains(&pfx) && !origs.contains(&orig);
        if a && b && fresh {
            ops.insert(op.to_owned());
            pfxs.insert(pfx);
            origs.insert(orig);
        }
    }
    ops.len()
}

#[derive(Debug, Clone)]
pub struct AttestationInput<'a> {
    pub record: &'a Jv,
    pub fetched_uri: Option<&'a str>,
    pub homeserver_domain: String,
    pub wot_hop: u8,
    pub loss_ref: Option<Vec<f64>>,
    pub loss_repro: Option<Vec<f64>>,
}
pub fn parity_matrix_passes(c: HardwareParityClass, lref: &[f64], lrep: &[f64]) -> bool {
    let Some(got) = recompute_parity_metrics(lref, lrep) else {
        return false;
    };
    let lim = PARITY_LIM[c as usize];
    (0..6).all(|i| got[i] <= lim[i])
}
pub fn evaluate_attestation_quorum(
    atts: &[AttestationInput<'_>],
    tb3: &str,
    (max_h, excl_s, now): (u8, bool, Option<u64>),
    self_pks: &HashSet<&str>,
    muted: &HashSet<&str>,
) -> (usize, bool) {
    let (mut aus, mut doms, mut pass, mut hf) = (HashSet::new(), HashSet::new(), 0usize, false);
    for a in atts {
        let r = a.record;
        let h1 = (1..=max_h).contains(&a.wot_hop) && vsig(r, a.fetched_uri, now).is_ok();
        let h2 = gs(r, "schema_version") == Some("common-knowledge.attestation.v1");
        let h_ok = h1 && h2 && gs(r, "target_record_blake3") == Some(tb3);
        let Some(au) = h_ok.then(|| gs(r, "author_pubkey")).flatten() else {
            continue;
        };
        let drop = muted.contains(au) || (excl_s && self_pks.contains(au));
        if drop || stage2_validate_authorized_content(r, None).is_err() {
            continue;
        }
        if gs(r, "verdict") == Some("hard_fail") {
            hf = true;
            continue;
        }
        let (lr, lp) = (a.loss_ref.as_deref(), a.loss_repro.as_deref());
        let pok = gs(r, "verdict") == Some("pass") && attestation_parity_ok(r, lr, lp);
        let dom = a.homeserver_domain.to_ascii_lowercase();
        if pok && !aus.contains(au) && !doms.contains(&dom) {
            aus.insert(au);
            doms.insert(dom);
            pass += 1;
        }
    }
    (pass, hf)
}

fn is_valid_homeserver_domain(dom: &str) -> bool {
    if dom != dom.trim() {
        return false;
    }
    if is_pk(dom) {
        return true;
    }
    !dom.is_empty()
        && dom.len() <= 253
        && dom.contains('.')
        && !dom.starts_with('.')
        && !dom.ends_with('.')
        && dom.split('.').all(|l| {
            (1..=63).contains(&l.len())
                && !l.starts_with('-')
                && !l.ends_with('-')
                && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        })
}

fn locators_match_retrieval(locs: &[Jv], infohash_v2: &str, https_url: &str) -> bool {
    let bt_ok = locs
        .iter()
        .any(|l| gs(l, "scheme") == Some("btih-v2") && gs(l, "infohash_v2") == Some(infohash_v2));
    let hs_ok = locs.iter().any(|l| {
        gs(l, "scheme") == Some("https")
            && gb(l, "supports_range") == Some(true)
            && gb(l, "bep19_webseed") == Some(true)
            && gs(l, "url") == Some(https_url)
            && is_non_synonym_https_host(https_url)
    });
    bt_ok && hs_ok
}

pub const WOT_FOLLOW_SIG_DOMAIN: &[u8] = b"common-knowledge-wot-follow-v1\0";
const MAX_PKARR_DNS_BYTES: usize = 1_000;

pub fn wot_follow_preimage(follower_pubkey: &str, followee_pubkey: &str) -> Vec<u8> {
    [
        WOT_FOLLOW_SIG_DOMAIN,
        follower_pubkey.as_bytes(),
        b"\0",
        followee_pubkey.as_bytes(),
    ]
    .concat()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedFollowEdge {
    pub follower_pubkey: String,
    pub followee_pubkey: String,
    pub sig_b64url: String,
}

#[derive(Debug, Clone)]
pub struct VerifiedWotGraph {
    local_pubkey: String,
    hop1: HashSet<String>,
    hop2: HashSet<String>,
    muted: HashSet<String>,
}
impl VerifiedWotGraph {
    pub fn new(
        local_pubkey: &str,
        hop1_follows: HashSet<String>,
        hop2_edges: &[SignedFollowEdge],
        muted: HashSet<String>,
    ) -> Res<Self> {
        chk!(is_pk(local_pubkey), Schema("wot local_pubkey".into()));
        for pk in &hop1_follows {
            chk!(is_pk(pk), Schema("wot hop1 pubkey".into()));
        }
        for pk in &muted {
            chk!(is_pk(pk), Schema("wot muted pubkey".into()));
        }
        let hop1: HashSet<String> = hop1_follows
            .into_iter()
            .filter(|pk| pk != local_pubkey && !muted.contains(pk))
            .collect();
        let mut hop2 = HashSet::new();
        for edge in hop2_edges {
            chk!(
                is_pk(&edge.follower_pubkey) && is_pk(&edge.followee_pubkey),
                Schema("wot edge pubkey".into())
            );
            let pk_bytes: [u8; 32] = z32_decode(&edge.follower_pubkey, 32)
                .map_err(|e| Crypto(e.0))?
                .try_into()
                .map_err(|_| Crypto("wot pk len".into()))?;
            let sig = dec_sig(&edge.sig_b64url).map_err(|e| Crypto(e.0))?;
            let pre = wot_follow_preimage(&edge.follower_pubkey, &edge.followee_pubkey);
            ed25519_verify_strict(&pk_bytes, &sig, &pre).map_err(|e| Crypto(e.0))?;
            if hop1.contains(&edge.follower_pubkey)
                && edge.followee_pubkey != local_pubkey
                && !muted.contains(&edge.followee_pubkey)
                && !hop1.contains(&edge.followee_pubkey)
            {
                hop2.insert(edge.followee_pubkey.clone());
            }
        }
        Ok(Self {
            local_pubkey: local_pubkey.to_owned(),
            hop1,
            hop2,
            muted,
        })
    }
    pub fn hop_of(&self, pubkey: &str) -> Option<u8> {
        if pubkey == self.local_pubkey || self.muted.contains(pubkey) {
            None
        } else if self.hop1.contains(pubkey) {
            Some(1)
        } else if self.hop2.contains(pubkey) {
            Some(2)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedPkarrHomeserverProof {
    pub seq_us: u64,
    pub dns_packet: Vec<u8>,
    pub sig: [u8; 64],
}

fn read_dns_name(p: &[u8], pos: &mut usize) -> Res<String> {
    let (mut ls, mut cur, mut jmp, mut seen, mut tot) =
        (Vec::new(), *pos, false, HashSet::new(), 0usize);
    loop {
        let &b = p.get(cur).ok_or_else(|| Schema("dns eof".into()))?;
        if b == 0 {
            if !jmp {
                *pos = cur + 1;
            }
            break;
        }
        if (b & 0xC0) == 0xC0 {
            let &b2 = p.get(cur + 1).ok_or_else(|| Schema("dns ptr eof".into()))?;
            let ptr = (((b & 0x3F) as usize) << 8) | (b2 as usize);
            chk!(ptr < p.len() && seen.insert(ptr), Schema("dns ptr".into()));
            if !jmp {
                *pos = cur + 2;
                jmp = true;
            }
            cur = ptr;
            continue;
        }
        chk!((b & 0xC0) == 0, Schema("dns label".into()));
        let end = cur + 1 + b as usize;
        let lbl = p
            .get(cur + 1..end)
            .ok_or_else(|| Schema("dns lbl eof".into()))?;
        let s = std::str::from_utf8(lbl).map_err(|_| Schema("dns utf8".into()))?;
        tot += b as usize + 1;
        chk!(tot <= 255, Schema("dns name len".into()));
        ls.push(s.to_ascii_lowercase());
        cur = end;
    }
    Ok(ls.join("."))
}

fn verify_pkarr_homeserver_domain(
    author_pubkey: &str,
    proof: &SignedPkarrHomeserverProof,
) -> Res<String> {
    chk!(
        is_pk(author_pubkey) && (12..=MAX_PKARR_DNS_BYTES).contains(&proof.dns_packet.len()),
        Schema("pkarr proof bounds".into())
    );
    let pk_bytes: [u8; 32] = z32_decode(author_pubkey, 32)
        .map_err(|e| Crypto(e.0))?
        .try_into()
        .map_err(|_| Crypto("pkarr pk len".into()))?;
    let pre = [
        format!("3:seqi{}e1:v{}:", proof.seq_us, proof.dns_packet.len()).as_bytes(),
        proof.dns_packet.as_slice(),
    ]
    .concat();
    ed25519_verify_strict(&pk_bytes, &proof.sig, &pre).map_err(|e| Crypto(e.0))?;
    let b = proof.dns_packet.as_slice();
    chk!((b[2] & 0x80) != 0, Schema("dns not reply".into()));
    let u16be = |i: usize| u16::from_be_bytes([b[i], b[i + 1]]) as usize;
    let (qd, an, ns, ar, mut pos) = (u16be(4), u16be(6), u16be(8), u16be(10), 12usize);
    for _ in 0..qd {
        let _ = read_dns_name(b, &mut pos)?;
        pos = pos.checked_add(4).ok_or(Schema("dns qd".into()))?;
        chk!(pos <= b.len(), Schema("dns qd eof".into()));
    }
    let expected_owner = format!("_pubky.{author_pubkey}");
    let mut found: Option<String> = None;
    for idx in 0..(an + ns + ar) {
        let name = read_dns_name(b, &mut pos)?;
        chk!(pos + 10 <= b.len(), Schema("dns rr eof".into()));
        let (rtype, rclass, rdlen) = (u16be(pos) as u16, u16be(pos + 2) as u16, u16be(pos + 8));
        pos += 10;
        let rdata_off = pos;
        let rdata_end = pos.checked_add(rdlen).ok_or(Schema("dns rdlen".into()))?;
        chk!(rdata_end <= b.len(), Schema("dns rdata eof".into()));
        pos = rdata_end;
        if idx < an
            && found.is_none()
            && name == expected_owner
            && rclass == 1
            && matches!(rtype, 64 | 65)
            && rdlen >= 3
        {
            let mut tpos = rdata_off + 2;
            let tgt = read_dns_name(b, &mut tpos)?;
            if tpos <= rdata_end && is_valid_homeserver_domain(&tgt) {
                found = Some(tgt);
            }
        }
    }
    chk!(pos == b.len(), Schema("dns trailing".into()));
    found.ok_or_else(|| Schema("pkarr missing verified _pubky homeserver".into()))
}

#[derive(Debug, Clone, Copy)]
pub enum RetrievedBundleSource<'a> {
    StagedDir(&'a Path),
    FileMap(&'a BTreeMap<String, Vec<u8>>),
}

fn verify_retrieved_bundle_source(checkpoint: &Jv, src: RetrievedBundleSource<'_>) -> Res<u64> {
    let files = ga(checkpoint, "files").ok_or(Schema("checkpoint files".into()))?;
    chk!(!files.is_empty(), Schema("empty checkpoint files".into()));
    let expected_merkle = gs(checkpoint, "bundle_merkle_blake3")
        .ok_or(Schema("checkpoint bundle_merkle_blake3".into()))?;
    let staged_dir = match src {
        RetrievedBundleSource::StagedDir(p) => {
            Some(VerifiedDir::open_ancestors_nofollow(p, false).map_err(|e| Io(e.to_string()))?)
        }
        RetrievedBundleSource::FileMap(_) => None,
    };
    let mut owned_entries: Vec<(String, u64, String, String)> = Vec::with_capacity(files.len());
    let mut total_bytes = 0u64;
    for entry in files {
        let rel = gs(entry, "relative_path").ok_or(Schema("file relative_path".into()))?;
        let exp_len = gu(entry, "byte_length").ok_or(Schema("file byte_length".into()))?;
        let exp_sha = gs(entry, "sha256").ok_or(Schema("file sha256".into()))?;
        let exp_b3 = gs(entry, "blake3").ok_or(Schema("file blake3".into()))?;
        let bytes = match (&staged_dir, src) {
            (Some(vdir), _) => vdir
                .read_relative_file_bounded(Path::new(rel), exp_len)
                .map_err(|e| Io(e.to_string()))?,
            (None, RetrievedBundleSource::FileMap(map)) => map
                .get(rel)
                .ok_or_else(|| Schema(format!("missing retrieved file: {rel}")))?
                .clone(),
            _ => unreachable!(),
        };
        let got_len = bytes.len() as u64;
        chk!(
            got_len == exp_len,
            Schema("retrieved length mismatch".into())
        );
        let got_sha = hex::encode(Sha256::digest(&bytes));
        let got_b3 = blake3::hash(&bytes).to_hex().to_string();
        chk!(
            got_sha == exp_sha && got_b3 == exp_b3,
            Schema("retrieved digest mismatch".into())
        );
        total_bytes = total_bytes.saturating_add(got_len);
        owned_entries.push((rel.to_owned(), got_len, got_sha, got_b3));
    }
    let refs: Vec<(&str, u64, &str, &str)> = owned_entries
        .iter()
        .map(|(r, l, s, b)| (r.as_str(), *l, s.as_str(), b.as_str()))
        .collect();
    let computed_merkle = compute_bundle_merkle_blake3(&refs).map_err(|e| Schema(e.0))?;
    chk!(
        computed_merkle == expected_merkle && total_bytes >= 1,
        Schema("retrieved bundle merkle mismatch".into())
    );
    Ok(total_bytes)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedLocatorRetrieval {
    target_checkpoint_uri: String,
    target_checkpoint_blake3: String,
    target_bundle_merkle_blake3: String,
    bep52_infohash_v2: String,
    bep52_bytes_verified: u64,
    https_url: String,
    https_bytes_verified: u64,
}
impl VerifiedLocatorRetrieval {
    pub fn verify_from_retrieved_bundles(
        checkpoint: &Jv,
        locators_override: Option<&[Jv]>,
        (bep52_infohash_v2, bep52_src): (&str, RetrievedBundleSource<'_>),
        (https_url, https_src): (&str, RetrievedBundleSource<'_>),
        now: Option<u64>,
    ) -> Res<Self> {
        chk!(
            gs(checkpoint, "schema_version") == Some("common-knowledge.checkpoint.v1"),
            Schema("locator checkpoint schema".into())
        );
        let ck_b3 = vsig(checkpoint, None, now).map_err(|e| Crypto(e.0))?;
        let ck_uri = ruri(checkpoint).ok_or(Schema("locator checkpoint uri".into()))?;
        let expected_bmk = gs(checkpoint, "bundle_merkle_blake3")
            .ok_or(Schema("locator bundle_merkle_blake3".into()))?;
        chk!(
            hex_s(bep52_infohash_v2, 64, 64) && is_non_synonym_https_host(https_url),
            Schema("locator retrieval evidence".into())
        );
        let locs = match locators_override {
            Some(ls) => ls,
            None => ga(checkpoint, "bundle_locators").ok_or(Schema("bundle_locators".into()))?,
        };
        chk!(
            locators_match_retrieval(locs, bep52_infohash_v2, https_url),
            Schema("locator retrieval mismatch".into())
        );
        let bep52_bytes_verified = verify_retrieved_bundle_source(checkpoint, bep52_src)?;
        let https_bytes_verified = verify_retrieved_bundle_source(checkpoint, https_src)?;
        Ok(Self {
            target_checkpoint_uri: ck_uri,
            target_checkpoint_blake3: ck_b3,
            target_bundle_merkle_blake3: expected_bmk.to_owned(),
            bep52_infohash_v2: bep52_infohash_v2.to_owned(),
            bep52_bytes_verified,
            https_url: https_url.to_owned(),
            https_bytes_verified,
        })
    }
    pub fn target_checkpoint_uri(&self) -> &str {
        &self.target_checkpoint_uri
    }
    pub fn target_checkpoint_blake3(&self) -> &str {
        &self.target_checkpoint_blake3
    }
    pub fn target_bundle_merkle_blake3(&self) -> &str {
        &self.target_bundle_merkle_blake3
    }
    pub fn bep52_bytes_verified(&self) -> u64 {
        self.bep52_bytes_verified
    }
    pub fn https_bytes_verified(&self) -> u64 {
        self.https_bytes_verified
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedAutoForkEndorsement {
    attestation_blake3: String,
    author_pubkey: String,
    target_project_uri: String,
    target_checkpoint_uri: String,
    target_checkpoint_blake3: String,
    target_bundle_merkle_blake3: String,
    homeserver_domain: String,
    wot_hop: u8,
    verdict_is_hard_fail: bool,
}
impl VerifiedAutoForkEndorsement {
    pub fn verify(
        record: &Jv,
        fetched_uri: Option<&str>,
        wot: &VerifiedWotGraph,
        homeserver_proof: &SignedPkarrHomeserverProof,
        loss_series: Option<(&[f64], &[f64])>,
        now: Option<u64>,
    ) -> Res<Self> {
        chk!(
            gs(record, "schema_version") == Some("common-knowledge.attestation.v1"),
            Schema("endorsement schema".into())
        );
        let attestation_blake3 = vsig(record, fetched_uri, now).map_err(|e| Crypto(e.0))?;
        stage2_validate_authorized_content(record, None).map_err(Schema)?;
        let author_pubkey = gs(record, "author_pubkey")
            .ok_or(Schema("endorsement author".into()))?
            .to_owned();
        let wot_hop = wot
            .hop_of(&author_pubkey)
            .ok_or(Schema("endorsement outside verified WoT".into()))?;
        let homeserver_domain = verify_pkarr_homeserver_domain(&author_pubkey, homeserver_proof)?;
        let target_project_uri = gs(record, "project_uri")
            .ok_or(Schema("endorsement project_uri".into()))?
            .to_owned();
        let target_checkpoint_uri = gs(record, "target_uri")
            .ok_or(Schema("endorsement target_uri".into()))?
            .to_owned();
        let target_checkpoint_blake3 = gs(record, "target_record_blake3")
            .ok_or(Schema("endorsement target_record_blake3".into()))?
            .to_owned();
        let target_bundle_merkle_blake3 = gs(record, "target_bundle_merkle_blake3")
            .ok_or(Schema("endorsement target_bundle_merkle_blake3".into()))?
            .to_owned();
        let verdict = gs(record, "verdict").ok_or(Schema("endorsement verdict".into()))?;
        let verdict_is_hard_fail = match verdict {
            "hard_fail" => true,
            "pass" => {
                let Some((lr, lp)) = loss_series else {
                    return Err(Schema("endorsement missing loss series".into()));
                };
                chk!(
                    has_reachable_verified_locators(record)
                        && attestation_parity_ok(record, Some(lr), Some(lp)),
                    Schema("endorsement parity/locators".into())
                );
                false
            }
            _ => return Err(Schema("endorsement unsupported verdict".into())),
        };
        Ok(Self {
            attestation_blake3,
            author_pubkey,
            target_project_uri,
            target_checkpoint_uri,
            target_checkpoint_blake3,
            target_bundle_merkle_blake3,
            homeserver_domain,
            wot_hop,
            verdict_is_hard_fail,
        })
    }
    pub fn attestation_blake3(&self) -> &str {
        &self.attestation_blake3
    }
    pub fn author_pubkey(&self) -> &str {
        &self.author_pubkey
    }
    pub fn is_hard_fail(&self) -> bool {
        self.verdict_is_hard_fail
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedForkTarget {
    fork_uri: String,
    fork_blake3: String,
    new_project_uri: String,
    new_checkpoint_uri: String,
    new_checkpoint_blake3: String,
    new_checkpoint_bundle_merkle_blake3: String,
}
impl VerifiedForkTarget {
    pub fn fork_uri(&self) -> &str {
        &self.fork_uri
    }
    pub fn fork_blake3(&self) -> &str {
        &self.fork_blake3
    }
    pub fn new_project_uri(&self) -> &str {
        &self.new_project_uri
    }
    pub fn new_checkpoint_uri(&self) -> &str {
        &self.new_checkpoint_uri
    }
    pub fn new_checkpoint_blake3(&self) -> &str {
        &self.new_checkpoint_blake3
    }
    pub fn new_checkpoint_bundle_merkle_blake3(&self) -> &str {
        &self.new_checkpoint_bundle_merkle_blake3
    }
}
pub type ForkEndorsement = VerifiedAutoForkEndorsement;
#[derive(Debug, Clone)]
pub struct ForkCandidate<'a> {
    pub fork_record: &'a Jv,
    pub fork_fetched_uri: Option<&'a str>,
    pub parent: (&'a Jv, &'a Jv, &'a Jv),
    pub next: (&'a Jv, &'a Jv, &'a Jv),
    pub inherited_retrieval: VerifiedLocatorRetrieval,
    pub new_checkpoint_retrieval: VerifiedLocatorRetrieval,
    pub endorsements: Vec<VerifiedAutoForkEndorsement>,
}

pub fn verify_fork_target(
    st: &PrivateFsmState,
    c: &ForkCandidate<'_>,
    now: Option<u64>,
) -> Res<VerifiedForkTarget> {
    let ce = |e: ck_core::crypto::CryptoError| Crypto(e.0);
    let sv = |r| vsig(r, None, now).map_err(ce);
    let (((pp, pe, pc), (np, ne, nc)), fr) = ((c.parent, c.next), c.fork_record);
    let is_f = gs(fr, "schema_version") == Some("common-knowledge.fork.v1");
    chk!(is_f, Schema("fork".into()));
    let fb3 = vsig(fr, c.fork_fetched_uri, now).map_err(ce)?;
    let (ppb, peb, pcb, npb, neb, ncb) = (sv(pp)?, sv(pe)?, sv(pc)?, sv(np)?, sv(ne)?, sv(nc)?);
    for r in [fr, np, ne, nc] {
        stage2_validate_authorized_content(r, None).map_err(Schema)?;
    }
    let furi = ruri(fr).ok_or(Schema("uri".into()))?;
    let new_project_uri = ruri(np).ok_or(Schema("new_project_uri".into()))?;
    let new_checkpoint_uri = ruri(nc).ok_or(Schema("new_checkpoint_uri".into()))?;
    let new_checkpoint_bundle_merkle_blake3 = gs(nc, "bundle_merkle_blake3")
        .ok_or(Schema("new_checkpoint_bundle_merkle_blake3".into()))?
        .to_owned();
    let m = |k, v: &str| gs(fr, k) == Some(v);
    let u = |k, r| gs(fr, k) == ruri(r).as_deref();
    let p1 = m("parent_project_uri", &st.project_uri) && m("parent_project_blake3", &ppb);
    let p2 = m("parent_experiment_uri", &st.experiment_uri) && m("parent_experiment_blake3", &peb);
    let (cu, cb) = (
        &st.last_verified_checkpoint_uri,
        &st.last_verified_checkpoint_blake3,
    );
    let bm = &st.last_verified_bundle_merkle_blake3;
    let p3 = m("parent_checkpoint_uri", cu) && m("parent_checkpoint_blake3", cb);
    let p4 = m("parent_checkpoint_blake3", &pcb) && m("parent_bundle_merkle_blake3", bm);
    let n1 = u("new_project_uri", np) && m("new_project_blake3", &npb);
    let n2 = u("new_experiment_uri", ne) && m("new_experiment_blake3", &neb);
    let n3 = u("new_checkpoint_uri", nc) && m("new_checkpoint_blake3", &ncb);
    let lin = chk_fork_lineage(fr).map_err(Schema)?;
    let cont = match (gs(pp, "parent_fork_uri"), gs(pp, "parent_fork_blake3")) {
        (Some(u), Some(b)) => lin.last().copied() == Some((u, b)),
        (None, None) => lin.is_empty(),
        _ => false,
    };
    let inh_locs = ga(fr, "inherited_checkpoint_locators").unwrap();
    let nc_locs = ga(nc, "bundle_locators").unwrap();
    let l1 = has_independent_bep52_bep19(inh_locs);
    let l2 = has_independent_bep52_bep19(nc_locs);
    let ir = &c.inherited_retrieval;
    let nr = &c.new_checkpoint_retrieval;
    let r1 = ir.target_checkpoint_uri == *cu
        && ir.target_checkpoint_blake3 == pcb
        && ir.target_bundle_merkle_blake3 == *bm
        && locators_match_retrieval(inh_locs, &ir.bep52_infohash_v2, &ir.https_url);
    let r2 = nr.target_checkpoint_uri == new_checkpoint_uri
        && nr.target_checkpoint_blake3 == ncb
        && nr.target_bundle_merkle_blake3 == new_checkpoint_bundle_merkle_blake3
        && locators_match_retrieval(nc_locs, &nr.bep52_infohash_v2, &nr.https_url);
    let cyc = lin.iter().all(|&(u, b)| u != furi && b != fb3);
    let ok = p1 && p2 && p3 && p4 && n1 && n2 && n3 && cont && l1 && l2 && r1 && r2 && cyc;
    chk!(ok, Schema("fork".into()));
    let pctx = ParentAuthContext {
        project: Some(pp),
        experiment: Some(pe),
        ..Default::default()
    };
    vauth(nc, np, Some(ne), Some(pc), true, now, pctx).map_err(ce)?;
    Ok(VerifiedForkTarget {
        fork_uri: furi,
        fork_blake3: fb3,
        new_project_uri,
        new_checkpoint_uri,
        new_checkpoint_blake3: ncb,
        new_checkpoint_bundle_merkle_blake3,
    })
}

fn score_fork_endorsements(
    vt: &VerifiedForkTarget,
    c: &ForkCandidate<'_>,
    muted: &HashSet<&str>,
) -> Option<(u32, usize)> {
    let (np, ne, nc) = c.next;
    let self_pks: HashSet<&str> = [
        gs(c.fork_record, "author_pubkey"),
        gs(np, "author_pubkey"),
        gs(ne, "author_pubkey"),
        gs(ne, "coordinator_pubkey"),
        gs(nc, "author_pubkey"),
    ]
    .into_iter()
    .flatten()
    .collect();
    let (mut sc, mut ids, mut h2, mut doms, mut h1) =
        (0u32, HashSet::new(), HashSet::new(), HashSet::new(), false);
    for e in &c.endorsements {
        if !(1..=2).contains(&e.wot_hop) {
            continue;
        }
        let bound = e.target_project_uri == vt.new_project_uri()
            && e.target_checkpoint_uri == vt.new_checkpoint_uri()
            && e.target_checkpoint_blake3 == vt.new_checkpoint_blake3()
            && e.target_bundle_merkle_blake3 == vt.new_checkpoint_bundle_merkle_blake3();
        if !bound
            || muted.contains(e.author_pubkey.as_str())
            || self_pks.contains(e.author_pubkey.as_str())
        {
            continue;
        }
        if e.verdict_is_hard_fail {
            return None;
        }
        if !ids.insert(e.author_pubkey.as_str()) {
            continue;
        }
        let dom = e.homeserver_domain.to_ascii_lowercase();
        match e.wot_hop {
            1 => {
                sc = sc.saturating_add(2);
                h1 = true;
                doms.insert(dom);
            }
            2 if h2.insert(dom.clone()) => {
                sc = sc.saturating_add(1);
                doms.insert(dom);
            }
            _ => {}
        }
    }
    h1.then_some((sc, doms.len()))
}

pub fn select_auto_fork_candidate_with_domains(
    st: &PrivateFsmState,
    (mode, min_score, min_distinct_domains, now): (&str, u32, usize, Option<u64>),
    cands: &[ForkCandidate<'_>],
    muted: &HashSet<&str>,
) -> Option<(VerifiedForkTarget, usize)> {
    if st.fsm_state != "PAUSED"
        || mode != "auto_follow_quorum"
        || min_score == 0
        || min_distinct_domains == 0
    {
        return None;
    }
    let mut elig = Vec::new();
    for c in cands {
        let Ok(vt) = verify_fork_target(st, c, now) else {
            continue;
        };
        if let Some((sc, dcnt)) = score_fork_endorsements(&vt, c, muted) {
            if sc >= min_score && dcnt >= min_distinct_domains {
                let cr = gu(c.fork_record, "created_at").unwrap_or(0);
                elig.push((
                    sc,
                    cr,
                    gs(c.fork_record, "timestamp_id").unwrap_or(""),
                    vt,
                    dcnt,
                ));
            }
        }
    }
    elig.sort_by(|(s1, cr1, tid1, vt1, _), (s2, cr2, tid2, vt2, _)| {
        (Reverse(*s1), *cr1, *tid1, vt1.fork_uri()).cmp(&(
            Reverse(*s2),
            *cr2,
            *tid2,
            vt2.fork_uri(),
        ))
    });
    elig.into_iter().next().map(|(_, _, _, vt, d)| (vt, d))
}

pub fn select_auto_fork_candidate(
    st: &PrivateFsmState,
    (mode, min_score, now): (&str, u32, Option<u64>),
    cands: &[ForkCandidate<'_>],
    muted: &HashSet<&str>,
) -> Option<VerifiedForkTarget> {
    select_auto_fork_candidate_with_domains(st, (mode, min_score, 2, now), cands, muted)
        .map(|(vt, _)| vt)
}

#[derive(Debug, Clone)]
pub struct FsmConfig {
    pub checkpoint_cadence_sec: u64,
    pub max_manifest_staleness_sec: u64,
    pub grace_sec: u64,
    pub min_mirrors_k: u32,
    pub min_wot_attestations_m: u32,
    pub allowance_end_after_pause_sec: u64,
    pub auto_fork_quorum: bool,
}
impl Default for FsmConfig {
    fn default() -> Self {
        Self {
            checkpoint_cadence_sec: 1_200,
            max_manifest_staleness_sec: 3_600,
            grace_sec: 600,
            min_mirrors_k: 3,
            min_wot_attestations_m: 2,
            allowance_end_after_pause_sec: 86_400,
            auto_fork_quorum: false,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerifiedCheckpointKind {
    CurrentOnly,
    NextFromParent,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedCheckpointProgress {
    kind: VerifiedCheckpointKind,
    project_uri: String,
    experiment_uri: String,
    parent_checkpoint_uri: Option<String>,
    parent_checkpoint_blake3: Option<String>,
    checkpoint_seq: u64,
    global_step: u64,
    checkpoint_uri: String,
    checkpoint_blake3: String,
    bundle_merkle_blake3: String,
}
impl VerifiedCheckpointProgress {
    pub fn verify_next(
        raw: &[u8],
        uri: Option<&str>,
        state: &PrivateFsmState,
        (proj, exp, parent_ckpt): (&Jv, &Jv, &Jv),
        history: &CheckpointHistoryIndex,
        now: Option<u64>,
        sbom: Option<&[&str]>,
    ) -> Res<Self> {
        state.validate()?;
        let ce = |e: ck_core::crypto::CryptoError| Crypto(e.0);
        let _ = vsig(proj, None, now).map_err(ce)?;
        let _ = vsig(exp, None, now).map_err(ce)?;
        chk!(
            bound_p(exp, proj, now).is_some(),
            Schema("exp lineage".into())
        );
        let parent_b3 = vsig(parent_ckpt, None, now).map_err(ce)?;
        let p_ok = ruri(proj).as_deref() == Some(state.project_uri.as_str())
            && ruri(exp).as_deref() == Some(state.experiment_uri.as_str())
            && ruri(parent_ckpt).as_deref() == Some(state.last_verified_checkpoint_uri.as_str())
            && parent_b3 == state.last_verified_checkpoint_blake3
            && gs(parent_ckpt, "bundle_merkle_blake3")
                == Some(state.last_verified_bundle_merkle_blake3.as_str())
            && gu(parent_ckpt, "checkpoint_seq") == Some(state.local_checkpoint_seq)
            && gu(parent_ckpt, "global_step") == Some(state.local_step);
        chk!(p_ok, Schema("parent anchor mismatch".into()));
        let outcome = ingest_authorized_record(
            raw,
            uri,
            (proj, Some(exp), Some(parent_ckpt)),
            history,
            (state.local_checkpoint_seq, state.local_step, now),
            sbom,
        );
        let (checkpoint_blake3, checkpoint_seq, global_step) = match outcome {
            IngestOutcome::AcceptedAuthorized {
                record_blake3,
                checkpoint_seq: Some(q),
                global_step: Some(t),
            } => (record_blake3, q, t),
            IngestOutcome::AuthorizedHardViolation {
                evidence_blake3,
                reason,
            } => {
                return Err(AuthorizedHardViolation {
                    evidence_blake3,
                    reason,
                });
            }
            IngestOutcome::DroppedUnauthorized(reason) => {
                return Err(Crypto(format!("unauthorized checkpoint: {reason}")));
            }
            _ => return Err(Schema("not a checkpoint".into())),
        };
        let rec = parse_strict_ijson_safe(raw).map_err(|e| Schema(e.0))?;
        let checkpoint_uri = ruri(&rec).ok_or(Schema("checkpoint uri".into()))?;
        let bundle_merkle_blake3 = gs(&rec, "bundle_merkle_blake3")
            .ok_or(Schema("bundle_merkle_blake3".into()))?
            .to_owned();
        let next_seq = state
            .local_checkpoint_seq
            .checked_add(1)
            .ok_or(RollbackDetected("checkpoint_seq overflow".into()))?;
        let par_u = gs(&rec, "parent_checkpoint_uri");
        let par_b = gs(&rec, "parent_checkpoint_blake3");
        let contiguous = checkpoint_seq == next_seq
            && global_step > state.local_step
            && gs(&rec, "project_uri") == Some(state.project_uri.as_str())
            && gs(&rec, "experiment_uri") == Some(state.experiment_uri.as_str())
            && par_u == Some(state.last_verified_checkpoint_uri.as_str())
            && par_b == Some(state.last_verified_checkpoint_blake3.as_str());
        chk!(
            contiguous,
            RollbackDetected("non-contiguous or cross-lineage checkpoint".into())
        );
        Ok(Self {
            kind: VerifiedCheckpointKind::NextFromParent,
            project_uri: state.project_uri.clone(),
            experiment_uri: state.experiment_uri.clone(),
            parent_checkpoint_uri: Some(state.last_verified_checkpoint_uri.clone()),
            parent_checkpoint_blake3: Some(state.last_verified_checkpoint_blake3.clone()),
            checkpoint_seq,
            global_step,
            checkpoint_uri,
            checkpoint_blake3,
            bundle_merkle_blake3,
        })
    }
    pub fn verify_current(
        raw: &[u8],
        uri: Option<&str>,
        state: &PrivateFsmState,
        (proj, exp): (&Jv, &Jv),
        now: Option<u64>,
        sbom: Option<&[&str]>,
    ) -> Res<Self> {
        state.validate()?;
        let ce = |e: ck_core::crypto::CryptoError| Crypto(e.0);
        let _ = vsig(proj, None, now).map_err(ce)?;
        let _ = vsig(exp, None, now).map_err(ce)?;
        chk!(
            bound_p(exp, proj, now).is_some(),
            Schema("exp lineage".into())
        );
        let rec = parse_strict_ijson_safe(raw).map_err(|e| Schema(e.0))?;
        let b3 = vsig(&rec, uri, now).map_err(ce)?;
        chk!(
            gs(&rec, "schema_version") == Some("common-knowledge.checkpoint.v1")
                && auth_ckpt(&rec, proj, Some(exp), now).is_some(),
            Crypto("unauthorized current checkpoint".into())
        );
        stage2_validate_authorized_content(&rec, sbom).map_err(Schema)?;
        let ok = ruri(proj).as_deref() == Some(state.project_uri.as_str())
            && ruri(exp).as_deref() == Some(state.experiment_uri.as_str())
            && ruri(&rec).as_deref() == Some(state.last_verified_checkpoint_uri.as_str())
            && b3 == state.last_verified_checkpoint_blake3
            && gs(&rec, "bundle_merkle_blake3")
                == Some(state.last_verified_bundle_merkle_blake3.as_str())
            && gu(&rec, "checkpoint_seq") == Some(state.local_checkpoint_seq)
            && gu(&rec, "global_step") == Some(state.local_step);
        chk!(ok, RollbackDetected("current checkpoint mismatch".into()));
        Ok(Self {
            kind: VerifiedCheckpointKind::CurrentOnly,
            project_uri: state.project_uri.clone(),
            experiment_uri: state.experiment_uri.clone(),
            parent_checkpoint_uri: None,
            parent_checkpoint_blake3: None,
            checkpoint_seq: state.local_checkpoint_seq,
            global_step: state.local_step,
            checkpoint_uri: state.last_verified_checkpoint_uri.clone(),
            checkpoint_blake3: b3,
            bundle_merkle_blake3: state.last_verified_bundle_merkle_blake3.clone(),
        })
    }
    pub fn checkpoint_seq(&self) -> u64 {
        self.checkpoint_seq
    }
    pub fn global_step(&self) -> u64 {
        self.global_step
    }
    pub fn checkpoint_uri(&self) -> &str {
        &self.checkpoint_uri
    }
    pub fn checkpoint_blake3(&self) -> &str {
        &self.checkpoint_blake3
    }
    pub fn bundle_merkle_blake3(&self) -> &str {
        &self.bundle_merkle_blake3
    }
}

fn validate_checkpoint_progress(
    cur: &PrivateFsmState,
    cp: &VerifiedCheckpointProgress,
) -> Res<bool> {
    let uri_ok = puri(&cp.checkpoint_uri)
        .is_ok_and(|(_, p)| p.schema_version == "common-knowledge.checkpoint.v1");
    chk!(
        uri_ok
            && hex_s(&cp.checkpoint_blake3, 64, 64)
            && hex_s(&cp.bundle_merkle_blake3, 64, 64)
            && cp.project_uri == cur.project_uri
            && cp.experiment_uri == cur.experiment_uri,
        Schema("verified_checkpoint".into())
    );
    if cp.checkpoint_seq == cur.local_checkpoint_seq
        && cp.global_step == cur.local_step
        && cp.checkpoint_uri == cur.last_verified_checkpoint_uri
        && cp.checkpoint_blake3 == cur.last_verified_checkpoint_blake3
        && cp.bundle_merkle_blake3 == cur.last_verified_bundle_merkle_blake3
    {
        return Ok(false);
    }
    chk!(
        cp.kind == VerifiedCheckpointKind::NextFromParent,
        RollbackDetected("current-only checkpoint proof cannot advance FSM state".into())
    );
    let next_seq = cur
        .local_checkpoint_seq
        .checked_add(1)
        .ok_or(RollbackDetected("checkpoint_seq overflow".into()))?;
    if cp.checkpoint_seq == next_seq
        && cp.global_step > cur.local_step
        && cp.parent_checkpoint_uri.as_deref() == Some(cur.last_verified_checkpoint_uri.as_str())
        && cp.parent_checkpoint_blake3.as_deref()
            == Some(cur.last_verified_checkpoint_blake3.as_str())
    {
        return Ok(true);
    }
    Err(RollbackDetected(
        "checkpoint progression rollback, gap, or parent mismatch".into(),
    ))
}

#[derive(Debug, Clone, Default)]
pub struct TickInputs {
    pub now_unix_ms: u64,
    pub elapsed_since_last_tick_ms: u64,
    pub offline: bool,
    pub latest_checkpoint_created_at_sec: Option<u64>,
    pub latest_checkpoint_step: u64,
    pub verified_checkpoint: Option<VerifiedCheckpointProgress>,
    pub license_clean: bool,
    pub format_safe: bool,
    pub independent_mirrors: u32,
    pub wot_attestations: u32,
    pub unrefuted_hard_fail: bool,
    pub authorized_hard_violation_blake3: Option<String>,
    pub operator_approved_fork: Option<VerifiedForkTarget>,
    pub auto_fork_ready: Option<VerifiedForkTarget>,
}

fn state_implies_allowance_ended(s: &PrivateFsmState) -> bool {
    s.fsm_state == "FORKED"
        || s.allowance_end_deadline_unix_ms
            .is_some_and(|dl| s.fsm_state != "PAUSED" || (s.updated_at / 1_000) >= dl)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WalIdentity {
    dir_dev_ino: (u64, u64),
    file_name: Vec<u8>,
}

fn sanitize_actions_for_state(act: FsmActions, st: &PrivateFsmState, eff_ae: bool) -> FsmActions {
    use ComputeAction::*;
    use PaykitAction::*;
    use SeedingAction::*;
    match st.fsm_state.as_str() {
        "FORKED" => (SwitchToFork, EmitAllowanceEnd, SeedExitAndFork),
        "PAUSED" => (
            Halt,
            if eff_ae { EmitAllowanceEnd } else { Suspend },
            SeedVerified,
        ),
        "WARNING" => (
            if act.0 == Halt {
                Halt
            } else {
                FinishStepHaltPublish
            },
            if eff_ae { EmitAllowanceEnd } else { Defer },
            SeedVerified,
        ),
        _ => (
            act.0,
            if eff_ae { EmitAllowanceEnd } else { act.1 },
            SeedVerified,
        ),
    }
}

#[derive(Debug, Clone)]
pub struct CredibleExitFsm {
    pub state: PrivateFsmState,
    pub cfg: FsmConfig,
    allowance_ended: bool,
    wal_id: Option<WalIdentity>,
}
impl CredibleExitFsm {
    pub fn new(state: PrivateFsmState, cfg: FsmConfig) -> Res<Self> {
        state.validate()?;
        let allowance_ended = state_implies_allowance_ended(&state);
        Ok(Self {
            state,
            cfg,
            allowance_ended,
            wal_id: None,
        })
    }
    fn open_and_check_wal_binding(
        &self,
        wal: &LocalStateWal,
    ) -> Res<(VerifiedDir, CString, WalIdentity)> {
        match self.wal_id {
            None => wal.open_verified(true),
            Some(ref bound) => match wal.open_verified_existing()? {
                Some((dir, name, id)) => {
                    chk!(
                        *bound == id,
                        RollbackDetected("FSM bound to a different WAL".into())
                    );
                    Ok((dir, name, id))
                }
                None => Err(RollbackDetected("FSM bound to a different WAL".into())),
            },
        }
    }
    pub fn from_anchor(anchor: WalAnchor, wal: &LocalStateWal, cfg: FsmConfig) -> Res<Self> {
        LocalStateWal::verify_anchor(&anchor)?;
        let (dir, name, wid) = wal.open_verified(false)?;
        let _lk = acquire_dir_lock(&dir, &name)?;
        let tip = LocalStateWal::load_in_dir(&dir, &name)?;
        chk!(
            tip.as_ref() == Some(&anchor),
            RollbackDetected("anchor does not match live WAL tip".into())
        );
        let allowance_ended =
            anchor.allowance_ended || state_implies_allowance_ended(&anchor.state);
        Ok(Self {
            state: anchor.state,
            cfg,
            allowance_ended,
            wal_id: Some(wid),
        })
    }
    pub fn from_wal(wal: &LocalStateWal, cfg: FsmConfig) -> Res<Option<Self>> {
        let Some((dir, name, wid)) = wal.open_verified_existing()? else {
            return Ok(None);
        };
        let _lk = acquire_dir_lock(&dir, &name)?;
        let Some(anchor) = LocalStateWal::load_in_dir(&dir, &name)? else {
            return Ok(None);
        };
        let allowance_ended =
            anchor.allowance_ended || state_implies_allowance_ended(&anchor.state);
        Ok(Some(Self {
            state: anchor.state,
            cfg,
            allowance_ended,
            wal_id: Some(wid),
        }))
    }
    pub fn allowance_ended(&self) -> bool {
        self.allowance_ended
    }
    pub fn is_wal_backed(&self) -> bool {
        self.wal_id.is_some()
    }
    pub fn commit_to_wal(&mut self, wal: &LocalStateWal) -> Res<WalAnchor> {
        let (dir, name, wid) = self.open_and_check_wal_binding(wal)?;
        let anc = LocalStateWal::commit_with_allowance_in_dir(
            &dir,
            &name,
            &self.state,
            self.allowance_ended,
            self.wal_id.is_some(),
        )?;
        self.state = anc.state.clone();
        self.allowance_ended = anc.allowance_ended || state_implies_allowance_ended(&anc.state);
        self.wal_id = Some(wid);
        Ok(anc)
    }
    pub fn tick_and_commit(
        &mut self,
        inp: &TickInputs,
        wal: &LocalStateWal,
    ) -> Res<(FsmActions, WalAnchor)> {
        let (dir, name, wid) = self.open_and_check_wal_binding(wal)?;
        let mut next = self.clone();
        let act = next.tick(inp)?;
        let anc = LocalStateWal::commit_with_allowance_in_dir(
            &dir,
            &name,
            &next.state,
            next.allowance_ended,
            self.wal_id.is_some(),
        )?;
        let eff_ae = anc.allowance_ended || state_implies_allowance_ended(&anc.state);
        let safe_act = sanitize_actions_for_state(act, &anc.state, eff_ae);
        self.state = anc.state.clone();
        self.allowance_ended = eff_ae;
        self.wal_id = Some(wid);
        Ok((safe_act, anc))
    }
    pub fn reauthorize_allowance(
        &mut self,
        now_ms: u64,
        wal: Option<&LocalStateWal>,
    ) -> Res<Option<WalAnchor>> {
        self.state.validate()?;
        chk!(
            self.wal_id.is_none() || wal.is_some(),
            RollbackDetected("wal-backed FSM requires WAL for reauthorization".into())
        );
        let opened_wal = match wal {
            Some(w) => Some(self.open_and_check_wal_binding(w)?),
            None => None,
        };
        chk!(
            self.state.fsm_state == "HEALTHY" && !self.state.hard_violation_locked,
            RollbackDetected("cannot reauthorize allowance".into())
        );
        let prev = LocalStateWal::state_hash(&self.state)?;
        let mut next = self.state.clone();
        next.allowance_end_deadline_unix_ms = None;
        next.state_seq = next.state_seq.saturating_add(1);
        next.prev_state_blake3 = Some(prev);
        next.updated_at = now_ms.saturating_mul(1_000);
        next.validate()?;
        let anc = match opened_wal {
            Some((dir, name, wid)) => {
                let a = LocalStateWal::reauthorize_allowance_in_dir(
                    &dir,
                    &name,
                    &next,
                    self.wal_id.is_some(),
                )?;
                self.wal_id = Some(wid);
                Some(a)
            }
            None => None,
        };
        self.state = next;
        self.allowance_ended = false;
        Ok(anc)
    }
    pub fn effective_warning_deadline_ms(&self, now_ms: u64) -> Option<u64> {
        let cap = now_ms.saturating_add(self.cfg.grace_sec.saturating_mul(1_000));
        self.state.warning_deadline_unix_ms.map(|dl| dl.min(cap))
    }
    pub fn tick(&mut self, inp: &TickInputs) -> Res<FsmActions> {
        use ComputeAction::*;
        use PaykitAction::*;
        use SeedingAction::*;
        self.state.validate()?;
        let cur = self.state.fsm_state.clone();
        if cur == "FORKED" {
            self.allowance_ended = true;
            return Ok((SwitchToFork, EmitAllowanceEnd, SeedExitAndFork));
        }
        let prev = LocalStateWal::state_hash(&self.state)?;
        let (now, nsec, c) = (inp.now_unix_ms, inp.now_unix_ms / 1_000, &self.cfg);
        let p_hd = inp.authorized_hard_violation_blake3.is_some() || inp.unrefuted_hard_fail;
        let af = (cur == "PAUSED" && c.auto_fork_quorum).then_some(inp.auto_fork_ready.as_ref());
        let fk = inp.operator_approved_fork.as_ref().or_else(|| af.flatten());
        let can_advance_cp = !p_hd
            && !self.state.hard_violation_locked
            && fk.is_none()
            && !inp.offline
            && inp.license_clean
            && inp.format_safe;
        let cp_should_advance = match (&inp.verified_checkpoint, can_advance_cp) {
            (Some(cp), true) => Some(validate_checkpoint_progress(&self.state, cp)?),
            _ => None,
        };
        let observed_step = if cp_should_advance.is_some() {
            inp.verified_checkpoint
                .as_ref()
                .map_or(inp.latest_checkpoint_step, |cp| {
                    inp.latest_checkpoint_step.max(cp.global_step)
                })
        } else {
            inp.latest_checkpoint_step
        };
        let p_fr = inp.latest_checkpoint_created_at_sec.is_some_and(|ct| {
            let f = nsec <= ct.saturating_add(c.max_manifest_staleness_sec);
            f && ct <= nsec.saturating_add(MAX_CLOCK_FUTURE_SKEW_SEC)
                && observed_step >= self.state.local_step
        });
        let qk = inp.independent_mirrors >= c.min_mirrors_k
            && inp.wot_attestations >= c.min_wot_attestations_m;
        let p_all = p_fr && inp.license_clean && inp.format_safe && !p_hd && qk;
        let stab = (c.checkpoint_cadence_sec / 4).clamp(60, 300) * 1_000;
        let eff_dl = self.effective_warning_deadline_ms(now);
        let gr_ms = c.grace_sec.saturating_mul(1_000);
        let ae_ms = c.allowance_end_after_pause_sec.saturating_mul(1_000);
        let s = &mut self.state;
        s.local_connectivity = if inp.offline { "OFFLINE" } else { "ONLINE" }.into();
        if cur == "PAUSED" && s.hard_violation_locked && s.allowance_end_deadline_unix_ms.is_none()
        {
            s.allowance_end_deadline_unix_ms = Some(now.saturating_add(EMERGENCY_ALLOWANCE_END_MS));
        }
        let ae_due = s.allowance_end_deadline_unix_ms.is_some_and(|d| now >= d);
        self.allowance_ended |= cur == "PAUSED" && ae_due;
        let pe = |e| if e { EmitAllowanceEnd } else { Suspend };
        let act = if p_hd {
            (s.fsm_state, s.hard_violation_locked) = ("PAUSED".into(), true);
            let ev = inp
                .authorized_hard_violation_blake3
                .as_ref()
                .or(s.hard_violation_evidence_blake3.as_ref());
            let fb = ev.unwrap_or(&s.last_verified_checkpoint_blake3);
            s.hard_violation_evidence_blake3 = Some(fb.clone());
            (s.warning_deadline_unix_ms, s.healthy_since_unix_ms) = (None, None);
            s.pause_started_unix_ms.get_or_insert(now);
            let em = now.saturating_add(EMERGENCY_ALLOWANCE_END_MS);
            let dl = s.allowance_end_deadline_unix_ms.map_or(em, |o| o.min(em));
            s.allowance_end_deadline_unix_ms = Some(dl);
            self.allowance_ended |= now >= dl;
            (Halt, pe(self.allowance_ended), SeedVerified)
        } else if let Some(vt) = fk {
            puri(&vt.fork_uri).map_err(|e| Schema(e.0))?;
            (self.allowance_ended, s.fsm_state) = (true, "FORKED".into());
            s.fork_target_uri = Some(vt.fork_uri.clone());
            (s.warning_deadline_unix_ms, s.healthy_since_unix_ms) = (None, None);
            (SwitchToFork, EmitAllowanceEnd, SeedExitAndFork)
        } else if inp.offline {
            let dt = inp.elapsed_since_last_tick_ms;
            s.warning_deadline_unix_ms = s.warning_deadline_unix_ms.map(|v| v.saturating_add(dt));
            s.healthy_since_unix_ms = s.healthy_since_unix_ms.map(|v| v.saturating_add(dt));
            let p = if cur == "PAUSED" {
                (Halt, pe(self.allowance_ended))
            } else {
                (FinishStepHaltPublish, Defer)
            };
            (p.0, p.1, SeedVerified)
        } else {
            if cp_should_advance == Some(true) {
                if let Some(cp) = &inp.verified_checkpoint {
                    s.local_checkpoint_seq = cp.checkpoint_seq;
                    s.local_step = cp.global_step;
                    s.last_verified_checkpoint_uri = cp.checkpoint_uri.clone();
                    s.last_verified_checkpoint_blake3 = cp.checkpoint_blake3.clone();
                    s.last_verified_bundle_merkle_blake3 = cp.bundle_merkle_blake3.clone();
                }
            }
            if p_all && !s.hard_violation_locked {
                s.healthy_since_unix_ms.get_or_insert(now);
            } else {
                s.healthy_since_unix_ms = None;
            }
            let p_st = s
                .healthy_since_unix_ms
                .is_some_and(|h| now.saturating_sub(h) >= stab);
            let ok_p = if self.allowance_ended {
                EmitAllowanceEnd
            } else {
                ExecuteWithinBounds
            };
            match cur.as_str() {
                "HEALTHY" if p_all => (Continue, ok_p, SeedVerified),
                "HEALTHY" => {
                    s.fsm_state = "WARNING".into();
                    s.warning_deadline_unix_ms = Some(now.saturating_add(gr_ms));
                    (FinishStepHaltPublish, Defer, SeedVerified)
                }
                "WARNING" if now >= eff_dl.unwrap_or(now) => {
                    (s.fsm_state, s.warning_deadline_unix_ms) = ("PAUSED".into(), None);
                    s.pause_started_unix_ms = Some(now);
                    let dl = *s
                        .allowance_end_deadline_unix_ms
                        .get_or_insert(now.saturating_add(ae_ms));
                    self.allowance_ended |= now >= dl;
                    (Halt, pe(self.allowance_ended), SeedVerified)
                }
                "WARNING" if p_st => {
                    (s.fsm_state, s.warning_deadline_unix_ms) = ("HEALTHY".into(), None);
                    (Continue, ok_p, SeedVerified)
                }
                "WARNING" => {
                    s.warning_deadline_unix_ms = eff_dl;
                    (FinishStepHaltPublish, Defer, SeedVerified)
                }
                "PAUSED" if !s.hard_violation_locked && p_st => {
                    (s.fsm_state, s.pause_started_unix_ms) = ("HEALTHY".into(), None);
                    if self.allowance_ended {
                        s.allowance_end_deadline_unix_ms.get_or_insert(now);
                    } else {
                        s.allowance_end_deadline_unix_ms = None;
                    }
                    (Continue, ok_p, SeedVerified)
                }
                _ => (Halt, pe(self.allowance_ended), SeedVerified),
            }
        };
        s.state_seq = s.state_seq.saturating_add(1);
        s.prev_state_blake3 = Some(prev);
        s.updated_at = now.saturating_mul(1_000);
        s.validate()?;
        Ok(act)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WalAnchor {
    state: PrivateFsmState,
    state_blake3: String,
    allowance_ended: bool,
    anchor_blake3: String,
}
impl WalAnchor {
    pub fn state(&self) -> &PrivateFsmState {
        &self.state
    }
    pub fn state_blake3(&self) -> &str {
        &self.state_blake3
    }
    pub fn allowance_ended(&self) -> bool {
        self.allowance_ended
    }
    pub fn anchor_blake3(&self) -> &str {
        &self.anchor_blake3
    }
}
pub struct LocalStateWal(pub PathBuf);
impl LocalStateWal {
    fn open_verified(&self, create_missing: bool) -> Res<(VerifiedDir, CString, WalIdentity)> {
        let (dir, name) = VerifiedDir::open_parent_and_name(&self.0, create_missing)
            .map_err(|e| Io(e.to_string()))?;
        let wid = WalIdentity {
            dir_dev_ino: dir.dev_ino().map_err(|e| Io(e.to_string()))?,
            file_name: name.as_bytes().to_vec(),
        };
        Ok((dir, name, wid))
    }
    fn open_verified_existing(&self) -> Res<Option<(VerifiedDir, CString, WalIdentity)>> {
        match VerifiedDir::open_parent_and_name(&self.0, false) {
            Ok((dir, name)) => {
                let wid = WalIdentity {
                    dir_dev_ino: dir.dev_ino().map_err(|e| Io(e.to_string()))?,
                    file_name: name.as_bytes().to_vec(),
                };
                Ok(Some((dir, name, wid)))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(Io(e.to_string())),
        }
    }
    fn state_hash(c: &PrivateFsmState) -> Res<String> {
        let jv = parse_strict_ijson(&serde_json::to_vec(c).unwrap()).map_err(|e| Schema(e.0))?;
        rec_b3(&jv).map_err(|e| Schema(e.0))
    }
    fn anchor_hash(state_blake3: &str, allowance_ended: bool) -> String {
        let mut h = blake3::Hasher::new();
        h.update(b"ck-wal-anchor-v1\0");
        h.update(state_blake3.as_bytes());
        h.update(&[0u8, u8::from(allowance_ended)]);
        h.finalize().to_hex().to_string()
    }
    fn check_tip(an: &WalAnchor, c: &PrivateFsmState, cb3: &str) -> Res<()> {
        let a = &an.state;
        let pm = c.prev_state_blake3.as_deref() == Some(an.state_blake3.as_str());
        let gap = c.state_seq > a.state_seq && (c.state_seq != a.state_seq + 1 || !pm);
        let fk = a.fsm_state == "FORKED"
            && (c.fsm_state != "FORKED" || c.fork_target_uri != a.fork_target_uri);
        let ctx = c.project_uri == a.project_uri && c.experiment_uri == a.experiment_uri;
        let eq =
            c.state_seq > a.state_seq || (c.state_seq == a.state_seq && cb3 == an.state_blake3);
        let ok = ctx && eq && !gap && !fk && (!a.hard_violation_locked || c.hard_violation_locked);
        chk!(ok, RollbackDetected("WAL rollback".into()));
        Ok(())
    }
    pub fn verify_anchor(a: &WalAnchor) -> Res<()> {
        a.state.validate()?;
        chk!(
            Self::state_hash(&a.state)? == a.state_blake3,
            RollbackDetected("WAL digest mismatch".into())
        );
        chk!(
            Self::anchor_hash(&a.state_blake3, a.allowance_ended) == a.anchor_blake3,
            RollbackDetected("WAL anchor digest mismatch".into())
        );
        Ok(())
    }
    fn load_in_dir(dir: &VerifiedDir, name: &CStr) -> Res<Option<WalAnchor>> {
        let Some(raw) = dir
            .read_file_bounded_nofollow_optional(name, MAX_STATE_FILE_BYTES)
            .map_err(|e| Io(e.to_string()))?
        else {
            return Ok(None);
        };
        let a: WalAnchor =
            serde_json::from_slice(&raw).map_err(|e| RollbackDetected(e.to_string()))?;
        Self::verify_anchor(&a)?;
        Ok(Some(a))
    }
    pub fn load(&self) -> Res<Option<WalAnchor>> {
        let (dir, name) = match VerifiedDir::open_parent_and_name(&self.0, false) {
            Ok(v) => v,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Io(e.to_string())),
        };
        Self::load_in_dir(&dir, &name)
    }
    pub fn verify_no_rollback(&self, c: &PrivateFsmState) -> Res<String> {
        c.validate()?;
        let cb3 = Self::state_hash(c)?;
        if let Some(an) = self.load()? {
            Self::check_tip(&an, c, &cb3)?;
        }
        Ok(cb3)
    }
    pub fn commit(&self, st: &PrivateFsmState) -> Res<WalAnchor> {
        self.commit_with_allowance(st, state_implies_allowance_ended(st))
    }
    pub fn commit_with_allowance(
        &self,
        st: &PrivateFsmState,
        allowance_ended: bool,
    ) -> Res<WalAnchor> {
        let (dir, name, _) = self.open_verified(true)?;
        Self::commit_with_allowance_in_dir(&dir, &name, st, allowance_ended, false)
    }
    fn commit_with_allowance_in_dir(
        dir: &VerifiedDir,
        name: &CStr,
        st: &PrivateFsmState,
        allowance_ended: bool,
        require_existing: bool,
    ) -> Res<WalAnchor> {
        let _lk = acquire_dir_lock(dir, name)?;
        st.validate()?;
        let (st_b3, cur) = (Self::state_hash(st)?, Self::load_in_dir(dir, name)?);
        chk!(
            !require_existing || cur.is_some(),
            RollbackDetected("bound WAL file missing".into())
        );
        let prev_ae = cur.as_ref().is_some_and(|a| a.allowance_ended);
        let mut eff = st.clone();
        if let Some(ref an) = cur {
            let a = &an.state;
            let ctx = st.project_uri == a.project_uri && st.experiment_uri == a.experiment_uri;
            chk!(
                ctx && st.project_slug == a.project_slug,
                RollbackDetected("WAL cross".into())
            );
            if st.state_seq == a.state_seq && st_b3 == an.state_blake3 {
                let merged_ae =
                    an.allowance_ended || allowance_ended || state_implies_allowance_ended(st);
                if merged_ae == an.allowance_ended {
                    return Ok(an.clone());
                }
                let anc = WalAnchor {
                    state: an.state.clone(),
                    state_blake3: an.state_blake3.clone(),
                    allowance_ended: merged_ae,
                    anchor_blake3: Self::anchor_hash(&an.state_blake3, merged_ae),
                };
                let bytes = serde_json::to_vec(&anc).map_err(|e| Io(e.to_string()))?;
                atomic_write_in_dir(dir, name, &bytes)?;
                return Ok(anc);
            }
            let same = st.state_seq == a.state_seq && st.prev_state_blake3 == a.prev_state_blake3;
            let hv_l = st.hard_violation_locked && !a.hard_violation_locked;
            let fk_l = st.fsm_state == "FORKED" && a.fsm_state != "FORKED";
            let late =
                st.state_seq <= a.state_seq && (hv_l || fk_l) && st.prev_state_blake3.is_some();
            if same || late {
                let mut m = merge_peer_states(a, st)?;
                let seq = a
                    .state_seq
                    .checked_add(1)
                    .ok_or(RollbackDetected("seq".into()))?;
                (m.device_id, m.state_seq) = (a.device_id.clone(), seq);
                m.prev_state_blake3 = Some(an.state_blake3.clone());
                m.updated_at = a.updated_at.max(st.updated_at);
                if a.fsm_state == "FORKED" {
                    (m.fsm_state, m.fork_target_uri) = ("FORKED".into(), a.fork_target_uri.clone());
                    (m.warning_deadline_unix_ms, m.healthy_since_unix_ms) = (None, None);
                }
                eff = m;
            }
        }
        eff.validate()?;
        let state_blake3 = Self::state_hash(&eff)?;
        if let Some(ref an) = cur {
            Self::check_tip(an, &eff, &state_blake3)?;
        }
        let eff_ae = prev_ae || allowance_ended || state_implies_allowance_ended(&eff);
        let anchor_blake3 = Self::anchor_hash(&state_blake3, eff_ae);
        let anc = WalAnchor {
            state: eff,
            state_blake3,
            allowance_ended: eff_ae,
            anchor_blake3,
        };
        let bytes = serde_json::to_vec(&anc).map_err(|e| Io(e.to_string()))?;
        atomic_write_in_dir(dir, name, &bytes)?;
        Ok(anc)
    }
    pub fn reauthorize_allowance(&self, st: &PrivateFsmState) -> Res<WalAnchor> {
        let (dir, name, _) = self.open_verified(true)?;
        Self::reauthorize_allowance_in_dir(&dir, &name, st, false)
    }
    fn reauthorize_allowance_in_dir(
        dir: &VerifiedDir,
        name: &CStr,
        st: &PrivateFsmState,
        require_existing: bool,
    ) -> Res<WalAnchor> {
        let _lk = acquire_dir_lock(dir, name)?;
        st.validate()?;
        chk!(
            st.fsm_state == "HEALTHY"
                && !st.hard_violation_locked
                && st.allowance_end_deadline_unix_ms.is_none(),
            RollbackDetected("cannot reauthorize allowance".into())
        );
        let (state_blake3, cur) = (Self::state_hash(st)?, Self::load_in_dir(dir, name)?);
        chk!(
            !require_existing || cur.is_some(),
            RollbackDetected("bound WAL file missing".into())
        );
        if let Some(ref an) = cur {
            Self::check_tip(an, st, &state_blake3)?;
        }
        let anchor_blake3 = Self::anchor_hash(&state_blake3, false);
        let anc = WalAnchor {
            state: st.clone(),
            state_blake3,
            allowance_ended: false,
            anchor_blake3,
        };
        let bytes = serde_json::to_vec(&anc).map_err(|e| Io(e.to_string()))?;
        atomic_write_in_dir(dir, name, &bytes)?;
        Ok(anc)
    }
}

pub fn merge_peer_states(a: &PrivateFsmState, b: &PrivateFsmState) -> Res<PrivateFsmState> {
    fn ms<T: Ord + Clone>(a: &Option<T>, b: &Option<T>) -> Option<T> {
        match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y).clone()),
            _ => a.clone().or_else(|| b.clone()),
        }
    }
    fn tk(s: &PrivateFsmState) -> (u64, u64, &str, &str, &str) {
        let u = s.last_verified_checkpoint_uri.as_str();
        let c = s.last_verified_checkpoint_blake3.as_str();
        let m = s.last_verified_bundle_merkle_blake3.as_str();
        (s.local_checkpoint_seq, s.local_step, u, c, m)
    }
    fn mk(s: &PrivateFsmState) -> (u64, u64, Option<&str>, &str) {
        let p = s.prev_state_blake3.as_deref();
        (s.state_seq, s.updated_at, p, &s.local_connectivity)
    }
    fn sk(s: &PrivateFsmState) -> (u64, usize, Reverse<u64>, Option<u64>) {
        let st = ["HEALTHY", "WARNING", "PAUSED"];
        let r = st.iter().position(|&x| x == s.fsm_state).unwrap_or(0);
        let w = Reverse(s.warning_deadline_unix_ms.unwrap_or(u64::MAX));
        (s.local_checkpoint_seq, r, w, s.healthy_since_unix_ms)
    }
    a.validate()?;
    b.validate()?;
    let ok = a.project_uri == b.project_uri && a.experiment_uri == b.experiment_uri;
    chk!(
        ok && a.project_slug == b.project_slug,
        Schema("cross".into())
    );
    let mut out = if tk(b) > tk(a) { b } else { a }.clone();
    let meta = if mk(b) > mk(a) { b } else { a };
    let stat = if sk(b) > sk(a) { b } else { a };
    let locked = a.hard_violation_locked || b.hard_violation_locked;
    let a_fork = (a.fsm_state == "FORKED")
        .then(|| a.fork_target_uri.clone())
        .flatten();
    let b_fork = (b.fsm_state == "FORKED")
        .then(|| b.fork_target_uri.clone())
        .flatten();
    let merged_fork = ms(&a_fork, &b_fork);
    out.device_id = a.device_id.clone().min(b.device_id.clone());
    (out.state_seq, out.updated_at) = (meta.state_seq, meta.updated_at);
    out.prev_state_blake3 = meta.prev_state_blake3.clone();
    out.local_connectivity = meta.local_connectivity.clone();
    out.hard_violation_locked = locked;
    let ev = &a.hard_violation_evidence_blake3;
    let ad = &a.allowance_end_deadline_unix_ms;
    out.hard_violation_evidence_blake3 = ms(ev, &b.hard_violation_evidence_blake3);
    out.pause_started_unix_ms = ms(&a.pause_started_unix_ms, &b.pause_started_unix_ms);
    out.allowance_end_deadline_unix_ms = ms(ad, &b.allowance_end_deadline_unix_ms);
    out.nonce_write_counter = a.nonce_write_counter.max(b.nonce_write_counter);
    (out.warning_deadline_unix_ms, out.healthy_since_unix_ms) = (None, None);
    out.fork_target_uri = None;
    // FORKED is strictly sticky for the parent subscription and dominates regardless of local_checkpoint_seq.
    if let Some(furi) = merged_fork {
        (out.fsm_state, out.fork_target_uri) = ("FORKED".into(), Some(furi));
    } else if locked {
        out.fsm_state = "PAUSED".into();
    } else {
        out.fsm_state = stat.fsm_state.clone();
        out.warning_deadline_unix_ms = stat.warning_deadline_unix_ms;
        out.healthy_since_unix_ms = stat.healthy_since_unix_ms;
    }
    out.validate()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ck_core::crypto::z32_encode;
    use ed25519_dalek::{Signer as _, SigningKey};

    fn build_test_pkarr_proof(
        sk: &SigningKey,
        target: &str,
        rtype: u16,
    ) -> SignedPkarrHomeserverProof {
        let author = z32_encode(&sk.verifying_key().to_bytes());
        let mut pkt = vec![0u8, 0, 0x84, 0, 0, 0, 0, 1, 0, 0, 0, 0];
        let push_name = |name: &str, out: &mut Vec<u8>| {
            for lbl in name.trim_end_matches('.').split('.') {
                out.push(lbl.len() as u8);
                out.extend_from_slice(lbl.as_bytes());
            }
            out.push(0);
        };
        push_name(&format!("_pubky.{author}"), &mut pkt);
        pkt.extend_from_slice(&rtype.to_be_bytes());
        pkt.extend_from_slice(&1u16.to_be_bytes());
        pkt.extend_from_slice(&3600u32.to_be_bytes());
        let mut rdata = vec![0u8, 0];
        push_name(target, &mut rdata);
        pkt.extend_from_slice(&(rdata.len() as u16).to_be_bytes());
        pkt.extend_from_slice(&rdata);
        let seq_us = 1_797_773_400_000_000u64;
        let pre = [
            format!("3:seqi{seq_us}e1:v{}:", pkt.len()).as_bytes(),
            pkt.as_slice(),
        ]
        .concat();
        let sig = sk.sign(&pre).to_bytes();
        SignedPkarrHomeserverProof {
            seq_us,
            dns_packet: pkt,
            sig,
        }
    }

    #[test]
    fn homeserver_domain_accepts_dotted_dns_and_z32_pubky_keys() {
        let hs_sk = SigningKey::from_bytes(&[0x42; 32]);
        let hs_z32 = z32_encode(&hs_sk.verifying_key().to_bytes());
        let author_sk = SigningKey::from_bytes(&[0x43; 32]);
        let author_z32 = z32_encode(&author_sk.verifying_key().to_bytes());

        assert!(is_valid_homeserver_domain("hs1.example.org"));
        assert!(is_valid_homeserver_domain("a-1.b-2.pubky.app"));
        assert!(is_valid_homeserver_domain(&hs_z32));

        assert!(!is_valid_homeserver_domain(""));
        assert!(!is_valid_homeserver_domain("localhost"));
        assert!(!is_valid_homeserver_domain(" hs1.example.org"));
        assert!(!is_valid_homeserver_domain("hs1.example.org "));
        assert!(!is_valid_homeserver_domain(&format!(" {hs_z32}")));
        assert!(!is_valid_homeserver_domain(&format!("{hs_z32}\n")));
        assert!(!is_valid_homeserver_domain(".leading.org"));
        assert!(!is_valid_homeserver_domain("trailing.org."));
        assert!(!is_valid_homeserver_domain(&hs_z32.to_ascii_uppercase()));
        assert!(!is_valid_homeserver_domain(&format!("{}a", &hs_z32[..51])));
        assert!(!is_valid_homeserver_domain(&format!("0{}", &hs_z32[1..])));

        // Signed PKARR packets with dotted DNS and bare 52-char z-base-32 (HTTPS & SVCB) both verify.
        let dns_proof = build_test_pkarr_proof(&author_sk, "hs1.example.org", 65);
        assert_eq!(
            verify_pkarr_homeserver_domain(&author_z32, &dns_proof).unwrap(),
            "hs1.example.org"
        );
        let z32_https = build_test_pkarr_proof(&author_sk, &hs_z32, 65);
        assert_eq!(
            verify_pkarr_homeserver_domain(&author_z32, &z32_https).unwrap(),
            hs_z32
        );
        let z32_svcb = build_test_pkarr_proof(&author_sk, &hs_z32, 64);
        assert_eq!(
            verify_pkarr_homeserver_domain(&author_z32, &z32_svcb).unwrap(),
            hs_z32
        );

        // Single-label non-z32 target fails closed.
        let bad_single = build_test_pkarr_proof(&author_sk, "localhost", 65);
        assert!(verify_pkarr_homeserver_domain(&author_z32, &bad_single).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn wal_binding_and_commit_use_single_verified_dir_descriptor() {
        use std::fs;
        use std::os::unix::fs::symlink;

        let gpath = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../vectors/v1/golden-vectors.v1.json");
        let g = parse_strict_ijson(&fs::read(gpath).unwrap()).unwrap();
        let st_jv = &g.get("private_records").unwrap().as_array().unwrap()[2];
        let st0: PrivateFsmState =
            serde_json::from_slice(&ck_core::jcs::canonicalize_jcs(st_jv).unwrap()).unwrap();

        let base = std::env::temp_dir().join(format!("ck-fsm-wal-sfd-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let wal_dir = base.join("active");
        let moved_dir = base.join("moved_orig");
        let attacker_dir = base.join("attacker");
        fs::create_dir_all(&wal_dir).unwrap();
        fs::create_dir_all(&attacker_dir).unwrap();

        let wal = LocalStateWal(wal_dir.join("state.wal"));
        let mut fsm = CredibleExitFsm::new(st0.clone(), FsmConfig::default()).unwrap();
        let a0 = fsm.commit_to_wal(&wal).unwrap();

        // Open verified (dir, name, wid) ONCE, then swap parent pathname to an attacker symlink.
        let (dir, name, wid) = fsm.open_and_check_wal_binding(&wal).unwrap();
        assert_eq!(fsm.wal_id.as_ref(), Some(&wid));
        fs::rename(&wal_dir, &moved_dir).unwrap();
        symlink(&attacker_dir, &wal_dir).unwrap();

        // Commit and reauthorize through the single open VerifiedDir land strictly in moved_dir!
        let mut st1 = a0.state().clone();
        st1.state_seq += 1;
        st1.prev_state_blake3 = Some(a0.state_blake3().to_owned());
        st1.updated_at += 1_000;
        let a1 =
            LocalStateWal::commit_with_allowance_in_dir(&dir, &name, &st1, true, true).unwrap();
        assert!(a1.allowance_ended());

        let mut st2 = a1.state().clone();
        st2.state_seq += 1;
        st2.prev_state_blake3 = Some(a1.state_blake3().to_owned());
        st2.allowance_end_deadline_unix_ms = None;
        st2.updated_at += 1_000;
        let a2 = LocalStateWal::reauthorize_allowance_in_dir(&dir, &name, &st2, true).unwrap();
        assert!(!a2.allowance_ended());

        // Attacker directory was never touched; original moved_dir holds the committed WAL tip.
        assert!(!attacker_dir.join("state.wal").exists());
        let moved_wal = LocalStateWal(moved_dir.join("state.wal"));
        assert_eq!(moved_wal.load().unwrap().as_ref(), Some(&a2));

        // Fresh calls through symlinked wal_dir fail closed without touching attacker_dir.
        assert!(fsm.commit_to_wal(&wal).is_err());
        assert!(fsm
            .reauthorize_allowance(st2.updated_at / 1_000 + 10, Some(&wal))
            .is_err());
        assert!(!attacker_dir.join("state.wal").exists());

        // Replacing wal_dir with a fresh directory (different inode at same path) is rejected as cross-WAL.
        fs::remove_file(&wal_dir).unwrap();
        fs::create_dir_all(&wal_dir).unwrap();
        assert!(matches!(
            fsm.commit_to_wal(&wal),
            Err(FsmError::RollbackDetected(_))
        ));

        // Calling with the renamed directory path (same verified inode + filename) still binds and commits.
        fsm.state = st2;
        assert!(fsm.commit_to_wal(&moved_wal).is_ok());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn score_fork_endorsements_binds_distinct_domains_to_contributing_votes() {
        let s = |x: &str| x.to_owned();
        let vt = VerifiedForkTarget {
            fork_uri: s("pubky://p2/pub/common-knowledge/forks/f"),
            fork_blake3: s("f0"),
            new_project_uri: s("pubky://p2/pub/common-knowledge/projects/p"),
            new_checkpoint_uri: s("pubky://p2/pub/common-knowledge/checkpoints/c"),
            new_checkpoint_blake3: s("c0"),
            new_checkpoint_bundle_merkle_blake3: s("m0"),
        };
        let (fr, ne) = (
            ck_core::jcs::parse_strict_ijson(br#"{"author_pubkey":"p2"}"#).unwrap(),
            ck_core::jcs::parse_strict_ijson(
                br#"{"author_pubkey":"p2","coordinator_pubkey":"coord2"}"#,
            )
            .unwrap(),
        );
        let ret = VerifiedLocatorRetrieval {
            target_checkpoint_uri: s(""),
            target_checkpoint_blake3: s(""),
            target_bundle_merkle_blake3: s(""),
            bep52_infohash_v2: s(""),
            bep52_bytes_verified: 0,
            https_url: s(""),
            https_bytes_verified: 0,
        };
        let mk = |pk: &str, dom: &str, hop: u8, u: &str| VerifiedAutoForkEndorsement {
            attestation_blake3: format!("a_{pk}"),
            author_pubkey: s(pk),
            target_project_uri: vt.new_project_uri.clone(),
            target_checkpoint_uri: s(u),
            target_checkpoint_blake3: vt.new_checkpoint_blake3.clone(),
            target_bundle_merkle_blake3: vt.new_checkpoint_bundle_merkle_blake3.clone(),
            homeserver_domain: s(dom),
            wot_hop: hop,
            verdict_is_hard_fail: false,
        };
        let (u, bu) = (vt.new_checkpoint_uri.as_str(), "pubky://p2/other");
        let cases = [
            (vec![mk("v1", "hs1", 1, u), mk("v3", "HS1", 2, u)], (3, 1)),
            (
                vec![
                    mk("v1", "hs1", 1, u),
                    mk("v3", "hs1", 2, u),
                    mk("v2", "hs2", 2, bu),
                ],
                (3, 1),
            ),
            (
                vec![
                    mk("v1", "hs1", 1, u),
                    mk("v3", "hs1", 2, u),
                    mk("coord2", "hs2", 2, u),
                ],
                (3, 1),
            ),
            (vec![mk("v1", "hs1", 1, u), mk("v2", "hs2", 2, u)], (3, 2)),
        ];
        for (es, exp) in cases {
            let c = ForkCandidate {
                fork_record: &fr,
                fork_fetched_uri: None,
                parent: (&fr, &ne, &fr),
                next: (&fr, &ne, &fr),
                inherited_retrieval: ret.clone(),
                new_checkpoint_retrieval: ret.clone(),
                endorsements: es,
            };
            assert_eq!(score_fork_endorsements(&vt, &c, &HashSet::new()), Some(exp));
        }
    }
}
