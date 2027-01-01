// SPDX-License-Identifier: Apache-2.0
//! Additive v1.1 key lifecycle (`KeyRotationRecord`, `KeyDelegationRecord`) and `DatasetManifest` roles.
#![forbid(unsafe_code)]
use crate::crypto::{
    check_compact_sig, record_canonical_blake3 as b3_of, verify_domain_sig,
    verify_public_record_signature as v_sig, CryptoError as E, MAX_SAFE_TIMESTAMP_MICROS as MAX_US,
    MIN_TIMESTAMP_MICROS as MIN_US,
};
use crate::jcs::{canonicalize_jcs as cjcs, JsonValue as JV};
use crate::paths::{
    is_valid_pubky_id as is_pk, is_valid_slug_id as is_slug, is_valid_timestamp_id as is_tid,
    parse_common_knowledge_uri as p_uri,
};
use crate::{
    ALLOWED_DELEGATED_RECORD_TYPES as DEL_T, DATASET_ROLES,
    KEY_DELEGATION_COUNTERSIG_DOMAIN as D_DEL, KEY_ROTATION_NEW_KEY_DOMAIN as D_ROT,
    MAX_AUTHORITY_GRAPH_DELEGATIONS as MAX_D, MAX_AUTHORITY_GRAPH_ROTATIONS as MAX_R,
    MAX_KEY_DELEGATION_TTL_MICROS as MAX_TTL, MAX_ROTATION_CHAIN_DEPTH as MAX_DEPTH,
};
use std::collections::{HashMap, HashSet, VecDeque};

type R<T> = Result<T, E>;
type AR = AuthorityResolution;
type Pair = (String, String);
type RevDel = (u64, Option<String>, Option<String>);
const SV_ROT: &str = "common-knowledge.key-rotation.v1.1";
const SV_DEL: &str = "common-knowledge.key-delegation.v1.1";
const ROT_K: &str = "schema_version rotation_id seq prev_rotation_blake3 mode created_at author_pubkey old_pubkey new_pubkey effective_at revoked_from recovery_pubkey revoked_delegation_id new_key_signature signature";
const DEL_K: &str = "schema_version delegation_id created_at author_pubkey issuer_pubkey delegate_pubkey allowed_record_types not_before expires_at project_uri experiment_uri delegate_signature signature";
const ORC_K: &str = "suite_id task_count oracle_manifest_sha256 oracle_manifest_blake3 sealed_pool_digest_sha256 allow_network";
const ROT_B: &str = "schema_version rotation_id seq old_pubkey new_pubkey effective_at";
const DEL_B: &str = "schema_version delegation_id issuer_pubkey delegate_pubkey allowed_record_types not_before expires_at project_uri experiment_uri";
const ROT_N: &str = "new_pubkey effective_at recovery_pubkey new_key_signature";
const DOC_E: &[&str] = &[".md", ".txt", ".rst", ".html", ".json", ".jsonl"];

macro_rules! req {
    ($c:expr, $m:expr) => {
        if !$c {
            return Err(E($m.into()));
        }
    };
}
fn h64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
fn os<'a>(v: &'a JV, k: &str) -> Option<&'a str> {
    v.get(k)?.as_str()
}
fn rs<'a>(v: &'a JV, k: &str) -> R<&'a str> {
    os(v, k).ok_or_else(|| E(k.into()))
}
fn r_arr<'a>(v: &'a JV, k: &str) -> R<&'a [JV]> {
    v.get(k).and_then(JV::as_array).ok_or_else(|| E(k.into()))
}
fn ru(v: &JV, k: &str) -> R<u64> {
    v.get(k).and_then(JV::as_u64).ok_or_else(|| E(k.into()))
}
fn rus(v: &JV, k: &str) -> R<u64> {
    let n = ru(v, k)?;
    req!((MIN_US..=MAX_US).contains(&n), k);
    Ok(n)
}
fn nn<'a>(v: &'a JV, k: &str) -> Option<&'a JV> {
    v.get(k).filter(|x| !matches!(x, JV::Null))
}
fn an(v: &JV, ks: &str) -> bool {
    ks.split(' ').all(|k| matches!(v.get(k), Some(JV::Null)))
}
fn uri_of(v: &JV) -> R<String> {
    let s = v.get("signature").ok_or_else(|| E("s".into()))?;
    let (a, p) = (rs(v, "author_pubkey")?, rs(s, "canonical_storage_path")?);
    Ok(format!("pubky://{a}{p}"))
}
fn keys(v: &JV, rq: &str, opt: &str) -> R<()> {
    let e = v.as_object().ok_or_else(|| E("o".into()))?;
    let ok = |x: &str| rq.split(' ').chain(opt.split(' ')).any(|k| k == x);
    let has = rq.split(' ').all(|k| e.iter().any(|(x, _)| x == k));
    req!(has && e.iter().all(|(x, _)| ok(x)), "keys");
    Ok(())
}
fn csig(v: &JV, k: &str, s: &str, dom: &[u8], ks: &str) -> R<()> {
    let sig = check_compact_sig(v.get(k).ok_or_else(|| E(k.into()))?, s)?;
    let f = |bk: &str| Ok((bk.into(), v.get(bk).ok_or_else(|| E(bk.into()))?.clone()));
    let j = cjcs(&JV::Object(ks.split(' ').map(f).collect::<R<Vec<_>>>()?)).map_err(|e| E(e.0))?;
    verify_domain_sig(s, &sig, dom, &j)
}
fn put_min(m: &mut HashMap<String, u64>, k: String, v: u64) {
    m.entry(k).and_modify(|x| *x = (*x).min(v)).or_insert(v);
}
pub fn schema_to_record_type(sv: &str) -> Option<&'static str> {
    Some(match sv {
        "common-knowledge.project.v1" => "ProjectRecord",
        "common-knowledge.experiment.v1" => "ExperimentRecord",
        "common-knowledge.dataset.v1" => "DatasetManifest",
        "common-knowledge.checkpoint.v1" => "CheckpointManifest",
        "common-knowledge.contribution.v1" => "ContributionRecord",
        "common-knowledge.attestation.v1" => "ReproductionAttestation",
        "common-knowledge.release.v1" => "ReleaseRecord",
        "common-knowledge.fork.v1" => "ForkRecord",
        SV_ROT => "KeyRotationRecord",
        SV_DEL => "KeyDelegationRecord",
        _ => return None,
    })
}
pub fn verify_key_rotation_record(rec: &JV, uri: Option<&str>, now: Option<u64>) -> R<String> {
    keys(rec, ROT_K, "reason ext")?;
    req!(rs(rec, "schema_version")? == SV_ROT, "sv");
    let b3 = v_sig(rec, uri, now)?;
    let (seq, mode, cat) = (ru(rec, "seq")?, rs(rec, "mode")?, rus(rec, "created_at")?);
    let (au, old) = (rs(rec, "author_pubkey")?, rs(rec, "old_pubkey")?);
    let p_ok = (seq == 1 && nn(rec, "prev_rotation_blake3").is_none())
        || (seq > 1 && os(rec, "prev_rotation_blake3").is_some_and(h64));
    let r_str = |s: &str| !s.is_empty() && s.chars().count() <= 512;
    let r_ok = rec
        .get("reason")
        .is_none_or(|x| x.as_str().is_some_and(r_str));
    let eo = rec.get("ext").is_none_or(|x| x.as_object().is_some());
    req!(
        (1..=1_000_000).contains(&seq) && is_pk(old) && p_ok && r_ok && eo,
        "hdr"
    );
    let has_r = os(rec, "reason").is_some_and(|s| !s.is_empty());
    match mode {
        "rotate" => {
            let (np, eff) = (rs(rec, "new_pubkey")?, rus(rec, "effective_at")?);
            let rk_ok = |r: &str| is_pk(r) && r != old && r != np;
            let rk = nn(rec, "recovery_pubkey").is_none()
                || os(rec, "recovery_pubkey").is_some_and(rk_ok);
            let ok = au == old && is_pk(np) && np != old && eff >= cat && rk;
            req!(ok && an(rec, "revoked_from revoked_delegation_id"), "rot");
            csig(rec, "new_key_signature", np, D_ROT, ROT_B)?;
        }
        "revoke" => {
            let ok = an(rec, ROT_N) && nn(rec, "revoked_delegation_id").is_none() && has_r;
            req!(ok && rus(rec, "revoked_from").is_ok(), "rev");
        }
        "revoke_delegation" => {
            let did = rs(rec, "revoked_delegation_id")?;
            let ok = au == old && an(rec, ROT_N) && is_tid(did) && has_r;
            req!(ok && rus(rec, "revoked_from").is_ok(), "rdel");
            if let Some(ext) = rec.get("ext") {
                if let Some(v) = nn(ext, "revoked_delegation_uri") {
                    let s = v.as_str().ok_or_else(|| E("u".into()))?;
                    let (_, dp) = p_uri(s).map_err(|e| E(e.0))?;
                    let pd = dp.params.get("delegation_id").map(String::as_str);
                    req!(dp.schema_version == SV_DEL && pd == Some(did), "rdel_uri");
                }
                for key in ["revoked_delegation_blake3", "revocation_target_blake3"] {
                    if let Some(v) = nn(ext, key) {
                        req!(v.as_str().is_some_and(h64), "rdel_b3");
                    }
                }
            }
        }
        _ => return Err(E("mode".into())),
    }
    Ok(b3)
}
pub fn verify_key_delegation_record(rec: &JV, uri: Option<&str>, now: Option<u64>) -> R<String> {
    keys(rec, DEL_K, "ext")?;
    req!(rs(rec, "schema_version")? == SV_DEL, "sv");
    let b3 = v_sig(rec, uri, now)?;
    let (iss, del) = (rs(rec, "issuer_pubkey")?, rs(rec, "delegate_pubkey")?);
    let (al, cat) = (r_arr(rec, "allowed_record_types")?, rus(rec, "created_at")?);
    let (nb, ex) = (rus(rec, "not_before")?, rus(rec, "expires_at")?);
    let mut seen = HashSet::new();
    let al_ok = (1..=2).contains(&al.len())
        && al.iter().all(|x| {
            x.as_str()
                .is_some_and(|s| DEL_T.contains(&s) && seen.insert(s))
        });
    let id_ok = rs(rec, "author_pubkey")? == iss && is_pk(iss) && is_pk(del) && iss != del && al_ok;
    let eo = rec.get("ext").is_none_or(|x| x.as_object().is_some());
    req!(
        id_ok && nb <= ex && ex - nb <= MAX_TTL && cat <= ex && eo,
        "del"
    );
    let mut ps = None;
    if nn(rec, "project_uri").is_some() {
        let (_, p) = p_uri(rs(rec, "project_uri")?).map_err(|e| E(e.0))?;
        req!(p.schema_version == "common-knowledge.project.v1", "proj");
        ps = p.params.get("project_slug").cloned();
    }
    if nn(rec, "experiment_uri").is_some() {
        let (_, ep) = p_uri(rs(rec, "experiment_uri")?).map_err(|e| E(e.0))?;
        let ep_ok = ep.schema_version == "common-knowledge.experiment.v1";
        req!(
            ps.is_some() && ep_ok && ep.params.get("project_slug") == ps.as_ref(),
            "exp"
        );
    }
    csig(rec, "delegate_signature", del, D_DEL, DEL_B)?;
    Ok(b3)
}
pub fn verify_dataset_role_profile(m: &JV) -> R<()> {
    let role = os(m, "dataset_role").unwrap_or("training_corpus");
    req!(DATASET_ROLES.contains(&role), "role");
    let suite = nn(m, "eval_oracle_suite");
    if role == "eval_oracle_suite" {
        let s = suite.ok_or_else(|| E("s".into()))?;
        keys(s, ORC_K, "retrieval_index_sha256")?;
        let hks = "oracle_manifest_sha256 oracle_manifest_blake3 sealed_pool_digest_sha256";
        let hs = hks.split(' ').all(|k| os(s, k).is_some_and(h64));
        let ri = s
            .get("retrieval_index_sha256")
            .is_none_or(|x| x.as_str().is_some_and(h64));
        let tc = (1..=1_000_000).contains(&ru(s, "task_count").unwrap_or(0));
        let net = s.get("allow_network") == Some(&JV::Bool(false));
        req!(
            is_slug(rs(s, "suite_id")?) && tc && net && hs && ri,
            "suite"
        );
    } else {
        req!(suite.is_none(), "suite_forb");
    }
    if role == "documentation_bundle" {
        let doc = |p: &str| DOC_E.iter().any(|e| p.to_ascii_lowercase().ends_with(e));
        req!(
            r_arr(m, "shards")?
                .iter()
                .any(|s| os(s, "relative_path").is_some_and(doc)),
            "doc_shard"
        );
    }
    if role == "selection_report" {
        req!(
            m.get("selection_report_file")
                .and_then(JV::as_object)
                .is_some(),
            "sel_rep"
        );
    }
    Ok(())
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthorityMode {
    Direct,
    Rotated,
    Delegated,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorityResolution {
    pub mode: AuthorityMode,
    pub principal_pubkey: String,
    pub signer_pubkey: String,
    pub delegation_id: Option<String>,
    pub rotation_seq: u64,
}
#[derive(Debug, Clone, Default)]
pub struct KeyAuthorityGraph {
    roots: HashMap<String, String>,
    succ: HashMap<String, (String, u64, u64, String)>,
    eff: HashMap<String, (u64, u64)>,
    rev_k: HashMap<String, u64>,
    root_cut: HashMap<String, u64>,
    rec_k: HashMap<String, String>,
    del_id: HashMap<Pair, JV>,
    del_uri: HashMap<String, JV>,
    del_by: HashMap<String, Vec<JV>>,
    rev_d: HashMap<Pair, Vec<RevDel>>,
    ver_r: HashMap<String, (String, String, u64)>,
    auth_rd: HashSet<String>,
    anc: HashSet<String>,
}
fn mk_res(mode: AuthorityMode, p: &str, s: &str, d: Option<&str>, seq: u64) -> AR {
    AR {
        mode,
        principal_pubkey: p.into(),
        signer_pubkey: s.into(),
        delegation_id: d.map(Into::into),
        rotation_seq: seq,
    }
}
impl KeyAuthorityGraph {
    pub fn root_of<'a>(&'a self, pk: &'a str) -> &'a str {
        self.roots.get(pk).map_or(pk, String::as_str)
    }
    fn active(&self, pk: &str, cat: u64, b3: &str) -> R<u64> {
        if let Some(&rt) = self.rev_k.get(pk) {
            req!(cat < rt && self.anc.contains(b3), "rev");
        }
        if let Some((_, e, _, _)) = self.succ.get(pk) {
            req!(cat < *e, "sup");
        }
        if let Some(&(e, seq)) = self.eff.get(pk) {
            req!(cat >= e, "pre");
            return Ok(seq);
        }
        Ok(0)
    }
    pub fn check_key_active(&self, pk: &str, created_at: u64, record_b3: &str) -> R<u64> {
        self.active(pk, created_at, record_b3)
    }
    pub fn check_publisher_delegation_not_revoked(
        &self,
        issuer_pk: &str,
        delegation_id: &str,
        delegation_b3: &str,
        created_at: u64,
        record_b3: &str,
    ) -> R<()> {
        let root = self.root_of(issuer_pk);
        let key = (root.to_owned(), delegation_id.to_owned());
        if let Some(revs) = self.rev_d.get(&key) {
            let hit = revs
                .iter()
                .filter(|(_, _, b3)| b3.as_deref().is_none_or(|b| b == delegation_b3))
                .map(|(rv, _, _)| *rv)
                .min();
            if let Some(rv) = hit {
                req!(created_at < rv && self.anc.contains(record_b3), "del_rev");
            }
        }
        if let Some(&cut) = self.root_cut.get(root) {
            req!(created_at < cut && self.anc.contains(record_b3), "lin");
        }
        Ok(())
    }
    fn cdel(&self, d: &JV, rec: &JV, rt: &str, b3: &str, er: Option<&str>) -> R<AR> {
        req!(DEL_T.contains(&rt), "del_forb");
        let (au, cat) = (rs(rec, "author_pubkey")?, ru(rec, "created_at")?);
        let (iss, did) = (rs(d, "issuer_pubkey")?, rs(d, "delegation_id")?);
        let (al, ir) = (r_arr(d, "allowed_record_types")?, self.root_of(iss));
        let (nb, ex) = (
            ru(d, "not_before").unwrap_or(0),
            ru(d, "expires_at").unwrap_or(0),
        );
        let ps = nn(d, "project_uri").is_none() || rec.get("project_uri") == d.get("project_uri");
        let es = nn(d, "experiment_uri").is_none()
            || rec.get("experiment_uri") == d.get("experiment_uri");
        let t_ok = al.iter().any(|x| x.as_str() == Some(rt));
        let ok = rs(d, "delegate_pubkey")? == au && er.is_none_or(|x| x == ir) && t_ok;
        req!(ok && cat >= nb && cat <= ex && ps && es, "del_mis");
        let (dk, db3) = ((ir.to_owned(), did.to_owned()), b3_of(d)?);
        if let Some(revs) = self.rev_d.get(&dk) {
            let du = uri_of(d)?;
            let hit = |(_, pu, pb): &&RevDel| {
                pu.as_deref().is_none_or(|u| u == du) && pb.as_deref().is_none_or(|b| b == db3)
            };
            if let Some(rv) = revs.iter().filter(hit).map(|(rv, _, _)| *rv).min() {
                req!(cat < rv && rv > nb && self.anc.contains(b3), "del_rev");
            }
        }
        self.active(iss, ru(d, "created_at").unwrap_or(0), &db3)?;
        self.active(au, cat, b3)?;
        if let Some(&cc) = self.root_cut.get(ir) {
            req!(cat < cc && self.anc.contains(b3), "lin");
        }
        Ok(mk_res(AuthorityMode::Delegated, ir, au, Some(did), 0))
    }
    pub fn resolve_record_authority(&self, rec: &JV, ep_arg: Option<&str>) -> R<AR> {
        let rt = schema_to_record_type(rs(rec, "schema_version")?).ok_or_else(|| E("sv".into()))?;
        let (au, cat, b3) = (
            rs(rec, "author_pubkey")?,
            ru(rec, "created_at")?,
            b3_of(rec)?,
        );
        let er = ep_arg.map(|p| self.root_of(p));
        let mk = |same, p: &str, q| {
            mk_res(
                if same {
                    AuthorityMode::Direct
                } else {
                    AuthorityMode::Rotated
                },
                p,
                au,
                None,
                q,
            )
        };
        if rt == "KeyRotationRecord" {
            if let Some((rr, rm, rseq)) = self.ver_r.get(&b3) {
                req!(er.is_none_or(|x| x == rr), "rot_prin");
                if rm == "rotate" {
                    if let Some(&rv) = self.rev_k.get(au) {
                        req!(cat < rv && self.anc.contains(&b3), "rr");
                    }
                } else if rm == "revoke_delegation" {
                    self.active(au, cat, &b3)?;
                    req!(self.auth_rd.contains(&b3), "rdel_auth");
                }
                return Ok(mk(au == rr, rr, *rseq));
            }
        }
        if let Some(u) = rec.get("ext").and_then(|e| os(e, "key_delegation_uri")) {
            req!(DEL_T.contains(&rt), "del_forb");
            let d = self.del_uri.get(u).ok_or_else(|| E("u".into()))?;
            return self.cdel(d, rec, rt, &b3, er);
        }
        let try_d = |want: Option<&str>| -> R<AR> {
            req!(DEL_T.contains(&rt), "del_forb");
            let mut last = E("no_del".into());
            for d in self.del_by.get(au).map_or(&[][..], Vec::as_slice) {
                match self.cdel(d, rec, rt, &b3, want) {
                    Ok(r) => return Ok(r),
                    Err(e) => last = e,
                }
            }
            Err(last)
        };
        let ar = self.root_of(au);
        if let Some(ep) = er {
            if ar == ep {
                return Ok(mk(ep_arg == Some(au), ep, self.active(au, cat, &b3)?));
            }
            return try_d(Some(ep));
        }
        if self.del_by.contains_key(au) && DEL_T.contains(&rt) {
            if let Ok(r) = try_d(None) {
                return Ok(r);
            }
        }
        Ok(mk(au == ar, ar, self.active(au, cat, &b3)?))
    }
}
pub fn build_key_authority_graph(
    rots: &[JV],
    dels: &[JV],
    rec_keys: Option<&HashMap<String, String>>,
    anchors: Option<&HashSet<String>>,
    now: Option<u64>,
) -> R<KeyAuthorityGraph> {
    req!(rots.len() <= MAX_R && dels.len() <= MAX_D, "graph_budget");
    let mut g = KeyAuthorityGraph {
        anc: anchors.cloned().unwrap_or_default(),
        ..Default::default()
    };
    for (k, v) in rec_keys.into_iter().flatten() {
        req!(is_pk(k) && is_pk(v) && k != v, "rec_k");
        g.rec_k.insert(k.clone(), v.clone());
    }
    let mut ver = HashMap::with_capacity(rots.len());
    for r in rots {
        ver.insert(verify_key_rotation_record(r, None, now)?, r.clone());
    }
    let mut ord: Vec<_> = ver.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    ord.sort_by_key(|(b, r)| {
        let (sq, ca) = (ru(r, "seq").unwrap_or(0), ru(r, "created_at").unwrap_or(0));
        (os(r, "mode") != Some("rotate"), sq, ca, b.clone())
    });
    let (mut s_rs, mut s_1, mut used) = (HashSet::new(), HashSet::new(), HashSet::new());
    let mut meta: HashMap<String, (String, Option<u64>, String)> = HashMap::new();
    let (mut rcat, mut depth): (HashMap<String, u64>, HashMap<String, usize>) = Default::default();
    let mut pend_rd = Vec::new();
    for (b3, rot) in ord {
        let (seq, mode) = (ru(&rot, "seq")?, rs(&rot, "mode")?);
        let (old, au) = (rs(&rot, "old_pubkey")?, rs(&rot, "author_pubkey")?);
        let (root, pe, pmode) = if seq == 1 {
            (g.root_of(old).to_owned(), None, None)
        } else {
            let pb = rs(&rot, "prev_rotation_blake3")?;
            let pr = ver.get(pb).ok_or_else(|| E("p".into()))?;
            let pm = meta.get(pb).ok_or_else(|| E("m".into()))?;
            let ek = if pm.2 == "rotate" {
                "new_pubkey"
            } else {
                "old_pubkey"
            };
            let m_ok = if mode == "rotate" {
                pm.2 == "rotate"
            } else {
                pm.2 != "revoke"
            };
            let c_ok = ru(pr, "seq").ok() == Some(seq - 1) && m_ok && old == rs(pr, ek)?;
            req!(c_ok && s_rs.insert((pm.0.clone(), seq)), "chain");
            (pm.0.clone(), pm.1, Some(pm.2.clone()))
        };
        if mode == "rotate" {
            let (np, eff) = (rs(&rot, "new_pubkey")?, ru(&rot, "effective_at")?);
            let dn = depth.get(&root).copied().unwrap_or(0) + 1;
            let s1 = seq > 1 || s_1.insert(format!("{root}:r"));
            let u_ok = !g.succ.contains_key(old) && !used.contains(np) && !g.roots.contains_key(np);
            req!(
                dn <= MAX_DEPTH && s1 && u_ok && pe.is_none_or(|p| eff >= p),
                "fork_cyc"
            );
            depth.insert(root.clone(), dn);
            g.roots.insert(old.into(), root.clone());
            g.roots.insert(np.into(), root.clone());
            g.succ.insert(old.into(), (np.into(), eff, seq, b3.clone()));
            g.eff.insert(np.into(), (eff, seq));
            rcat.insert(old.into(), ru(&rot, "created_at")?);
            used.extend([old.to_owned(), np.to_owned()]);
            if let Some(rk) = os(&rot, "recovery_pubkey") {
                g.rec_k.insert(np.into(), rk.into());
            }
            meta.insert(b3.clone(), (root.clone(), Some(eff), "rotate".into()));
        } else {
            let rf = ru(&rot, "revoked_from")?;
            g.roots.entry(old.into()).or_insert_with(|| root.clone());
            if mode == "revoke" {
                let s1 = seq > 1 || s_1.insert(format!("{root}:k:{old}"));
                let ok = s1 && (au == old || g.rec_k.get(old).map(String::as_str) == Some(au));
                req!(ok, "rev_auth");
                put_min(&mut g.rev_k, old.into(), rf);
            } else {
                let (did, ext) = (rs(&rot, "revoked_delegation_id")?, rot.get("ext"));
                let gs_e = |k| ext.and_then(|e| os(e, k)).map(str::to_owned);
                let (ru_v, rb_v) = (
                    gs_e("revoked_delegation_uri"),
                    gs_e("revoked_delegation_blake3").or_else(|| gs_e("revocation_target_blake3")),
                );
                let (rus, rbs) = (ru_v.as_deref().unwrap_or(""), rb_v.as_deref().unwrap_or(""));
                req!(
                    seq > 1 || s_1.insert(format!("{root}:d:{did}:{rus}:{rbs}")),
                    "dup_rdel"
                );
                if let Some(ref u) = ru_v {
                    req!(
                        g.root_of(&p_uri(u).map_err(|e| E(e.0))?.0) == root,
                        "xroot_rdel"
                    );
                }
                let prd = (pmode.as_deref() == Some("revoke_delegation"))
                    .then(|| os(&rot, "prev_rotation_blake3").map(str::to_owned))
                    .flatten();
                let item = (
                    b3.clone(),
                    root.clone(),
                    au.to_owned(),
                    ru(&rot, "created_at")?,
                );
                pend_rd.push((item, did.to_owned(), (rf, ru_v, rb_v), prd));
            }
            meta.insert(b3.clone(), (root.clone(), pe, mode.into()));
        }
        g.ver_r.insert(b3, (root, mode.into(), seq));
    }
    let mut q: VecDeque<_> = g.rev_k.iter().map(|(k, &v)| (k.clone(), v)).collect();
    while let Some((old, rt)) = q.pop_front() {
        if let Some((np, eff, _, rb3)) = g.succ.get(&old).cloned() {
            let prop =
                rcat.get(&old).copied().unwrap_or(eff) >= rt || eff >= rt || !g.anc.contains(&rb3);
            if prop && g.rev_k.get(&np).is_none_or(|&x| rt.min(eff) < x) {
                g.rev_k.insert(np.clone(), rt.min(eff));
                q.push_back((np, rt.min(eff)));
            }
        }
    }
    for (pk, &rt) in &g.rev_k {
        put_min(&mut g.root_cut, g.roots.get(pk).unwrap_or(pk).clone(), rt);
    }
    for ((b3, root, au, cat), did, rd_v, prd) in pend_rd {
        let p_ok = prd.as_deref().is_none_or(|p| g.auth_rd.contains(p));
        if g.root_of(&au) == root && p_ok && g.active(&au, cat, &b3).is_ok() {
            g.auth_rd.insert(b3);
            g.rev_d.entry((root, did)).or_default().push(rd_v);
        }
    }
    let (mut dkeys, mut vd) = (HashSet::new(), Vec::with_capacity(dels.len()));
    for d in dels {
        verify_key_delegation_record(d, None, now)?;
        dkeys.insert(rs(d, "delegate_pubkey")?.to_owned());
        vd.push((uri_of(d)?, d.clone()));
    }
    for (uri, d) in vd {
        let iss = rs(&d, "issuer_pubkey")?;
        req!(!dkeys.contains(iss), "trans_del");
        let dk = (
            g.root_of(iss).to_owned(),
            rs(&d, "delegation_id")?.to_owned(),
        );
        req!(g.del_id.get(&dk).is_none_or(|ex| ex == &d), "dup_did");
        g.del_id.insert(dk, d.clone());
        g.del_uri.insert(uri, d.clone());
        g.del_by
            .entry(rs(&d, "delegate_pubkey")?.into())
            .or_default()
            .push(d);
    }
    Ok(g)
}
