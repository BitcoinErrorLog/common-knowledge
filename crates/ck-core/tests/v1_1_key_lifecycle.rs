// SPDX-License-Identifier: Apache-2.0
//! Workstream C6 Rust parity tests: v1.1 key lifecycle T1..T16, Round 2 & Round 3 hardening, roles, and CLI.
use base64::{engine::general_purpose::URL_SAFE_NO_PAD as B64, Engine as _};
use ck_core::crypto::{
    record_canonical_blake3 as b3, verify_public_record_signature as v_sig,
    verify_publisher_authorization as v_auth, z32_encode, ParentAuthContext,
};
use ck_core::jcs::{canonicalize_jcs as cjcs, parse_strict_ijson as pjson, JsonValue as JV};
use ck_core::key_lifecycle::{
    build_key_authority_graph as build_g, verify_dataset_role_profile as v_role,
    verify_key_delegation_record as v_del, verify_key_rotation_record as v_rot,
    AuthorityMode as AM, KeyAuthorityGraph as Graph,
};
use ck_core::paths::{build_key_delegation_path as del_p, build_key_rotation_path as rot_p};
use ck_core::{
    KEY_DELEGATION_COUNTERSIG_DOMAIN as D_DEL, KEY_ROTATION_NEW_KEY_DOMAIN as D_ROT,
    MAX_AUTHORITY_GRAPH_ROTATIONS as MAX_R, MAX_KEY_DELEGATION_TTL_MICROS as MAX_TTL,
    RECORD_SIG_DOMAIN as D_REC,
};
use ed25519_dalek::{Signer as _, SigningKey};
use std::collections::HashSet;
use std::slice::from_ref as sref;
use std::{fs, path::PathBuf, process::Command};

const NOW: u64 = 1_797_800_000_000_000;
const CK: &[u8] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const SV_R: &str = "common-knowledge.key-rotation.v1.1";
const SV_D: &str = "common-knowledge.key-delegation.v1.1";
fn tid(u: u64) -> String {
    (0..13)
        .map(|i| CK[(((u << 1) >> (60 - i * 5)) & 31) as usize] as char)
        .collect()
}
fn pk(b: u8) -> String {
    z32_encode(SigningKey::from_bytes(&[b; 32]).verifying_key().as_bytes())
}
fn gs<'a>(r: &'a JV, k: &str) -> &'a str {
    r.get(k).unwrap().as_str().unwrap()
}
fn sp(r: &JV) -> &str {
    gs(r.get("signature").unwrap(), "canonical_storage_path")
}
fn pj(s: &str) -> JV {
    pjson(s.as_bytes()).unwrap()
}
fn q(o: Option<&str>) -> String {
    o.map_or_else(|| "null".into(), |s| format!("\"{s}\""))
}
fn omit(v: &JV, drop: &str) -> JV {
    let it = v.as_object().unwrap().iter();
    JV::Object(it.filter(|(k, _)| k != drop).cloned().collect())
}
fn mj(o: &JV, patch: &str) -> JV {
    let mut e = o.as_object().unwrap().to_vec();
    for (k, v) in pj(patch).as_object().unwrap() {
        match e.iter().position(|(x, _)| x == k) {
            Some(i) => e[i].1 = v.clone(),
            None => e.push((k.clone(), v.clone())),
        }
    }
    JV::Object(e)
}
fn sraw(s: u8, m: &[u8]) -> String {
    B64.encode(SigningKey::from_bytes(&[s; 32]).sign(m).to_bytes())
}
fn csig(s: u8, dom: &[u8], body: &JV) -> String {
    let (sig, p) = (sraw(s, &[dom, &cjcs(body).unwrap()].concat()), pk(s));
    format!(r#"{{"alg":"Ed25519","signer":"{p}","canonicalization":"JCS-RFC8785","sig":"{sig}"}}"#)
}
fn sign(s: u8, rec: JV, path: &str) -> JV {
    let p = pk(s);
    let body = mj(
        &omit(&rec, "signature"),
        &format!(r#"{{"author_pubkey":"{p}"}}"#),
    );
    let jcs = cjcs(&body).unwrap();
    let sig = sraw(s, &[D_REC, path.as_bytes(), &[0], &jcs].concat());
    let h = blake3::hash(&jcs).to_hex();
    let f = format!(
        r#"{{"signature":{{"alg":"Ed25519","signer":"{p}","canonicalization":"JCS-RFC8785","canonical_storage_path":"{path}","payload_blake3":"{h}","sig":"{sig}"}}}}"#
    );
    mj(&body, &f)
}
fn rot(rid: u64, seq: u64, prev: Option<&str>, old: u8, nk: u8, eff: u64, rk: Option<u8>) -> JV {
    let (id, op, np, pr, rks) = (tid(rid), pk(old), pk(nk), q(prev), q(rk.map(pk).as_deref()));
    let bs = format!(
        r#"{{"schema_version":"{SV_R}","rotation_id":"{id}","seq":{seq},"old_pubkey":"{op}","new_pubkey":"{np}","effective_at":{eff}}}"#
    );
    let cs = csig(nk, D_ROT, &pj(&bs));
    let xs = format!(
        r#"{{"schema_version":"{SV_R}","rotation_id":"{id}","seq":{seq},"prev_rotation_blake3":{pr},"mode":"rotate","created_at":{rid},"author_pubkey":"{op}","old_pubkey":"{op}","new_pubkey":"{np}","effective_at":{eff},"revoked_from":null,"recovery_pubkey":{rks},"revoked_delegation_id":null,"new_key_signature":{cs}}}"#
    );
    sign(old, pj(&xs), &rot_p(&id).unwrap())
}
fn rm(
    m: (u64, u64, Option<&str>, &str),
    ks: (u8, u8, u64),
    rx: (Option<&str>, &str, Option<&str>),
) -> JV {
    let ((rid, seq, prev, mode), (s, old, rf), (rd, rsn, ext)) = (m, ks, rx);
    let (id, spk, op, pr, rds) = (tid(rid), pk(s), pk(old), q(prev), q(rd));
    let exs = ext.map_or_else(String::new, |e| format!(r#","ext":{e}"#));
    let xs = format!(
        r#"{{"schema_version":"{SV_R}","rotation_id":"{id}","seq":{seq},"prev_rotation_blake3":{pr},"mode":"{mode}","created_at":{rid},"author_pubkey":"{spk}","old_pubkey":"{op}","new_pubkey":null,"effective_at":null,"revoked_from":{rf},"recovery_pubkey":null,"revoked_delegation_id":{rds},"new_key_signature":null,"reason":"{rsn}"{exs}}}"#
    );
    sign(s, pj(&xs), &rot_p(&id).unwrap())
}
fn del(did: u64, iss: u8, dl: u8, ts: &[&str], nb: u64, exp: u64, puri: Option<&str>) -> JV {
    let (id, ip, dp, pu) = (tid(did), pk(iss), pk(dl), q(puri));
    let aj = format!(r#"["{}"]"#, ts.join(r#"",""#));
    let bs = format!(
        r#"{{"schema_version":"{SV_D}","delegation_id":"{id}","issuer_pubkey":"{ip}","delegate_pubkey":"{dp}","allowed_record_types":{aj},"not_before":{nb},"expires_at":{exp},"project_uri":{pu},"experiment_uri":null}}"#
    );
    let cs = csig(dl, D_DEL, &pj(&bs));
    let xs = format!(
        r#"{{"schema_version":"{SV_D}","delegation_id":"{id}","created_at":{did},"author_pubkey":"{ip}","issuer_pubkey":"{ip}","delegate_pubkey":"{dp}","allowed_record_types":{aj},"not_before":{nb},"expires_at":{exp},"project_uri":{pu},"experiment_uri":null,"delegate_signature":{cs}}}"#
    );
    sign(iss, pj(&xs), &del_p(&id).unwrap())
}

#[test]
fn v1_1_key_lifecycle_truth_table_roles_and_round3_hardening() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let doc =
        pjson(&fs::read(dir.join("../../vectors/v1/golden-vectors.v1.json")).unwrap()).unwrap();
    let arr = doc.get("public_records").unwrap().as_array().unwrap();
    let g = |k: &str| {
        arr.iter()
            .find(|r| gs(r, "schema_version") == format!("common-knowledge.{k}.v1"))
            .unwrap()
            .clone()
    };
    let (proj, exp, ds, ckpt) = (g("project"), g("experiment"), g("dataset"), g("checkpoint"));
    let (contrib, rel, fork) = (g("contribution"), g("release"), g("fork"));
    let (t0, teff, trev, tc) = (NOW - 500_000, NOW - 200_000, NOW - 100_000, NOW - 499_980);
    let (k1, emp) = (pk(0x11), HashSet::new());
    let spm = |r: &JV, s: u8, p: &str| sign(s, mj(r, p), sp(r));
    let rs = |r: &JV, s: u8, ts: u64| spm(r, s, &format!(r#"{{"created_at":{ts}}}"#));
    let uri = |r: &JV| format!("pubky://{}{}", gs(r, "author_pubkey"), sp(r));
    let bg0 = |r: &[JV], d: &[JV]| build_g(r, d, None, Some(&emp), Some(NOW));
    let bga = |r: &[JV], d: &[JV], a: &JV| {
        let hs = HashSet::from([b3(a).unwrap()]);
        build_g(r, d, None, Some(&hs), Some(NOW)).unwrap()
    };
    let ra = |g: &Graph, r: &JV, p: &str| g.resolve_record_authority(r, Some(p)).map(|x| x.mode);
    let eq = |g: &Graph, r: &JV, m: AM| assert_eq!(ra(g, r, &k1).unwrap(), m);
    let no1 = |g: &Graph, r: &JV| assert!(ra(g, r, &k1).is_err());
    let bad_g = |r: &[JV], d: &[JV]| assert!(bg0(r, d).is_err());
    let bad_d = |d: &JV| assert!(v_del(d, None, Some(NOW)).is_err());
    let rev = |t, sq, pr, s, o| rm((t, sq, pr, "revoke"), (s, o, t), (None, "revoked", None));
    let rdf = |t, rf, s, d| {
        rm(
            (t, 1, None, "revoke_delegation"),
            (s, s, rf),
            (Some(d), "r", None),
        )
    };
    let rdl = |t, s, d| rdf(t, t, s, d);
    let p1j = format!(r#"{{"created_at":{t0},"updated_at":{t0}}}"#);
    let p1 = spm(&proj, 0x11, &p1j);
    let (p1u, p1b) = (uri(&p1), b3(&p1).unwrap());
    eq(&bg0(&[], &[]).unwrap(), &p1, AM::Direct);
    let r1 = rot(t0 + 1, 1, None, 0x11, 0x22, teff, Some(0x44));
    let r1b = v_rot(&r1, None, Some(NOW)).unwrap();
    let gr = bg0(sref(&r1), &[]).unwrap();
    let p2 = rs(&proj, 0x22, teff);
    eq(&gr, &p2, AM::Rotated);
    let (eid, cid, pk2, sl) = (tid(teff), tid(teff + 1), pk(0x22), gs(&exp, "project_slug"));
    let ep = format!("/pub/common-knowledge/v1/experiments/{sl}/{eid}.json");
    let ej = format!(
        r#"{{"experiment_id":"{eid}","created_at":{teff},"project_uri":"{p1u}","project_record_blake3":"{p1b}","coordinator_pubkey":"{pk2}"}}"#
    );
    let e_rot = sign(0x22, mj(&exp, &ej), &ep);
    eq(&gr, &e_rot, AM::Rotated);
    no1(&gr, &rs(&exp, 0x33, teff));
    let sb = gs(&ckpt, "step_bucket");
    let cp = format!("/pub/common-knowledge/v1/checkpoints/{sl}/{eid}/{sb}/{cid}.json");
    let (eu, eb, ct) = (uri(&e_rot), b3(&e_rot).unwrap(), teff + 1);
    let cj = format!(
        r#"{{"checkpoint_id":"{cid}","experiment_id":"{eid}","created_at":{ct},"project_uri":"{p1u}","project_record_blake3":"{p1b}","experiment_uri":"{eu}","experiment_record_blake3":"{eb}"}}"#
    );
    let ck_ok = sign(0x22, mj(&omit(&ckpt, "publisher_delegation"), &cj), &cp);
    let pc = |g| ParentAuthContext {
        key_graph: g,
        ..Default::default()
    };
    let va = |kg| v_auth(&ck_ok, &p1, Some(&e_rot), None, false, Some(NOW), pc(kg));
    assert!(va(Some(&gr)).is_ok() && va(None).is_err());
    no1(&gr, &rs(&proj, 0x22, teff - 1));
    no1(&gr, &rs(&proj, 0x11, teff));
    eq(&gr, &p1, AM::Direct);
    let bsig = format!(r#"{{"sig":"{}"}}"#, "A".repeat(86));
    let bs =
        String::from_utf8(cjcs(&mj(r1.get("new_key_signature").unwrap(), &bsig)).unwrap()).unwrap();
    let r_rsn = |n| {
        rm(
            (t0 + 2, 1, None, "revoke"),
            (0x11, 0x11, t0 + 2),
            (None, &"é".repeat(n), None),
        )
    };
    let br0 = mj(&r1, &format!(r#"{{"new_key_signature":{bs}}}"#));
    for br in [
        br0,
        rot(t0 + 2, 1, None, 0x11, 0x11, teff, None),
        r_rsn(513),
    ] {
        assert!(v_rot(&br, None, Some(NOW)).is_err());
    }
    assert!(v_rot(&r_rsn(300), None, Some(NOW)).is_ok());
    for bc in [
        rot(t0 + 3, 2, Some(&r1b), 0x22, 0x11, teff + 1, None),
        rot(t0 + 4, 1, None, 0x11, 0x33, teff + 1, None),
        rot(t0 + 5, 3, Some(&r1b), 0x22, 0x33, teff + 1, None),
        rev(trev + 1, 2, Some(&r1b), 0x33, 0x22),
    ] {
        bad_g(&[r1.clone(), bc], &[]);
    }
    let rv = rev(trev, 2, Some(&r1b), 0x44, 0x22);
    let g_rv = bg0(&[r1.clone(), rv.clone()], &[]).unwrap();
    no1(&g_rv, &rs(&proj, 0x22, trev));
    no1(&g_rv, &p2);
    eq(&bga(&[r1.clone(), rv.clone()], &[], &p2), &p2, AM::Rotated);
    let r_imm = rot(t0 + 6, 1, None, 0x33, 0x66, t0 + 6, None);
    let rv_s = rev(t0 + 7, 1, None, 0x77, 0x77);
    let gm = bg0(&[r_imm.clone(), rv_s.clone()], &[]).unwrap();
    assert_eq!(
        (ra(&gm, &r_imm, &pk(0x33)), ra(&gm, &rv_s, &pk(0x77))),
        (Ok(AM::Direct), Ok(AM::Direct))
    );
    bad_g(&[rv_s, rev(t0 + 8, 1, None, 0x77, 0x77)], &[]);
    let (c1, c2) = (
        ["ContributionRecord"],
        ["ContributionRecord", "ReproductionAttestation"],
    );
    let d1 = del(t0 + 10, 0x11, 0x55, &c2, t0 + 10, NOW, Some(&p1u));
    let (g_d, du, sd1) = (bg0(&[], sref(&d1)).unwrap(), uri(&d1), sref(&d1));
    let cp_ok = format!(
        r#"{{"created_at":{tc},"project_uri":"{p1u}","ext":{{"key_delegation_uri":"{du}"}}}}"#
    );
    let c_ok = spm(&contrib, 0x55, &cp_ok);
    eq(&g_d, &c_ok, AM::Delegated);
    let k3 = pk(0x33);
    let oob = format!("pubky://{k3}/pub/common-knowledge/v1/projects/o.json");
    let c_own = spm(
        &contrib,
        0x55,
        &format!(r#"{{"created_at":{tc},"project_uri":"{oob}"}}"#),
    );
    assert_eq!(
        g_d.resolve_record_authority(&c_own, None).unwrap().mode,
        AM::Direct
    );
    let ttl = t0 + 11 + MAX_TTL + 1;
    bad_d(&del(t0 + 11, 0x11, 0x55, &c1, t0 + 11, ttl, None));
    no1(&g_d, &rs(&c_ok, 0x55, NOW + 1));
    no1(
        &g_d,
        &spm(&c_ok, 0x55, &format!(r#"{{"project_uri":"{oob}"}}"#)),
    );
    for (ft, s) in [
        ("ProjectRecord", &proj),
        ("ExperimentRecord", &exp),
        ("DatasetManifest", &ds),
        ("CheckpointManifest", &ckpt),
        ("ReleaseRecord", &rel),
        ("ForkRecord", &fork),
        ("KeyRotationRecord", &r1),
        ("KeyDelegationRecord", &d1),
    ] {
        bad_d(&del(t0 + 12, 0x11, 0x55, &[ft], t0 + 12, NOW, None));
        no1(&g_d, &rs(s, 0x55, tc));
    }
    let did1 = gs(&d1, "delegation_id");
    let (rd_a, rd_v) = (rdl(t0 + 14, 0x33, did1), rdl(t0 + 15, 0x11, did1));
    eq(&bg0(sref(&rd_a), sd1).unwrap(), &c_ok, AM::Delegated);
    no1(&bg0(&[rd_a, rd_v], sd1).unwrap(), &c_ok);
    let miss = format!(r#"{{"revoked_delegation_blake3":"{}"}}"#, "0".repeat(64));
    let m0 = (t0 + 12, 1, None, "revoke_delegation");
    let rd_non = rm(m0, (0x11, 0x11, t0 + 12), (Some(did1), "m", Some(&miss)));
    eq(&bg0(sref(&rd_non), sd1).unwrap(), &c_ok, AM::Delegated);
    let g_rn = bg0(&[rd_non, rdl(t0 + 18, 0x11, did1)], sd1).unwrap();
    no1(&g_rn, &c_ok);
    let (r1v, rrv) = (vec![r1.clone()], vec![r1.clone(), rv.clone()]);
    for (mut all, rdr, anc) in [
        (r1v.clone(), rdf(teff, t0 + 15, 0x11, did1), false),
        (r1v, rdf(teff - 1, t0 + 15, 0x22, did1), false),
        (rrv, rdf(trev, t0 + 15, 0x22, did1), true),
    ] {
        all.push(rdr.clone());
        let g = if anc {
            bga(&all, sd1, &c_ok)
        } else {
            bg0(&all, sd1).unwrap()
        };
        no1(&g, &rdr);
        eq(&g, &c_ok, AM::Delegated);
    }
    let g_ds = bg0(sref(&rot(t0 + 12, 1, None, 0x55, 0x88, t0 + 25, None)), sd1).unwrap();
    eq(&g_ds, &c_ok, AM::Delegated);
    no1(&g_ds, &rs(&c_ok, 0x55, t0 + 25));
    let r2 = rot(t0 + 2, 2, Some(&r1b), 0x22, 0x99, teff + 10, Some(0x44));
    let r2b = v_rot(&r2, None, Some(NOW)).unwrap();
    let c3 = [r1.clone(), r2, rev(trev, 3, Some(&r2b), 0x44, 0x99)];
    no1(&bg0(&c3, sd1).unwrap(), &c_ok);
    eq(&bga(&c3, sd1, &c_ok), &c_ok, AM::Delegated);
    no1(&bg0(&[r1.clone(), rv.clone()], sd1).unwrap(), &c_ok);
    eq(&bga(&[r1, rv], sd1, &c_ok), &c_ok, AM::Delegated);
    let d_tr = del(t0 + 16, 0x55, 0x66, &c1, t0 + 16, NOW, None);
    bad_g(&[], &[d1, d_tr]);
    assert!(v_sig(&rs(&proj, 0x11, 8_999_000_000_000_000), None, None).is_err());
    assert!(build_g(&vec![JV::Null; MAX_R + 1], &[], None, None, Some(NOW)).is_err());
    let (ha, hb, hc) = ("a".repeat(64), "b".repeat(64), "c".repeat(64));
    let ss = format!(
        r#"{{"suite_id":"coding-bench-v1","task_count":50,"allow_network":false,"oracle_manifest_sha256":"{ha}","oracle_manifest_blake3":"{hb}","sealed_pool_digest_sha256":"{hc}"}}"#
    );
    let po = format!(r#"{{"dataset_role":"eval_oracle_suite","eval_oracle_suite":{ss}}}"#);
    let ds_o = mj(&ds, &po);
    assert!(v_role(&ds_o).is_ok());
    let sn = ss.replace("false", "true");
    let b1 = mj(&ds_o, &format!(r#"{{"eval_oracle_suite":{sn}}}"#));
    let p2 = format!(r#"{{"dataset_role":"training_corpus","eval_oracle_suite":{ss}}}"#);
    for bad_ds in [
        b1,
        mj(&ds, &p2),
        mj(&ds, r#"{"dataset_role":"documentation_bundle"}"#),
    ] {
        assert!(v_role(&bad_ds).is_err());
    }
}

#[test]
fn ck_core_cli_json_envelope_passthrough_and_exit_codes() {
    let run = |a: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_ck-core"))
            .args(a)
            .output()
            .unwrap()
    };
    for (args, rc, ok) in [
        (&["--json", "spdx-check", "Apache-2.0"][..], 0, true),
        (&["--json", "spdx-check", "GPL-3.0-only"][..], 2, false),
        (&["--json", "bogus"][..], 3, false),
    ] {
        let out = run(args);
        let j = pjson(&out.stdout).unwrap();
        let nil = if ok { "error" } else { "result" };
        assert_eq!(out.status.code(), Some(rc));
        assert_eq!(gs(&j, "schema_version"), "ck-cli-output-v1");
        assert_eq!(j.get("ok"), Some(&JV::Bool(ok)));
        assert_eq!(j.get("exit_code"), Some(&JV::Uint(rc as u64)));
        assert_eq!(j.get(nil), Some(&JV::Null));
    }
    let pt = run(&["spdx-check", "Apache-2.0", "--", "--json"]);
    assert_eq!((pt.status.code(), pt.stdout.is_empty()), (Some(3), true));
    let pa = [
        "--json",
        "spdx-check",
        "CC0-1.0",
        "--category",
        "dataset_and_base_weights",
        "--provenance",
        "us_gov_work",
    ];
    let pd = pjson(&run(&pa).stdout).unwrap();
    let pdr = pd.get("result").unwrap();
    assert_eq!(gs(pdr, "public_domain_provenance"), "us_gov_work");
    let fj = pjson(&run(&["--json", "fsm", "--help"]).stdout).unwrap();
    assert_eq!(gs(&fj, "schema_version"), "ck-cli-output-v1");
    assert_eq!(gs(&fj, "command"), "fsm");
}
