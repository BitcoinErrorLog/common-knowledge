// SPDX-License-Identifier: Apache-2.0

//! Golden-vector, RFC 8439/9180 HPKE, durable Grant Session, and Round 3 security tests.

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt as _;
use std::{
    collections::HashSet, fs, net::IpAddr, path::Path, path::PathBuf, process::Command, sync::Arc,
    thread,
};

use base64::{engine::general_purpose::URL_SAFE_NO_PAD as B64, Engine as _};
use ck_core::crypto::{record_canonical_blake3 as rb3, z32_encode};
use ck_core::jcs::{canonicalize_jcs as jcs, parse_strict_ijson as pijson, JsonValue as JV};
use ck_fsm::{fsm::*, rwe::*, FsmError};
use ed25519_dalek::{Signer as _, SigningKey};

fn jg<'a>(v: &'a JV, k: &str) -> &'a str {
    v.get(k).unwrap().as_str().unwrap()
}
fn js(s: &str) -> JV {
    JV::String(s.into())
}
fn hx(s: &str) -> Vec<u8> {
    hex::decode(s).unwrap()
}
fn sk(v: &JV, k: &str, nv: JV) -> JV {
    let mut m = v.as_object().unwrap().to_vec();
    m.retain(|(ek, _)| ek != k);
    m.push((k.into(), nv));
    JV::Object(m)
}
fn ma(v: &JV, k: &str, i: usize, f: impl FnOnce(&JV) -> JV) -> JV {
    let mut a = v.get(k).unwrap().as_array().unwrap().to_vec();
    a[i] = f(&a[i]);
    JV::Array(a)
}
fn rj_path(rec: &JV, seed: u8, path: &str, mods: &[(&str, JV)]) -> JV {
    let skey = SigningKey::from_bytes(&[seed; 32]);
    let pk = z32_encode(&skey.verifying_key().to_bytes());
    let mut b = sk(
        &rec.without_key("signature").unwrap(),
        "author_pubkey",
        js(&pk),
    );
    for (k, v) in mods {
        b = sk(&b, k, v.clone());
    }
    let jb = jcs(&b).unwrap();
    let pre = [ck_core::RECORD_SIG_DOMAIN, path.as_bytes(), b"\0", &jb].concat();
    let b3 = blake3::hash(&jb).to_hex().to_string();
    let sg = B64.encode(skey.sign(&pre).to_bytes());
    let sj = serde_json::json!({"alg":"Ed25519","signer":pk,"canonicalization":"JCS-RFC8785","canonical_storage_path":path,"payload_blake3":b3,"sig":sg});
    sk(&b, "signature", pijson(sj.to_string().as_bytes()).unwrap())
}
fn rj(rec: &JV, seed: u8, mods: &[(&str, JV)]) -> JV {
    let path = jg(rec.get("signature").unwrap(), "canonical_storage_path");
    rj_path(rec, seed, path, mods)
}
fn verify_loc_ret(ckpt: &JV, locs_override: Option<&[JV]>) -> VerifiedLocatorRetrieval {
    let locs =
        locs_override.unwrap_or_else(|| ckpt.get("bundle_locators").unwrap().as_array().unwrap());
    let bt = locs.iter().find(|l| jg(l, "scheme") == "btih-v2").unwrap();
    let hs = locs.iter().find(|l| jg(l, "scheme") == "https").unwrap();
    VerifiedLocatorRetrieval::verify(
        ckpt,
        locs_override,
        (jg(bt, "infohash_v2"), 1024),
        (jg(hs, "url"), 1024),
        jg(ckpt, "bundle_merkle_blake3"),
        None,
    )
    .unwrap()
}
fn verify_end(r: &JV, dom: &str, hop: u8, lr: &[f64], lp: &[f64]) -> VerifiedAutoForkEndorsement {
    VerifiedAutoForkEndorsement::verify(r, None, hop, dom, Some((lr, lp)), None).unwrap()
}
fn rs(r: &JV, s: u8, ps: &[(&str, &str)]) -> (JV, String) {
    let m: Vec<_> = ps.iter().map(|&(k, v)| (k, js(v))).collect();
    let v = rj(r, s, &m);
    let h = rb3(&v).unwrap();
    (v, h)
}
fn golden_loss_series() -> (Vec<f64>, Vec<f64>) {
    let (r0, p0) = (3.4105f64, 3.4108f64);
    let r1 = 0.00091f64 / 0.000267f64;
    let p1 = r1 + 0.00091f64;
    let d_m = (20.0 * 0.00042 - (p0 - r0) - 0.00091) / 18.0;
    let rel_m = (20.0 * 0.000123 - (p0 - r0) / r0 - 0.000267) / 18.0;
    let r_m = d_m / rel_m;
    let mut lr = vec![r0, r1];
    let mut lp = vec![p0, p1];
    lr.extend([r_m; 18]);
    lp.extend([r_m + d_m; 18]);
    (lr, lp)
}
fn ai<'a>(r: &'a JV, d: &str, h: u8) -> AttestationInput<'a> {
    AttestationInput {
        record: r,
        fetched_uri: None,
        homeserver_domain: d.into(),
        wot_hop: h,
        loss_ref: None,
        loss_repro: None,
    }
}
fn ai_loss<'a>(r: &'a JV, d: &str, h: u8, lr: &[f64], lp: &[f64]) -> AttestationInput<'a> {
    AttestationInput {
        record: r,
        fetched_uri: None,
        homeserver_domain: d.into(),
        wot_hop: h,
        loss_ref: Some(lr.to_vec()),
        loss_repro: Some(lp.to_vec()),
    }
}
fn mk_s(b: &PrivateFsmState, q: (u64, u64, bool), st: &str, fu: Option<&str>) -> PrivateFsmState {
    let mut s = b.clone();
    (s.state_seq, s.local_checkpoint_seq, s.hard_violation_locked) = q;
    (s.fsm_state, s.fork_target_uri) = (st.into(), fu.map(str::to_owned));
    s.hard_violation_evidence_blake3 = q.2.then(|| "e".repeat(64));
    s.warning_deadline_unix_ms = b.warning_deadline_unix_ms.filter(|_| st == "WARNING");
    s.healthy_since_unix_ms = b.healthy_since_unix_ms.filter(|_| st == "HEALTHY");
    s
}
fn u_of(v: &JV) -> String {
    format!(
        "pubky://{}{}",
        jg(v, "author_pubkey"),
        jg(v.get("signature").unwrap(), "canonical_storage_path")
    )
}
fn cli(d: Option<&Path>, s: &str) -> std::process::Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ck-fsm"));
    if let Some(p) = d {
        c.current_dir(p);
    }
    c.args(s.split_whitespace()).output().unwrap()
}

#[test]
fn rwe_hpke_sessions_cli_and_fsm_round3_suite() {
    use ComputeAction::*;
    use PaykitAction::*;
    let td = std::env::temp_dir().join(format!("ck-fsm-t-{}", std::process::id()));
    let _ = fs::remove_dir_all(&td);
    fs::create_dir_all(&td).unwrap();
    let okc = |d, s: &str| cli(d, s).status.success();

    let rk: [u8; 32] = hx("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f")
        .try_into()
        .unwrap();
    let rn: [u8; 12] = hx("070000004041424344454647").try_into().unwrap();
    let ra = hx("50515253c0c1c2c3c4c5c6c7");
    let rpt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    let rexp = hx("d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d63dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b3692ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc3ff4def08e4b7a9de576d26586cec64b61161ae10b594f09e26a7e902ecbd0600691");
    let rgot = chacha20poly1305_seal(&rk, &rn, &ra, rpt);
    assert!(rgot == rexp && chacha20poly1305_open(&rk, &rn, &ra, &rgot).unwrap() == rpt);
    let ie = hx("4270e54ffd08d79d5928020af4686d8f6b7d35dbe470265f1f5aa22816ce860e");
    let ir = hx("668b37171f1072f3cf12ea8a236a45df23fc13b82af3609ad1e354f6ef817550");
    let ((ske, pke), (skr, pkr)) = (hpke_derive_keypair(&ie), hpke_derive_keypair(&ir));
    let inf = hx("4f6465206f6e2061204772656369616e2055726e");
    let aad = hx("436f756e742d30");
    let pt = hx("4265617574792069732074727574682c20747275746820626561757479");
    let (enc, ct) = hpke_seal_base_with_ephemeral(&pkr, &inf, &aad, &pt, &ske).unwrap();
    let eh = "70d38d79781fecc84e9cd20c48dd3e1029f26d46f329dc98130462f06f2d541b";
    let ch = "b09c2de7992b3617039b7e9d0700d5e9b071748611f58d7be831f04afd8188be600b4ed076e5b4bd4ef907cc4a";
    let op = hpke_open_base(&enc, &skr, &inf, &aad, &ct).unwrap();
    assert!(enc == pke && hex::encode(enc) == eh && hex::encode(&ct) == ch && op == pt);

    let gpath =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vectors/v1/golden-vectors.v1.json");
    let g = pijson(&fs::read(gpath).unwrap()).unwrap();
    let sd = g.get("test_seeds").unwrap();
    let ow = jg(sd.get("coordinator").unwrap(), "pubkey_z32");
    let oth = jg(sd.get("fork_coordinator").unwrap(), "pubkey_z32");
    let pv = g.get("private_records").unwrap().as_array().unwrap();
    let [p1, p2, fs_b] = [0, 1, 2].map(|i| jcs(&pv[i]).unwrap());
    for (k, b) in [("node_policy", &p1), ("sponsor_allowances", &p2)] {
        validate_private_record_json(k, b).unwrap();
    }
    let mut st: PrivateFsmState = serde_json::from_slice(&fs_b).unwrap();
    st.validate().unwrap();
    let st0 = st.clone();
    let scs = ["/priv/common-knowledge/v1/", "/priv/social/v1/mutes/"];
    let bun = ScopedEncryptionKeyBundle::from_identity_secret(&[0x11; 32], &scs).unwrap();
    let dk = |p: &str| bun.derive_for_path(p).unwrap();
    let p_fs = fsm_state_path(&st.project_slug, &st.device_id).unwrap();
    let k_fs = dk(&p_fs);
    let dbg = format!("{bun:?}");
    let n1 = dk("/priv/common-knowledge/v1/caf\u{00e9}.enc");
    let n2 = dk("/priv/common-knowledge/v1/cafe\u{0301}.enc");
    assert!(dbg.contains(scs[0]) && !dbg.contains("17, 17") && n1 != n2);
    assert!(bun.derive_for_path("/priv/other/a.enc").is_err());
    let (pc, cst) = (st.nonce_write_counter, NonceCounterStore(td.join("ctr")));
    let sw = seal_fsm_state_persisted(&k_fs, ow, &p_fs, &mut st, &cst).unwrap();
    let ok_o =
        open_private_binary(&k_fs, ow, &p_fs, &sw).unwrap() == serde_json::to_vec(&st).unwrap();
    let bad_o = open_private_binary(&k_fs, oth, &p_fs, &sw).is_err();
    assert!(sw.starts_with(PRIV_HEADER) && st.nonce_write_counter == pc + 1 && ok_o && bad_o);
    let ip = "/priv/common-knowledge/v1/index/8/g0/hot";
    let ne = seal_private_binary(&k_fs, ow, &p_fs, &fs_b, MAX_NONCE_WRITE_COUNTER);
    let ie2 = seal_private_binary(&dk(ip), ow, ip, b"idx", 0);
    let ib = IndexSealer::seal(&bun, ip, b"saved-index-v8").unwrap();
    assert!(matches!(ne, Err(FsmError::NonceCeilingExceeded(_))));
    assert!(matches!(ie2, Err(FsmError::IndexSealerBoundary(_))));
    assert!(
        !ib.starts_with(PRIV_HEADER)
            && IndexSealer::open(&bun, ip, &ib).unwrap() == b"saved-index-v8"
    );

    let (cid, g5) = ("common-knowledge.app", STANDARD_5_SCOPE_GRANT);
    let r5 = validate_rwe_grant_profile(g5, cid, true).unwrap();
    assert!((r5.hpke_wire_bytes, r5.headroom_bytes) == (1_401, 647));
    for c in [
        g5.replace("v1/:rwe", ":rwe"),
        g5.replace("tags/:rw", "tags/:rwe"),
        format!("{g5},/priv/extra/secret/:rwe"),
    ] {
        assert!(validate_rwe_grant_profile(&c, cid, true).is_err());
    }
    let usk = SigningKey::from_bytes(&[0x31; 32]);
    let csk = SigningKey::from_bytes(&[0x32; 32]);
    let uz = z32_encode(&usk.verifying_key().to_bytes());
    let cz = z32_encode(&csk.verifying_key().to_bytes());
    let (rx_sk, rx_pk) = hpke_derive_keypair(&[0x44; 32]);
    let (w_sk, _) = hpke_derive_keypair(&[0x45; 32]);
    let (t0, id3) = (1_797_768_000u64, (uz.as_str(), cid, cz.as_str()));
    let wire = seal_grant_approval_v1(&usk, &cz, &rx_pk, (g5, cid), (t0, 3_600, true)).unwrap();
    let mut rt = GrantAuthRuntime::default();
    let oa = |r: &mut GrantAuthRuntime, w, k, t| r.open_approval(w, k, id3, (t, true));
    let bad_oa = [
        (&wire[..], &w_sk, t0 + 10),
        (b"bare.jws", &rx_sk, t0 + 10),
        (&wire[..], &rx_sk, t0 + 3601),
    ];
    for (w, k, t) in bad_oa {
        assert!(oa(&mut rt, w, k, t).is_err());
    }
    let vga = oa(&mut rt, &wire, &rx_sk, t0 + 10).unwrap();
    assert!(oa(&mut rt, &wire, &rx_sk, t0 + 10).is_err());
    let aud = "https://hs.example/auth/grant/session";
    let pop = sign_grant_pop(&csk, &vga.grant_jws, aud, t0 + 100).unwrap();
    let ex = |r: &mut GrantAuthRuntime| r.exchange_session(&vga.grant_jws, &pop, aud, t0 + 100);
    let sess = ex(&mut rt).unwrap();
    let br = sess.bearer_token.as_str();
    let reqs = [
        ("PUT", p_fs.as_str(), t0 + 150, true),
        ("DELETE", &p_fs, t0 + 150, true),
        ("PUT", "/priv/other/x.enc", t0 + 150, false),
        ("PUT", &p_fs, sess.expires_at_sec, false),
    ];
    for (m, p, t, ok) in reqs {
        assert!(rt.authorize_request(br, m, &uz, p, t).is_ok() == ok);
    }
    rt.revoke_grant(&vga.jti);
    assert!(!format!("{sess:?}").contains(br) && ex(&mut rt).is_err());
    assert!(rt
        .authorize_request(br, "PUT", &uz, &p_fs, t0 + 150)
        .is_err());

    let dp = |n: &str| td.join(n).display().to_string();
    let (is, os, ss, cs, gss) = (dp("in"), dp("out"), dp("sec"), dp("cf"), dp("g.json"));
    fs::write(td.join("in"), &fs_b).unwrap();
    fs::write(td.join("sec"), hex::encode([0x11u8; 32])).unwrap();
    let o1 = cli(
        None,
        &format!("fsm open {is} --owner {ow} --path {p_fs} --secret-hex 11"),
    );
    assert!(
        !o1.status.success()
            && String::from_utf8_lossy(&o1.stderr).contains("--secret-hex forbidden")
    );
    let pre = format!("fsm seal {is} --out {os} --owner {ow} --path {p_fs}");
    let ok_s = format!("{pre} --counter-file {cs} --secret-file {ss}");
    let sb = |b: &[u8]| {
        fs::write(td.join("in"), b).unwrap();
        okc(None, &ok_s)
    };
    let sv = |q, u| serde_json::to_vec(&mk_s(&st0, (q, 1, false), "FORKED", Some(u))).unwrap();
    assert!(!okc(None, &format!("{pre} --counter 1 --secret-file {ss}")));
    assert!(sb(&fs_b) && !sb(&fs_b) && !sb(b"{\"x\":1}"));
    assert!(sb(&sv(10, &st0.project_uri)) && !sb(&sv(11, &st0.experiment_uri)));
    let gr = &vga.grant_jws;
    let pop2 = sign_grant_pop(&csk, gr, aud, t0 + 120).unwrap();
    let pop3 = sign_grant_pop(&csk, gr, aud, t0 + 125).unwrap();
    let ac = |sf: &str, pp: &str, t: u64| {
        format!("fsm authorize-req {sf} --grant {gr} --pop {pp} --aud {aud} --method PUT --owner {uz} --path {p_fs} --now {t}")
    };
    let sf = format!("--state-file {gss}");
    let (au2, au3) = (ac(&sf, &pop2, t0 + 120), ac(&sf, &pop3, t0 + 125));
    let seq_cli = [
        (ac("", &pop2, t0 + 120), false),
        (au2.clone(), false),
        (format!("fsm init-grant-state {sf}"), true),
        (au2.clone(), true),
        (au2, false),
        (format!("fsm revoke-grant {sf} --jti {}", vga.jti), true),
        (au3.clone(), false),
    ];
    for (cmd, want) in seq_cli {
        assert!(okc(None, &cmd) == want);
    }
    fs::write(td.join("g.json"), b"{tampered").unwrap();
    assert!(!okc(None, &au3) && parent_sync_dir(Path::new("bare.json")) == Path::new("."));
    let root_g = serde_json::json!({"seen_approvals":[],"revoked":[],"pop_jtis":[],"sessions":{"t":{"bearer_token":"t","owner_z32":uz,"grant_jti":"j1","scopes":[["/","rwe"]],"expires_at_sec":t0 + 600}}});
    fs::write(td.join("g_root.json"), root_g.to_string()).unwrap();
    assert!(GrantAuthRuntime::with_state_file(&td.join("g_root.json"), false, |_| Ok(())).is_err());
    assert!(parent_sync_dir(Path::new("/a/b.json")) == Path::new("/a"));
    fs::write(td.join("in"), &fs_b).unwrap();
    let bc = format!("fsm seal {is} --out bare.enc --owner {ow} --path {p_fs} --counter-file bare.ctr --secret-file {ss}");
    assert!(okc(Some(&td), &bc) && td.join("bare.enc").exists());
    #[cfg(unix)]
    {
        let md = fs::metadata(td.join("g.json")).unwrap();
        let nr = td.join("nr_dir");
        fs::create_dir_all(&nr).unwrap();
        let sp = |m| fs::set_permissions(&nr, fs::Permissions::from_mode(m)).unwrap();
        sp(0o300);
        let ro = fs::File::open(&nr).is_ok();
        let ok = okc(Some(&nr), "fsm init-grant-state --state-file b.json");
        sp(0o700);
        assert!((md.permissions().mode() & 0o777) == 0o600 && (ro || !ok));
    }

    let (bms, bsec) = (1_797_773_400_000u64, 1_797_773_400u64);
    let s2 = |r: &JV| stage2_validate_authorized_content(r, None).is_ok();
    let pr = g.get("public_records").unwrap().as_array().unwrap();
    let (proj, ds, exp, ck0) = (&pr[0], &pr[1], &pr[2], &pr[3]);
    let (ck1, mr, att) = (&pr[5], &pr[7], &pr[8]);
    let (fp, fe_r, fc_r, fr) = (&pr[12], &pr[13], &pr[14], &pr[15]);
    let ck1d = ck1.without_key("publisher_delegation").unwrap();
    assert!(pr.iter().all(s2) && !s2(&sk(proj, "extra", JV::Int(1))));
    let q0 = (st0.state_seq, st0.local_checkpoint_seq, false);
    let pst = mk_s(&st0, q0, "PAUSED", None);
    let (furi, fb3) = (u_of(fr), rb3(fr).unwrap());
    let (np_uri, nc_uri, nc_b3) = (u_of(fp), u_of(fc_r), rb3(fc_r).unwrap());
    let nc_bmk = jg(fc_r, "bundle_merkle_blake3");
    let tp = [
        ("project_uri", np_uri.as_str()),
        ("target_uri", nc_uri.as_str()),
        ("target_record_blake3", nc_b3.as_str()),
        ("target_bundle_merkle_blake3", nc_bmk),
    ];
    let (glr, glp) = golden_loss_series();
    let [e1, e2, e3] = [0x71, 0x72, 0x73].map(|s| rs(att, s, &tp).0);
    let ends = vec![
        verify_end(&e1, "h1.org", 1, &glr, &glp),
        verify_end(&e2, "h2.org", 2, &glr, &glp),
        verify_end(&e3, "h3.org", 2, &glr, &glp),
    ];
    let inh_locs = fr
        .get("inherited_checkpoint_locators")
        .unwrap()
        .as_array()
        .unwrap();
    let mut fc = ForkCandidate {
        fork_record: fr,
        fork_fetched_uri: None,
        parent: (proj, exp, ck1),
        next: (fp, fe_r, fc_r),
        inherited_retrieval: verify_loc_ret(ck1, Some(inh_locs)),
        new_checkpoint_retrieval: verify_loc_ret(fc_r, None),
        endorsements: ends,
    };
    let (es, afm) = (HashSet::new(), ("auto_follow_quorum", 4, None));
    let vt = select_auto_fork_candidate(&pst, afm, std::slice::from_ref(&fc), &es).unwrap();
    assert!(vt.fork_uri() == furi);
    // Missing external loss series (None) and mid-series spike must fail closed at endorsement verification.
    assert!(VerifiedAutoForkEndorsement::verify(&e1, None, 1, "h1.org", None, None).is_err());
    let mut glp_spike = glp.clone();
    glp_spike[14] += 0.5;
    assert!(VerifiedAutoForkEndorsement::verify(
        &e1,
        None,
        1,
        "h1.org",
        Some((&glr, &glp_spike)),
        None
    )
    .is_err());
    let cke = e1.get("checks").unwrap();
    let lvu = ma(cke, "locators_verified", 1, |l| {
        sk(l, "reachable", JV::Bool(false))
    });
    let c_np = sk(cke, "zero_pickle_verified", JV::Bool(false));
    let c_ur = sk(cke, "locators_verified", lvu);
    let bad_es = [
        sk(&e1, "t", JV::Int(1)),
        rj(&e1, 0x71, &[("checks", c_np)]),
        rj(&e1, 0x71, &[("checks", c_ur)]),
    ];
    for er in &bad_es {
        assert!(VerifiedAutoForkEndorsement::verify(
            er,
            None,
            1,
            "h1.org",
            Some((&glr, &glp)),
            None
        )
        .is_err());
    }
    assert!(VerifiedAutoForkEndorsement::verify(
        &e1,
        None,
        1,
        "h1.org",
        Some((&[3.4105; 20], &[3.9; 20])),
        None
    )
    .is_err());
    fc.endorsements.clear();
    let lin_v = |u: &str, b: &str| {
        pijson(
            serde_json::json!([{"fork_uri": u, "fork_record_blake3": b}])
                .to_string()
                .as_bytes(),
        )
        .unwrap()
    };
    let str_lin = rj(fr, 0x22, &[("fork_lineage", JV::Array(vec![js(&furi)]))]);
    let sl = ma(fr, "inherited_checkpoint_locators", 1, |l| {
        sk(l, "url", js("https://hs.pubky.app/ck/"))
    });
    assert!(!s2(&str_lin));
    let bad_fs = [
        rj(fr, 0x22, &[("parent_project_uri", js(&furi))]),
        rj(mr, 0x22, &[]),
        str_lin,
        rj(fr, 0x22, &[("fork_lineage", lin_v(&furi, &fb3))]),
        rj(fr, 0x22, &[("inherited_checkpoint_locators", sl)]),
    ];
    for r in &bad_fs {
        let mut c = fc.clone();
        c.fork_record = r;
        assert!(verify_fork_target(&pst, &c, None).is_err());
    }
    let bypass_urls = [
        "https://hs.pubky.app./ck/",
        "https://synonym.to./ck/",
        "https://localhost./ck/",
        "https://100.64.0.1/ck/",
        "https://0x7f.0.0.1/ck/",
        "https://0177.0.0.1/ck/",
        "https://127.1/ck/",
        "https://[::ffff:127.0.0.1]/ck/",
    ];
    for u in bypass_urls {
        assert!(!is_non_synonym_https_host(u), "must reject {u}");
        let bl = ma(fr, "inherited_checkpoint_locators", 1, |l| {
            sk(l, "url", js(u))
        });
        let bfr = rj(fr, 0x22, &[("inherited_checkpoint_locators", bl)]);
        let mut c = fc.clone();
        c.fork_record = &bfr;
        assert!(verify_fork_target(&pst, &c, None).is_err(), "fork {u}");
    }
    for u in [
        "https://[::1]/ck/",
        "https://[fe80::1]/ck/",
        "https://[2001:db8::1]/ck/",
        "https://127.0.0.0x1/ck/",
        "https://foo.onion/ck/",
        "https://foo.local/ck/",
        "https://user@mirror.example.net/ck/",
        "https://mirror.example.net:+443/ck/",
        "https://mirror.example.net:0/ck/",
    ] {
        assert!(!is_non_synonym_https_host(u), "must reject {u}");
    }
    for u in [
        "https://community-mirror.example.net/ck/",
        "https://1.1.1.1/ck/",
        "https://[2606:4700:4700::1111]:443/ck/",
    ] {
        assert!(is_non_synonym_https_host(u), "must allow {u}");
    }
    for bad_port_url in [
        "https://mirror.example.net:+443/ck/",
        "https://mirror.example.net:0/ck/",
    ] {
        let bl = ma(fr, "inherited_checkpoint_locators", 1, |l| {
            sk(l, "url", js(bad_port_url))
        });
        assert!(!s2(&rj(fr, 0x22, &[("inherited_checkpoint_locators", bl)])));
    }
    let au = "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/forks/olmicro-150m-diloco/0036645WWK300.json";
    let ab = "b".repeat(64);
    let (pp_f, pb) = rs(
        proj,
        0x11,
        &[("parent_fork_uri", au), ("parent_fork_blake3", &ab)],
    );
    let (pe_f, eb) = rs(exp, 0x11, &[("project_record_blake3", &pb)]);
    let (pc_f, cb) = rs(
        &ck1d,
        0x11,
        &[
            ("project_record_blake3", &pb),
            ("experiment_record_blake3", &eb),
        ],
    );
    let cu = u_of(&pc_f);
    let (nc_f, nb) = rs(
        fc_r,
        0x55,
        &[
            ("parent_checkpoint_uri", &cu),
            ("parent_checkpoint_blake3", &cb),
        ],
    );
    let fr_p = [
        ("parent_project_blake3", pb.as_str()),
        ("parent_experiment_blake3", &eb),
        ("parent_checkpoint_uri", &cu),
        ("parent_checkpoint_blake3", &cb),
        ("new_checkpoint_blake3", &nb),
    ];
    let fr_ok = rj(
        &rs(fr, 0x55, &fr_p).0,
        0x55,
        &[("fork_lineage", lin_v(au, &ab))],
    );
    let fr_el = rj(&fr_ok, 0x55, &[("fork_lineage", JV::Array(vec![]))]);
    let mut pst_f = pst;
    (
        pst_f.last_verified_checkpoint_uri,
        pst_f.last_verified_checkpoint_blake3,
    ) = (cu, cb);
    let fr_ok_inh = fr_ok
        .get("inherited_checkpoint_locators")
        .unwrap()
        .as_array()
        .unwrap();
    let mut c_ok = ForkCandidate {
        fork_record: &fr_ok,
        parent: (&pp_f, &pe_f, &pc_f),
        next: (fp, fe_r, &nc_f),
        inherited_retrieval: verify_loc_ret(&pc_f, Some(fr_ok_inh)),
        new_checkpoint_retrieval: verify_loc_ret(&nc_f, None),
        ..fc
    };
    assert!(verify_fork_target(&pst_f, &c_ok, None).is_ok());
    c_ok.fork_record = &fr_el;
    assert!(verify_fork_target(&pst_f, &c_ok, None).is_err());

    let hi = |now: u64| {
        let mut t = TickInputs::default();
        (t.now_unix_ms, t.elapsed_since_last_tick_ms) = (now, 10_000);
        (t.latest_checkpoint_step, t.latest_checkpoint_created_at_sec) = (500, Some(now / 1_000));
        (
            t.license_clean,
            t.format_safe,
            t.independent_mirrors,
            t.wot_attestations,
        ) = (true, true, 3, 2);
        t
    };
    let mut fsm = CredibleExitFsm::new(st0.clone(), FsmConfig::default()).unwrap();
    assert!(fsm.tick(&hi(bms + 10_000)).unwrap().0 == Continue);
    let mut stl = hi(bms + 20_000);
    stl.latest_checkpoint_created_at_sec = Some(bsec - 4_000);
    let a1 = fsm.tick(&stl).unwrap();
    let dl0 = fsm.state.warning_deadline_unix_ms.unwrap();
    let seq0 = fsm.state.state_seq;
    assert!(fsm.state.fsm_state == "WARNING" && a1.1 == Defer && dl0 == bms + 620_000);
    assert!(fsm.effective_warning_deadline_ms(bms - 500_000) == Some(bms + 100_000));
    assert!(fsm.state.state_seq == seq0);
    let (mut fsm_c, mut rb) = (fsm.clone(), stl);
    rb.now_unix_ms = bms - 500_000;
    fsm_c.tick(&rb).unwrap();
    assert!(fsm_c.state.warning_deadline_unix_ms == Some(bms + 100_000));
    rb.now_unix_ms = bms + 100_000;
    assert!(fsm_c.tick(&rb).unwrap().0 == Halt && fsm_c.state.fsm_state == "PAUSED");
    let mut off = hi(bms + 70_000);
    (off.offline, off.elapsed_since_last_tick_ms) = (true, 50_000);
    fsm.tick(&off).unwrap();
    let dl1 = dl0 + 50_000;
    fsm.tick(&hi(dl1 - 350_000)).unwrap();
    assert!(fsm.tick(&hi(dl1)).unwrap().0 == Halt);
    let mut fsm_p = fsm.clone();
    let exp_p = fsm_p.state.allowance_end_deadline_unix_ms.unwrap();
    fsm_p.state.healthy_since_unix_ms = Some(exp_p);
    let w_ae = LocalStateWal(td.join("wal_ae"));
    fsm_p.commit_to_wal(&w_ae).unwrap();
    let (ap, anc_ae) = fsm_p.tick_and_commit(&hi(exp_p + 310_000), &w_ae).unwrap();
    assert!(
        ap.0 == Continue
            && ap.1 == EmitAllowanceEnd
            && fsm_p.state.fsm_state == "HEALTHY"
            && anc_ae.allowance_ended
    );
    // Restart from WAL: allowance_ended MUST persist across restart without ExecuteWithinBounds.
    let recovered_state = fsm_p.state.clone();
    drop(fsm_p);
    let mut fsm_re = CredibleExitFsm::from_wal(&w_ae, FsmConfig::default())
        .unwrap()
        .unwrap();
    assert!(fsm_re.allowance_ended());
    let (ap_re, anc_re) = fsm_re.tick_and_commit(&hi(exp_p + 320_000), &w_ae).unwrap();
    assert!(ap_re.0 == Continue && ap_re.1 == EmitAllowanceEnd && anc_re.allowance_ended);
    // Restart directly from recovered PrivateFsmState (without WAL) also preserves allowance_ended.
    let mut fsm_st_re = CredibleExitFsm::new(recovered_state, FsmConfig::default()).unwrap();
    assert!(fsm_st_re.allowance_ended());
    assert!(fsm_st_re.tick(&hi(exp_p + 320_000)).unwrap().1 == EmitAllowanceEnd);
    // Tampering allowance_ended true->false in WAL must fail closed via anchor_blake3.
    let w_ae_raw = fs::read_to_string(&w_ae.0).unwrap();
    let w_ae_tamp = LocalStateWal(td.join("wal_ae_tamp"));
    fs::write(
        &w_ae_tamp.0,
        w_ae_raw.replace("\"allowance_ended\":true", "\"allowance_ended\":false"),
    )
    .unwrap();
    assert!(matches!(
        w_ae_tamp.load(),
        Err(FsmError::RollbackDetected(_))
    ));
    // Explicit reauthorization clears allowance_ended in WAL and survives subsequent restart.
    let anc_reauth = fsm_re
        .reauthorize_allowance(exp_p + 330_000, Some(&w_ae))
        .unwrap()
        .unwrap();
    assert!(!anc_reauth.allowance_ended && !fsm_re.allowance_ended());
    let mut fsm_re2 = CredibleExitFsm::from_wal(&w_ae, FsmConfig::default())
        .unwrap()
        .unwrap();
    assert!(!fsm_re2.allowance_ended());
    assert!(fsm_re2.tick(&hi(exp_p + 340_000)).unwrap().1 == ExecuteWithinBounds);
    assert!(fsm.tick(&hi(dl1 + 310_000)).unwrap().0 == Continue);
    let tv = dl1 + 400_000;
    let mut hv = hi(tv);
    (
        hv.authorized_hard_violation_blake3,
        hv.operator_approved_fork,
    ) = (Some("a".repeat(64)), Some(vt.clone()));
    assert!(
        fsm.tick(&hv).unwrap().0 == Halt
            && fsm.state.fsm_state == "PAUSED"
            && fsm.state.hard_violation_locked
    );
    assert!(fsm.reauthorize_allowance(tv + 1_000, None).is_err());
    // Hard violation honors the 5-minute EMERGENCY_ALLOWANCE_END_MS grace window before latching allowance_ended.
    assert!(
        !CredibleExitFsm::new(fsm.state.clone(), FsmConfig::default())
            .unwrap()
            .allowance_ended()
    );
    assert!(fsm.tick(&hi(tv + 350_000)).unwrap().1 == EmitAllowanceEnd);
    let mut fk = hi(tv + 710_000);
    fk.operator_approved_fork = Some(vt);
    assert!(fsm.tick(&fk).unwrap().0 == SwitchToFork && fsm.state.fsm_state == "FORKED");
    let fk_snap = fsm.state.clone();
    let mut fk_off = hi(tv + 720_000);
    fk_off.offline = true;
    assert!(fsm.tick(&fk_off).unwrap().0 == SwitchToFork && fsm.state == fk_snap);
    assert!(mk_s(&st0, (5, 1, false), "HEALTHY", Some(&furi))
        .validate()
        .is_err());

    let mut hist = CheckpointHistoryIndex::default();
    let eh = CheckpointHistoryIndex::default();
    hist.insert_record(ck1).unwrap();
    let p3 = (proj, Some(exp), Some(ck0));
    let ing =
        |v: &JV, h| ingest_authorized_record(&jcs(v).unwrap(), None, p3, h, (0, 0, None), None);
    let is_hv = |o| matches!(o, IngestOutcome::AuthorizedHardViolation { .. });
    let rc1 = |k, v| rj(&ck1d, 0x11, &[(k, v)]);
    let bcl = pijson(br#"{"first_party_spdx":"Apache-2.0","third_party_code_spdx_set":["GPL-3.0-only"],"dataset_and_base_weights_spdx_set":["CC-BY-NC-4.0"],"sbom_blake3":"801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb"}"#).unwrap();
    let eq_m = [
        ("global_step", JV::Int(501)),
        ("bundle_merkle_blake3", js(&"c".repeat(64))),
    ];
    let f0 = |f: fn(&JV) -> JV| rc1("files", ma(ck1, "files", 0, f));
    let bic = JV::Array(vec![JV::Object(vec![("x".into(), JV::Int(1))])]);
    for k in ["rng_state_summary", "included_contributions"] {
        assert!(is_hv(ing(
            &rj(&ck1d.without_key(k).unwrap(), 0x11, &[]),
            &eh
        )));
    }
    for b in [
        rc1("transitive_license_closure", bcl),
        f0(|f| f.without_key("pieces_root").unwrap()),
        f0(|f| sk(f, "role", js("bogus"))),
        rc1("included_contributions", bic),
    ] {
        assert!(is_hv(ing(&b, &eh)));
    }
    assert!(is_hv(ing(&rj(&ck1d, 0x11, &eq_m), &hist)));
    let v_z0 = f0(|f| sk(f, "byte_length", JV::Int(0)));
    let v_zn = f0(|f| sk(&sk(f, "byte_length", JV::Int(0)), "pieces_root", JV::Null));
    let ok_ck = matches!(
        ing(ck1, &eh),
        IngestOutcome::AcceptedAuthorized {
            checkpoint_seq: Some(1),
            ..
        }
    );
    let sh_np = ma(ds, "shards", 0, |s| {
        sk(
            s,
            "provenance",
            s.get("provenance")
                .unwrap()
                .without_key("public_domain_provenance")
                .unwrap(),
        )
    });
    let ok_ds = matches!(
        ingest_authorized_record(
            &jcs(ds).unwrap(),
            None,
            (proj, Some(exp), None),
            &eh,
            (0, 0, None),
            None,
        ),
        IngestOutcome::AcceptedAuthorized { .. }
    );
    // Stage-2-valid dataset re-signed with different digest must be dropped when exp pins original record_blake3.
    let ds_alt = rj(ds, 0x11, &[("created_at", JV::Uint(1_797_773_400_000_001))]);
    let o_ds_pin_valid = ingest_authorized_record(
        &jcs(&ds_alt).unwrap(),
        None,
        (proj, Some(exp), None),
        &eh,
        (0, 0, None),
        None,
    );
    assert!(matches!(
        o_ds_pin_valid,
        IngestOutcome::DroppedUnauthorized(_)
    ));
    let bds_rec = rj(ds, 0x11, &[("shards", sh_np)]);
    let bds = jcs(&bds_rec).unwrap();
    // Unpinned mutated dataset is dropped at Stage 1 because record_blake3 mismatches exp.
    let o_ds_unpinned =
        ingest_authorized_record(&bds, None, (proj, Some(exp), None), &eh, (0, 0, None), None);
    assert!(matches!(
        o_ds_unpinned,
        IngestOutcome::DroppedUnauthorized(_)
    ));
    // Pinned mutated dataset passes Stage 1 and fails Stage 2 provenance as AuthorizedHardViolation.
    let bds_b3 = rb3(&bds_rec).unwrap();
    let dref_bad = sk(
        exp.get("dataset_manifest_ref").unwrap(),
        "record_blake3",
        js(&bds_b3),
    );
    let exp_bad = rj(exp, 0x11, &[("dataset_manifest_ref", dref_bad)]);
    let o_ds = ingest_authorized_record(
        &bds,
        None,
        (proj, Some(&exp_bad), None),
        &eh,
        (0, 0, None),
        None,
    );
    assert!(ok_ds && !s2(&v_z0) && s2(&v_zn) && ok_ck && is_hv(o_ds));
    // Conjunctive shard provenance accepts canonical sorted AND; rejects OR/WITH/parens/unsorted/dup/missing PD!
    let mk_conj = |lic: &str, expr: &str, leaves: &[&str], with_pd: bool| {
        let mut p = sk(
            ds.get("shards").unwrap().as_array().unwrap()[0]
                .get("provenance")
                .unwrap(),
            "license_spdx",
            js(lic),
        );
        p = sk(&p, "license_expression", js(expr));
        p = sk(
            &p,
            "license_spdx_leaves",
            JV::Array(leaves.iter().map(|s| js(s)).collect()),
        );
        p = sk(&p, "attribution_file_path", js("meta/ATTRIBUTIONS.jsonl"));
        p = sk(&p, "copyright_notice", js("Copyright (c) Example"));
        if with_pd {
            p = sk(&p, "public_domain_provenance", js("cc0_dedication"));
        } else {
            let mut m = p.as_object().unwrap().to_vec();
            m.retain(|(k, _)| k != "public_domain_provenance");
            p = JV::Object(m);
        }
        rj(
            ds,
            0x11,
            &[("shards", ma(ds, "shards", 0, |s| sk(s, "provenance", p)))],
        )
    };
    assert!(s2(&mk_conj(
        "CC-BY-4.0",
        "CC-BY-4.0 AND CC0-1.0",
        &["CC-BY-4.0", "CC0-1.0"],
        true
    )));
    for (lic, ex, lvs, pd) in [
        (
            "CC-BY-4.0",
            "CC-BY-4.0 AND CC0-1.0",
            &["CC-BY-4.0"][..],
            true,
        ),
        (
            "CC-BY-4.0",
            "CC-BY-4.0 AND CC0-1.0",
            &["CC-BY-4.0", "CC0-1.0"][..],
            false,
        ),
        ("MIT", "MIT OR GPL-3.0-only", &["MIT"][..], false),
        (
            "Apache-2.0",
            "Apache-2.0 WITH LLVM-exception",
            &["Apache-2.0"][..],
            false,
        ),
        ("MIT", "((MIT))", &["MIT"][..], false),
        (
            "MIT",
            "MIT AND Apache-2.0",
            &["Apache-2.0", "MIT"][..],
            false,
        ),
        ("MIT", "MIT AND MIT", &["MIT", "MIT"][..], false),
    ] {
        assert!(!s2(&mk_conj(lic, ex, lvs, pd)));
    }

    let (tb3, mnow) = (jg(mr, "target_record_blake3"), 1_797_773_000u64);
    let ip1: IpAddr = "198.51.100.1".parse().unwrap();
    for (o, t, w) in [
        ("https://mirror-b.example.net", mnow - 10, 1),
        ("https://evil.example.net", mnow - 10, 0),
        ("https://mirror-b.example.net", mnow + 900, 0),
    ] {
        let m = MirrorObservation {
            receipt_record: mr,
            resolved_ip: ip1,
            https_origin: o.into(),
            last_full_retrieval_unix_sec: t,
        };
        assert!(count_independent_mirrors(&[m], &es, &es, tb3, mnow) == w);
    }
    let ip6: IpAddr = "::ffff:198.51.100.9".parse().unwrap();
    assert!(network_prefix_key(ip1) == network_prefix_key(ip6));

    let atb = jg(att, "target_record_blake3");
    let (att2, fg) = (rj(att, 0x81, &[]), sk(att, "t", JV::Int(1)));
    let hf_bad = rj(att, 0x82, &[("verdict", js("hard_fail"))]);
    let hf_m = [
        ("verdict", js("hard_fail")),
        ("failure_reasons", JV::Array(vec![js("loss_divergence")])),
    ];
    let hf_ok = rj(att, 0x83, &hf_m);
    let cks = att.get("checks").unwrap();
    let ct1 = sk(
        cks.get("continuation_test").unwrap(),
        "reproduced_loss",
        JV::Float(9.5),
    );
    let att_lie = rj(att, 0x84, &[("checks", sk(cks, "continuation_test", ct1))]);
    let atts = [
        ai_loss(att, "hs-a.org", 1, &glr, &glp),
        ai_loss(&att2, "hs-a.org", 2, &glr, &glp),
        ai_loss(&att2, "hs-b.org", 2, &glr, &glp),
        ai_loss(&fg, "hs-c.org", 1, &glr, &glp),
    ];
    let eq =
        |s: &[AttestationInput<'_>]| evaluate_attestation_quorum(s, atb, (2, true, None), &es, &es);
    assert!(eq(&atts) == (2, false) && eq(&atts[3..]) == (0, false));
    // Mandatory per-step parity negative cases:
    // 1. (None, None) must fail closed.
    assert!(eq(&[ai(att, "hs-a.org", 1)]) == (0, false));
    // 2. Length < 20 (19 steps) must fail closed.
    assert!(eq(&[ai_loss(att, "hs-a.org", 1, &glr[..19], &glp[..19])]) == (0, false));
    // 3. Length != resumed_steps (21 steps when record says 20, or 20 steps when record says 25) must fail closed.
    let (mut lr21, mut lp21) = (glr.clone(), glp.clone());
    lr21.push(glr[2]);
    lp21.push(glp[2]);
    assert!(eq(&[ai_loss(att, "hs-a.org", 1, &lr21, &lp21)]) == (0, false));
    let ct25 = sk(
        cks.get("continuation_test").unwrap(),
        "resumed_steps",
        JV::Uint(25),
    );
    let att_25 = rj(att, 0x85, &[("checks", sk(cks, "continuation_test", ct25))]);
    assert!(eq(&[ai_loss(&att_25, "hs-a.org", 1, &glr, &glp)]) == (0, false));
    // 4. Mid-series spike at step 15 with honest step-1 must fail closed.
    let mut lp_spike = glp.clone();
    lp_spike[14] += 0.5;
    assert!(eq(&[ai_loss(att, "hs-a.org", 1, &glr, &lp_spike)]) == (0, false));
    // 5. Series whose recomputed mean/max does not match record summary within 1e-9 must fail closed.
    let mut lp_flat = glr.clone();
    lp_flat[0] = glp[0];
    assert!(eq(&[ai_loss(att, "hs-a.org", 1, &glr, &lp_flat)]) == (0, false));
    for (r, d, w) in [
        (&hf_bad, "hs-d.org", (0, false)),
        (&hf_ok, "hs-d.org", (0, true)),
        (&att_lie, "hs-e.org", (0, false)),
    ] {
        assert!(eq(&[ai_loss(r, d, 1, &glr, &glp)]) == w);
    }
    let mut bad_p = ai(att, "hs-f.org", 1);
    (bad_p.loss_ref, bad_p.loss_repro) = (Some(vec![3.4105; 20]), Some(vec![3.9; 20]));
    assert!(eq(&[bad_p]) == (0, false));

    let mut s5 = mk_s(&st0, (5, 1, false), "HEALTHY", None);
    s5.warning_deadline_unix_ms = Some(bms + 600_000);
    let wal = Arc::new(LocalStateWal(td.join("wal")));
    let a5 = wal.commit(&s5).unwrap();
    let mut s6l = mk_s(&s5, (6, 1, true), "PAUSED", None);
    let mut s6u = mk_s(&s5, (6, 1, false), "HEALTHY", None);
    (s6l.prev_state_blake3, s6u.prev_state_blake3) =
        (Some(a5.state_blake3.clone()), Some(a5.state_blake3));
    let w_ab = LocalStateWal(td.join("wal_ab"));
    w_ab.commit(&s5).unwrap();
    assert!(w_ab.commit(&s6u).unwrap().state.state_seq == 6);
    let m_ab = w_ab.commit(&s6l).unwrap();
    assert!(
        m_ab.state.state_seq == 7
            && m_ab.state.hard_violation_locked
            && m_ab.state.fsm_state == "PAUSED"
    );
    let (w1, w2, c1, c2) = (wal.clone(), wal.clone(), s6l.clone(), s6u.clone());
    let t1 = thread::spawn(move || w1.commit(&c1));
    let t2 = thread::spawn(move || w2.commit(&c2));
    let (r1, r2) = (t1.join().unwrap().unwrap(), t2.join().unwrap().unwrap());
    let fin = wal.load().unwrap().unwrap();
    // Concurrent WAL commits merging allowance_ended monotonically (true || false == true).
    let w_ae_race = Arc::new(LocalStateWal(td.join("wal_ae_race")));
    w_ae_race.commit(&s5).unwrap();
    let mut s6u2 = s6u.clone();
    s6u2.updated_at += 1_000;
    let (wa1, wa2, ca1, ca2) = (w_ae_race.clone(), w_ae_race.clone(), s6u, s6u2);
    let ta1 = thread::spawn(move || wa1.commit_with_allowance(&ca1, true));
    let ta2 = thread::spawn(move || wa2.commit_with_allowance(&ca2, false));
    let _ = (ta1.join().unwrap().unwrap(), ta2.join().unwrap().unwrap());
    let fin_ae = w_ae_race.load().unwrap().unwrap();
    assert!(fin_ae.state.state_seq == 7 && fin_ae.allowance_ended);
    let mut s8u = mk_s(&s5, (8, 1, false), "HEALTHY", None);
    s8u.prev_state_blake3 = Some(fin.state_blake3.clone());
    let is_rb = |r: Result<WalAnchor, FsmError>| matches!(r, Err(FsmError::RollbackDetected(_)));
    assert!(
        a5.state.warning_deadline_unix_ms == Some(bms + 600_000)
            && r1.state.state_seq != r2.state.state_seq
    );
    assert!(
        fin.state.state_seq == 7
            && fin.state.hard_violation_locked
            && fin.state.fsm_state == "PAUSED"
    );
    assert!(is_rb(wal.commit(&s5)) && is_rb(wal.commit(&s8u)));
    let w_bad = LocalStateWal(td.join("wal_bad"));
    let w_raw = fs::read_to_string(&wal.0).unwrap();
    let w_dig = w_raw.replace(&fin.state_blake3, &"f".repeat(64));
    fs::write(&w_bad.0, &w_dig).unwrap();
    assert!(matches!(w_bad.load(), Err(FsmError::RollbackDetected(_))));
    let w_ext = w_raw.replacen('{', "{\"extra\":1,", 1);
    fs::write(&w_bad.0, &w_ext).unwrap();
    assert!(matches!(w_bad.load(), Err(FsmError::RollbackDetected(_))));
    let mut p_hi = mk_s(&s5, (5, 9, false), "HEALTHY", None);
    p_hi.device_id = "2222222222222222".into();
    let p_fl = mk_s(&s5, (5, 1, false), "FORKED", Some(&furi));
    let p_fh = mk_s(&s5, (5, 9, false), "FORKED", Some(&furi));
    let mut p_lk = s6l;
    (p_lk.device_id, p_lk.allowance_end_deadline_unix_ms) =
        ("1111111111111111".into(), Some(bms + 300_000));
    let m = |x: &PrivateFsmState, y: &PrivateFsmState| merge_peer_states(x, y).unwrap();
    assert!(m(&p_fl, &p_hi).fsm_state == "FORKED" && m(&p_fh, &p_hi).fsm_state == "FORKED");
    assert!(m(&p_lk, &p_hi).fsm_state == "PAUSED");
    let ps = [s5, p_hi, p_fl, p_fh, p_lk];
    for x in &ps {
        assert!(m(x, x) == *x);
        for y in &ps {
            let xy = m(x, y);
            assert!(xy == m(y, x));
            for z in &ps {
                assert!(m(&xy, z) == m(x, &m(y, z)));
            }
        }
    }
    let _ = fs::remove_dir_all(&td);
}

fn load_golden() -> JV {
    let gpath =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vectors/v1/golden-vectors.v1.json");
    pijson(&fs::read(gpath).unwrap()).unwrap()
}

fn hi_tick(now: u64) -> TickInputs {
    TickInputs {
        now_unix_ms: now,
        elapsed_since_last_tick_ms: 10_000,
        latest_checkpoint_created_at_sec: Some(now / 1_000),
        latest_checkpoint_step: 500,
        license_clean: true,
        format_safe: true,
        independent_mirrors: 3,
        wot_attestations: 2,
        ..TickInputs::default()
    }
}

#[test]
fn sticky_forked_multi_device_merge_and_wal_truth_table() {
    let td = std::env::temp_dir().join(format!("ck-fsm-fork-merge-{}", std::process::id()));
    let _ = fs::remove_dir_all(&td);
    fs::create_dir_all(&td).unwrap();
    let g = load_golden();
    let st0: PrivateFsmState = serde_json::from_slice(
        &jcs(&g.get("private_records").unwrap().as_array().unwrap()[2]).unwrap(),
    )
    .unwrap();
    let pr = g.get("public_records").unwrap().as_array().unwrap();
    let (furi1, furi2, bms) = (u_of(&pr[15]), u_of(&pr[12]), 1_797_773_400_000u64);

    let with_dev = |mut s: PrivateFsmState, d: &str| {
        s.device_id = d.into();
        s
    };
    let s_healthy_hi = with_dev(
        mk_s(&st0, (5, 9, false), "HEALTHY", None),
        "2222222222222222",
    );
    let mut s_warn_hi = with_dev(
        mk_s(&st0, (6, 9, false), "WARNING", None),
        "3333333333333333",
    );
    s_warn_hi.warning_deadline_unix_ms = Some(bms + 600_000);
    let s_paused_hi = with_dev(
        mk_s(&st0, (7, 9, false), "PAUSED", None),
        "4444444444444444",
    );
    let s_locked_hi = with_dev(mk_s(&st0, (8, 9, true), "PAUSED", None), "5555555555555555");
    let s_fork_lo = mk_s(&st0, (5, 1, false), "FORKED", Some(&furi1));
    let s_fork_hi = mk_s(&st0, (9, 9, false), "FORKED", Some(&furi1));
    let s_fork_alt = with_dev(
        mk_s(&st0, (7, 5, false), "FORKED", Some(&furi2)),
        "6666666666666666",
    );

    let m = |x: &PrivateFsmState, y: &PrivateFsmState| merge_peer_states(x, y).unwrap();
    for other in [&s_healthy_hi, &s_warn_hi, &s_paused_hi] {
        let merged = m(&s_fork_lo, other);
        assert!(
            merged.fsm_state == "FORKED"
                && merged.fork_target_uri.as_deref() == Some(furi1.as_str())
        );
        assert!(
            !merged.hard_violation_locked
                && merged.warning_deadline_unix_ms.is_none()
                && merged.healthy_since_unix_ms.is_none()
        );
        assert_eq!(merged, m(other, &s_fork_lo));
    }
    let fk_locked = m(&s_fork_lo, &s_locked_hi);
    assert!(
        fk_locked.fsm_state == "FORKED"
            && fk_locked.hard_violation_locked
            && fk_locked == m(&s_locked_hi, &s_fork_lo)
    );
    assert_eq!(
        m(&s_fork_lo, &s_fork_alt).fork_target_uri.as_deref(),
        Some(furi1.as_str().min(furi2.as_str()))
    );
    let mut new_lineage = s_healthy_hi.clone();
    new_lineage.project_uri = furi2;
    assert!(matches!(
        merge_peer_states(&s_fork_lo, &new_lineage),
        Err(FsmError::Schema(_))
    ));

    let all = [
        s_healthy_hi.clone(),
        s_warn_hi,
        s_paused_hi,
        s_locked_hi,
        s_fork_lo.clone(),
        s_fork_hi,
        s_fork_alt,
    ];
    for x in &all {
        assert_eq!(m(x, x), *x);
        for y in &all {
            let xy = m(x, y);
            assert_eq!(xy, m(y, x));
            for z in &all {
                assert_eq!(m(&xy, z), m(x, &m(y, z)));
            }
        }
    }

    let wal = LocalStateWal(td.join("wal_sticky"));
    let a1 = wal.commit(&s_healthy_hi).unwrap();
    let mut h_next = s_healthy_hi.clone();
    (h_next.state_seq, h_next.prev_state_blake3) = (a1.state.state_seq + 1, Some(a1.state_blake3));
    assert_eq!(wal.commit(&h_next).unwrap().state.fsm_state, "HEALTHY");
    let a3 = wal.commit(&s_fork_lo).unwrap();
    assert!(
        a3.state.fsm_state == "FORKED"
            && a3.state.fork_target_uri.as_deref() == Some(furi1.as_str())
            && a3.allowance_ended
    );
    let mut revert = s_healthy_hi;
    (revert.state_seq, revert.prev_state_blake3) = (a3.state.state_seq + 1, Some(a3.state_blake3));
    assert!(matches!(
        wal.commit(&revert),
        Err(FsmError::RollbackDetected(_))
    ));
    let _ = fs::remove_dir_all(&td);
}

#[test]
fn tick_checkpoint_progression_emergency_grace_and_zero_delay_pause() {
    use ComputeAction::*;
    use PaykitAction::*;
    let td = std::env::temp_dir().join(format!("ck-fsm-tick-{}", std::process::id()));
    let _ = fs::remove_dir_all(&td);
    fs::create_dir_all(&td).unwrap();
    let g = load_golden();
    let st0: PrivateFsmState = serde_json::from_slice(
        &jcs(&g.get("private_records").unwrap().as_array().unwrap()[2]).unwrap(),
    )
    .unwrap();
    let pr = g.get("public_records").unwrap().as_array().unwrap();
    let bms = 1_797_773_400_000u64;

    // 1. Authenticated, contiguous, lineage-bound checkpoint progression via CredibleExitFsm::tick.
    let (proj, exp, ck1, fc_r) = (&pr[0], &pr[2], &pr[5], &pr[14]);
    let ck1d = ck1.without_key("publisher_delegation").unwrap();
    let (ck1_uri, ck1_b3) = (u_of(ck1), rb3(ck1).unwrap());
    let ck1_bmk = jg(ck1, "bundle_merkle_blake3");
    let mk_ck = |seed: u8,
                 id: &str,
                 cat: u64,
                 seq: u64,
                 step: u64,
                 bkt: &str,
                 pu: &str,
                 pb: &str,
                 bm: &str| {
        let p = format!(
            "/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/{bkt}/{id}.json"
        );
        rj_path(
            &ck1d,
            seed,
            &p,
            &[
                ("checkpoint_id", js(id)),
                ("created_at", JV::Uint(cat)),
                ("checkpoint_seq", JV::Uint(seq)),
                ("global_step", JV::Uint(step)),
                ("step_bucket", js(bkt)),
                ("outer_round", JV::Uint(seq)),
                ("parent_checkpoint_uri", js(pu)),
                ("parent_checkpoint_blake3", js(pb)),
                ("parent_bundle_merkle_blake3", js(bm)),
            ],
        )
    };
    let ck2 = mk_ck(
        0x11,
        "0036645WWK300",
        1_797_773_400_000_000,
        2,
        1_000,
        "s000000001000",
        &ck1_uri,
        &ck1_b3,
        ck1_bmk,
    );
    let (ck2_raw, ck2_uri, ck2_b3) = (jcs(&ck2).unwrap(), u_of(&ck2), rb3(&ck2).unwrap());
    let ck2_bmk = jg(&ck2, "bundle_merkle_blake3");
    let ck3 = mk_ck(
        0x11,
        "003664FYR8Y00",
        1_797_778_800_000_000,
        3,
        1_500,
        "s000000001500",
        &ck2_uri,
        &ck2_b3,
        ck2_bmk,
    );
    let ck3_raw = jcs(&ck3).unwrap();
    let mut hist = CheckpointHistoryIndex::default();
    hist.insert_record(ck1).unwrap();

    // Negative seams: unsigned/tampered, unauthorized signer, cross-lineage (fork), seq gap, wrong parent.
    let mut bad_sig_raw = ck2_raw.clone();
    bad_sig_raw[10] ^= 0x20;
    assert!(VerifiedCheckpointProgress::verify_next(
        &bad_sig_raw,
        None,
        &st0,
        (proj, exp, ck1),
        &hist,
        None,
        None
    )
    .is_err());
    let ck2_unauth = mk_ck(
        0x55,
        "0036645WWK300",
        1_797_773_400_000_000,
        2,
        1_000,
        "s000000001000",
        &ck1_uri,
        &ck1_b3,
        ck1_bmk,
    );
    assert!(VerifiedCheckpointProgress::verify_next(
        &jcs(&ck2_unauth).unwrap(),
        None,
        &st0,
        (proj, exp, ck1),
        &hist,
        None,
        None
    )
    .is_err());
    assert!(VerifiedCheckpointProgress::verify_next(
        &jcs(fc_r).unwrap(),
        None,
        &st0,
        (proj, exp, ck1),
        &hist,
        None,
        None
    )
    .is_err());
    let ck_gap = mk_ck(
        0x11,
        "003664FYR8Y00",
        1_797_778_800_000_000,
        3,
        1_500,
        "s000000001500",
        &ck1_uri,
        &ck1_b3,
        ck1_bmk,
    );
    assert!(VerifiedCheckpointProgress::verify_next(
        &jcs(&ck_gap).unwrap(),
        None,
        &st0,
        (proj, exp, ck1),
        &hist,
        None,
        None
    )
    .is_err());
    let ck_bad_par = mk_ck(
        0x11,
        "0036645WWK300",
        1_797_773_400_000_000,
        2,
        1_000,
        "s000000001000",
        &ck1_uri,
        &"9".repeat(64),
        ck1_bmk,
    );
    assert!(VerifiedCheckpointProgress::verify_next(
        &jcs(&ck_bad_par).unwrap(),
        None,
        &st0,
        (proj, exp, ck1),
        &hist,
        None,
        None
    )
    .is_err());

    // Valid contiguous ck2 advances FSM state; idempotent repeat succeeds; stale ck2 on advanced state fails.
    let mut fsm = CredibleExitFsm::new(st0.clone(), FsmConfig::default()).unwrap();
    let next_cp = VerifiedCheckpointProgress::verify_next(
        &ck2_raw,
        None,
        &fsm.state,
        (proj, exp, ck1),
        &hist,
        None,
        None,
    )
    .unwrap();
    let mut t1 = hi_tick(bms + 10_000);
    (t1.latest_checkpoint_step, t1.verified_checkpoint) =
        (next_cp.global_step(), Some(next_cp.clone()));
    assert_eq!(fsm.tick(&t1).unwrap().0, Continue);
    assert_eq!(
        (
            fsm.state.local_checkpoint_seq,
            fsm.state.local_step,
            fsm.state.last_verified_checkpoint_uri.as_str(),
            fsm.state.last_verified_checkpoint_blake3.as_str(),
            fsm.state.last_verified_bundle_merkle_blake3.as_str(),
        ),
        (2, 1_000, ck2_uri.as_str(), ck2_b3.as_str(), ck2_bmk)
    );
    let mut t2 = hi_tick(bms + 20_000);
    (t2.latest_checkpoint_step, t2.verified_checkpoint) = (next_cp.global_step(), Some(next_cp));
    assert_eq!(fsm.tick(&t2).unwrap().0, Continue);
    // Feeding ck1 (verified for seq 1) into seq 2 state fails closed with RollbackDetected without mutating state.
    let snap = fsm.state.clone();
    let cur_ck1 = VerifiedCheckpointProgress::verify_current(
        &jcs(ck1).unwrap(),
        None,
        &st0,
        (proj, exp),
        None,
        None,
    )
    .unwrap();
    let mut tb = hi_tick(bms + 30_000);
    (tb.latest_checkpoint_step, tb.verified_checkpoint) = (1_000, Some(cur_ck1));
    assert!(matches!(fsm.tick(&tb), Err(FsmError::RollbackDetected(_))) && fsm.state == snap);
    // Unclean tick must not advance even with an authenticated ck3.
    hist.insert_record(&ck2).unwrap();
    let cp3 = VerifiedCheckpointProgress::verify_next(
        &ck3_raw,
        None,
        &fsm.state,
        (proj, exp, &ck2),
        &hist,
        None,
        None,
    )
    .unwrap();
    let mut t_unclean = hi_tick(bms + 40_000);
    (
        t_unclean.license_clean,
        t_unclean.latest_checkpoint_step,
        t_unclean.verified_checkpoint,
    ) = (false, 1_500, Some(cp3));
    assert!(
        fsm.tick(&t_unclean).unwrap().0 == FinishStepHaltPublish
            && fsm.state.local_checkpoint_seq == 2
    );

    // 1b. WAL-backed FSM coherence: commit_to_wal adopts merged state/allowance, reauthorize(None) forbidden, from_anchor verifies digests.
    let wal_coh = LocalStateWal(td.join("wal_coherence"));
    let mut fsm_a = CredibleExitFsm::new(st0.clone(), FsmConfig::default()).unwrap();
    let anc_init = fsm_a.commit_to_wal(&wal_coh).unwrap();
    assert!(fsm_a.is_wal_backed());
    // WAL-backed FSM MUST reject WAL-free reauthorize_allowance(..., None).
    assert!(matches!(
        fsm_a.reauthorize_allowance(bms + 5_000, None),
        Err(FsmError::RollbackDetected(_))
    ));
    // Tampered WalAnchor passed directly to from_anchor fails closed.
    let mut bad_anc = anc_init.clone();
    bad_anc.allowance_ended = true;
    assert!(matches!(
        CredibleExitFsm::from_anchor(bad_anc, FsmConfig::default()),
        Err(FsmError::RollbackDetected(_))
    ));
    // If WAL already latched allowance_ended=true at the same state_seq, commit_to_wal adopts it into live memory.
    let mut fsm_stale = CredibleExitFsm::new(st0.clone(), FsmConfig::default()).unwrap();
    wal_coh.commit_with_allowance(&st0, true).unwrap();
    let adopted = fsm_stale.commit_to_wal(&wal_coh).unwrap();
    assert!(adopted.allowance_ended && fsm_stale.allowance_ended() && fsm_stale.is_wal_backed());

    // 2. EMERGENCY_ALLOWANCE_END_MS 5-minute grace window across WAL commit and restart.
    let wal_hv = LocalStateWal(td.join("wal_hv_grace"));
    let mut fsm_hv = CredibleExitFsm::new(st0.clone(), FsmConfig::default()).unwrap();
    let tv = bms + 100_000;
    let mut hv_in = hi_tick(tv);
    hv_in.authorized_hard_violation_blake3 = Some("a".repeat(64));
    let (act0, anc0) = fsm_hv.tick_and_commit(&hv_in, &wal_hv).unwrap();
    assert!(
        act0.0 == Halt && act0.1 == Suspend && !fsm_hv.allowance_ended() && !anc0.allowance_ended
    );
    assert_eq!(
        fsm_hv.state.allowance_end_deadline_unix_ms,
        Some(tv + EMERGENCY_ALLOWANCE_END_MS)
    );
    let mut fsm_hv_re = CredibleExitFsm::from_wal(&wal_hv, FsmConfig::default())
        .unwrap()
        .unwrap();
    assert!(
        !fsm_hv_re.allowance_ended()
            && !CredibleExitFsm::new(fsm_hv_re.state.clone(), FsmConfig::default())
                .unwrap()
                .allowance_ended()
    );
    let (act1, anc1) = fsm_hv_re
        .tick_and_commit(&hi_tick(tv + EMERGENCY_ALLOWANCE_END_MS - 1), &wal_hv)
        .unwrap();
    assert!(act1.1 == Suspend && !anc1.allowance_ended);
    let (act2, anc2) = fsm_hv_re
        .tick_and_commit(&hi_tick(tv + EMERGENCY_ALLOWANCE_END_MS), &wal_hv)
        .unwrap();
    assert!(act2.1 == EmitAllowanceEnd && anc2.allowance_ended);
    assert!(CredibleExitFsm::from_wal(&wal_hv, FsmConfig::default())
        .unwrap()
        .unwrap()
        .allowance_ended());

    // 3. Zero-delay pause allowance end (allowance_end_after_pause_sec == 0).
    let mut fsm_z = CredibleExitFsm::new(
        st0,
        FsmConfig {
            allowance_end_after_pause_sec: 0,
            grace_sec: 60,
            ..FsmConfig::default()
        },
    )
    .unwrap();
    let mut stale = hi_tick(bms + 10_000);
    stale.latest_checkpoint_created_at_sec = Some((bms / 1_000) - 5_000);
    assert!(fsm_z.tick(&stale).unwrap().1 == Defer && fsm_z.state.fsm_state == "WARNING");
    let mut expire = hi_tick(fsm_z.state.warning_deadline_unix_ms.unwrap());
    expire.latest_checkpoint_created_at_sec = stale.latest_checkpoint_created_at_sec;
    let act_z = fsm_z.tick(&expire).unwrap();
    assert!(
        fsm_z.state.fsm_state == "PAUSED"
            && act_z.0 == Halt
            && act_z.1 == EmitAllowanceEnd
            && fsm_z.allowance_ended()
    );
    let _ = fs::remove_dir_all(&td);
}

#[test]
fn auto_follow_quorum_binds_new_checkpoint_and_honors_case_c() {
    let g = load_golden();
    let st0: PrivateFsmState = serde_json::from_slice(
        &jcs(&g.get("private_records").unwrap().as_array().unwrap()[2]).unwrap(),
    )
    .unwrap();
    let pr = g.get("public_records").unwrap().as_array().unwrap();
    let (proj, exp, ck1, att) = (&pr[0], &pr[2], &pr[5], &pr[8]);
    let (fp, fe_r, fc_r, fr) = (&pr[12], &pr[13], &pr[14], &pr[15]);
    let pst = mk_s(
        &st0,
        (st0.state_seq, st0.local_checkpoint_seq, false),
        "PAUSED",
        None,
    );
    let (glr, glp) = golden_loss_series();
    let (furi, fb3, np_uri, nc_uri, nc_b3, nc_bmk) = (
        u_of(fr),
        rb3(fr).unwrap(),
        u_of(fp),
        u_of(fc_r),
        rb3(fc_r).unwrap(),
        jg(fc_r, "bundle_merkle_blake3"),
    );
    let (es, afm) = (HashSet::new(), ("auto_follow_quorum", 4, None));
    let inh_locs = fr
        .get("inherited_checkpoint_locators")
        .unwrap()
        .as_array()
        .unwrap();
    let inh_ret = verify_loc_ret(ck1, Some(inh_locs));
    let nc_ret = verify_loc_ret(fc_r, None);
    // Zero-byte or mismatched-merkle locator retrieval fails closed at verification.
    let bt_ih = jg(&inh_locs[0], "infohash_v2");
    let hs_url = jg(&inh_locs[1], "url");
    assert!(VerifiedLocatorRetrieval::verify(
        ck1,
        Some(inh_locs),
        (bt_ih, 0),
        (hs_url, 1024),
        jg(ck1, "bundle_merkle_blake3"),
        None
    )
    .is_err());
    assert!(VerifiedLocatorRetrieval::verify(
        ck1,
        Some(inh_locs),
        (bt_ih, 1024),
        (hs_url, 1024),
        &"0".repeat(64),
        None
    )
    .is_err());

    let mk_cand = |tp: &[(&str, &str)]| [0x71, 0x72, 0x73].map(|s| rs(att, s, tp).0);
    let run_cand = |recs: &[JV; 3], extra: Option<&JV>| {
        let mut ends = vec![
            verify_end(&recs[0], "h1.org", 1, &glr, &glp),
            verify_end(&recs[1], "h2.org", 2, &glr, &glp),
            verify_end(&recs[2], "h3.org", 2, &glr, &glp),
        ];
        if let Some(ex) = extra {
            ends.push(
                VerifiedAutoForkEndorsement::verify(ex, None, 2, "h4.org", None, None).unwrap(),
            );
        }
        let fc = ForkCandidate {
            fork_record: fr,
            fork_fetched_uri: None,
            parent: (proj, exp, ck1),
            next: (fp, fe_r, fc_r),
            inherited_retrieval: inh_ret.clone(),
            new_checkpoint_retrieval: nc_ret.clone(),
            endorsements: ends,
        };
        select_auto_fork_candidate(&pst, afm, &[fc], &es)
    };
    // Old buggy target (fork_uri / fork_blake3) and wrong target_bundle_merkle_blake3 are rejected.
    let bad_bmk = "f".repeat(64);
    assert!(run_cand(
        &mk_cand(&[
            ("project_uri", &np_uri),
            ("target_uri", &furi),
            ("target_record_blake3", &fb3),
            ("target_bundle_merkle_blake3", nc_bmk)
        ]),
        None
    )
    .is_none());
    assert!(run_cand(
        &mk_cand(&[
            ("project_uri", &np_uri),
            ("target_uri", &nc_uri),
            ("target_record_blake3", &nc_b3),
            ("target_bundle_merkle_blake3", &bad_bmk)
        ]),
        None
    )
    .is_none());

    // Valid new_checkpoint binding succeeds; Case C hard_fail attestation disqualifies it.
    let tp_ok = [
        ("project_uri", np_uri.as_str()),
        ("target_uri", nc_uri.as_str()),
        ("target_record_blake3", nc_b3.as_str()),
        ("target_bundle_merkle_blake3", nc_bmk),
    ];
    let ok_recs = mk_cand(&tp_ok);
    let vt = run_cand(&ok_recs, None).unwrap();
    assert_eq!(
        (
            vt.fork_uri(),
            vt.new_checkpoint_uri(),
            vt.new_checkpoint_blake3(),
            vt.new_checkpoint_bundle_merkle_blake3()
        ),
        (furi.as_str(), nc_uri.as_str(), nc_b3.as_str(), nc_bmk)
    );
    let hf_att = rj(
        &rs(att, 0x74, &tp_ok).0,
        0x74,
        &[
            ("verdict", js("hard_fail")),
            ("failure_reasons", JV::Array(vec![js("loss_divergence")])),
        ],
    );
    assert!(run_cand(&ok_recs, Some(&hf_att)).is_none());

    // Exact auto-fork tie (same score, created_at, timestamp_id) breaks deterministically by fork_uri regardless of input order.
    let fr_alt = rj(fr, 0x66, &[]);
    let alt_uri = u_of(&fr_alt);
    assert_ne!(furi, alt_uri);
    let ok_ends = vec![
        verify_end(&ok_recs[0], "h1.org", 1, &glr, &glp),
        verify_end(&ok_recs[1], "h2.org", 2, &glr, &glp),
        verify_end(&ok_recs[2], "h3.org", 2, &glr, &glp),
    ];
    let cand_a = ForkCandidate {
        fork_record: fr,
        fork_fetched_uri: None,
        parent: (proj, exp, ck1),
        next: (fp, fe_r, fc_r),
        inherited_retrieval: inh_ret.clone(),
        new_checkpoint_retrieval: nc_ret.clone(),
        endorsements: ok_ends.clone(),
    };
    let cand_b = ForkCandidate {
        fork_record: &fr_alt,
        fork_fetched_uri: None,
        parent: (proj, exp, ck1),
        next: (fp, fe_r, fc_r),
        inherited_retrieval: inh_ret,
        new_checkpoint_retrieval: nc_ret,
        endorsements: ok_ends,
    };
    let want_uri = furi.as_str().min(alt_uri.as_str());
    assert_eq!(
        select_auto_fork_candidate(&pst, afm, &[cand_a.clone(), cand_b.clone()], &es)
            .unwrap()
            .fork_uri(),
        want_uri
    );
    assert_eq!(
        select_auto_fork_candidate(&pst, afm, &[cand_b, cand_a], &es)
            .unwrap()
            .fork_uri(),
        want_uri
    );
}

#[test]
fn schema_ipv6_urls_and_if_then_else_evaluation() {
    let g = load_golden();
    let pr = g.get("public_records").unwrap().as_array().unwrap();
    let fr = &pr[15];

    // Bracketed IPv6 HTTPS mirror URL and udp:// IPv6 tracker URL pass Stage-2 schema validation.
    for good_url in [
        "https://[2606:4700:4700::1111]/ck/",
        "https://[2606:4700:4700::1111]:443/ck/",
        "https://[2001:4860:4860::8888]:8443/ck/path",
    ] {
        let loc = ma(fr, "inherited_checkpoint_locators", 1, |l| {
            sk(l, "url", js(good_url))
        });
        let fr_v6 = rj(fr, 0x22, &[("inherited_checkpoint_locators", loc)]);
        assert!(
            stage2_validate_authorized_content(&fr_v6, None).is_ok(),
            "expected schema to accept {good_url}"
        );
    }
    let loc_tr = ma(fr, "inherited_checkpoint_locators", 0, |l| {
        sk(
            l,
            "trackers",
            JV::Array(vec![js("udp://[2606:4700:4700::1111]:6881/announce")]),
        )
    });
    assert!(stage2_validate_authorized_content(
        &rj(fr, 0x22, &[("inherited_checkpoint_locators", loc_tr)]),
        None
    )
    .is_ok());

    for bad_url in [
        "https://[not-ipv6]/ck/",
        "https://[2606:4700:4700::1111]:0/ck/",
        "https://[2606:4700:4700::1111]:65536/ck/",
        "https://[2606:4700:4700::1111]extra/ck/",
        "https://user@[2606:4700:4700::1111]/ck/",
        "https://[2606:4700:4700::1111]/ck/#frag",
        "https://2606:4700:4700::1111/ck/",
    ] {
        let loc = ma(fr, "inherited_checkpoint_locators", 1, |l| {
            sk(l, "url", js(bad_url))
        });
        let fr_bad = rj(fr, 0x22, &[("inherited_checkpoint_locators", loc)]);
        assert!(
            stage2_validate_authorized_content(&fr_bad, None).is_err(),
            "expected schema to reject {bad_url}"
        );
    }

    // JSON Schema Draft 2020-12 if / then / else truth table.
    let empty_defs = pijson(b"{}").unwrap();
    let sc_ite = pijson(
        br#"{
            "type": "object",
            "if": { "properties": { "kind": { "const": "a" } }, "required": ["kind"] },
            "then": { "required": ["alpha"] },
            "else": { "required": ["beta"] }
        }"#,
    )
    .unwrap();
    assert!(ck_fsm::eval_schema_with_defs(
        &pijson(br#"{"kind":"a","alpha":1}"#).unwrap(),
        &sc_ite,
        &empty_defs
    ));
    assert!(!ck_fsm::eval_schema_with_defs(
        &pijson(br#"{"kind":"a","beta":1}"#).unwrap(),
        &sc_ite,
        &empty_defs
    ));
    assert!(ck_fsm::eval_schema_with_defs(
        &pijson(br#"{"kind":"b","beta":1}"#).unwrap(),
        &sc_ite,
        &empty_defs
    ));
    assert!(!ck_fsm::eval_schema_with_defs(
        &pijson(br#"{"kind":"b","alpha":1}"#).unwrap(),
        &sc_ite,
        &empty_defs
    ));
    let sc_else_only = pijson(
        br#"{
            "type": "object",
            "if": { "properties": { "kind": { "const": "a" } }, "required": ["kind"] },
            "else": { "required": ["beta"] }
        }"#,
    )
    .unwrap();
    assert!(ck_fsm::eval_schema_with_defs(
        &pijson(br#"{"kind":"a"}"#).unwrap(),
        &sc_else_only,
        &empty_defs
    ));
    assert!(!ck_fsm::eval_schema_with_defs(
        &pijson(br#"{"kind":"b"}"#).unwrap(),
        &sc_else_only,
        &empty_defs
    ));
}

#[test]
fn audited_hpke_ikm_kat_and_os_flock_crash_recovery() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Audited hpke::single_shot_seal (via hpke_seal_base_with_ikm) matches RFC 9180 A.1.1 byte-for-byte.
    let ie: [u8; 32] = hx("4270e54ffd08d79d5928020af4686d8f6b7d35dbe470265f1f5aa22816ce860e")
        .try_into()
        .unwrap();
    let ir = hx("668b37171f1072f3cf12ea8a236a45df23fc13b82af3609ad1e354f6ef817550");
    let (skr, pkr) = hpke_derive_keypair(&ir);
    let inf = hx("4f6465206f6e2061204772656369616e2055726e");
    let aad = hx("436f756e742d30");
    let pt = hx("4265617574792069732074727574682c20747275746820626561757479");
    let (enc, ct) = hpke_seal_base_with_ikm(&pkr, &inf, &aad, &pt, &ie).unwrap();
    assert_eq!(
        hex::encode(enc),
        "70d38d79781fecc84e9cd20c48dd3e1029f26d46f329dc98130462f06f2d541b"
    );
    assert_eq!(
        hex::encode(&ct),
        "b09c2de7992b3617039b7e9d0700d5e9b071748611f58d7be831f04afd8188be600b4ed076e5b4bd4ef907cc4a"
    );
    assert_eq!(hpke_open_base(&enc, &skr, &inf, &aad, &ct).unwrap(), pt);

    // Random OS CSPRNG single_shot_seal round-trips cleanly and rejects all-zero low-order peer keys.
    let (enc2, ct2) = hpke_seal_base(&pkr, &inf, &aad, &pt).unwrap();
    assert_eq!(hpke_open_base(&enc2, &skr, &inf, &aad, &ct2).unwrap(), pt);
    assert!(hpke_seal_base(&[0u8; 32], &inf, &aad, &pt).is_err());
    assert!(hpke_open_base(&[0u8; 32], &skr, &inf, &aad, &ct2).is_err());

    // OS advisory flock: pre-existing stale .lock file from a SIGKILL crash does NOT deadlock acquisition.
    let td = std::env::temp_dir().join(format!("ck-fsm-flock-{}", std::process::id()));
    let _ = fs::remove_dir_all(&td);
    fs::create_dir_all(&td).unwrap();
    let target = td.join("state.json");
    let lock_path = PathBuf::from(format!("{}.lock", target.display()));
    fs::write(&lock_path, b"stale-crashed-pid-99999").unwrap();
    {
        let _g = acquire_file_lock(&target).unwrap();
        // A second independent handle sees OS flock contention immediately.
        let probe = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        assert!(fs2::FileExt::try_lock_exclusive(&probe).is_err());
    }
    // Lockfile inode stays intact after drop (no unlink race) and lock is released immediately.
    assert!(lock_path.exists());
    {
        let probe = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        fs2::FileExt::try_lock_exclusive(&probe).unwrap();
        fs2::FileExt::unlock(&probe).unwrap();
    }
    #[cfg(unix)]
    {
        let sym_target = td.join("sym_state.json");
        let sym_lock = PathBuf::from(format!("{}.lock", sym_target.display()));
        std::os::unix::fs::symlink(&lock_path, &sym_lock).unwrap();
        assert!(acquire_file_lock(&sym_target).is_err());
        let real_sub = td.join("real_sub");
        let sym_sub = td.join("sym_sub");
        fs::create_dir_all(&real_sub).unwrap();
        std::os::unix::fs::symlink(&real_sub, &sym_sub).unwrap();
        let sym_parent_target = sym_sub.join("state.json");
        assert!(acquire_file_lock(&sym_parent_target).is_err());
        assert!(atomic_write_synced(&sym_parent_target, b"x").is_err());
    }

    // Concurrent threads contending on acquire_file_lock maintain strict mutual exclusion.
    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let mut joins = Vec::new();
    for _ in 0..8 {
        let p = target.clone();
        let act = Arc::clone(&active);
        let mx = Arc::clone(&max_active);
        joins.push(thread::spawn(move || {
            for _ in 0..15 {
                let _g = acquire_file_lock(&p).unwrap();
                let cur = act.fetch_add(1, Ordering::SeqCst) + 1;
                mx.fetch_max(cur, Ordering::SeqCst);
                thread::yield_now();
                act.fetch_sub(1, Ordering::SeqCst);
            }
        }));
    }
    for j in joins {
        j.join().unwrap();
    }
    assert_eq!(max_active.load(Ordering::SeqCst), 1);

    let _ = fs::remove_dir_all(&td);
}
