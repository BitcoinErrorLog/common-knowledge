// SPDX-License-Identifier: Apache-2.0

//! Cross-language Rust conformance and P1 security regression suite.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use ed25519_dalek::{Signer as _, SigningKey};
use sha2::{Digest, Sha256};

use ck_core::crypto::*;
use ck_core::jcs::*;
use ck_core::paths::*;
use ck_core::validators::*;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}
fn golden() -> JsonValue {
    let p = root().join("vectors/v1/golden-vectors.v1.json");
    parse_strict_ijson(&fs::read(p).unwrap()).unwrap()
}
fn go<'a>(v: &'a JsonValue, k: &str) -> Option<&'a str> {
    v.get(k).and_then(JsonValue::as_str)
}
fn gs<'a>(v: &'a JsonValue, k: &str) -> &'a str {
    go(v, k).unwrap()
}
fn gu(v: &JsonValue, k: &str) -> u64 {
    v.get(k).unwrap().as_u64().unwrap()
}
fn ga<'a>(v: &'a JsonValue, k: &str) -> &'a [JsonValue] {
    v.get(k).unwrap().as_array().unwrap()
}
fn wf(obj: &JsonValue, key: &str, val: JsonValue) -> JsonValue {
    let mut e = obj.as_object().unwrap().to_vec();
    match e.iter().position(|(k, _)| k == key) {
        Some(p) => e[p].1 = val,
        None => e.push((key.to_owned(), val)),
    }
    JsonValue::Object(e)
}
fn wfs(obj: &JsonValue, pairs: &[(&str, JsonValue)]) -> JsonValue {
    pairs
        .iter()
        .fold(obj.clone(), |a, (k, v)| wf(&a, k, v.clone()))
}
fn ruri(r: &JsonValue) -> String {
    let p = gs(r.get("signature").unwrap(), "canonical_storage_path");
    build_common_knowledge_uri(gs(r, "author_pubkey"), p).unwrap()
}
fn js(s: &str) -> JsonValue {
    JsonValue::String(s.to_owned())
}
fn resign(rec: &JsonValue, seed_byte: u8) -> JsonValue {
    let sk = SigningKey::from_bytes(&[seed_byte; 32]);
    let pk = z32_encode(&sk.verifying_key().to_bytes());
    let path = gs(rec.get("signature").unwrap(), "canonical_storage_path").to_owned();
    let body = wf(
        &rec.without_key("signature").unwrap(),
        "author_pubkey",
        js(&pk),
    );
    let jcs = canonicalize_jcs(&body).unwrap();
    let pre = [ck_core::RECORD_SIG_DOMAIN, path.as_bytes(), b"\0", &jcs].concat();
    let sig_s = URL_SAFE_NO_PAD.encode(sk.sign(&pre).to_bytes());
    let sig = JsonValue::Object(vec![
        ("alg".into(), js("Ed25519")),
        ("signer".into(), js(&pk)),
        ("canonicalization".into(), js("JCS-RFC8785")),
        ("canonical_storage_path".into(), js(&path)),
        ("payload_blake3".into(), js(&blake3::hash(&jcs).to_hex())),
        ("sig".into(), js(&sig_s)),
    ]);
    wf(&body, "signature", sig)
}

fn gstr(s: &str) -> Vec<u8> {
    [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat()
}
fn gguf_v3(
    kvs: &[(&str, u32, Vec<u8>)],
    tensors: &[(&str, &[u64], u32, u64)],
    body: &[u8],
) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, vt, val) in kvs {
        out.extend([gstr(k), vt.to_le_bytes().to_vec(), val.clone()].concat());
    }
    for (name, dims, gt, off) in tensors {
        out.extend(gstr(name));
        out.extend((dims.len() as u32).to_le_bytes());
        for d in *dims {
            out.extend(d.to_le_bytes());
        }
        out.extend(gt.to_le_bytes());
        out.extend(off.to_le_bytes());
    }
    out.resize(out.len().div_ceil(32) * 32, 0);
    out.extend_from_slice(body);
    out
}

#[test]
fn verifies_13_schemas_7_seeds_16_sigs_full_auth_mtd_and_49_pins() {
    let mut sc = 0usize;
    for e in fs::read_dir(root().join("schemas/v1")).unwrap().flatten() {
        if e.path().extension().and_then(|s| s.to_str()) == Some("json") {
            let v = parse_strict_ijson(&fs::read(e.path()).unwrap()).unwrap();
            assert!(v.get("$id").is_some());
            sc += 1;
        }
    }
    assert_eq!(sc, 13);

    let b = golden();
    let seeds = b.get("test_seeds").unwrap().as_object().unwrap();
    assert_eq!(seeds.len(), 7);
    for (_, info) in seeds {
        let raw = hex::decode(gs(info, "seed_hex")).unwrap();
        let pk = SigningKey::from_bytes(&raw.try_into().unwrap())
            .verifying_key()
            .to_bytes();
        assert_eq!(z32_encode(&pk), gs(info, "pubkey_z32"));
        if let Some(app) = go(info, "app_id_z32") {
            assert_eq!(derive_paykit_app_id(&pk), app);
        }
    }

    let recs = ga(&b, "public_records");
    assert_eq!(recs.len(), 16);
    let (mut by_uri, mut by_path, mut digs, mut mks) = (
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
    );
    for r in recs {
        let (author, path) = (
            gs(r, "author_pubkey"),
            gs(r.get("signature").unwrap(), "canonical_storage_path"),
        );
        let uri = build_common_knowledge_uri(author, path).unwrap();
        parse_common_knowledge_uri(&uri).unwrap();
        digs.insert(
            uri.clone(),
            verify_fetched_public_record(r, &uri, None).unwrap(),
        );
        by_uri.insert(uri.clone(), r);
        by_path.insert(path.to_owned(), r);
        for (lk, hk) in [
            ("files", "bundle_merkle_blake3"),
            ("artifacts", "bundle_merkle_blake3"),
            ("shards", "shards_merkle_blake3"),
        ] {
            if let Some(arr) = r.get(lk).and_then(JsonValue::as_array) {
                let rows: Vec<_> = arr
                    .iter()
                    .map(|e| {
                        (
                            gs(e, "relative_path"),
                            gu(e, "byte_length"),
                            gs(e, "sha256"),
                            gs(e, "blake3"),
                        )
                    })
                    .collect();
                let m = compute_bundle_merkle_blake3(&rows).unwrap();
                assert_eq!(m, gs(r, hk));
                mks.insert(uri.clone(), m.clone());
                if lk == "shards" {
                    let did = compute_dataset_id(author, gs(r, "project_slug"), &m).unwrap();
                    assert_eq!(
                        (
                            did.as_str(),
                            compute_dataset_urn(author, gs(r, "project_slug"), &did)
                                .unwrap()
                                .as_str()
                        ),
                        (gs(r, "dataset_id"), gs(r, "dataset_urn"))
                    );
                }
            }
        }
        if go(r, "kind") == Some("mirror_receipt") {
            verify_mirror_challenge_proof(r).unwrap();
        }
    }

    let mut del_n = 0usize;
    for r in recs {
        if matches!(
            gs(r, "schema_version"),
            "common-knowledge.checkpoint.v1" | "common-knowledge.release.v1"
        ) {
            let (proj, exp, par) = (
                by_uri[gs(r, "project_uri")],
                go(r, "experiment_uri").map(|u| by_uri[u]),
                go(r, "parent_checkpoint_uri").map(|u| by_uri[u]),
            );
            let fa = par.is_some_and(|p| p.get("project_uri") != r.get("project_uri"));
            let pctx = ParentAuthContext {
                project: fa.then(|| by_uri[gs(par.unwrap(), "project_uri")]),
                experiment: fa.then(|| by_uri[gs(par.unwrap(), "experiment_uri")]),
                release: go(r, "parent_release_uri").map(|u| by_uri[u]),
                ..Default::default()
            };
            verify_publisher_authorization(r, proj, exp, par, fa, None, pctx).unwrap();
            del_n += usize::from(r.get("publisher_delegation").is_some());
        }
    }
    assert_eq!(del_n, 2);

    const PAIRS: &[(&str, &str)] = &[
        ("project_uri", "project_record_blake3"),
        ("experiment_uri", "experiment_record_blake3"),
        ("parent_project_uri", "parent_project_blake3"),
        ("parent_experiment_uri", "parent_experiment_blake3"),
        ("parent_checkpoint_uri", "parent_checkpoint_blake3"),
        ("parent_checkpoint_uri", "parent_bundle_merkle_blake3"),
        ("source_checkpoint_uri", "source_checkpoint_blake3"),
        ("source_checkpoint_uri", "source_bundle_merkle_blake3"),
        ("parent_release_uri", "parent_release_blake3"),
        ("new_project_uri", "new_project_blake3"),
        ("new_experiment_uri", "new_experiment_blake3"),
        ("new_checkpoint_uri", "new_checkpoint_blake3"),
        ("new_checkpoint_uri", "new_checkpoint_bundle_merkle_blake3"),
        ("target_uri", "target_record_blake3"),
        ("target_uri", "target_bundle_merkle_blake3"),
        ("uri", "record_blake3"),
        ("contribution_uri", "contribution_record_blake3"),
        ("attestation_uri", "attestation_record_blake3"),
    ];
    fn walk(
        n: &JsonValue,
        by_u: &HashMap<String, &JsonValue>,
        d: &HashMap<String, String>,
        mk: &HashMap<String, String>,
        ds: &str,
        c: &mut usize,
    ) {
        if let Some(entries) = n.as_object() {
            for &(uk, hk) in PAIRS {
                if let (Some(u), Some(h)) = (go(n, uk), go(n, hk)) {
                    let map = if hk.contains("bundle_merkle") { mk } else { d };
                    assert_eq!(h, map[u]);
                    *c += 1;
                }
            }
            if let (Some(pu), Some(ps)) =
                (go(n, "parent_release_uri"), go(n, "parent_artifact_sha256"))
            {
                assert!(ga(by_u[pu], "artifacts")
                    .iter()
                    .any(|a| gs(a, "sha256") == ps));
                *c += 1;
            }
            if let Some(cp) = n.get("bep52_challenge_proof") {
                assert_eq!(gs(cp, "target_record_blake3"), d[gs(n, "target_uri")]);
                *c += 1;
            }
            if let Some(cur) = n.get("data_stream_cursor") {
                assert_eq!(gs(cur, "dataset_manifest_blake3"), ds);
                *c += 1;
            }
            entries
                .iter()
                .for_each(|(_, v)| walk(v, by_u, d, mk, ds, c));
        } else if let Some(items) = n.as_array() {
            items.iter().for_each(|i| walk(i, by_u, d, mk, ds, c));
        }
    }
    let (ds_dig, mut pins) = (record_canonical_blake3(&recs[1]).unwrap(), 0usize);
    recs.iter()
        .for_each(|r| walk(r, &by_uri, &digs, &mks, &ds_dig, &mut pins));
    assert_eq!(pins, 49);

    let mtd = b.get("metadata_torrent_descriptor").unwrap();
    let auths = HashSet::from([gs(by_uri[gs(mtd, "project_uri")], "author_pubkey")]);
    verify_metadata_torrent_descriptor(mtd, &auths).unwrap();
    for m in ga(mtd, "records") {
        let jcs = canonicalize_jcs(by_path[gs(m, "canonical_storage_path")]).unwrap();
        let b3 = blake3::hash(&jcs).to_hex();
        let sha = hex::encode(Sha256::digest(&jcs));
        assert_eq!(gu(m, "byte_length"), jcs.len() as u64);
        assert_eq!(gs(m, "blake3"), b3.as_str());
        assert_eq!(
            (gs(m, "sha256"), gs(m, "pieces_root")),
            (sha.as_str(), sha.as_str())
        );
    }
}

#[test]
fn pr5_p1_crypto_auth_and_validator_regressions() {
    let b = golden();
    let recs = ga(&b, "public_records");
    let (proj, exp, gen, s500, mir, rel, fproj, fexp, fckpt) = (
        &recs[0], &recs[2], &recs[3], &recs[5], &recs[7], &recs[9], &recs[12], &recs[13], &recs[14],
    );

    let bad_mir1 = wf(mir, "target_record_blake3", js(&"0".repeat(64)));
    let bad_mir2 = wf(mir, "kind", js("eval_result"));
    assert!(
        verify_mirror_challenge_proof(&bad_mir1).is_err()
            && verify_mirror_challenge_proof(&bad_mir2).is_err()
    );
    let spoof = "pubky://n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json";
    assert!(verify_fetched_public_record(proj, spoof, None).is_err());
    assert!(verify_public_record_signature(
        proj,
        None,
        Some(gu(proj, "created_at") - 7_200_000_001)
    )
    .is_err());

    let vpa = verify_publisher_authorization;
    let (empty, no_p) = (JsonValue::Object(vec![]), ParentAuthContext::default());
    let fp = ParentAuthContext {
        project: Some(proj),
        experiment: Some(exp),
        ..no_p
    };
    for (r, pr, ex, pa, fa) in [
        (gen, &empty, Some(exp), None, false),
        (rel, proj, None, None, false),
        (s500, proj, Some(exp), None, false),
        (fckpt, fproj, Some(fexp), Some(s500), false),
        (fckpt, fproj, Some(fexp), Some(s500), true),
    ] {
        assert!(vpa(r, pr, ex, pa, fa, None, no_p).is_err());
    }
    assert!(vpa(fckpt, fproj, Some(fexp), Some(s500), true, None, fp).is_ok());

    let ndel = |r: &JsonValue| r.without_key("publisher_delegation").unwrap();
    let vol_pk = z32_encode(
        &SigningKey::from_bytes(&[0x33; 32])
            .verifying_key()
            .to_bytes(),
    );
    let exp_alt = resign(&wf(exp, "coordinator_pubkey", js(&vol_pk)), 0x11);
    let ea_b3 = record_canonical_blake3(&exp_alt).unwrap();
    let d_rel = resign(
        &wfs(
            &ndel(rel),
            &[
                ("experiment_uri", js(&ruri(&exp_alt))),
                ("experiment_record_blake3", js(&ea_b3)),
            ],
        ),
        0x11,
    );
    assert!(vpa(&d_rel, proj, Some(&exp_alt), None, false, None, no_p).is_ok());

    let rogue_p = resign(&ndel(gen), 0x33);
    let (ru, rb) = (ruri(&rogue_p), record_canonical_blake3(&rogue_p).unwrap());
    let rpair = [
        ("parent_checkpoint_uri", js(&ru)),
        ("parent_checkpoint_blake3", js(&rb)),
    ];
    let child_r = resign(&wfs(&ndel(s500), &rpair), 0x11);
    let fork_r = resign(&wfs(fckpt, &rpair), 0x55);
    let null_m = resign(
        &wf(&ndel(s500), "parent_bundle_merkle_blake3", JsonValue::Null),
        0x11,
    );
    let bad_q = resign(
        &wf(&recs[11], "parent_artifact_sha256", js(&"0".repeat(64))),
        0x11,
    );
    let rogue_rel = resign(&ndel(rel), 0x33);
    let cr_pair = [
        ("parent_release_uri", js(&ruri(&rogue_rel))),
        (
            "parent_release_blake3",
            js(&record_canonical_blake3(&rogue_rel).unwrap()),
        ),
    ];
    let child_rr = resign(&wfs(&recs[11], &cr_pair), 0x11);
    let rel_p = ParentAuthContext {
        release: Some(rel),
        ..no_p
    };
    let rr_p = ParentAuthContext {
        release: Some(&rogue_rel),
        ..no_p
    };
    assert!(vpa(&child_r, proj, Some(exp), Some(&rogue_p), false, None, no_p).is_err());
    assert!(vpa(&fork_r, fproj, Some(fexp), Some(&rogue_p), true, None, fp).is_err());
    assert!(vpa(&null_m, proj, Some(exp), Some(gen), false, None, no_p).is_err());
    assert!(vpa(&recs[11], proj, Some(exp), None, false, None, no_p).is_err());
    assert!(vpa(&child_rr, proj, Some(exp), None, false, None, rr_p).is_err());
    assert!(vpa(&bad_q, proj, Some(exp), None, false, None, rel_p).is_err());

    let del = s500.get("publisher_delegation").unwrap();
    let bad_del = wf(
        del,
        "coordinator_signature",
        wf(del.get("coordinator_signature").unwrap(), "alg", js("none")),
    );
    assert!(verify_publisher_delegation(
        &bad_del,
        gs(exp, "coordinator_pubkey"),
        s500,
        "checkpoint"
    )
    .is_err());
    let mtd = b.get("metadata_torrent_descriptor").unwrap();
    let mut rev = ga(mtd, "records").to_vec();
    rev.reverse();
    let bad_mtd = wf(mtd, "records", JsonValue::Array(rev));
    assert!(verify_metadata_torrent_descriptor(
        &bad_mtd,
        &HashSet::from([gs(proj, "author_pubkey")])
    )
    .is_err());

    let mut non_canon_y = [0xFFu8; 32];
    (non_canon_y[0], non_canon_y[31]) = (0xED, 0x7F);
    assert!(ed25519_verify_strict(&non_canon_y, &[0u8; 64], b"x").is_err());
    let adv = b.get("adversarial_vectors").unwrap();
    let nb_in = JsonValue::Object(vec![
        ("\u{E000}".into(), js("bmp_private_use")),
        ("\u{10000}".into(), js("non_bmp_surrogate")),
    ]);
    assert_eq!(
        hex::encode(canonicalize_jcs(&nb_in).unwrap()),
        gs(
            adv.get("non_bmp_utf16_jcs").unwrap(),
            "expected_rfc8785_jcs_hex"
        )
    );
    assert!(parse_strict_ijson(br#"{"a":1,"a":2}"#).is_err());
    assert!(decode_canonical_ed25519_sig(gs(
        adv.get("non_canonical_base64url_pad_bits").unwrap(),
        "mutated_non_canonical_sig"
    ))
    .is_err());
    let sk = SigningKey::from_bytes(&[0x11u8; 32]);
    let mut mal = sk.sign(b"m").to_bytes();
    mal[32..64].fill(0xFF);
    assert!(ed25519_verify_strict(&sk.verifying_key().to_bytes(), &mal, b"m").is_err());

    for v in ga(&b, "bep52_vectors") {
        let sz = usize::try_from(gu(v, "file_size_bytes")).unwrap();
        let pl = usize::try_from(gu(v, "piece_length")).unwrap();
        let data = go(v, "fill_byte_hex")
            .map(|h| vec![hex::decode(h).unwrap()[0]; sz])
            .unwrap_or_default();
        let (rt, layers) = compute_bep52_merkle(&data, pl).unwrap();
        assert_eq!(
            (rt.as_deref(), layers.len()),
            (go(v, "pieces_root"), ga(v, "piece_layers").len())
        );
    }
    assert_eq!(
        (
            step_bucket(500).unwrap().as_str(),
            day_bucket(1_797_773_400_000_000).as_str()
        ),
        ("s000000000500", "d20261220")
    );
    for p in [
        build_project_path("demo"),
        build_experiment_path("demo", "003663WYSAB00"),
        build_dataset_path("demo", "B0TPH2V3XMW4TXR3NW030MQHT8"),
        build_release_path("demo", "v1-0-0"),
        build_checkpoint_path("demo", "003663WYSAB00", 500, "0036643NBRX00"),
        build_attestation_path("demo", 1_797_773_400_000_000, "0036645WWK300"),
        build_fork_path("demo", "003664FYR8Y00"),
    ] {
        assert!(p.is_ok());
    }
    for df in [".pkl", "pkg/.bin", ".so", ".pt", ".pth"] {
        assert!(
            validate_relative_path(df, true).is_err()
                && validate_archive_entry_paths(&[(df, 0o100_644)], false).is_err()
        );
    }

    let hdr = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut st = (hdr.len() as u64).to_le_bytes().to_vec();
    st.extend(hdr);
    st.extend([1.0f32, 2.5].iter().flat_map(|v| v.to_le_bytes()));
    assert_eq!(validate_safetensors_bytes(&st).unwrap(), 1);
    let kv = |ft: u32| {
        vec![
            ("general.architecture", 8, gstr("qwen3")),
            ("general.file_type", 4, ft.to_le_bytes().to_vec()),
        ]
    };
    let (f32_kv, q4_kv, q2k_kv, q4km_kv) = (kv(0), kv(2), kv(10), kv(15));
    let (gg, vg) = (gguf_v3, |b: &[u8]| validate_gguf_bytes(b, true, false));
    let g_q4 = gg(&q4_kv, &[("blk.0.w", &[32, 1], 2, 0)], &[0; 18]);
    assert_eq!(validate_gguf_bytes(&g_q4, true, true).unwrap(), (3, 1));
    let mut m_body = vec![0u8; 544];
    m_body.extend([1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()));
    let m_ts: &[(&str, &[u64], u32, u64)] = &[
        ("blk.0.attn_q.weight", &[256, 1], 12, 0),
        ("blk.0.attn_k.weight", &[256, 1], 12, 160),
        ("output.weight", &[256, 1], 14, 320),
        ("output_norm.weight", &[2], 0, 544),
    ];
    assert_eq!(vg(&gg(&q4km_kv, m_ts, &m_body)).unwrap(), (3, 4));
    let b_q6: &[(&str, &[u64], u32, u64)] = &[
        ("output.weight", &[256, 1], 14, 0),
        ("token_embd.weight", &[256, 1], 14, 224),
    ];
    let b_aq: &[(&str, &[u64], u32, u64)] = &[
        ("blk.0.ffn_up.weight", &[256, 1], 10, 0),
        ("blk.0.ffn_gate.weight", &[256, 1], 10, 96),
        ("blk.0.attn_q.weight", &[256, 1], 14, 192),
    ];
    let b_u1: &[(&str, &[u64], u32, u64)] = &[
        ("blk.0.attn_q.norm.weight", &[256, 1], 14, 0),
        ("completely_unrelated_normalizer.weight", &[256, 1], 14, 224),
        ("core.scale.weight", &[256, 1], 14, 448),
    ];
    let b_1d: &[(&str, &[u64], u32, u64)] = &[("blk.0.attn_q.weight", &[256], 14, 0)];
    let f4: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    // Independent literal ggml-common.h quantized block checks (0xFF payload passes; NaN/Inf at exact offsets fails).
    const LIT_Q: &[(u32, u32, u64, usize, &[usize])] = &[
        (2, 2, 32, 18, &[0]),
        (3, 3, 32, 20, &[0, 2]),
        (8, 6, 32, 22, &[0]),
        (9, 7, 32, 24, &[0, 2]),
        (7, 8, 32, 34, &[0]),
        (10, 10, 256, 84, &[80, 82]),
        (12, 11, 256, 110, &[108]),
        (15, 12, 256, 144, &[0, 2]),
        (17, 13, 256, 176, &[0, 2]),
        (18, 14, 256, 210, &[208]),
        (36, 34, 256, 54, &[52]),
        (37, 35, 256, 66, &[64]),
    ];
    for &(ft, gt, be, bb, offs) in LIT_Q {
        let mut ok_blk = vec![0xFFu8; bb];
        for &o in offs {
            ok_blk[o..o + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        }
        assert!(vg(&gg(&kv(ft), &[("blk.0.w", &[be, 1], gt, 0)], &ok_blk)).is_ok());
        for &o in offs {
            for pat in [0x7C00u16, 0xFC00u16, 0x7E00u16] {
                let mut bad_blk = ok_blk.clone();
                bad_blk[o..o + 2].copy_from_slice(&pat.to_le_bytes());
                assert!(vg(&gg(&kv(ft), &[("blk.0.w", &[be, 1], gt, 0)], &bad_blk)).is_err());
            }
        }
    }
    for bad in [
        gg(&f32_kv, &[("wrap", &[1u64 << 62, 2], 0, 0)], &[]),
        gg(&q4_kv, &[("blk.0.w", &[256], 14, 0)], &[0; 210]),
        gg(&[("general.architecture", 8, gstr("qwen3"))], &[], &[]),
        gg(&q2k_kv, b_q6, &[0; 434]),
        gg(&q2k_kv, b_aq, &[0; 402]),
        gg(&q2k_kv, b_u1, &[0; 658]),
        gg(&q2k_kv, b_1d, &[0; 210]),
        gg(&q4_kv, &[("output.weight", &[2, 2], 0, 0)], &f4),
    ] {
        assert!(vg(&bad).is_err());
    }
    let fhex = "9515000000000000004e8c086275696c74696e738c04626f6f6c9329522e";
    let frame_p = hex::decode(fhex).unwrap();
    let marks_p = [&vec![b'('; 520][..], b"cbuiltins\nlen\n()tR."].concat();
    let vt = validate_tok16_bytes;
    for bad_t in [
        b"PK\x03\x04".as_slice(),
        b"cbuiltins\neval\n(S'1+1'\ntR.",
        b"i__main__\nEvil\n.",
        b"G\x00\x00\x00\x00\x00\x00\x00\x000cos\nsystem\nS'id'\nRN.",
        b"P1\ncos\nsystem\n(S'id'\ntR.",
        b"S'1'\nQcos\nsystem\n(S'id'\ntR.\x00",
        b"\x82\x01)R.\x00",
        &frame_p,
        &marks_p,
    ] {
        assert!(vt(bad_t, 65_536, None).is_err());
    }
    for tok in [0x2E62u16, 0x2E52, 0x2E6F, 0x2E93] {
        assert_eq!(vt(&tok.to_le_bytes(), 32_000, Some(1)).unwrap(), 1);
    }
    assert_eq!(vt(&[10, 0, 20, 0], 32_000, Some(2)).unwrap(), 2);

    let vs = validate_unpacked_source_tree;
    assert!(vs(&root().join("crates/ck-core/src"), false)
        .unwrap()
        .contains(&"lib.rs".into()));
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp = std::env::temp_dir().join(format!("ck-rust-{ns}"));
    let tree = tmp.join("tree");
    fs::create_dir_all(&tree).unwrap();
    let rs_src = "// SPDX-License-Identifier: Apache-2.0\npub fn ok() {}\n";
    fs::write(tree.join("train.rs"), rs_src).unwrap();
    assert!(validate_unpacked_source_tree_with_limits(&tree, false, 10, 1024, 10).is_err());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&tree, tmp.join("sym")).unwrap();
        assert!(vs(&tmp.join("sym"), false).is_err());
        fs::write(tmp.join("out.rs"), "secret\n").unwrap();
        fs::hard_link(tmp.join("out.rs"), tree.join("hard.rs")).unwrap();
        assert!(vs(&tree, false).is_err());
    }
    let _ = fs::remove_dir_all(&tmp);

    // P1-IDX-3 class-wide regression: extra injected keys inside `signature` must fail closed.
    let gv = golden();
    let proj = &ga(&gv, "public_records")[0];
    let mut sig_entries = proj.get("signature").unwrap().as_object().unwrap().to_vec();
    sig_entries.push(("extra".into(), JsonValue::Uint(1)));
    let malleable = wf(proj, "signature", JsonValue::Object(sig_entries));
    assert!(verify_public_record_signature(&malleable, None, None).is_err());
}

#[test]
fn c2_experiment_binding_author_enforcement_and_unified_file_validators() {
    let b = golden();
    let recs = ga(&b, "public_records");
    let (proj, exp, gen) = (&recs[0], &recs[2], &recs[3]);

    // 1. Explicit ExperimentBinding typing rejects malformed types and unpaired fields.
    assert_eq!(
        extract_experiment_binding(&JsonValue::Object(vec![])).unwrap(),
        ExperimentBinding::Untrained
    );
    assert_eq!(
        extract_experiment_binding(&JsonValue::Object(vec![
            ("experiment_uri".into(), JsonValue::Null),
            ("experiment_record_blake3".into(), JsonValue::Null),
        ]))
        .unwrap(),
        ExperimentBinding::Untrained
    );
    assert!(matches!(
        extract_experiment_binding(gen).unwrap(),
        ExperimentBinding::Trained { .. }
    ));
    let bad_types = [
        wf(gen, "experiment_uri", JsonValue::Uint(42)),
        wf(gen, "experiment_record_blake3", JsonValue::Bool(true)),
        wf(gen, "experiment_record_blake3", JsonValue::Null),
        wf(gen, "experiment_uri", JsonValue::Null),
        wf(gen, "experiment_record_blake3", js("not-hex-64")),
    ];
    for bad in bad_types {
        assert!(extract_experiment_binding(&bad).is_err());
    }

    // 2. Unauthorized third-party ExperimentRecord claiming another author's project fails closed.
    let rogue_exp = resign(exp, 0x77);
    let rogue_exp_b3 = record_canonical_blake3(&rogue_exp).unwrap();
    let child_on_rogue_exp = resign(
        &wfs(
            &gen.without_key("publisher_delegation").unwrap(),
            &[
                ("experiment_uri", js(&ruri(&rogue_exp))),
                ("experiment_record_blake3", js(&rogue_exp_b3)),
            ],
        ),
        0x11,
    );
    assert!(verify_publisher_authorization(
        &child_on_rogue_exp,
        proj,
        Some(&rogue_exp),
        None,
        false,
        None,
        ParentAuthContext::default(),
    )
    .is_err());

    // 3. Unified file validators: FP8 NaN, unknown extension fail-closed, EOF non-zero pad, and symlink rejection.
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp = std::env::temp_dir().join(format!("ck-core-c2-{ns}"));
    fs::create_dir_all(&tmp).unwrap();

    let mk_fp8 = |dtype: &str, bytes: &[u8]| {
        let h = format!(
            r#"{{"w":{{"dtype":"{dtype}","shape":[{}],"data_offsets":[0,{}]}}}}"#,
            bytes.len(),
            bytes.len()
        );
        [
            (h.len() as u64).to_le_bytes().as_slice(),
            h.as_bytes(),
            bytes,
        ]
        .concat()
    };
    let ok_e5_b = mk_fp8("F8_E5M2", &[0x3c, 0x00]);
    let ok_e5 = tmp.join("ok_e5.safetensors");
    fs::write(&ok_e5, &ok_e5_b).unwrap();
    validate_artifact_file(&ok_e5, "ok_e5.safetensors", ok_e5_b.len() as u64).unwrap();

    let nan_e5_b = mk_fp8("F8_E5M2", &[0x7d, 0x00]);
    let nan_e5 = tmp.join("nan_e5.safetensors");
    fs::write(&nan_e5, &nan_e5_b).unwrap();
    assert!(validate_artifact_file(&nan_e5, "nan_e5.safetensors", nan_e5_b.len() as u64).is_err());

    let nan_e4_b = mk_fp8("F8_E4M3", &[0x7f, 0x00]);
    let nan_e4 = tmp.join("nan_e4.safetensors");
    fs::write(&nan_e4, &nan_e4_b).unwrap();
    assert!(validate_artifact_file(&nan_e4, "nan_e4.safetensors", nan_e4_b.len() as u64).is_err());

    let unknown = tmp.join("payload.bin");
    fs::write(&unknown, b"arbitrary").unwrap();
    assert!(validate_artifact_file(&unknown, "payload.bin", 9).is_err());

    let kv = vec![
        ("general.architecture", 8, gstr("qwen3")),
        ("general.file_type", 4, 0u32.to_le_bytes().to_vec()),
    ];
    let mut g_bad_pad = gguf_v3(
        &kv,
        &[("w", &[2], 0, 0)],
        &[1.0f32, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    g_bad_pad.extend([0u8, 0, 0, 1]);
    let g_pad_p = tmp.join("badpad.gguf");
    fs::write(&g_pad_p, &g_bad_pad).unwrap();
    assert!(validate_artifact_file(&g_pad_p, "badpad.gguf", g_bad_pad.len() as u64).is_err());

    // Strict all-leaf GGUF general.license enforcement (reject disallowed OR / WITH branches).
    for (idx, bad_lic) in [
        "MIT OR GPL-3.0-only",
        "MIT OR MPL-2.0",
        "MIT OR Apache-2.0 WITH LicenseRef-Evil",
        "MIT OR Apache-2.0 WITH GPL-3.0-only",
        "MIT OR DocumentRef-Evil",
        "MIT OR Apache-2.0+",
        "CC0-1.0 OR AGPL-3.0-only",
        "MIT OR ISC",
    ]
    .iter()
    .enumerate()
    {
        let bkv = vec![
            ("general.architecture", 8, gstr("qwen3")),
            ("general.file_type", 4, 0u32.to_le_bytes().to_vec()),
            ("general.license", 8, gstr(bad_lic)),
        ];
        let g_bad_lic = gguf_v3(&bkv, &[], &[]);
        let p = tmp.join(format!("bad_lic_{idx}.gguf"));
        fs::write(&p, &g_bad_lic).unwrap();
        assert!(
            validate_artifact_file(&p, &format!("bad_lic_{idx}.gguf"), g_bad_lic.len() as u64)
                .is_err(),
            "GGUF must reject general.license='{bad_lic}'"
        );
    }

    #[cfg(unix)]
    {
        let sym = tmp.join("link.safetensors");
        std::os::unix::fs::symlink(&ok_e5, &sym).unwrap();
        assert!(validate_artifact_file(&sym, "link.safetensors", ok_e5_b.len() as u64).is_err());
    }

    // 4. Role-aware CycloneDX 1.6 SBOM license validation (OL9 Ring 2 allowlist + Ring 3 vendor ban + recursive walk).
    let ok_sbom = br#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"licenses":[{"expression":"Apache-2.0"}],"component":{"name":"app-root","licenses":[{"expression":"Apache-2.0"}],"components":[{"name":"sub-mod","licenses":[{"license":{"id":"MIT"}}]}]}},"components":[{"name":"rustls","purl":"pkg:cargo/rustls@0.23.0?feature=ring#src/lib","licenses":[{"expression":"Apache-2.0 OR MIT"}],"components":[{"name":"ring-sub","purl":"pkg:npm/%40types/node@20.0.0","licenses":[{"expression":"ISC"}]}]},{"name":"blake3","licenses":[{"license":{"id":"Apache-2.0"}}]},{"name":"numpy","licenses":[{"expression":"BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0"}]},{"name":"tiny-util","licenses":[{"license":{"id":"Unlicense"}}]}]}"#;
    let sbom_ok_p = tmp.join("sbom.cdx.json");
    fs::write(&sbom_ok_p, ok_sbom).unwrap();
    ck_core::validators::validate_artifact_file_with_role(
        &sbom_ok_p,
        "sbom.cdx.json",
        ok_sbom.len() as u64,
        Some("sbom_cyclonedx"),
    )
    .unwrap();
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    for rel in [
        "proofs/exp1-150m-wan/cyclonedx-sbom.json",
        "proofs/exp2-qwen3-coding-loop/sbom.cdx.json",
    ] {
        let p = repo_root.join(rel);
        let len = fs::metadata(&p).unwrap().len();
        ck_core::validators::validate_artifact_file_with_role(&p, rel, len, Some("sbom_cyclonedx"))
            .unwrap_or_else(|e| panic!("published proof SBOM '{rel}' must validate: {e}"));
    }

    let ok_meta =
        r#""metadata":{"component":{"name":"app","licenses":[{"expression":"Apache-2.0"}]}}"#;
    let bad_sboms: Vec<(&str, String)> = vec![
        (
            "meta_missing.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "meta_comp_missing.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"licenses":[{"expression":"Apache-2.0"}]},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "gpl.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"copyleft","licenses":[{{"expression":"GPL-3.0-only"}}]}}]}}"#),
        ),
        (
            "nested_gpl.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"wrapper","licenses":[{{"expression":"MIT"}}],"components":[{{"name":"nested-gpl","licenses":[{{"expression":"GPL-3.0-only"}}]}}]}}]}}"#),
        ),
        (
            "nested_missing_lic.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"wrapper","licenses":[{{"expression":"MIT"}}],"components":[{{"name":"nested-unlicensed"}}]}}]}}"#),
        ),
        (
            "meta_missing_lic.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"component":{"name":"app"}},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "meta_bad_lic.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"licenses":[{"expression":"GPL-3.0-only"}],"component":{"name":"app","licenses":[{"expression":"Apache-2.0"}]}},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "meta_ring1_cc0_or_apache.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"component":{"name":"app","licenses":[{"expression":"CC0-1.0 OR Apache-2.0"}]}},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "meta_ring1_unlicense_or_apache.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"component":{"name":"app","licenses":[{"expression":"Unlicense OR Apache-2.0"}]}},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "meta_ring1_with_evil.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"component":{"name":"app","licenses":[{"expression":"Apache-2.0 OR Apache-2.0 WITH LicenseRef-Evil"}]}},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "comp_mit_or_gpl.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"dep","licenses":[{{"expression":"MIT OR GPL-3.0-only"}}]}}]}}"#),
        ),
        (
            "comp_mit_or_mpl.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"dep","licenses":[{{"expression":"MIT OR MPL-2.0"}}]}}]}}"#),
        ),
        (
            "comp_mit_or_ccby.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"dep","licenses":[{{"expression":"MIT OR CC-BY-4.0"}}]}}]}}"#),
        ),
        (
            "comp_mit_or_docref.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"dep","licenses":[{{"expression":"MIT OR DocumentRef-Evil"}}]}}]}}"#),
        ),
        (
            "comp_mit_or_plus.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"dep","licenses":[{{"expression":"MIT OR Apache-2.0+"}}]}}]}}"#),
        ),
        (
            "comp_mit_or_with_evil.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"dep","licenses":[{{"expression":"MIT OR Apache-2.0 WITH LicenseRef-Evil"}}]}}]}}"#),
        ),
        (
            "comp_cc0_or_agpl.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"dep","licenses":[{{"expression":"CC0-1.0 OR AGPL-3.0-only"}}]}}]}}"#),
        ),
        (
            "meta_nvidia.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"component":{"name":"nvidia-cublas","licenses":[{"expression":"Apache-2.0"}]}},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "dual_expr_and_lic.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"smuggled","licenses":[{{"expression":"MIT","license":{{"id":"GPL-3.0-only"}}}}]}}]}}"#),
        ),
        (
            "dual_lic_id_and_name.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"smuggled-name","licenses":[{{"license":{{"id":"MIT","name":"GPL-3.0-only"}}}}]}}]}}"#),
        ),
        (
            "meta_null.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":null,"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "meta_lics_null.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"licenses":null,"component":{"name":"app","licenses":[{"expression":"Apache-2.0"}]}},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "meta_lics_empty.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"licenses":[],"component":{"name":"app","licenses":[{"expression":"Apache-2.0"}]}},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "meta_lics_obj.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"licenses":{},"component":{"name":"app","licenses":[{"expression":"Apache-2.0"}]}},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "meta_lics_cc0_or_apache.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"licenses":[{"expression":"CC0-1.0 OR Apache-2.0"}],"component":{"name":"app","licenses":[{"expression":"Apache-2.0"}]}},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "meta_lics_with_llvm.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"licenses":[{"expression":"Apache-2.0 WITH LLVM-exception"}],"component":{"name":"app","licenses":[{"expression":"Apache-2.0"}]}},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "meta_lics_mit.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"licenses":[{"license":{"id":"MIT"}}],"component":{"name":"app","licenses":[{"expression":"Apache-2.0"}]}},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "meta_comp_null.json",
            r#"{"bomFormat":"CycloneDX","specVersion":"1.6","metadata":{"component":null},"components":[{"name":"ok","licenses":[{"expression":"MIT"}]}]}"#.into(),
        ),
        (
            "comp_group_null.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"ok","group":null,"licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "comp_purl_null.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"ok","purl":null,"licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "comp_nested_null.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"ok","components":null,"licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_colon_nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:generic/foo:nvidia@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "group_nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","group":"com.nvidia","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_nvidia_path.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:oci/nvidia/base@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_nvidia_terminal.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:pypi/nvidia@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "pynvml.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"pynvml","purl":"pkg:pypi/pynvml@11.5.0","licenses":[{{"expression":"BSD-3-Clause"}}]}}]}}"#),
        ),
        (
            "purl_single_enc_nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:pypi/%6Evidia-cublas@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_single_enc_oci_nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:oci/%6e%76%69%64%69%61/base@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_double_enc_nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:pypi/%256Evidia-cublas@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_double_enc_cuda.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:pypi/%2563%2575%2564%2561@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_double_enc_oci_nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:oci/%256e%2576%2569%2564%2569%2561/base@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "name_double_enc_nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"%256Evidia-cublas","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "group_double_enc_nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","group":"%2563%256f%256d%252e%256e%2576%2569%2564%2569%2561","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_enc_delim_nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:oci/foo%2Fnvidia-cublas@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_over_encoded_6x.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:pypi/%25252525256dit@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "name_over_encoded_6x.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"%25252525256dit","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_malformed_pct_trunc.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:pypi/foo%2@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_malformed_pct_hex.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:pypi/foo%GG@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_malformed_utf8.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:pypi/foo%FF@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "name_malformed_pct.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"foo%2","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_encoded_nul.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:pypi/foo%00bar@1.0","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "name_ws_nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":" nvidia-cublas ","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "name_ws_mkl.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":" mkl ","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "name_ws_tqdm.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":" tqdm ","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "name_ws_certifi.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":" certifi ","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "name_pep503_underscore.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"nvidia_cublas","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "name_pep503_dot.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"nvidia.cublas","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "name_uppercase_mkl.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"MKL","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_qualifier_nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:pypi/helper@1.0?vendor=nvidia-cublas","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_qualifier_double_enc_cuda.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:pypi/helper@1.0?extra=%2563%2575%2564%2561","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "purl_subpath_nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"helper","purl":"pkg:pypi/helper@1.0#vendor/nvidia_cublas/lib","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "mpl.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"weakcopyleft","licenses":[{{"license":{{"id":"MPL-2.0"}}}}]}}]}}"#),
        ),
        (
            "or_mpl.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"dual-mpl","licenses":[{{"expression":"BSD-3-Clause OR MPL-2.0"}}]}}]}}"#),
        ),
        (
            "nc.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"noncomm","licenses":[{{"expression":"CC-BY-NC-4.0"}}]}}]}}"#),
        ),
        (
            "nvidia.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"nvidia-cublas-cu12","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "missing_lic.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[{{"name":"unlicensed"}}]}}"#),
        ),
        (
            "bad_ver.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.5",{ok_meta},"components":[{{"name":"x","licenses":[{{"expression":"MIT"}}]}}]}}"#),
        ),
        (
            "empty_comps.json",
            format!(r#"{{"bomFormat":"CycloneDX","specVersion":"1.6",{ok_meta},"components":[]}}"#),
        ),
    ];
    for (fname, raw_str) in &bad_sboms {
        let raw = raw_str.as_bytes();
        let p = tmp.join(fname);
        fs::write(&p, raw).unwrap();
        assert!(
            ck_core::validators::validate_artifact_file_with_role(
                &p,
                fname,
                raw.len() as u64,
                Some("sbom_cyclonedx"),
            )
            .is_err(),
            "CycloneDX SBOM '{fname}' must fail closed"
        );
    }
    // Deep nesting > 32 MUST fail closed cleanly without stack overflow.
    let mut deep = serde_json::json!({"name": "leaf", "licenses": [{"expression": "MIT"}]});
    for i in 0..34 {
        deep = serde_json::json!({"name": format!("lvl-{i}"), "licenses": [{"expression": "MIT"}], "components": [deep]});
    }
    let deep_sbom = serde_json::to_vec(&serde_json::json!({
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "metadata": {"component": {"name": "app", "licenses": [{"expression": "Apache-2.0"}]}},
        "components": [deep]
    }))
    .unwrap();
    let deep_p = tmp.join("deep.json");
    fs::write(&deep_p, &deep_sbom).unwrap();
    assert!(ck_core::validators::validate_artifact_file_with_role(
        &deep_p,
        "deep.json",
        deep_sbom.len() as u64,
        Some("sbom_cyclonedx"),
    )
    .is_err());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn rfc7493_safe_integer_boundaries_cover_raw_and_programmatic_records() {
    for raw in [
        br#"{"n":9007199254740991}"#.as_slice(),
        br#"{"n":-9007199254740991}"#.as_slice(),
    ] {
        assert!(parse_strict_ijson_safe(raw).is_ok());
    }
    for raw in [
        br#"{"n":9007199254740992}"#.as_slice(),
        br#"{"n":9007199254740993}"#.as_slice(),
        br#"{"n":-9007199254740992}"#.as_slice(),
        br#"{"n":1e20}"#.as_slice(),
        br#"{"n":9007199254740992.0}"#.as_slice(),
        br#"{"n":9007199254740993e0}"#.as_slice(),
        br#"{"ext":{"n":999999999999999999999999999999}}"#.as_slice(),
    ] {
        assert!(parse_strict_ijson_safe(raw).is_err());
        assert!(parse_strict_ijson(raw).is_ok());
    }
    assert!(parse_strict_ijson_safe(br#"{"s":"9007199254740993"}"#).is_ok());

    let b = golden();
    let project = &ga(&b, "public_records")[0];
    let unsafe_record = wf(
        project,
        "ext",
        JsonValue::Object(vec![("n".into(), JsonValue::Uint(MAX_SAFE_INT as u64 + 1))]),
    );
    assert!(verify_public_record_signature(&unsafe_record, None, None).is_err());
    assert!(verify_fetched_public_record(&unsafe_record, &ruri(project), None).is_err());
    let mut raw = canonicalize_jcs(project).unwrap();
    raw.pop();
    raw.extend_from_slice(br#", "ext":{"n":9007199254740993}}"#);
    assert!(verify_fetched_public_record_bytes(&raw, &ruri(project), None).is_err());
    let unsafe_float = wf(
        project,
        "ext",
        JsonValue::Object(vec![("n".into(), JsonValue::Float(1e20))]),
    );
    assert!(verify_public_record_signature(&unsafe_float, None, None).is_err());
    let duplicate = JsonValue::Object(vec![
        ("n".into(), JsonValue::Uint(1)),
        ("n".into(), JsonValue::Uint(2)),
    ]);
    assert!(canonicalize_jcs(&duplicate).is_err());
    assert!(assert_ijson_safe_integers(&duplicate).is_err());
}
