// SPDX-License-Identifier: Apache-2.0

//! Cross-language Rust conformance and P1 security regression suite.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use ed25519_dalek::{Signer as _, SigningKey};
use sha2::{Digest, Sha256};

use ck_core::crypto::{
    decode_canonical_ed25519_sig, derive_paykit_app_id, ed25519_verify_strict,
    record_canonical_blake3, verify_fetched_public_record, verify_metadata_torrent_descriptor,
    verify_mirror_challenge_proof, verify_public_record_signature, verify_publisher_authorization,
    verify_publisher_delegation, z32_encode,
};
use ck_core::jcs::{canonicalize_jcs, parse_strict_ijson, JsonValue};
use ck_core::paths::{
    build_attestation_path, build_checkpoint_path, build_common_knowledge_uri, build_dataset_path,
    build_experiment_path, build_fork_path, build_project_path, build_release_path,
    compute_bep52_merkle, compute_bundle_merkle_blake3, compute_dataset_id, compute_dataset_urn,
    day_bucket, parse_common_knowledge_uri, step_bucket, validate_relative_path,
};
use ck_core::validators::{
    validate_archive_entry_paths, validate_gguf_bytes, validate_safetensors_bytes,
    validate_tok16_bytes, validate_unpacked_source_tree, validate_unpacked_source_tree_with_limits,
};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}
fn golden() -> JsonValue {
    parse_strict_ijson(&fs::read(root().join("vectors/v1/golden-vectors.v1.json")).unwrap())
        .unwrap()
}
fn gs<'a>(v: &'a JsonValue, k: &str) -> &'a str {
    v.get(k).unwrap().as_str().unwrap()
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
        out.extend_from_slice(&gstr(k));
        out.extend_from_slice(&vt.to_le_bytes());
        out.extend_from_slice(val);
    }
    for (name, dims, gt, off) in tensors {
        out.extend_from_slice(&gstr(name));
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in *dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&gt.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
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
            assert!(parse_strict_ijson(&fs::read(e.path()).unwrap())
                .unwrap()
                .get("$id")
                .is_some());
            sc += 1;
        }
    }
    assert_eq!(sc, 13);

    let b = golden();
    let seeds = b.get("test_seeds").unwrap().as_object().unwrap();
    assert_eq!(seeds.len(), 7);
    for (_, info) in seeds {
        let arr: [u8; 32] = hex::decode(gs(info, "seed_hex"))
            .unwrap()
            .try_into()
            .unwrap();
        let pk = SigningKey::from_bytes(&arr).verifying_key().to_bytes();
        assert_eq!(z32_encode(&pk), gs(info, "pubkey_z32"));
        if let Some(app) = info.get("app_id_z32").and_then(JsonValue::as_str) {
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
                    assert_eq!(did, gs(r, "dataset_id"));
                    assert_eq!(
                        compute_dataset_urn(author, gs(r, "project_slug"), &did).unwrap(),
                        gs(r, "dataset_urn")
                    );
                }
            }
        }
        if r.get("kind").and_then(JsonValue::as_str) == Some("mirror_receipt") {
            verify_mirror_challenge_proof(r).unwrap();
        }
    }

    let mut del_n = 0usize;
    for r in recs {
        let sv = gs(r, "schema_version");
        if sv == "common-knowledge.checkpoint.v1" || sv == "common-knowledge.release.v1" {
            let proj = by_uri[gs(r, "project_uri")];
            let exp = r
                .get("experiment_uri")
                .and_then(JsonValue::as_str)
                .map(|u| by_uri[u]);
            let par = r
                .get("parent_checkpoint_uri")
                .and_then(JsonValue::as_str)
                .map(|u| by_uri[u]);
            let fa = par.is_some_and(|p| p.get("project_uri") != r.get("project_uri"));
            verify_publisher_authorization(r, proj, exp, par, fa, None).unwrap();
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
                if let (Some(u), Some(h)) = (
                    n.get(uk).and_then(JsonValue::as_str),
                    n.get(hk).and_then(JsonValue::as_str),
                ) {
                    assert_eq!(
                        h,
                        if hk.contains("bundle_merkle") {
                            &mk[u]
                        } else {
                            &d[u]
                        }
                    );
                    *c += 1;
                }
            }
            if let (Some(pu), Some(psha)) = (
                n.get("parent_release_uri").and_then(JsonValue::as_str),
                n.get("parent_artifact_sha256").and_then(JsonValue::as_str),
            ) {
                assert!(ga(by_u[pu], "artifacts")
                    .iter()
                    .any(|a| gs(a, "sha256") == psha));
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
            for (_, v) in entries {
                walk(v, by_u, d, mk, ds, c);
            }
        } else if let Some(items) = n.as_array() {
            for item in items {
                walk(item, by_u, d, mk, ds, c);
            }
        }
    }
    let (ds_dig, mut pins) = (record_canonical_blake3(&recs[1]).unwrap(), 0usize);
    for r in recs {
        walk(r, &by_uri, &digs, &mks, &ds_dig, &mut pins);
    }
    assert_eq!(pins, 49);

    let mtd = b.get("metadata_torrent_descriptor").unwrap();
    verify_metadata_torrent_descriptor(
        mtd,
        &HashSet::from([gs(by_uri[gs(mtd, "project_uri")], "author_pubkey")]),
    )
    .unwrap();
    for m in ga(mtd, "records") {
        let jcs = canonicalize_jcs(by_path[gs(m, "canonical_storage_path")]).unwrap();
        let sha = hex::encode(Sha256::digest(&jcs));
        assert_eq!(
            (
                gu(m, "byte_length"),
                gs(m, "blake3"),
                gs(m, "sha256"),
                gs(m, "pieces_root")
            ),
            (
                jcs.len() as u64,
                blake3::hash(&jcs).to_hex().as_str(),
                sha.as_str(),
                sha.as_str()
            )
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

    // P1 #2, #3, #4, #5 crypto & authorization regressions
    let bad_mir1 = wf(
        mir,
        "target_record_blake3",
        JsonValue::String("0".repeat(64)),
    );
    let bad_mir2 = wf(mir, "kind", JsonValue::String("eval_result".into()));
    assert!(verify_mirror_challenge_proof(&bad_mir1).is_err());
    assert!(verify_mirror_challenge_proof(&bad_mir2).is_err());
    let spoof = "pubky://n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json";
    assert!(verify_fetched_public_record(proj, spoof, None).is_err());
    let early = Some(gu(proj, "created_at") - 7_200_000_001);
    assert!(verify_public_record_signature(proj, None, early).is_err());

    let empty = JsonValue::Object(vec![]);
    for (rec, pr, ex, pa) in [
        (gen, &empty, Some(exp), None),
        (rel, proj, None, None),
        (s500, proj, Some(exp), None),
        (fckpt, fproj, Some(fexp), Some(s500)),
    ] {
        assert!(verify_publisher_authorization(rec, pr, ex, pa, false, None).is_err());
    }
    assert!(
        verify_publisher_authorization(fckpt, fproj, Some(fexp), Some(s500), true, None).is_ok()
    );

    let del = s500.get("publisher_delegation").unwrap();
    let bad_cs = wf(
        del.get("coordinator_signature").unwrap(),
        "alg",
        JsonValue::String("none".into()),
    );
    let bad_del = wf(del, "coordinator_signature", bad_cs);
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
    let auths = HashSet::from([gs(proj, "author_pubkey")]);
    assert!(verify_metadata_torrent_descriptor(&bad_mtd, &auths).is_err());

    let mut non_canon_y = [0xFFu8; 32];
    (non_canon_y[0], non_canon_y[31]) = (0xED, 0x7F);
    assert!(ed25519_verify_strict(&non_canon_y, &[0u8; 64], b"x").is_err());
    let adv = b.get("adversarial_vectors").unwrap();
    let nb_in = JsonValue::Object(vec![
        (
            "\u{E000}".into(),
            JsonValue::String("bmp_private_use".into()),
        ),
        (
            "\u{10000}".into(),
            JsonValue::String("non_bmp_surrogate".into()),
        ),
    ]);
    let exp_nb = gs(
        adv.get("non_bmp_utf16_jcs").unwrap(),
        "expected_rfc8785_jcs_hex",
    );
    assert_eq!(hex::encode(canonicalize_jcs(&nb_in).unwrap()), exp_nb);
    assert!(parse_strict_ijson(br#"{"a":1,"a":2}"#).is_err());
    let bad_sig = gs(
        adv.get("non_canonical_base64url_pad_bits").unwrap(),
        "mutated_non_canonical_sig",
    );
    assert!(decode_canonical_ed25519_sig(bad_sig).is_err());
    let sk = SigningKey::from_bytes(&[0x11u8; 32]);
    let mut mal = sk.sign(b"m").to_bytes();
    mal[32..64].fill(0xFF);
    assert!(ed25519_verify_strict(&sk.verifying_key().to_bytes(), &mal, b"m").is_err());

    // BEP 52 vectors, buckets, canonical paths, dotfiles
    for v in ga(&b, "bep52_vectors") {
        let (sz, pl) = (
            usize::try_from(gu(v, "file_size_bytes")).unwrap(),
            usize::try_from(gu(v, "piece_length")).unwrap(),
        );
        let data = v
            .get("fill_byte_hex")
            .and_then(JsonValue::as_str)
            .map(|h| vec![hex::decode(h).unwrap()[0]; sz])
            .unwrap_or_default();
        let (rt, layers) = compute_bep52_merkle(&data, pl).unwrap();
        assert_eq!(
            rt.as_deref(),
            v.get("pieces_root").and_then(JsonValue::as_str)
        );
        assert_eq!(layers.len(), ga(v, "piece_layers").len());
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
        build_checkpoint_path("demo", "003663WYSAB00", 500, "0036643NBRX00"),
        build_attestation_path("demo", 1_797_773_400_000_000, "0036645WWK300"),
        build_release_path("demo", "v1-0-0"),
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

    // P1 #1 & P1 #6: Safetensors, GGUF u128 overflow + file_type, .tok16 ZIP magic, bounded source tree
    let hdr = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let st = [
        &(hdr.len() as u64).to_le_bytes()[..],
        hdr,
        &1.0f32.to_le_bytes(),
        &2.5f32.to_le_bytes(),
    ]
    .concat();
    assert_eq!(validate_safetensors_bytes(&st).unwrap(), 1);
    let kv = |ft: u32| {
        vec![
            ("general.architecture", 8, gstr("qwen3")),
            ("general.file_type", 4, ft.to_le_bytes().to_vec()),
        ]
    };
    let (f32_kv, q4_kv) = (kv(0), kv(2));
    let good_q4 = gguf_v3(&q4_kv, &[("blk.0.w", &[32, 1], 2, 0)], &[0u8; 18]);
    assert_eq!(validate_gguf_bytes(&good_q4, true, true).unwrap(), (3, 1));
    for bad in [
        gguf_v3(&f32_kv, &[("wrap", &[1u64 << 62, 2], 0, 0)], &[]),
        gguf_v3(&q4_kv, &[("blk.0.w", &[256], 14, 0)], &[0u8; 210]),
        gguf_v3(&[("general.architecture", 8, gstr("qwen3"))], &[], &[]),
    ] {
        assert!(validate_gguf_bytes(&bad, true, false).is_err());
    }
    assert!(validate_tok16_bytes(b"PK\x03\x04", 65_536, Some(2)).is_err());
    assert_eq!(
        validate_tok16_bytes(&[10, 0, 20, 0], 32_000, Some(2)).unwrap(),
        2
    );

    let srcs = validate_unpacked_source_tree(&root().join("crates/ck-core/src"), false).unwrap();
    assert!(srcs.contains(&"lib.rs".to_owned()));
    let tmp = std::env::temp_dir().join(format!(
        "ck-rust-src-{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let tree = tmp.join("tree");
    fs::create_dir_all(&tree).unwrap();
    fs::write(
        tree.join("train.rs"),
        "// SPDX-License-Identifier: Apache-2.0\npub fn ok() {}\n",
    )
    .unwrap();
    assert!(validate_unpacked_source_tree_with_limits(&tree, false, 10, 1024, 10).is_err());
    #[cfg(unix)]
    {
        let sym = tmp.join("sym_root");
        std::os::unix::fs::symlink(&tree, &sym).unwrap();
        assert!(validate_unpacked_source_tree(&sym, false).is_err());
        let outside = tmp.join("outside.rs");
        fs::write(&outside, "secret\n").unwrap();
        fs::hard_link(&outside, tree.join("hard.rs")).unwrap();
        assert!(validate_unpacked_source_tree(&tree, false).is_err());
    }
    let _ = fs::remove_dir_all(&tmp);
}
