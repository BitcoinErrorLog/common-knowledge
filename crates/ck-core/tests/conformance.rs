// SPDX-License-Identifier: Apache-2.0

//! Cross-language Rust conformance suite covering all 16 public record signatures,
//! 2 PublisherDelegation signatures, 1 MetadataTorrentDescriptor signature, 1 mirror challenge,
//! 49 cross-record pins, 7 BEP 52 vectors, 4 adversarial vectors, S >= L malleability,
//! canonical path builders, and all 4 zero-pickle structural validators.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;

use ed25519_dalek::{Signer as _, SigningKey};
use sha2::{Digest, Sha256};

use ck_core::crypto::{
    decode_canonical_ed25519_sig, derive_paykit_app_id, ed25519_verify_strict,
    record_canonical_blake3, verify_metadata_torrent_descriptor, verify_mirror_challenge_proof,
    verify_public_record_signature, verify_publisher_delegation, z32_encode,
};
use ck_core::jcs::{canonicalize_jcs, parse_strict_ijson, JsonValue};
use ck_core::paths::{
    build_attestation_path, build_checkpoint_path, compute_bep52_merkle,
    compute_bundle_merkle_blake3, compute_dataset_id, day_bucket, parse_common_knowledge_uri,
    step_bucket,
};
use ck_core::validators::{
    validate_gguf_bytes, validate_safetensors_bytes, validate_tok16_bytes,
    validate_unpacked_source_tree,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_golden_bundle() -> JsonValue {
    let path = repo_root().join("vectors/v1/golden-vectors.v1.json");
    let raw = fs::read(&path).expect("golden-vectors.v1.json must exist");
    parse_strict_ijson(&raw).expect("golden-vectors.v1.json must be strict I-JSON")
}

#[test]
fn verifies_all_13_schemas_are_strict_ijson() {
    let dir = repo_root().join("schemas/v1");
    let mut count = 0usize;
    for entry in fs::read_dir(&dir).expect("schemas/v1 directory") {
        let p = entry.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) == Some("json") {
            let raw = fs::read(&p).unwrap();
            let parsed = parse_strict_ijson(&raw).expect("schema must pass strict I-JSON");
            assert!(parsed.get("$id").is_some());
            count += 1;
        }
    }
    assert_eq!(count, 13);
}

#[test]
fn verifies_test_seeds_and_paykit_app_ids() {
    let bundle = load_golden_bundle();
    let seeds = bundle.get("test_seeds").unwrap().as_object().unwrap();
    assert_eq!(seeds.len(), 7);
    for (role, info) in seeds {
        let seed_bytes = hex::decode(info.get("seed_hex").unwrap().as_str().unwrap()).unwrap();
        let arr: [u8; 32] = seed_bytes.try_into().unwrap();
        let sk = SigningKey::from_bytes(&arr);
        let pk_bytes = sk.verifying_key().to_bytes();
        assert_eq!(
            z32_encode(&pk_bytes),
            info.get("pubkey_z32").unwrap().as_str().unwrap(),
            "seed mismatch for {role}"
        );
        if let Some(app_id) = info.get("app_id_z32").and_then(JsonValue::as_str) {
            assert_eq!(derive_paykit_app_id(&pk_bytes), app_id);
        }
    }
}

#[test]
fn verifies_all_golden_signatures_delegations_mtd_and_49_cross_record_pins() {
    let bundle = load_golden_bundle();
    let public_records = bundle.get("public_records").unwrap().as_array().unwrap();
    assert_eq!(public_records.len(), 16);

    let mut by_uri: HashMap<String, &JsonValue> = HashMap::new();
    let mut by_path: HashMap<String, &JsonValue> = HashMap::new();
    let mut digests: HashMap<String, String> = HashMap::new();
    let mut merkles: HashMap<String, String> = HashMap::new();
    let mut delegation_count = 0usize;
    let mut mirror_challenge_count = 0usize;

    for rec in public_records {
        let digest = verify_public_record_signature(rec).expect("golden signature must verify");
        let author = rec.get("author_pubkey").unwrap().as_str().unwrap();
        let path = rec
            .get("signature")
            .unwrap()
            .get("canonical_storage_path")
            .unwrap()
            .as_str()
            .unwrap();
        let uri = format!("pubky://{author}{path}");
        parse_common_knowledge_uri(&uri).expect("canonical URI must parse");
        by_uri.insert(uri.clone(), rec);
        by_path.insert(path.to_owned(), rec);
        digests.insert(uri.clone(), digest);

        // Verify bundle Merkle roots & dataset_id
        for list_key in ["files", "artifacts", "shards"] {
            if let Some(arr) = rec.get(list_key).and_then(JsonValue::as_array) {
                let rows: Vec<(&str, u64, &str, &str)> = arr
                    .iter()
                    .map(|e| {
                        (
                            e.get("relative_path").unwrap().as_str().unwrap(),
                            e.get("byte_length").unwrap().as_u64().unwrap(),
                            e.get("sha256").unwrap().as_str().unwrap(),
                            e.get("blake3").unwrap().as_str().unwrap(),
                        )
                    })
                    .collect();
                let computed = compute_bundle_merkle_blake3(&rows).unwrap();
                let expected_key = if list_key == "shards" {
                    "shards_merkle_blake3"
                } else {
                    "bundle_merkle_blake3"
                };
                assert_eq!(computed, rec.get(expected_key).unwrap().as_str().unwrap());
                merkles.insert(uri.clone(), computed.clone());
                if list_key == "shards" {
                    let slug = rec.get("project_slug").unwrap().as_str().unwrap();
                    let did = compute_dataset_id(author, slug, &computed).unwrap();
                    assert_eq!(did, rec.get("dataset_id").unwrap().as_str().unwrap());
                }
            }
        }

        if rec.get("kind").and_then(JsonValue::as_str) == Some("mirror_receipt") {
            verify_mirror_challenge_proof(rec).expect("mirror challenge must verify");
            mirror_challenge_count += 1;
        }
    }
    assert_eq!(mirror_challenge_count, 1);

    // Verify delegations on checkpoints and releases
    for rec in public_records {
        if let Some(del) = rec.get("publisher_delegation") {
            let exp_uri = rec.get("experiment_uri").unwrap().as_str().unwrap();
            let coord = by_uri[exp_uri]
                .get("coordinator_pubkey")
                .unwrap()
                .as_str()
                .unwrap();
            let role = if rec.get("schema_version").unwrap().as_str().unwrap()
                == "common-knowledge.checkpoint.v1"
            {
                "checkpoint"
            } else {
                "release"
            };
            verify_publisher_delegation(del, coord, rec, role).expect("delegation must verify");
            delegation_count += 1;
        }
    }
    assert_eq!(delegation_count, 2);

    // Verify all 49 cross-record URI/BLAKE3 pins
    const PIN_PAIRS: &[(&str, &str)] = &[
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

    fn check_pins(
        node: &JsonValue,
        by_uri: &HashMap<String, &JsonValue>,
        digests: &HashMap<String, String>,
        merkles: &HashMap<String, String>,
        dataset_digest: &str,
        count: &mut usize,
    ) {
        if let Some(entries) = node.as_object() {
            for &(uk, hk) in PIN_PAIRS {
                if let (Some(u), Some(h)) = (
                    node.get(uk).and_then(JsonValue::as_str),
                    node.get(hk).and_then(JsonValue::as_str),
                ) {
                    let expected = if hk.contains("bundle_merkle") {
                        &merkles[u]
                    } else {
                        &digests[u]
                    };
                    assert_eq!(h, expected, "pin mismatch for {uk} -> {hk}");
                    *count += 1;
                }
            }
            if let (Some(pu), Some(psha)) = (
                node.get("parent_release_uri").and_then(JsonValue::as_str),
                node.get("parent_artifact_sha256").and_then(JsonValue::as_str),
            ) {
                let parent = by_uri[pu];
                let found = parent
                    .get("artifacts")
                    .unwrap()
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|a| a.get("sha256").and_then(JsonValue::as_str) == Some(psha));
                assert!(found, "parent_artifact_sha256 not in parent release");
                *count += 1;
            }
            if let Some(cp) = node.get("bep52_challenge_proof") {
                let tu = node.get("target_uri").unwrap().as_str().unwrap();
                assert_eq!(
                    cp.get("target_record_blake3").unwrap().as_str().unwrap(),
                    digests[tu]
                );
                *count += 1;
            }
            if let Some(cursor) = node.get("data_stream_cursor") {
                assert_eq!(
                    cursor.get("dataset_manifest_blake3").unwrap().as_str().unwrap(),
                    dataset_digest
                );
                *count += 1;
            }
            for (_, v) in entries {
                check_pins(v, by_uri, digests, merkles, dataset_digest, count);
            }
        } else if let Some(items) = node.as_array() {
            for item in items {
                check_pins(item, by_uri, digests, merkles, dataset_digest, count);
            }
        }
    }

    let dataset_digest = public_records
        .iter()
        .find(|r| r.get("schema_version").and_then(JsonValue::as_str) == Some("common-knowledge.dataset.v1"))
        .map(|r| record_canonical_blake3(r).unwrap())
        .unwrap();

    let mut pin_count = 0usize;
    for rec in public_records {
        check_pins(rec, &by_uri, &digests, &merkles, &dataset_digest, &mut pin_count);
    }
    assert_eq!(pin_count, 49);

    // Verify MetadataTorrentDescriptor signature + 7 member digests
    let mtd = bundle.get("metadata_torrent_descriptor").unwrap();
    let proj_uri = mtd.get("project_uri").unwrap().as_str().unwrap();
    let proj_author = by_uri[proj_uri].get("author_pubkey").unwrap().as_str().unwrap();
    let authorized = HashSet::from([proj_author]);
    verify_metadata_torrent_descriptor(mtd, &authorized).expect("MTD signature must verify");
    let members = mtd.get("records").unwrap().as_array().unwrap();
    assert_eq!(members.len(), 7);
    for m in members {
        let p = m.get("canonical_storage_path").unwrap().as_str().unwrap();
        let target = by_path[p];
        let jcs = canonicalize_jcs(target).unwrap();
        assert_eq!(m.get("byte_length").unwrap().as_u64().unwrap(), jcs.len() as u64);
        assert_eq!(m.get("blake3").unwrap().as_str().unwrap(), blake3::hash(&jcs).to_hex().as_str());
        let sha_hex = hex::encode(Sha256::digest(&jcs));
        assert_eq!(m.get("sha256").unwrap().as_str().unwrap(), sha_hex);
        assert_eq!(m.get("pieces_root").unwrap().as_str().unwrap(), sha_hex);
    }
}

#[test]
fn verifies_bep52_and_adversarial_vectors_including_malleability() {
    let bundle = load_golden_bundle();
    let bep52 = bundle.get("bep52_vectors").unwrap().as_array().unwrap();
    assert_eq!(bep52.len(), 7);
    for v in bep52 {
        let size = v.get("file_size_bytes").unwrap().as_u64().unwrap() as usize;
        let pl = v.get("piece_length").unwrap().as_u64().unwrap() as usize;
        let data = match v.get("fill_byte_hex").and_then(JsonValue::as_str) {
            Some(hx) => vec![hex::decode(hx).unwrap()[0]; size],
            None => Vec::new(),
        };
        let (root, layers) = compute_bep52_merkle(&data, pl).unwrap();
        assert_eq!(root.as_deref(), v.get("pieces_root").and_then(JsonValue::as_str));
        let exp_layers: Vec<String> = v
            .get("piece_layers")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(layers, exp_layers);
    }

    let adv = bundle.get("adversarial_vectors").unwrap();
    // 1. Non-BMP UTF-16 JCS sort order
    let obj = JsonValue::Object(vec![
        ("\u{E000}".into(), JsonValue::String("bmp_private_use".into())),
        ("\u{10000}".into(), JsonValue::String("non_bmp_surrogate".into())),
    ]);
    let jcs = canonicalize_jcs(&obj).unwrap();
    let non_bmp = adv.get("non_bmp_utf16_jcs").unwrap();
    assert_eq!(hex::encode(&jcs), non_bmp.get("expected_rfc8785_jcs_hex").unwrap().as_str().unwrap());
    assert_eq!(
        blake3::hash(&jcs).to_hex().as_str(),
        non_bmp.get("expected_blake3").unwrap().as_str().unwrap()
    );

    // 2. Duplicate JSON key rejection
    let dup_raw = adv
        .get("duplicate_json_key_rejection")
        .unwrap()
        .get("raw_json")
        .unwrap()
        .as_str()
        .unwrap();
    assert!(parse_strict_ijson(dup_raw.as_bytes()).is_err());

    // 3. Non-canonical Base64url pad bits
    let b64 = adv.get("non_canonical_base64url_pad_bits").unwrap();
    assert!(decode_canonical_ed25519_sig(b64.get("valid_sig").unwrap().as_str().unwrap()).is_ok());
    assert!(
        decode_canonical_ed25519_sig(b64.get("mutated_non_canonical_sig").unwrap().as_str().unwrap())
            .is_err()
    );

    // 4. Small-order identity point rejection (RFC 8032 strict)
    let id_hex = adv
        .get("small_order_ed25519_identity_point")
        .unwrap()
        .get("pubkey_hex")
        .unwrap()
        .as_str()
        .unwrap();
    let id_pk: [u8; 32] = hex::decode(id_hex).unwrap().try_into().unwrap();
    let mut forged = [0u8; 64];
    forged[..32].copy_from_slice(&id_pk);
    assert!(ed25519_verify_strict(&id_pk, &forged, b"anything").is_err());

    // 5. S >= L signature malleability rejection
    let sk = SigningKey::from_bytes(&[0x11u8; 32]);
    let pk = sk.verifying_key().to_bytes();
    let mut malleable = sk.sign(b"test-malleability").to_bytes();
    // Set scalar S bytes[32..64] to >= L (0xFF..FF)
    malleable[32..64].fill(0xFF);
    assert!(ed25519_verify_strict(&pk, &malleable, b"test-malleability").is_err());
}

#[test]
fn verifies_buckets_and_rust_binary_validators() {
    assert_eq!(step_bucket(0).unwrap(), "s000000000000");
    assert_eq!(step_bucket(999).unwrap(), "s000000000500");
    assert_eq!(step_bucket(999_999_999_999).unwrap(), "s999999999500");
    assert_eq!(day_bucket(1_797_773_400_000_000), "d20261220");
    assert_eq!(
        build_checkpoint_path("demo-run", "003663WYSAB00", 500, "0036643NBRX00").unwrap(),
        "/pub/common-knowledge/v1/checkpoints/demo-run/003663WYSAB00/s000000000500/0036643NBRX00.json"
    );
    assert_eq!(
        build_attestation_path("demo-run", 1_797_773_400_000_000, "0036645WWK300").unwrap(),
        "/pub/common-knowledge/v1/attestations/demo-run/d20261220/0036645WWK300.json"
    );

    // Valid safetensors
    let header = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut st = Vec::new();
    st.extend_from_slice(&(header.len() as u64).to_le_bytes());
    st.extend_from_slice(header);
    st.extend_from_slice(&1.0f32.to_le_bytes());
    st.extend_from_slice(&2.5f32.to_le_bytes());
    assert_eq!(validate_safetensors_bytes(&st).unwrap(), 1);

    // Duplicate key rejected
    let dup_hdr = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut bad_st = Vec::new();
    bad_st.extend_from_slice(&(dup_hdr.len() as u64).to_le_bytes());
    bad_st.extend_from_slice(dup_hdr);
    bad_st.extend_from_slice(&1.0f32.to_le_bytes());
    assert!(validate_safetensors_bytes(&bad_st).is_err());

    // Valid .tok16 and out-of-vocab rejection
    let tok_ok = [10u16.to_le_bytes(), 31999u16.to_le_bytes()].concat();
    assert_eq!(validate_tok16_bytes(&tok_ok, 32000, Some(2)).unwrap(), 2);
    let tok_oob = [32000u16.to_le_bytes()].concat();
    assert!(validate_tok16_bytes(&tok_oob, 32000, None).is_err());

    // Valid GGUF v3 and invalid version rejection
    let mut gguf = Vec::new();
    gguf.extend_from_slice(b"GGUF");
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    gguf.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
    let k = b"general.architecture";
    gguf.extend_from_slice(&(k.len() as u64).to_le_bytes());
    gguf.extend_from_slice(k);
    gguf.extend_from_slice(&8u32.to_le_bytes()); // STRING
    let v = b"qwen3";
    gguf.extend_from_slice(&(v.len() as u64).to_le_bytes());
    gguf.extend_from_slice(v);
    while gguf.len() % 32 != 0 {
        gguf.push(0);
    }
    assert_eq!(validate_gguf_bytes(&gguf, true).unwrap(), (3, 0));
    gguf[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert!(validate_gguf_bytes(&gguf, true).is_err());
    assert_eq!(validate_gguf_bytes(&gguf, false).unwrap(), (2, 0));

    // Unpacked source tree check on crates/ck-core/src
    let checked = validate_unpacked_source_tree(&repo_root().join("crates/ck-core/src"), false)
        .expect("crates/ck-core/src must pass unpacked source-tree validator");
    assert!(checked.contains(&"lib.rs".to_owned()));
}
