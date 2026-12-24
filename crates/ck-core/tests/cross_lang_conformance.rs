// SPDX-License-Identifier: Apache-2.0

//! Shared cross-language v1 conformance runner consuming `tests/conformance/v1_conformance_pack.json`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;

use base64::{engine::general_purpose::STANDARD as B64_STD, Engine as _};
use sha2::{Digest, Sha256};

use ck_core::crypto::{
    decode_canonical_ed25519_sig, ed25519_verify_strict, record_canonical_blake3,
    verify_fetched_public_record, verify_publisher_authorization, z32_decode, ParentAuthContext,
};
use ck_core::jcs::{canonicalize_jcs, parse_strict_ijson, JsonValue};
use ck_core::paths::{
    build_common_knowledge_uri, day_bucket, parse_canonical_storage_path, step_bucket,
    validate_relative_path,
};
use ck_core::spdx::{evaluate_spdx, LicenseCategory};
use ck_core::validators::{validate_gguf_bytes, validate_safetensors_bytes, validate_tok16_bytes};

fn pack() -> JsonValue {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/v1_conformance_pack.json");
    parse_strict_ijson(&fs::read(p).expect("read pack")).expect("parse pack")
}
fn s<'a>(v: &'a JsonValue, k: &str) -> &'a str {
    v.get(k).and_then(JsonValue::as_str).unwrap()
}
fn arr<'a>(v: &'a JsonValue, k: &str) -> &'a [JsonValue] {
    v.get(k).unwrap().as_array().unwrap()
}
fn spdx_cat(name: &str) -> LicenseCategory {
    match name {
        "first_party" => LicenseCategory::FirstParty,
        "third_party_code" => LicenseCategory::ThirdPartyCode,
        "dataset_and_base_weights" => LicenseCategory::DatasetAndBaseWeights,
        other => panic!("unknown SPDX category: {other}"),
    }
}

fn validate_record_spdx_fields(rec: &JsonValue) -> Result<(), String> {
    match s(rec, "schema_version") {
        "common-knowledge.project.v1" => {
            let lp = rec.get("license_policy").ok_or("missing license_policy")?;
            evaluate_spdx(
                s(lp, "first_party_code_and_weights_spdx"),
                LicenseCategory::FirstParty,
                None,
            )
            .map_err(|e| e.message)?;
            for item in arr(lp, "third_party_code_spdx") {
                evaluate_spdx(
                    item.as_str().unwrap(),
                    LicenseCategory::ThirdPartyCode,
                    None,
                )
                .map_err(|e| e.message)?;
            }
            for item in arr(lp, "dataset_and_base_weights_spdx") {
                let expr = item.as_str().unwrap();
                let prov = match expr {
                    "CC0-1.0" | "Unlicense" => Some("cc0_dedication"),
                    "PDM-1.0" => Some("pdm_1_0"),
                    _ => None,
                };
                evaluate_spdx(expr, LicenseCategory::DatasetAndBaseWeights, prov)
                    .map_err(|e| e.message)?;
            }
        }
        "common-knowledge.dataset.v1" => {
            let prov = rec
                .get("public_domain_provenance")
                .and_then(JsonValue::as_str);
            evaluate_spdx(
                s(rec, "aggregate_license_spdx"),
                LicenseCategory::DatasetAndBaseWeights,
                prov,
            )
            .map_err(|e| e.message)?;
        }
        "common-knowledge.experiment.v1"
        | "common-knowledge.checkpoint.v1"
        | "common-knowledge.contribution.v1"
        | "common-knowledge.release.v1"
        | "common-knowledge.fork.v1" => {
            evaluate_spdx(s(rec, "license_spdx"), LicenseCategory::FirstParty, None)
                .map_err(|e| e.message)?;
        }
        "common-knowledge.attestation.v1" => {}
        other => return Err(format!("unexpected schema {other}")),
    }
    Ok(())
}

#[test]
fn positive_eight_v1_records_jcs_ed25519_paths_and_spdx() {
    let root = pack();
    let now_us = root.get("now_unix_us").unwrap().as_u64().unwrap();
    let pos = arr(&root, "positive_records");
    assert_eq!(pos.len(), 8);

    let (mut seen, mut by_kind) = (HashSet::new(), HashMap::new());
    for entry in pos {
        let (kind, rec, path, author) = (
            s(entry, "kind"),
            entry.get("record").unwrap(),
            s(entry, "canonical_path"),
            s(entry, "author_pubkey"),
        );
        seen.insert(kind);
        by_kind.insert(kind, rec.clone());
        let uri = build_common_knowledge_uri(author, path).unwrap();
        parse_canonical_storage_path(path).unwrap();

        let jcs = canonicalize_jcs(&rec.without_key("signature").unwrap()).unwrap();
        assert_eq!(
            blake3::hash(&jcs).to_hex().as_str(),
            s(entry, "expected_payload_blake3")
        );
        let pre = [ck_core::RECORD_SIG_DOMAIN, path.as_bytes(), b"\0", &jcs].concat();
        assert_eq!(
            hex::encode(Sha256::digest(&pre)),
            s(entry, "expected_preimage_sha256")
        );

        let rec_b3 = verify_fetched_public_record(rec, &uri, Some(now_us)).unwrap();
        assert_eq!(rec_b3, s(entry, "expected_record_blake3"));
        assert_eq!(record_canonical_blake3(rec).unwrap(), rec_b3);

        let pk: [u8; 32] = z32_decode(author, 32).unwrap().try_into().unwrap();
        let sig = decode_canonical_ed25519_sig(s(rec.get("signature").unwrap(), "sig")).unwrap();
        ed25519_verify_strict(&pk, &sig, &pre).unwrap();
        validate_record_spdx_fields(rec).unwrap();
    }
    for req in [
        "project",
        "experiment",
        "dataset",
        "contribution",
        "checkpoint",
        "attestation",
        "release",
        "fork",
    ] {
        assert!(seen.contains(req), "missing schema {req}");
    }
    verify_publisher_authorization(
        &by_kind["checkpoint"],
        &by_kind["project"],
        Some(&by_kind["experiment"]),
        None,
        false,
        Some(now_us),
        ParentAuthContext::default(),
    )
    .unwrap();
    verify_publisher_authorization(
        &by_kind["release"],
        &by_kind["project"],
        Some(&by_kind["experiment"]),
        None,
        false,
        Some(now_us),
        ParentAuthContext::default(),
    )
    .unwrap();
}

#[test]
fn path_buckets_and_ol9_spdx_matrix() {
    let root = pack();
    let buckets = root.get("path_bucket_vectors").unwrap();
    for sb in arr(buckets, "step_buckets") {
        assert_eq!(
            step_bucket(sb.get("step").unwrap().as_u64().unwrap()).unwrap(),
            s(sb, "expected")
        );
    }
    for db in arr(buckets, "day_buckets") {
        assert_eq!(
            day_bucket(db.get("unix_us").unwrap().as_u64().unwrap()),
            s(db, "expected")
        );
    }
    let spdx = root.get("spdx_vectors").unwrap();
    for v in arr(spdx, "valid") {
        evaluate_spdx(
            s(v, "expr"),
            spdx_cat(s(v, "category")),
            v.get("provenance").and_then(JsonValue::as_str),
        )
        .unwrap();
    }
    for v in arr(spdx, "invalid") {
        assert!(
            evaluate_spdx(s(v, "expr"), spdx_cat(s(v, "category")), None).is_err(),
            "{}",
            s(v, "id")
        );
    }
}

#[test]
fn adversarial_records_and_binary_artifacts_fail_closed() {
    let root = pack();
    let now_us = root.get("now_unix_us").unwrap().as_u64().unwrap();
    let pos_project = arr(&root, "positive_records")
        .iter()
        .find(|e| s(e, "kind") == "project")
        .unwrap()
        .get("record")
        .unwrap();

    for v in arr(&root, "adversarial_record_vectors") {
        let (id, fc, rec, path) = (
            s(v, "id"),
            s(v, "failure_class"),
            v.get("record").unwrap(),
            s(v, "canonical_path"),
        );
        let uri = build_common_knowledge_uri(s(rec, "author_pubkey"), path).unwrap();
        match fc {
            "signature_preimage_path_mismatch" => {
                assert!(
                    verify_fetched_public_record(rec, &uri, Some(now_us)).is_err(),
                    "{id}"
                );
            }
            "ed25519_non_canonical_s" | "ed25519_small_order_point" => {
                let pk: [u8; 32] = z32_decode(s(rec, "author_pubkey"), 32)
                    .unwrap()
                    .try_into()
                    .unwrap();
                let sig =
                    decode_canonical_ed25519_sig(s(rec.get("signature").unwrap(), "sig")).unwrap();
                let jcs = canonicalize_jcs(&rec.without_key("signature").unwrap()).unwrap();
                let pre = [ck_core::RECORD_SIG_DOMAIN, path.as_bytes(), b"\0", &jcs].concat();
                assert!(ed25519_verify_strict(&pk, &sig, &pre).is_err(), "{id}");
                assert!(
                    verify_fetched_public_record(rec, &uri, Some(now_us)).is_err(),
                    "{id}"
                );
            }
            "ol9_forbidden_spdx" => assert!(validate_record_spdx_fields(rec).is_err(), "{id}"),
            "publisher_authorization_mismatch" => {
                let bound = v
                    .get("parent_context")
                    .unwrap()
                    .get("bound_checkpoint")
                    .unwrap();
                assert_ne!(s(rec, "author_pubkey"), s(pos_project, "author_pubkey"));
                assert!(
                    verify_publisher_authorization(
                        bound,
                        pos_project,
                        Some(rec),
                        None,
                        false,
                        Some(now_us),
                        ParentAuthContext::default()
                    )
                    .is_err(),
                    "{id}"
                );
            }
            "banned_artifact_extension" => {
                let rel = s(&arr(rec, "files")[0], "relative_path");
                assert!(validate_relative_path(rel, true).is_err(), "{id}");
            }
            other => panic!("unhandled failure_class: {other}"),
        }
    }

    for bv in arr(&root, "binary_artifact_vectors") {
        let raw = B64_STD.decode(s(bv, "payload_b64")).unwrap();
        let expect_valid = matches!(bv.get("expect_valid"), Some(JsonValue::Bool(true)));
        let ok = match s(bv, "format") {
            "safetensors" => validate_safetensors_bytes(&raw).is_ok(),
            "gguf" => validate_gguf_bytes(&raw, true, false).is_ok(),
            "tok16" => validate_tok16_bytes(
                &raw,
                bv.get("vocab_size").unwrap().as_u64().unwrap() as u32,
                None,
            )
            .is_ok(),
            other => panic!("unknown format {other}"),
        };
        assert_eq!(ok, expect_valid, "{}", s(bv, "id"));
    }
}
