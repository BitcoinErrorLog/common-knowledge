// SPDX-License-Identifier: Apache-2.0

//! Shared cross-language v1 conformance runner consuming `tests/conformance/v1_conformance_pack.json`
//! via production `ck_core` + `ck_fsm::fsm::stage2_validate_authorized_content`.

use std::collections::{HashMap, HashSet};
use std::{fs, path::PathBuf};

use base64::{engine::general_purpose::STANDARD as B64_STD, Engine as _};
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
use ck_core::validators::{
    validate_artifact_file_with_role, validate_gguf_bytes, validate_jinja_template_bytes,
    validate_safetensors_bytes, validate_tok16_bytes, MAX_SOURCE_FILE_BYTES,
};
use ck_fsm::fsm::stage2_validate_authorized_content;
use sha2::{Digest, Sha256};

fn pack() -> JsonValue {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance/v1_conformance_pack.json");
    parse_strict_ijson(&fs::read(p).unwrap()).unwrap()
}
fn s<'a>(v: &'a JsonValue, k: &str) -> &'a str {
    v.get(k).and_then(JsonValue::as_str).unwrap()
}
fn arr<'a>(v: &'a JsonValue, k: &str) -> &'a [JsonValue] {
    v.get(k).unwrap().as_array().unwrap()
}
fn u64f(v: &JsonValue, k: &str) -> u64 {
    v.get(k).unwrap().as_u64().unwrap()
}
fn spdx_cat(name: &str) -> LicenseCategory {
    match name {
        "first_party" => LicenseCategory::FirstParty,
        "third_party_code" => LicenseCategory::ThirdPartyCode,
        "dataset_and_base_weights" => LicenseCategory::DatasetAndBaseWeights,
        o => panic!("unknown SPDX category: {o}"),
    }
}
fn sig_pre(rec: &JsonValue, path: &str) -> Vec<u8> {
    let jcs = canonicalize_jcs(&rec.without_key("signature").unwrap()).unwrap();
    [ck_core::RECORD_SIG_DOMAIN, path.as_bytes(), b"\0", &jcs].concat()
}
fn strict_sig(rec: &JsonValue, author: &str, pre: &[u8]) -> Result<(), String> {
    let pk: [u8; 32] = z32_decode(author, 32).unwrap().try_into().unwrap();
    let sig = decode_canonical_ed25519_sig(s(rec.get("signature").unwrap(), "sig")).unwrap();
    ed25519_verify_strict(&pk, &sig, pre).map_err(|e| e.0)
}
fn check_auth(rec: &JsonValue, proj: &JsonValue, exp: &JsonValue, now: u64) -> Result<(), String> {
    let ctx = ParentAuthContext::default();
    verify_publisher_authorization(rec, proj, Some(exp), None, false, Some(now), ctx)
        .map_err(|e| e.0)
}

#[test]
fn positive_eight_v1_records_jcs_schema_ed25519_paths_and_spdx() {
    let root = pack();
    let (now, pos) = (u64f(&root, "now_unix_us"), arr(&root, "positive_records"));
    assert_eq!(pos.len(), 8);
    let (mut seen, mut by_k) = (HashSet::new(), HashMap::new());
    for e in pos {
        let (id, kind, path, au) = (
            s(e, "id"),
            s(e, "kind"),
            s(e, "canonical_path"),
            s(e, "author_pubkey"),
        );
        let rec = e.get("record").unwrap();
        seen.insert(kind);
        by_k.insert(kind, rec.clone());
        let uri = build_common_knowledge_uri(au, path).unwrap();
        parse_canonical_storage_path(path).unwrap();
        stage2_validate_authorized_content(rec, None).unwrap_or_else(|m| panic!("{id}: {m}"));
        let jcs = canonicalize_jcs(&rec.without_key("signature").unwrap()).unwrap();
        assert_eq!(
            blake3::hash(&jcs).to_hex().as_str(),
            s(e, "expected_payload_blake3")
        );
        let pre = sig_pre(rec, path);
        assert_eq!(
            hex::encode(Sha256::digest(&pre)),
            s(e, "expected_preimage_sha256")
        );
        let rb3 = verify_fetched_public_record(rec, &uri, Some(now)).unwrap();
        assert_eq!(
            (rb3.as_str(), record_canonical_blake3(rec).unwrap()),
            (s(e, "expected_record_blake3"), rb3.clone())
        );
        strict_sig(rec, au, &pre).unwrap();
    }
    let reqs = [
        "project",
        "experiment",
        "dataset",
        "contribution",
        "checkpoint",
        "attestation",
        "release",
        "fork",
    ];
    assert!(reqs.iter().all(|k| seen.contains(k)));
    check_auth(
        &by_k["checkpoint"],
        &by_k["project"],
        &by_k["experiment"],
        now,
    )
    .unwrap();
    check_auth(&by_k["release"], &by_k["project"], &by_k["experiment"], now).unwrap();
}

#[test]
fn path_buckets_and_ol9_spdx_matrix() {
    let root = pack();
    let (bk, sp) = (
        root.get("path_bucket_vectors").unwrap(),
        root.get("spdx_vectors").unwrap(),
    );
    for sb in arr(bk, "step_buckets") {
        assert_eq!(step_bucket(u64f(sb, "step")).unwrap(), s(sb, "expected"));
    }
    for db in arr(bk, "day_buckets") {
        assert_eq!(day_bucket(u64f(db, "unix_us")), s(db, "expected"));
    }
    for v in arr(sp, "valid") {
        let pv = v.get("provenance").and_then(JsonValue::as_str);
        evaluate_spdx(s(v, "expr"), spdx_cat(s(v, "category")), pv).unwrap();
    }
    for v in arr(sp, "invalid") {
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
    let now = u64f(&root, "now_unix_us");
    let proj = arr(&root, "positive_records")
        .iter()
        .find(|e| s(e, "kind") == "project")
        .unwrap()
        .get("record")
        .unwrap();
    for v in arr(&root, "adversarial_record_vectors") {
        let (id, fc, path) = (s(v, "id"), s(v, "failure_class"), s(v, "canonical_path"));
        let rec = v.get("record").unwrap();
        let au = s(rec, "author_pubkey");
        let uri = build_common_knowledge_uri(au, path).unwrap();
        match fc {
            "signature_preimage_path_mismatch" => assert!(
                verify_fetched_public_record(rec, &uri, Some(now)).is_err(),
                "{id}"
            ),
            "ed25519_non_canonical_s" | "ed25519_small_order_point" => {
                assert!(strict_sig(rec, au, &sig_pre(rec, path)).is_err(), "{id}");
                assert!(
                    verify_fetched_public_record(rec, &uri, Some(now)).is_err(),
                    "{id}"
                );
            }
            "ol9_forbidden_spdx" | "schema_invalid" | "attestation_semantics" => {
                assert!(
                    stage2_validate_authorized_content(rec, None).is_err(),
                    "{id}"
                );
            }
            "publisher_authorization_mismatch" => {
                let bnd = v
                    .get("parent_context")
                    .unwrap()
                    .get("bound_checkpoint")
                    .unwrap();
                assert_ne!(au, s(proj, "author_pubkey"));
                assert!(check_auth(bnd, proj, rec, now).is_err(), "{id}");
            }
            "banned_artifact_extension" => {
                let rel = s(&arr(rec, "files")[0], "relative_path");
                assert!(
                    stage2_validate_authorized_content(rec, None).is_err()
                        && validate_relative_path(rel, true).is_err(),
                    "{id}"
                );
            }
            o => panic!("unhandled failure_class: {o}"),
        }
    }
    let td = std::env::temp_dir().join(format!("ck-jinja-conf-{}", std::process::id()));
    fs::create_dir_all(&td).unwrap();
    for bv in arr(&root, "binary_artifact_vectors") {
        let raw = B64_STD.decode(s(bv, "payload_b64")).unwrap();
        let ok = match s(bv, "format") {
            "safetensors" => validate_safetensors_bytes(&raw).is_ok(),
            "gguf" => validate_gguf_bytes(&raw, true, false).is_ok(),
            "tok16" => validate_tok16_bytes(&raw, u64f(bv, "vocab_size") as u32, None).is_ok(),
            "jinja" => {
                let fp = td.join(format!("{}.jinja", s(bv, "id")));
                fs::write(&fp, &raw).unwrap();
                let r1 = validate_jinja_template_bytes(&raw).is_ok();
                let r2 = validate_artifact_file_with_role(
                    &fp,
                    "config/qwen3-ck-v1-nothink.jinja",
                    raw.len() as u64,
                    Some("documentation_bundle"),
                )
                .is_ok();
                assert_eq!(r1, r2, "{}", s(bv, "id"));
                r1
            }
            o => panic!("unknown format {o}"),
        };
        assert_eq!(
            ok,
            matches!(bv.get("expect_valid"), Some(JsonValue::Bool(true))),
            "{}",
            s(bv, "id")
        );
    }
    let big = vec![b'a'; MAX_SOURCE_FILE_BYTES + 1];
    let big_p = td.join("oversized.jinja");
    fs::write(&big_p, &big).unwrap();
    assert!(validate_jinja_template_bytes(&big).is_err());
    assert!(validate_artifact_file_with_role(
        &big_p,
        "config/qwen3-ck-v1-nothink.jinja",
        big.len() as u64,
        Some("documentation_bundle")
    )
    .is_err());
    let _ = fs::remove_dir_all(&td);
}
