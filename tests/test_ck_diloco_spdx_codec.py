# SPDX-License-Identifier: Apache-2.0
"""Tests for ck spdx-gate, cryptographic evidence, Llama-3 Unicode BPE, homogeneous shards, OuterEF, and 24 KiB codec."""

from __future__ import annotations

import copy, hashlib, json, os, struct, sys
from pathlib import Path

import pytest

from ck_core.cli import main as ck_cli_main
from ck_core.crypto import CryptoContractError
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_core.paths import compute_dataset_urn
from ck_core.validators import validate_safetensors_bytes, validate_tok16_bytes
from ck_diloco.codec import (
    BLOCK_SIZE, CANONICAL_1D_BF16_BYTES, CANONICAL_1D_PARAM_COUNT, CANONICAL_1D_TENSOR_COUNT,
    CANONICAL_2D_BLOCK_COUNT, CANONICAL_2D_TENSOR_COUNT, CANONICAL_150M_ARCH,
    CANONICAL_EMBED_PARAM_COUNT, CANONICAL_HEADER_BYTES, CANONICAL_HEADER_JSON_BYTES,
    CANONICAL_NON_EMBED_PARAM_COUNT, CANONICAL_PARAM_COUNT, CANONICAL_TENSOR_COUNT,
    DENSE_BF16_WIRE_BYTES, SPARSELOCO_UNPADDED_HEADER_BYTES, SPARSELOCO_WIRE_BYTES,
    CodecValidationError, ModelArchSpec, OuterEFState, SparseLoCoCodec, decode_block_topk_q2,
    decode_safetensors_dict, encode_block_topk_q2, encode_safetensors_dict, f32_to_bf16_u16, pack_f32_bytes, unpack_blocks_blob,
)
from ck_diloco.records import (
    APACHE_LICENSE_SHA256, bencode, build_bep52_v2_info_dict, create_dataset_revision_record,
    pubkey_z32_from_seed, read_apache_license_bytes, resolve_schemas_dir,
    serialize_records_bundle_jsonl, sign_public_record, validate_records_bundle_acyclic,
    verify_dataset_manifest_authority, verify_dataset_revision_record, verify_public_record_strict,
)
from ck_diloco.spdx_gate import (
    ALL_COMMON_PILE_SOURCES, DEFAULT_PIECE_LENGTH, TIER1_SOURCES, TIER2_SOURCES, TIER3_EXCLUDED_SOURCES,
    CKBpeTokenizer, SpdxGateError, _write_tok16_bytes, assign_pool, build_permissive_dataset,
    evaluate_common_pile_document, normalize_license_token, pretokenize_llama3, scrub_pii_and_secrets,
)

COORD_SEED = bytes.fromhex("11" * 32)
OTHER_SEED = bytes.fromhex("33" * 32)
COMMIT_40 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"


def _ev(obj: dict) -> tuple[dict, str]:
    return obj, hashlib.sha256(canonicalize_jcs(obj)).hexdigest()


def _doc(
    source: str, doc_id: str, lic: str, *,
    text: str = "Open permissive training sample for Common Knowledge distributed pretraining.",
    pd_prov: str | None = None, copyright_notice: str | None = "Copyright (c) Example Author",
    source_url: str | None = None, extra: dict | None = None, evidence: dict | None = None,
) -> dict:
    d: dict = {
        "source": source, "doc_id": doc_id, "text": text, "license": lic,
        "source_commit_sha": COMMIT_40, "snapshot_identifier": f"{source}-2026-12",
        "source_url": source_url or f"https://data.example.org/common-pile-v0.1/{source}",
        "title": f"Doc {doc_id}", "author": "Example Author",
    }
    if pd_prov is not None:
        d["public_domain_provenance"] = pd_prov
    if copyright_notice is not None:
        d["copyright_notice"] = copyright_notice
    if extra:
        d.update(extra)
    ev_obj = evidence if evidence is not None else {
        "source": source, "license": lic,
        **({"agency": d.get("gov_agency") or source, "us_gov_work": True} if pd_prov == "us_gov_work" else {}),
        **({k: d[k] for k in ("video_id", "gov_agency", "publication_year", "catalog_record_id", "oai_identifier", "detected_licenses") if k in d}),
    }
    ev_d, ev_sha = _ev(ev_obj)
    d.setdefault("provenance_evidence", ev_d)
    d.setdefault("provenance_evidence_sha256", ev_sha)
    if source == "youtube" and "video_license_snapshot_sha256" not in d:
        d["video_license_snapshot_sha256"] = ev_sha
    return d


def test_common_pile_31_source_matrix_cryptographic_evidence_and_pii_gate() -> None:
    assert (len(TIER1_SOURCES), len(TIER2_SOURCES), len(TIER3_EXCLUDED_SOURCES), len(ALL_COMMON_PILE_SOURCES)) == (13, 13, 5, 31)
    assert normalize_license_token("https://creativecommons.org/licenses/by/4.0/") == "CC-BY-4.0"
    assert normalize_license_token("https://creativecommons.org/publicdomain/zero/1.0/legalcode") == "CC0-1.0"
    assert normalize_license_token("https://creativecommons.org/licenses/by-sa/4.0/") != "CC-BY-4.0"

    good_docs = [
        _doc("usgpo", "g1", "PDM-1.0", pd_prov="us_gov_work", source_url="https://www.govinfo.gov/app/details/g1", extra={"gov_agency": "US GPO"}),
        _doc("pre_1929_books", "b1", "PDM-1.0", pd_prov="copyright_expired", extra={"publication_year": 1922}),
        _doc("arxiv_abstracts", "a1", "https://creativecommons.org/publicdomain/zero/1.0/", pd_prov="cc0_dedication", extra={"oai_identifier": "oai:arXiv.org:2501.00001"}),
        _doc("foodista", "f1", "https://creativecommons.org/licenses/by/4.0/"),
        _doc("youtube", "y1", "CC-BY-3.0", extra={"video_id": "vid123", "per_video_license_verified": True}),
        _doc("youtube", "y2", "CC-BY-3.0", extra={"video_id": "vid456", "per_video_license_verified": True}, evidence={"video_id": "vid456", "status": {"license": "creativeCommon"}}),
        _doc("github_archive", "gh1", "MIT", extra={"license_type": "permissive", "repo_name": "org/repo", "detected_licenses": ["MIT", "Apache-2.0"]}),
        _doc("peS2o", "p1", "CC-BY-4.0"),
        _doc("news", "n1", "CC-BY-4.0", extra={"publisher": "Open Civic News"}),
        _doc("foodista", "f-cc3", "https://creativecommons.org/licenses/by/3.0/"),
        _doc("stackv2_edu", "st-and", "MIT AND Apache-2.0", extra={"detected_licenses": ["MIT", "Apache-2.0"]}),
        _doc("stackv2_edu", "st-and-lo", "mit AND apache-2.0", extra={"detected_licenses": ["mit", "apache-2.0"]}),
        _doc("github_archive", "gh-lo-mit", "mit", extra={"license_type": "permissive", "repo_name": "org/lo", "detected_licenses": ["mit"]}),
        _doc("github_archive", "gh-lo-ap", "apache-2.0", extra={"license_type": "permissive", "repo_name": "org/lo2", "detected_licenses": ["apache-2.0"]}),
        _doc("github_archive", "gh-lo-bsd3", "bsd-3-clause", extra={"license_type": "permissive", "repo_name": "org/lo3", "detected_licenses": ["bsd-3-clause"]}),
        _doc("github_archive", "gh-lo-cc4", "cc-by-4.0", extra={"license_type": "permissive", "repo_name": "org/lo4", "detected_licenses": ["cc-by-4.0"]}),
        _doc("peS2o", "or-ev-ok", "MIT", evidence={"source": "peS2o", "license": "MIT OR GPL-3.0-only"}),
        _doc("peS2o", "and-pd-ccby", "CC0-1.0 AND CC-BY-4.0", pd_prov="cc0_dedication", copyright_notice="Copyright (c) Dual Author"),
    ]
    for gd in good_docs:
        dec = evaluate_common_pile_document(gd)
        assert dec.accepted, f"expected accept for {gd['source']}: {dec}"
        if gd["doc_id"] == "and-pd-ccby":
            assert dec.selected_spdx_leaves == ("CC-BY-4.0", "CC0-1.0")
            assert dec.public_domain_provenance == "cc0_dedication"
            assert dec.normalized_expression == "CC-BY-4.0 AND CC0-1.0"

    # Strict negative controls: YouTube NC/SA/ND URL bypass, uncorroborated us_gov_work, 'mit' inside 'submitted',
    # spoofed .gov path, unhashed youtube snapshot, tampered evidence hash, invalid OAI/year, Tier 3, copyleft, secrets.
    tampered_ev = _doc("peS2o", "bad-ev-sha", "CC-BY-4.0")
    tampered_ev["provenance_evidence_sha256"] = "0" * 64
    yt_no_ev = _doc("youtube", "yt-no-ev", "CC-BY-4.0", extra={"video_id": "v1", "per_video_license_verified": True, "video_license_snapshot_sha256": "a" * 64})
    yt_no_ev.pop("provenance_evidence")
    yt_no_ev.pop("provenance_evidence_sha256")
    prose_ev = _doc("peS2o", "prose-ev", "CC-BY-4.0")
    prose_ev["provenance_evidence"] = "CC-BY-4.0 plain prose"
    prose_ev["provenance_evidence_sha256"] = hashlib.sha256(b"CC-BY-4.0 plain prose").hexdigest()
    list_ev = _doc("peS2o", "list-ev", "CC-BY-4.0")
    list_ev["provenance_evidence"] = '["CC-BY-4.0"]'
    list_ev["provenance_evidence_sha256"] = hashlib.sha256(b'["CC-BY-4.0"]').hexdigest()
    bad_docs = [
        prose_ev, list_ev,
        *(_doc(s, f"t3-{s}", "CC-BY-4.0") for s in sorted(TIER3_EXCLUDED_SOURCES)),
        _doc("youtube", "yt-nc", "CC-BY-4.0", extra={"video_id": "vnc", "per_video_license_verified": True}, evidence={"video_id": "vnc", "license_url": "https://creativecommons.org/licenses/by-nc/4.0/"}),
        _doc("youtube", "yt-nc-sp", "CC-BY-4.0", extra={"video_id": "vnc2", "per_video_license_verified": True}, evidence={"video_id": "vnc2", "license": "CC BY NC 4.0"}),
        _doc("youtube", "yt-sa-sp", "CC-BY-4.0", extra={"video_id": "vsa2", "per_video_license_verified": True}, evidence={"video_id": "vsa2", "license": "CC BY SA 4.0"}),
        _doc("youtube", "yt-nd-sp", "CC-BY-4.0", extra={"video_id": "vnd2", "per_video_license_verified": True}, evidence={"video_id": "vnd2", "license": "CC BY ND 4.0"}),
        _doc("youtube", "yt-std", "CC-BY-3.0", extra={"video_id": "vstd", "per_video_license_verified": True}, evidence={"video_id": "vstd", "license": "Standard YouTube License"}),
        _doc("youtube", "yt-ver-mis", "CC-BY-4.0", extra={"video_id": "vmis", "per_video_license_verified": True}, evidence={"video_id": "vmis", "license": "CC-BY-3.0"}),
        _doc("youtube", "yt-cc-v4", "CC-BY-4.0", extra={"video_id": "vcc4", "per_video_license_verified": True}, evidence={"video_id": "vcc4", "status": {"license": "creativeCommon"}}),
        _doc("youtube", "yt-vid-mis", "CC-BY-3.0", extra={"video_id": "vidA", "per_video_license_verified": True}, evidence={"video_id": "vidB", "license": "CC-BY-3.0", "note": "mentions vidA"}),
        _doc("usgpo", "gov-uncorr", "PDM-1.0", pd_prov="us_gov_work", source_url="https://www.govinfo.gov/app/g1", evidence={"hello": "world"}),
        _doc("usgpo", "gov-str-false", "PDM-1.0", pd_prov="us_gov_work", source_url="https://www.govinfo.gov/app/g2", extra={"gov_agency": "US GPO"}, evidence={"agency": "US GPO", "us_gov_work": "false"}),
        _doc("usgpo", "gov-substr", "PDM-1.0", pd_prov="us_gov_work", source_url="https://www.govinfo.gov/app/g3", extra={"gov_agency": "US GPO"}, evidence={"note": "US GPO mentioned", "us_gov_work": True}),
        _doc("pre_1929_books", "yr-substr", "PDM-1.0", pd_prov="copyright_expired", extra={"publication_year": 1922}, evidence={"note": "printed near 1922"}),
        _doc("pre_1929_books", "yr-bool", "PDM-1.0", pd_prov="copyright_expired", extra={"publication_year": 1922}, evidence={"publication_year": True}),
        _doc("arxiv_abstracts", "oai-mis", "CC0-1.0", pd_prov="cc0_dedication", extra={"oai_identifier": "oai:arXiv.org:2501.00001"}, evidence={"oai_identifier": "oai:arXiv.org:2501.99999", "license": "CC0-1.0", "note": "oai:arXiv.org:2501.00001"}),
        _doc("peS2o", "nc-space", "CC-BY-4.0", evidence={"license": "CC BY NC 4.0"}),
        _doc("peS2o", "mit-substr", "MIT", evidence={"note": "submitted yesterday"}),
        _doc("peS2o", "tether-genesis-nc", "CC-BY-NC-4.0"), _doc("peS2o", "sa", "CC-BY-SA-4.0"),
        _doc("peS2o", "nd", "CC-BY-ND-4.0"), _doc("peS2o", "agpl", "AGPL-3.0-only"),
        _doc("peS2o", "busl", "BUSL-1.1"), _doc("peS2o", "unlic", "UNLICENSED"),
        _doc("peS2o", "missing-notice", "CC-BY-4.0", copyright_notice=None),
        _doc("peS2o", "oversized-notice", "CC-BY-4.0", copyright_notice="C" * 513),
        _doc("usgpo", "evil-gov-path", "PDM-1.0", pd_prov="us_gov_work", source_url="https://evil.com/.gov/fake"),
        _doc("pre_1929_books", "neg-year", "PDM-1.0", pd_prov="copyright_expired", extra={"publication_year": -100}),
        _doc("pre_1929_books", "too-recent", "PDM-1.0", pd_prov="copyright_expired", extra={"publication_year": 1935}),
        _doc("arxiv_abstracts", "bad-oai", "CC0-1.0", pd_prov="cc0_dedication", extra={"oai_identifier": "bad-oai"}),
        yt_no_ev, tampered_ev,
        _doc("news", "ox", "CC-BY-4.0", extra={"publisher": "Oxpeckers"}),
        _doc("github_archive", "copyleft-det", "MIT", extra={"license_type": "permissive", "repo_name": "a/b", "detected_licenses": ["MIT", "GPL-3.0-only"]}),
        _doc("stackv2_edu", "and-gpl", "MIT AND GPL-3.0-only", extra={"detected_licenses": ["MIT", "GPL-3.0-only"]}),
        _doc("stackv2_edu", "and-isc", "MIT AND ISC", extra={"detected_licenses": ["MIT", "ISC"]}),
        _doc("stackv2_edu", "and-ev-mis", "MIT AND Apache-2.0", extra={"detected_licenses": ["MIT", "Apache-2.0"]}, evidence={"source": "stackv2_edu", "license": "MIT", "detected_licenses": ["MIT", "Apache-2.0"]}),
        _doc("github_archive", "gh-isc", "isc", extra={"license_type": "permissive", "repo_name": "a/isc", "detected_licenses": ["isc"]}),
        _doc("github_archive", "gh-mpl", "mpl-2.0", extra={"license_type": "permissive", "repo_name": "a/mpl", "detected_licenses": ["mpl-2.0"]}),
        _doc("peS2o", "unver-ccby", "CCBY"),
        _doc("peS2o", "unver-cc0", "CC0"),
        _doc("foodista", "food-sa", "CC-BY-SA-4.0"),
        _doc("foodista", "food-and-mit", "CC-BY-4.0 AND MIT"),
        _doc("youtube", "yt-and-missing-leaf", "CC-BY-3.0 AND CC-BY-4.0", extra={"video_id": "v2leaf", "per_video_license_verified": True}, evidence={"video_id": "v2leaf", "license": "CC-BY-4.0"}),
        _doc("youtube", "yt-and-mit", "CC-BY-4.0 AND MIT", extra={"video_id": "vmit", "per_video_license_verified": True}, evidence={"video_id": "vmit", "license": "CC-BY-4.0 AND MIT"}),
        _doc("arxiv_abstracts", "arx-and-unlic", "CC0-1.0 AND Unlicense", pd_prov="cc0_dedication", extra={"oai_identifier": "oai:arXiv.org:2501.00001"}, evidence={"oai_identifier": "oai:arXiv.org:2501.00001", "license": "CC0-1.0"}),
        _doc("usgpo", "gov-no-lic-ev", "PDM-1.0", pd_prov="us_gov_work", source_url="https://www.govinfo.gov/app/g4", extra={"gov_agency": "US GPO"}, evidence={"agency": "US GPO", "us_gov_work": True}),
        _doc("usgpo", "gov-and-mit", "PDM-1.0 AND MIT", pd_prov="us_gov_work", source_url="https://www.govinfo.gov/app/g5", extra={"gov_agency": "US GPO"}, evidence={"agency": "US GPO", "us_gov_work": True, "license": "PDM-1.0 AND MIT"}),
        _doc("pre_1929_books", "exp-no-lic-ev", "PDM-1.0", pd_prov="copyright_expired", extra={"publication_year": 1922}, evidence={"publication_year": 1922}),
        _doc("pre_1929_books", "exp-and-mit", "PDM-1.0 AND MIT", pd_prov="copyright_expired", extra={"publication_year": 1922}, evidence={"publication_year": 1922, "license": "PDM-1.0 AND MIT"}),
        _doc("peS2o", "prose-arr", "MIT", evidence={"source": "peS2o", "license": "MIT", "note": "all rights reserved"}),
        _doc("peS2o", "prose-gnu-full", "MIT", evidence={"source": "peS2o", "license": "MIT", "note": "GNU General Public License v3"}),
        _doc("peS2o", "sec-bync-url", "CC-BY-4.0", evidence={"license": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by-nc/4.0/"}),
        _doc("peS2o", "sec-status-yt", "CC-BY-4.0", evidence={"license": "CC-BY-4.0", "status": {"license": "Standard YouTube License"}}),
        _doc("peS2o", "sec-nested-gpl", "MIT", evidence={"license": "MIT", "nested": {"license": "GPL-3.0-only"}}),
        _doc("peS2o", "sec-det-gpl", "MIT", evidence={"license": "MIT", "detected_licenses": ["GPL-3.0-only"]}),
        _doc("peS2o", "sec-conflict-url", "MIT", evidence={"license": "MIT", "license_url": "Apache-2.0"}),
        _doc("peS2o", "case-c", "Apache-2.0", extra={"conflict_quarantine": True}),
        _doc("peS2o", "secret-pem", "Apache-2.0", text="-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----"),
        _doc("peS2o", "secret-ghp", "Apache-2.0", text="token ghp_1234567890abcdefghijklmno leaked"),
    ]
    for bd in bad_docs:
        assert not evaluate_common_pile_document(bd).accepted, f"expected fail-closed reject for {bd['source']}/{bd['doc_id']}"

    cleaned, hits, secret = scrub_pii_and_secrets("Contact alice@corp.io or 555-123-4567; safe user@example.com")
    assert secret is None and "[REDACTED_EMAIL]" in cleaned and "[REDACTED_PHONE]" in cleaned and "user@example.com" in cleaned and set(hits) == {"email", "phone"}


def test_llama3_pretok_6tuple_shards_license_pkg_revisions_and_symlink_hardlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Exact Unicode Llama-3 pretokenizer (zero whole-text fallback).
    assert pretokenize_llama3("abc123") == ["abc", "123"]
    assert pretokenize_llama3("café 1234!") == ["café", " ", "123", "4", "!"]
    assert pretokenize_llama3("你好世界1234🚀🔥") == ["你好世界", "123", "4", "🚀🔥"]
    assert pretokenize_llama3("don't") == ["don", "'t"]
    tok = CKBpeTokenizer.train(["Common Knowledge's café 1234! " * 4, "你好世界1234🚀🔥 " * 4], max_merges=32)
    sample = "Common Knowledge's café 1234! 你好世界🚀"
    ids = tok.encode(sample, add_eos=True)
    assert tok.vocab_size == 32_768 and ids[-1] == 0 and tok.decode(ids[:-1]) == sample

    # Installed verbatim LICENSE resolution via sys.prefix + fail-closed on missing/truncated LICENSE!
    lic_real = read_apache_license_bytes()
    assert len(lic_real) >= 10_000 and hashlib.sha256(lic_real).hexdigest() == APACHE_LICENSE_SHA256
    fake_prefix = tmp_path / "wheel_prefix"
    (fake_prefix / "share" / "common-knowledge").mkdir(parents=True)
    (fake_prefix / "share" / "common-knowledge" / "LICENSE").write_bytes(lic_real)
    monkeypatch.setattr(sys, "prefix", str(fake_prefix))
    assert read_apache_license_bytes() == lic_real
    bad_lic = tmp_path / "short_LICENSE"
    bad_lic.write_text("SPDX-License-Identifier: Apache-2.0\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        read_apache_license_bytes(bad_lic)

    # Mix two CC-BY-4.0 sources (peS2o + foodista) AND two peS2o docs with distinct copyright_notice values in Pool 1!
    p1_p, p1_f, p2_docs, p3_docs = [], [], [], []
    for i in range(4000):
        if len(p1_p) < 2 and assign_pool("peS2o", f"p1p-{i:04d}") == "pool1":
            p1_p.append(f"p1p-{i:04d}")
        if len(p1_f) < 1 and assign_pool("foodista", f"p1f-{i:04d}") == "pool1":
            p1_f.append(f"p1f-{i:04d}")
        if len(p2_docs) < 1 and assign_pool("usgpo", f"p2-{i:04d}") == "pool2":
            p2_docs.append(f"p2-{i:04d}")
        if len(p3_docs) < 1 and assign_pool("peS2o", f"p3-{i:04d}") == "pool3":
            p3_docs.append(f"p3-{i:04d}")
        if len(p1_p) == 2 and len(p1_f) == 1 and len(p2_docs) == 1 and len(p3_docs) == 1:
            break

    docs = [
        _doc("peS2o", p1_p[0], "CC-BY-4.0", copyright_notice="Copyright (c) Author Alpha", text="Pool1 science alpha " * 5),
        _doc("peS2o", p1_p[1], "CC-BY-4.0", copyright_notice="Copyright (c) Author Beta", text="Pool1 science beta " * 5),
        _doc("foodista", p1_f[0], "CC-BY-4.0", copyright_notice="Copyright (c) Foodista Chef", text="Pool1 recipe text " * 5),
        _doc("usgpo", p2_docs[0], "PDM-1.0", pd_prov="us_gov_work", source_url="https://www.govinfo.gov/p2", extra={"gov_agency": "GPO"}, text="Pool2 gov text " * 5),
        _doc("peS2o", p3_docs[0], "Apache-2.0", text="Pool3 heldout text " * 5),
        _doc("wikimedia", "blocked-wiki", "CC-BY-SA-4.0"),
        _doc("peS2o", "conflict-1", "Apache-2.0", extra={"conflict_quarantine": True}),
    ]
    out_dir = tmp_path / "dataset_out"
    test_mirror = "https://mirror-a.common-knowledge.pubky.org/ck/datasets/"
    res = build_permissive_dataset(docs, output_dir=out_dir, project_slug="olmicro-150m-diloco", seed_32b=COORD_SEED, created_at_micros=1_797_768_300_000_000, mirror_base_url=test_mirror, tokenizer_max_merges=24)
    manifest = res["manifest"]
    coord_pk, other_pk = pubkey_z32_from_seed(COORD_SEED), pubkey_z32_from_seed(OTHER_SEED)
    # 6-tuple grouping splits Pool 1 into peS2o shard (multi-notice summary!) + foodista shard (verbatim single notice)!
    p1_shards = [s for s in manifest["shards"] if s["relative_path"].startswith("shards/pool1/")]
    assert len(p1_shards) == 2 and {s["provenance"]["source_name"] for s in p1_shards} == {"pool1-peS2o", "pool1-foodista"}
    pe_sh = next(s for s in p1_shards if s["provenance"]["source_name"] == "pool1-peS2o")
    fd_sh = next(s for s in p1_shards if s["provenance"]["source_name"] == "pool1-foodista")
    assert "Multiple distinct copyright notices (2 across 2 docs)" in pe_sh["provenance"]["copyright_notice"]
    assert fd_sh["provenance"]["copyright_notice"] == "Copyright (c) Foodista Chef"
    assert hashlib.sha256((out_dir / "LICENSE").read_bytes()).hexdigest() == APACHE_LICENSE_SHA256

    # Real BEP 52 v2 infohash consistency across all shards + selection_report_file + tok16 checks.
    ihs = {loc["infohash_v2"] for sh in manifest["shards"] for loc in sh["locators"] if loc["scheme"] == "btih-v2"}
    ihs.add(next(loc["infohash_v2"] for loc in manifest["selection_report_file"]["locators"] if loc["scheme"] == "btih-v2"))
    assert len(ihs) == 1 and next(iter(ihs)) == res["bundle_infohash_v2"]
    for sh in manifest["shards"]:
        validate_tok16_bytes((out_dir / sh["relative_path"]).read_bytes(), vocab_size=32_768, expected_token_count=sh["token_count"])
    with pytest.raises(Exception):
        _write_tok16_bytes([0, 32_768], vocab_size=32_768)
    with pytest.raises(Exception):
        _write_tok16_bytes([0x4B50, 0x0403], vocab_size=65_536)

    # Cross-curator URN rejection, cross-project revision rejection, backwards timestamp rejection, and bundle dataset authority!
    verify_dataset_manifest_authority(manifest, expected_curator_pubkey=coord_pk)
    bad_urn_body = copy.deepcopy(manifest)
    bad_urn_body["dataset_urn"] = compute_dataset_urn(other_pk, "olmicro-150m-diloco", manifest["dataset_id"])
    bad_urn = sign_public_record(bad_urn_body, manifest["signature"]["canonical_storage_path"], COORD_SEED)
    with pytest.raises(CryptoContractError, match="cross-curator URN"):
        verify_dataset_manifest_authority(bad_urn, expected_curator_pubkey=coord_pk)
    with pytest.raises(CryptoContractError, match="cross-curator URN"):
        serialize_records_bundle_jsonl([bad_urn])
    with pytest.raises(CryptoContractError, match="cross-curator URN"):
        validate_records_bundle_acyclic(canonicalize_jcs(bad_urn) + b"\n")
    # Schema-invalid signed DatasetManifest inside records_bundle.jsonl raises CryptoContractError (not raw ValidationError)!
    bad_schema_ds_body = {**manifest, "allow_non_commercial": True}
    bad_schema_ds = sign_public_record(bad_schema_ds_body, manifest["signature"]["canonical_storage_path"], COORD_SEED)
    with pytest.raises(CryptoContractError, match="v1 schema"):
        validate_records_bundle_acyclic(canonicalize_jcs(bad_schema_ds) + b"\n")

    res_other_proj = build_permissive_dataset(docs, output_dir=tmp_path / "ds_other_proj", project_slug="other-project", seed_32b=COORD_SEED, created_at_micros=1_797_769_300_000_000, mirror_base_url=test_mirror, tokenizer_max_merges=16)
    with pytest.raises(CryptoContractError, match="cross project_slug"):
        create_dataset_revision_record(parent_dataset=manifest, new_dataset=res_other_proj["manifest"], revision_seq=1, curator_seed_32b=COORD_SEED, created_at_micros=1_797_769_400_000_000, rationale="bad")
    # Manually forged cross-project DatasetRevisionRecord MUST fail verify_dataset_revision_record!
    forged_rev_body = {
        "schema_version": "common-knowledge.dataset-revision.v1", "revision_seq": 1, "project_slug": "other-project",
        "curator_pubkey": coord_pk, "author_pubkey": coord_pk, "created_at": 1_797_769_400_000_000,
        "parent_dataset_urn": manifest["dataset_urn"], "parent_dataset_blake3": res["manifest_blake3"],
        "new_dataset_urn": res_other_proj["manifest"]["dataset_urn"], "new_dataset_blake3": res_other_proj["manifest_blake3"], "rationale": "forged",
    }
    from ck_core.crypto import b64url_encode_nopad, ed25519_sign
    from ck_diloco.records import DATASET_REVISION_SIG_DOMAIN
    forged_rev = {**forged_rev_body, "signature": {"alg": "Ed25519", "signer": coord_pk, "canonicalization": "JCS-RFC8785", "sig": b64url_encode_nopad(ed25519_sign(COORD_SEED, DATASET_REVISION_SIG_DOMAIN + canonicalize_jcs(forged_rev_body)))}}
    with pytest.raises(CryptoContractError, match="cross-project"):
        verify_dataset_revision_record(forged_rev, parent_dataset=manifest, new_dataset=res_other_proj["manifest"], expected_curator_pubkey=coord_pk)

    res_back = build_permissive_dataset(docs[:-2] + [_doc("peS2o", p1_p[0] + "-b", "Apache-2.0", text="Backwards ts " * 5)], output_dir=tmp_path / "ds_back", project_slug="olmicro-150m-diloco", seed_32b=COORD_SEED, created_at_micros=1_797_760_000_000_000, mirror_base_url=test_mirror, tokenizer_max_merges=16)
    with pytest.raises(CryptoContractError, match="monotonic"):
        create_dataset_revision_record(parent_dataset=manifest, new_dataset=res_back["manifest"], revision_seq=1, curator_seed_32b=COORD_SEED, created_at_micros=1_797_769_400_000_000, rationale="backwards")

    # Pool 1 empty fails closed.
    with pytest.raises(SpdxGateError, match="Pool 1 is empty"):
        build_permissive_dataset([d for d in docs if d["source"] in {"usgpo", "peS2o"} and assign_pool(d["source"], d["doc_id"]) != "pool1"], output_dir=tmp_path / "no_p1", project_slug="olmicro-150m-diloco", seed_32b=COORD_SEED, created_at_micros=1_797_768_300_000_000, mirror_base_url=test_mirror)

    # Ancestor symlink rejected BEFORE mkdir + hardlinked target rejected BEFORE truncate!
    real_out = tmp_path / "outside"
    real_out.mkdir()
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_out)
    with pytest.raises(ValueError, match="symlink"):
        build_permissive_dataset(docs, output_dir=sym_parent / "new_child", project_slug="olmicro-150m-diloco", seed_32b=COORD_SEED, created_at_micros=1_797_768_300_000_000, mirror_base_url=test_mirror)
    assert not (real_out / "new_child").exists()

    hl_dir, victim = tmp_path / "hl_out", tmp_path / "victim.txt"
    hl_dir.mkdir()
    victim.write_bytes(b"precious-untouched-bytes")
    os.link(victim, hl_dir / "LICENSE")
    with pytest.raises(ValueError, match="hardlink"):
        build_permissive_dataset(docs, output_dir=hl_dir, project_slug="olmicro-150m-diloco", seed_32b=COORD_SEED, created_at_micros=1_797_768_300_000_000, mirror_base_url=test_mirror)
    assert victim.read_bytes() == b"precious-untouched-bytes"

    # Verify end-to-end conjunctive AND provenance preservation (CC0-1.0 AND CC-BY-4.0) through DatasetManifest + ATTRIBUTIONS.jsonl + NOTICE + tamper fail-closed!
    and_doc = _doc("peS2o", p1_p[0], "CC0-1.0 AND CC-BY-4.0", pd_prov="cc0_dedication", copyright_notice="Copyright (c) Dual Lic", text="Dual conjunct sample " * 5)
    res_and = build_permissive_dataset([and_doc], output_dir=tmp_path / "ds_and", project_slug="olmicro-150m-diloco", seed_32b=COORD_SEED, created_at_micros=1_797_768_400_000_000, mirror_base_url=test_mirror, tokenizer_max_merges=16)
    sh_and = res_and["manifest"]["shards"][0]["provenance"]
    assert sh_and["public_domain_provenance"] == "cc0_dedication" and sh_and["attribution_file_path"] == "meta/ATTRIBUTIONS.jsonl"
    assert sh_and["license_spdx_leaves"] == ["CC-BY-4.0", "CC0-1.0"] and sh_and["license_expression"] == "CC-BY-4.0 AND CC0-1.0"
    assert "CC-BY-4.0 AND CC0-1.0" in sh_and["copyright_notice"]
    assert "Included expressions: CC-BY-4.0 AND CC0-1.0=1" in (tmp_path / "ds_and" / "NOTICE").read_text(encoding="utf-8")
    attr_row_and = loads_strict_ijson((tmp_path / "ds_and" / "meta" / "ATTRIBUTIONS.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert attr_row_and["license_spdx_leaves"] == ["CC-BY-4.0", "CC0-1.0"] and attr_row_and["license_expression"] == "CC-BY-4.0 AND CC0-1.0" and attr_row_and["public_domain_provenance"] == "cc0_dedication"
    # Tampered leaves, OR/WITH/parens, unsorted, duplicates, or missing PD fail verify_dataset_manifest_authority!
    for mut_lic, mut_expr, mut_leaves, drop_pd in (
        ("CC-BY-4.0", "CC-BY-4.0 AND CC0-1.0", ["CC-BY-4.0"], False),
        ("CC-BY-4.0", "CC-BY-4.0 AND CC0-1.0", ["CC-BY-4.0", "CC0-1.0"], True),
        ("MIT", "MIT OR GPL-3.0-only", ["MIT"], True),
        ("Apache-2.0", "Apache-2.0 WITH LLVM-exception", ["Apache-2.0"], True),
        ("MIT", "((MIT))", ["MIT"], True),
        ("MIT", "MIT AND Apache-2.0", ["Apache-2.0", "MIT"], True),
        ("MIT", "MIT AND MIT", ["MIT", "MIT"], True),
    ):
        bm = copy.deepcopy(res_and["manifest"])
        pv = bm["shards"][0]["provenance"]
        pv["license_spdx"], pv["license_expression"], pv["license_spdx_leaves"] = mut_lic, mut_expr, mut_leaves
        if drop_pd: pv.pop("public_domain_provenance", None)
        bm = sign_public_record(bm, bm["signature"]["canonical_storage_path"], COORD_SEED)
        with pytest.raises(CryptoContractError):
            verify_dataset_manifest_authority(bm, expected_curator_pubkey=coord_pk)

    # CLI check-doc with --evidence-json/--evidence-sha256 & build via --curator-seed-file.
    ev_j, ev_s = _ev({"source": "peS2o", "license": "Apache-2.0"})
    assert ck_cli_main(["spdx-gate", "check-doc", "--source", "peS2o", "--license", "Apache-2.0", "--evidence-json", json.dumps(ev_j), "--evidence-sha256", ev_s]) == 0
    assert ck_cli_main(["spdx-gate", "check-doc", "--source", "peS2o", "--license", "Apache-2.0"]) == 2
    assert resolve_schemas_dir().is_dir()


def test_canonical_150m_200_tensor_codec_warmup_dense_bf16_and_atomic_outer_ef(tmp_path: Path) -> None:
    s = CANONICAL_150M_ARCH.summary()
    assert (s["total_params"], s["total_tensors"], s["tensors_2d"], s["tensors_1d"], s["blocks_64x64"]) == (CANONICAL_PARAM_COUNT, CANONICAL_TENSOR_COUNT, CANONICAL_2D_TENSOR_COUNT, CANONICAL_1D_TENSOR_COUNT, CANONICAL_2D_BLOCK_COUNT)
    assert (s["params_1d"], s["bf16_1d_bytes"], DENSE_BF16_WIRE_BYTES) == (CANONICAL_1D_PARAM_COUNT, CANONICAL_1D_BF16_BYTES, 298_143_744)
    assert CANONICAL_150M_ARCH.tensor_specs()[0].numel == CANONICAL_EMBED_PARAM_COUNT and s["total_params"] - CANONICAL_EMBED_PARAM_COUNT == CANONICAL_NON_EMBED_PARAM_COUNT

    nan_blk = [5.0] * BLOCK_SIZE
    nan_blk[4095] = float("nan")
    with pytest.raises(CodecValidationError, match="non-finite"):
        encode_block_topk_q2(nan_blk, k=41)
    tied = [0.0] * BLOCK_SIZE
    for pos in (10, 5, 200, 3):
        tied[pos] = 2.0
    assert encode_block_topk_q2(tied, k=2)[0] == [3, 5] and decode_block_topk_q2(*encode_block_topk_q2(tied, k=2))[3] == 2.0

    codec = SparseLoCoCodec(CANONICAL_150M_ARCH)
    active_blk = [((i % 19) - 9) * 0.05 for i in range(BLOCK_SIZE)]
    full_200 = codec.zero_sparse_template()
    full_200["model.embed_tokens.weight"] = {0: active_blk}
    full_200["model.layers.0.self_attn.q_proj.weight"] = {0: active_blk}
    full_200["model.layers.0.self_attn.q_norm.weight"] = [0.25 + i * 0.01 for i in range(64)]
    full_200["model.norm.weight"] = [1.0 + (i % 7) * 0.0625 for i in range(768)]

    with pytest.raises(CodecValidationError, match="missing"):
        codec.encode_wire({k: v for k, v in full_200.items() if k != "model.norm.weight"}, k=41)
    with pytest.raises(CodecValidationError, match="None"):
        codec.encode_wire({**full_200, "model.norm.weight": None}, k=41)
    with pytest.raises(CodecValidationError, match="unexpected"):
        codec.encode_wire({**full_200, "model.bogus.weight": [0.0]}, k=41)

    for k in (128, 82, 41):
        wire = codec.encode_wire(full_200, k=k)
        assert len(wire) == SPARSELOCO_WIRE_BYTES[k]
        hdr_len = struct.unpack_from("<Q", wire, 0)[0]
        assert hdr_len == CANONICAL_HEADER_JSON_BYTES and 8 + hdr_len == CANONICAL_HEADER_BYTES
        assert hdr_len - len(loads_strict_ijson(wire[8 : 8 + hdr_len])["__metadata__"]["_pad"]) == SPARSELOCO_UNPADDED_HEADER_BYTES[k]
        assert validate_safetensors_bytes(wire)["tensor_count"] == 200
        insp = codec.validate_and_inspect_wire(wire, expected_k=k)
        assert unpack_blocks_blob(insp["blobs_2d"]["model.layers.0.self_attn.q_proj.weight"], 144, k)[0][0] == encode_block_topk_q2(active_blk, k)[0]

    # Warmup emits uncompressed dense BF16 (298,143,744 B on canonical 150M) and resets EF only after valid encode!
    ef = OuterEFState(codec, num_slots=4)
    d2_in = {sp.name: ({0: active_blk} if sp.name == "model.layers.0.self_attn.q_proj.weight" else {}) for sp in codec.specs if sp.ndim == 2}
    d1_in = {sp.name: ([0.5] * sp.numel if sp.name == "model.norm.weight" else [0.0] * sp.numel) for sp in codec.specs if sp.ndim == 1}
    w_warm = ef.step_slot_blocks(0, d2_in, d1_in, k=41, warmup_active=True)
    assert len(w_warm) == DENSE_BF16_WIRE_BYTES and codec.validate_dense_bf16_wire(w_warm)["metadata"]["codec"] == "ck-dense-bf16-v1" and ef.slot_block_count(0) == 0
    w_ef1 = ef.step_slot_blocks(0, d2_in, d1_in, k=41, beta_ef=0.95, warmup_active=False)
    assert len(w_ef1) == SPARSELOCO_WIRE_BYTES[41] and ef.slot_block_count(0) == 1
    ef_bytes_s0 = ef.to_safetensors_bytes(0)
    ef_path = ef.save_slot_safetensors(0, tmp_path / "ef_out", "ef_slot_0.safetensors")

    # Atomic, slot-bound, fail-closed OuterEFState.load_safetensors_bytes (preserves prior state on ANY error!).
    ef2 = OuterEFState(codec, num_slots=4)
    ef2.load_slot_safetensors(0, ef_path)
    assert ef2.to_safetensors_bytes(0) == ef_bytes_s0
    # Cross-slot load (slot 0 payload -> slot 1) fails closed!
    with pytest.raises(CodecValidationError, match="slot"):
        ef2.load_safetensors_bytes(1, ef_bytes_s0)
    # Orphan .blocks tensor, duplicate block_id, and ef._empty mixed with real tensors ALL fail closed AND preserve slot 0!
    orphan = encode_safetensors_dict({"ef.model.layers.0.self_attn.q_proj.weight.blocks": ("F32", [1, BLOCK_SIZE], pack_f32_bytes(active_blk))}, metadata={"format": "ck-outer-ef-v1", "slot": "0", "arch": CANONICAL_150M_ARCH.name})
    dup_id = encode_safetensors_dict({"ef.model.layers.0.self_attn.q_proj.weight.block_ids": ("I64", [2], struct.pack("<2q", 0, 0)), "ef.model.layers.0.self_attn.q_proj.weight.blocks": ("F32", [2, BLOCK_SIZE], pack_f32_bytes(active_blk) * 2)}, metadata={"format": "ck-outer-ef-v1", "slot": "0", "arch": CANONICAL_150M_ARCH.name})
    mixed_empty = encode_safetensors_dict({"ef._empty": ("F32", [1], pack_f32_bytes([0.0])), "ef.model.layers.0.self_attn.q_proj.weight.block_ids": ("I64", [1], struct.pack("<q", 0)), "ef.model.layers.0.self_attn.q_proj.weight.blocks": ("F32", [1, BLOCK_SIZE], pack_f32_bytes(active_blk))}, metadata={"format": "ck-outer-ef-v1", "slot": "0", "arch": CANONICAL_150M_ARCH.name})
    for bad_ef in (orphan, dup_id, mixed_empty):
        with pytest.raises(CodecValidationError):
            ef2.load_safetensors_bytes(0, bad_ef)
        assert ef2.slot_block_count(0) == 1 and ef2.to_safetensors_bytes(0) == ef_bytes_s0

    # Compact 64x64 dense BF16 scatter + warmup roundtrip + safetensors validator enforcement.
    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    mini_codec = SparseLoCoCodec(mini_arch, fixed_header_json_bytes=2048)
    mini_ef = OuterEFState(mini_codec, num_slots=2)
    md2 = {sp.name: {0: active_blk} for sp in mini_codec.specs if sp.ndim == 2}
    md1 = {sp.name: [0.5] * sp.numel for sp in mini_codec.specs if sp.ndim == 1}
    mw_warm = mini_ef.step_slot_blocks(0, md2, md1, warmup_active=True)
    dec_mw = mini_codec.decode_dense_bf16_wire(mw_warm)
    assert abs(dec_mw["model.embed_tokens.weight"][0] - active_blk[0]) < 1e-2 and abs(dec_mw["model.norm.weight"][0] - 0.5) < 1e-3
    overlap_hdr = json.dumps({"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}, "b": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]}}).encode()
    with pytest.raises(CodecValidationError, match="safetensors validation failed"):
        decode_safetensors_dict(struct.pack("<Q", len(overlap_hdr)) + overlap_hdr + b"\x00" * 6)
    with pytest.raises(CodecValidationError, match="overflow"):
        f32_to_bf16_u16(1e39)
    # Large >32MB BF16 fast path enforces full structural header invariants (metadata, bool/neg shape, data_offsets)!
    pad33 = b"\x00" * 33_000_000
    for bad_hdr_obj in (
        {"__metadata__": [], "a": {"dtype": "BF16", "shape": [16_500_000], "data_offsets": [0, 33_000_000]}},
        {"__metadata__": {"codec": 123}, "a": {"dtype": "BF16", "shape": [16_500_000], "data_offsets": [0, 33_000_000]}},
        {"a": {"dtype": "BF16", "shape": [True, 16_500_000], "data_offsets": [0, 33_000_000]}},
        {"a": {"dtype": "BF16", "shape": [-1, -16_500_000], "data_offsets": [0, 33_000_000]}},
        {"a": {"dtype": "BF16", "shape": "bad", "data_offsets": [0, 33_000_000]}},
        {"a": {"dtype": "BF16", "shape": [16_500_000], "data_offsets": [0, 33_000_000, 99]}},
    ):
        bh = json.dumps(bad_hdr_obj).encode("utf-8")
        with pytest.raises(CodecValidationError):
            decode_safetensors_dict(struct.pack("<Q", len(bh)) + bh + pad33, fast_bf16_large=True)
    assert ck_cli_main(["diloco", "arch-info"]) == 0


def test_vectorized_sparseloco_bit_exact_and_150m_wire_codec() -> None:
    import numpy as np
    from ck_diloco.codec import encode_tensor_2d_blob
    from ck_diloco.sparseloco import (
        decode_dense_bf16_wire_arrays_fast, decode_tensor_2d_blob_fast, decode_wire_arrays_fast,
        encode_blocks_topk_q2_fast, encode_dense_bf16_wire_fast, encode_tensor_2d_blob_fast, encode_wire_fast,
    )

    # Bit-exact parity across codec.py, Torch fast path, forced-NumPy path, and non-64x64 compress_2d_delta_fast
    # on signed zeros (-0.0 / mixed +0.0/-0.0), near-1e-12 sigma, ties, constants, and negative-stride arrays.
    rng = np.random.default_rng(7)
    tied_blk = np.zeros(BLOCK_SIZE, dtype=np.float32)
    for pos in (10, 5, 200, 3, 99):
        tied_blk[pos] = 2.0
    const_blk = np.full(BLOCK_SIZE, -0.375, dtype=np.float32)
    rand_blk = rng.normal(0.0, 0.25, size=BLOCK_SIZE).astype(np.float32)
    neg_zero_blk = np.full(BLOCK_SIZE, -0.0, dtype=np.float32)
    mixed_zero_blk = np.where((np.arange(BLOCK_SIZE) % 2) == 0, -0.0, 0.0).astype(np.float32)
    near_eps_blk = np.full(BLOCK_SIZE, 1.0, dtype=np.float32)
    near_eps_blk[0] = np.float32(1.0 + 1e-7)
    blocks = np.stack([tied_blk, const_blk, rand_blk, neg_zero_blk, mixed_zero_blk, near_eps_blk], axis=0)
    blocks_64 = np.vstack([blocks, rng.normal(0.0, 0.25, size=(58, BLOCK_SIZE)).astype(np.float32)])
    for k in (128, 82, 41):
        for test_blks in (blocks, blocks_64, blocks_64[::-1, ::-1]):
            vi_t, vc_t, vl_t = encode_blocks_topk_q2_fast(test_blks, k, _force_numpy=False)
            vi_n, vc_n, vl_n = encode_blocks_topk_q2_fast(test_blks, k, _force_numpy=True)
            assert np.array_equal(vi_t, vi_n) and np.array_equal(vc_t, vc_n) and vl_t.tobytes() == vl_n.tobytes()
            for bi in range(min(6, test_blks.shape[0])):
                ref_i, ref_c, ref_l = encode_block_topk_q2(test_blks[bi].tolist(), k)
                assert vi_t[bi].tolist() == ref_i
                assert vc_t[bi].tolist() == ref_c
                assert vl_t[bi].tobytes() == struct.pack("<4e", *ref_l)
            # Specifically verify all -0.0 block produces +0.0 F16 LUT bytes (0x0000), never -0.0 (0x8000).
            if test_blks is blocks:
                assert vl_t[3].tobytes() == b"\x00" * 8 and vl_t[4].tobytes() == b"\x00" * 8

    arr2d = rng.normal(0.0, 0.1, size=(128, 128)).astype(np.float32)
    for k in (128, 82, 41):
        fast_blob = encode_tensor_2d_blob_fast(arr2d, (128, 128), k)
        ref_blob = encode_tensor_2d_blob(arr2d.reshape(-1).tolist(), (128, 128), k)
        assert fast_blob == ref_blob
        assert encode_tensor_2d_blob_fast(arr2d[::-1, ::-1], (128, 128), k) == encode_tensor_2d_blob(arr2d[::-1, ::-1].reshape(-1).tolist(), (128, 128), k)
        dec = decode_tensor_2d_blob_fast(fast_blob, (128, 128), k)
        assert dec.shape == (128, 128) and np.isfinite(dec).all()

    from ck_diloco.sparseloco import compress_2d_delta_fast
    non_blk = np.full((8, 12), -0.0, dtype=np.float32)
    comp_nb = compress_2d_delta_fast(non_blk, (8, 12), 41)
    assert comp_nb.shape == (8, 12) and comp_nb.tobytes() == b"\x00" * (8 * 12 * 4)

    bad = arr2d.copy(); bad[0, 0] = np.nan
    with pytest.raises(CodecValidationError, match="non-finite"):
        encode_tensor_2d_blob_fast(bad, (128, 128), 41)

    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    mini_codec = SparseLoCoCodec(mini_arch, fixed_header_json_bytes=2048)
    mini_np = {sp.name: rng.normal(0.0, 0.1, size=sp.shape).astype(np.float32) for sp in mini_arch.tensor_specs()}
    mini_py = {k: v.reshape(-1).tolist() for k, v in mini_np.items()}
    for k in (128, 82, 41):
        assert encode_wire_fast(mini_codec, mini_np, k=k) == mini_codec.encode_wire(mini_py, k=k)
        dec_arrs = decode_wire_arrays_fast(mini_codec, encode_wire_fast(mini_codec, mini_np, k=k), expected_k=k)
        assert set(dec_arrs.keys()) == set(mini_np.keys())
    assert encode_dense_bf16_wire_fast(mini_codec, mini_np) == mini_codec.encode_dense_bf16_wire(mini_py)
    dec_bf = decode_dense_bf16_wire_arrays_fast(mini_codec, encode_dense_bf16_wire_fast(mini_codec, mini_np))
    assert set(dec_bf.keys()) == set(mini_np.keys())
