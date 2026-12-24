# SPDX-License-Identifier: Apache-2.0
"""Offline cryptographic, schema, cross-record pin, Track C (7/7), SBOM, and hygiene tests for published proof manifests."""

from __future__ import annotations

import base64
import contextlib
import copy
import hashlib
import io
import ipaddress
import re
from pathlib import Path
from typing import Any

import blake3
import pytest

from ci.check_purity import validate_cyclonedx_sbom
from ck_core.constants import BANNED_ARTIFACT_EXTENSIONS
from ck_core.contract_gen import EXPECTED_SCHEMA_FILENAMES, build_schema_registry, make_ecma_validator
from ck_core.crypto import (
    CryptoContractError,
    decode_canonical_ed25519_sig,
    ed25519_verify_strict,
    record_canonical_blake3,
    verify_fetched_public_record,
    verify_public_record_signature,
    z32_decode,
)
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_core.paths import build_common_knowledge_uri, parse_common_knowledge_uri
from ck_eval.drill import (
    OPERATOR_APPROVAL_SIG_DOMAIN,
    DrillConfig,
    _flatten_c07_task_receipts,
    _verify_gate_signature,
    compute_c07_task_receipts_blake3,
    verify_drill_receipts,
)
from ck_eval.sandbox import SandboxSecurityError, verify_sandbox_receipt

REPO_ROOT = Path(__file__).resolve().parent.parent
PROOFS_DIR = REPO_ROOT / "proofs"
DOCS_PROOFS_DIR = REPO_ROOT / "docs" / "proofs"
SCHEMAS_DIR = REPO_ROOT / "schemas" / "v1"

MAX_FILE_BYTES = 100 * 1024
MAX_TRACK_C_BUNDLE_BYTES = 4 * 1024 * 1024
MAX_TOTAL_PACK_BYTES = 4_400_000

TRACK_C_BUNDLE_REL = "proofs/track-c-credible-exit/track_c_bound_receipts.json"
TRACK_C_SIGNED_NETWORK_FILES = frozenset({
    TRACK_C_BUNDLE_REL,
    "proofs/track-c-credible-exit/clean-exit_drill_config.json",
    "proofs/track-c-credible-exit/bound_c02_receipt.json",
    "proofs/track-c-credible-exit/bound_c05_receipt.json",
    "proofs/track-c-credible-exit/bound_c06_receipt.json",
})

EXPECTED_SIGNED_RECORDS: dict[str, set[str]] = {
    "exp1-150m-wan": {
        "project_record.json", "experiment_record.json", "checkpoint_manifest.json",
        "release_record.json", "reproduction_attestation.json",
    },
    "exp2-qwen3-coding-loop": {
        "project_record.json", "experiment_record.json", "dataset_manifest.json",
        "release_record.json", "reproduction_attestation.json",
    },
}

SIGNED_SCHEMA_VERSIONS = frozenset({
    "common-knowledge.project.v1", "common-knowledge.experiment.v1", "common-knowledge.dataset.v1",
    "common-knowledge.checkpoint.v1", "common-knowledge.contribution.v1",
    "common-knowledge.attestation.v1", "common-knowledge.release.v1", "common-knowledge.fork.v1",
})

STRICT_SECRET_AND_PATH_RE = re.compile(
    "|".join((
        "/" + "Volumes/", "/" + "Users/", "/" + "root/", "/" + "home/",
        "/" + "var/lib/ck", "/" + "opt/", "/" + "tmp/", "/" + "run/",
        "/" + "cursor" + "/" + "stores" + "/",
        r"bc-[0-9a-f]{8}\b",
        r"BEGIN [A-Z ]*" + "PRIVATE KEY",
        r"ghp_[A-Za-z0-9]{20,}",
        r"github_pat_[A-Za-z0-9_]{20,}",
        "[\u2014\u2013]",
    ))
)
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
IPV6_RE = re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{1,4}\b|\b[0-9a-fA-F]{1,4}::[0-9a-fA-F]{1,4}\b")
PKARR_ORG_RE = re.compile(r"pkarr" + r"\." + "org")
PROSE_ARROW_RE = re.compile(r"(?<!-)->|(?<!<)<-|\u2192|\u2190")

# Byte-verbatim Ed25519-signed strings inside committed Track C receipts
# (container-internal stderr/note and Step-0 DNS probe key; cannot be rewritten without breaking Ed25519 sigs).
SIGNED_C07_VERBATIM_ALLOWLIST = (
    "FATAL: ck-candidate must never mount " + "/" + "run/ck-verdict",
    "HTTP 404" + "->" + "200",
)

TRACK_C_NONCE = "ba1ea201c1fc442691bd94be42c0e91cdd6024a2383271e3a2dbffb32cb52643"
TRACK_C_RUNNER_PK = "njjdq9gffwowsgbcp6bxr3gdhbfstfsqi594xf6rgznaugys81yo"
TRACK_C_OBSERVER_PK = "ynnawciaef9txenu47ns1xjgqdnu5rpw7nsoo5ceakdhafd69cxy"
TRACK_C_VERIFIER_PK = "bwkgjka65d8mttkbq15zxj6dxr56wchw6pphu9ouxzim8o41d9jo"
TRACK_C_C07_PIN_B3 = "03ef09e6db02cd9b762368b622027763c2ccba686bec0a2a68c9205585add2a2"


@pytest.fixture(scope="module")
def schemas_and_registry() -> tuple[dict[str, dict[str, Any]], Any]:
    schemas = {f: loads_strict_ijson((SCHEMAS_DIR / f).read_text(encoding="utf-8")) for f in EXPECTED_SCHEMA_FILENAMES}
    return schemas, build_schema_registry(schemas)


def _validate_against_v1_schema(obj: dict[str, Any], schema_version: str, schemas: dict[str, dict[str, Any]], registry: Any) -> None:
    schema_name = f"{schema_version}.schema.json"
    assert schema_name in schemas, f"unknown v1 schema {schema_name!r}"
    make_ecma_validator(schemas[schema_name], registry).validate(obj)


def _scrub_signed_verbatim_exceptions(rel_path: str, text: str) -> str:
    if rel_path in {"proofs/track-c-credible-exit/bound_c07_receipt.json", TRACK_C_BUNDLE_REL}:
        for allowed in SIGNED_C07_VERBATIM_ALLOWLIST:
            text = text.replace(allowed, "")
    return text


_IPV4_DISALLOWED_NETS = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
    ipaddress.IPv4Network("100.64.0.0/10"),  # RFC 6598 CGNAT
    ipaddress.IPv4Network("169.254.0.0/16"),  # IPv4 link-local
)
_IPV6_ULA_NET = ipaddress.IPv6Network("fc00::/7")
_IPV6_LINK_LOCAL_NET = ipaddress.IPv6Network("fe80::/10")
_IPV6_SYNTHETIC_PROBE_NET = ipaddress.IPv6Network("fd00:c006::/64")
_IPV6_CANDIDATE_RE = re.compile(r"(?<![0-9a-fA-F:])[0-9a-fA-F:]{2,39}(?![0-9a-fA-F:])")


def _assert_no_private_ips(rel_path: str, text: str) -> None:
    for ip_str in set(IPV4_RE.findall(text)):
        try:
            addr = ipaddress.IPv4Address(ip_str)
        except ValueError:
            continue
        if any(addr in net for net in _IPV4_DISALLOWED_NETS):
            raise AssertionError(f"private/CGNAT/link-local IPv4 {ip_str!r} disallowed in {rel_path}")
    for tok in set(_IPV6_CANDIDATE_RE.findall(text)):
        if ":" not in tok:
            continue
        try:
            addr6 = ipaddress.IPv6Address(tok)
        except ValueError:
            continue
        if addr6 in _IPV6_LINK_LOCAL_NET:
            raise AssertionError(f"link-local IPv6 {tok!r} disallowed in {rel_path}")
        if addr6 in _IPV6_ULA_NET and addr6 not in _IPV6_SYNTHETIC_PROBE_NET:
            raise AssertionError(f"private ULA IPv6 {tok!r} disallowed in {rel_path}")


def test_proofs_pack_size_extensions_and_privacy_hygiene() -> None:
    proof_files = sorted(p for p in PROOFS_DIR.rglob("*") if p.is_file())
    doc_files = sorted(p for p in DOCS_PROOFS_DIR.rglob("*") if p.is_file())
    assert proof_files and doc_files

    total_bytes = 0
    for path in [*proof_files, *doc_files]:
        rel = path.relative_to(REPO_ROOT).as_posix()
        assert not path.is_symlink(), f"symlink disallowed: {rel}"
        suffix = path.suffix.lower()
        assert suffix not in BANNED_ARTIFACT_EXTENSIONS, f"banned extension in {rel}"
        assert suffix not in {".safetensors", ".tok16", ".gguf", ".torrent"}, f"bulk binary disallowed: {rel}"
        raw = path.read_bytes()
        limit = MAX_TRACK_C_BUNDLE_BYTES if rel == TRACK_C_BUNDLE_REL else MAX_FILE_BYTES
        assert len(raw) <= limit, f"{rel} exceeds size cap ({len(raw)} > {limit} bytes)"
        total_bytes += len(raw)
        text = _scrub_signed_verbatim_exceptions(rel, raw.decode("utf-8"))
        m = STRICT_SECRET_AND_PATH_RE.search(text)
        assert m is None, f"hygiene violation {m.group(0)!r} in {rel}"
        if rel in TRACK_C_SIGNED_NETWORK_FILES:
            # Signed verbatim Track C receipts record public DNS A/AAAA snapshots, RFC 5737 test nets,
            # synthetic fd00:c006::/64 probes, and destroyed ephemeral drill VMs; private RFC 1918,
            # CGNAT, link-local, and non-probe IPv6 ULA addresses remain strictly banned.
            _assert_no_private_ips(rel, text)
        else:
            for rx in (IPV4_RE, IPV6_RE, PKARR_ORG_RE):
                hit = rx.search(text)
                assert hit is None, f"hygiene violation {hit.group(0)!r} in {rel}"
        if path.is_relative_to(DOCS_PROOFS_DIR):
            arrow = PROSE_ARROW_RE.search(text)
            assert arrow is None, f"prose arrow violation {arrow.group(0)!r} in {rel}"

    assert total_bytes <= MAX_TOTAL_PACK_BYTES, f"proofs/ + docs/proofs/ exceeds total cap ({total_bytes} bytes)"

    # Also enforce hygiene on root README, docs/VERIFY.md, site content / LLM packs, and E2E / proof test files.
    extra_prose_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs/VERIFY.md",
        REPO_ROOT / "apps/site/public/llms.txt",
        REPO_ROOT / "apps/site/public/llms-full.txt",
        *sorted((REPO_ROOT / "apps/site/src/data").glob("*.ts")),
    ]
    for path in extra_prose_files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        for rx in (STRICT_SECRET_AND_PATH_RE, IPV4_RE, IPV6_RE, PKARR_ORG_RE, PROSE_ARROW_RE):
            hit = rx.search(text)
            assert hit is None, f"hygiene violation {hit.group(0)!r} in {rel}"

    for path in (REPO_ROOT / "apps/site/tests/site.spec.ts", Path(__file__).resolve()):
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        for rx in (STRICT_SECRET_AND_PATH_RE, IPV6_RE, PKARR_ORG_RE):
            hit = rx.search(text)
            assert hit is None, f"hygiene violation {hit.group(0)!r} in {rel}"


def test_docs_proofs_readme_verification_snippet_executes_verbatim(monkeypatch: pytest.MonkeyPatch) -> None:
    readme = (DOCS_PROOFS_DIR / "README.md").read_text(encoding="utf-8")
    m = re.search(
        r"### 2\. Inspect and Verify Every 6-Key v1 Public Record via Python\s+```bash\s+PYTHONPATH=python python3 -c '\n(.*?)\n'\s+```",
        readme,
        re.DOTALL,
    )
    assert m is not None, "Section 2 Python verification snippet missing from docs/proofs/README.md"
    buf = io.StringIO()
    monkeypatch.chdir(REPO_ROOT)
    with contextlib.redirect_stdout(buf):
        exec(compile(m.group(1), str(DOCS_PROOFS_DIR / "README.md"), "exec"), {})
    lines = [line for line in buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 10
    assert all(line.startswith("OK  proofs/exp") and "blake3=" in line for line in lines)


def test_all_published_signed_records_verify_offline_against_v1_schemas_and_ed25519(
    schemas_and_registry: tuple[dict[str, dict[str, Any]], Any],
) -> None:
    schemas, registry = schemas_and_registry
    verified_count = 0

    for exp_dir_name, expected_files in EXPECTED_SIGNED_RECORDS.items():
        exp_dir = PROOFS_DIR / exp_dir_name
        records: dict[str, dict[str, Any]] = {}
        digests: dict[str, str] = {}
        uris: dict[str, str] = {}
        for fname in sorted(expected_files):
            rec = loads_strict_ijson((exp_dir / fname).read_text(encoding="utf-8"))
            sv = rec.get("schema_version")
            assert sv in SIGNED_SCHEMA_VERSIONS
            _validate_against_v1_schema(rec, sv, schemas, registry)

            expected_uri = build_common_knowledge_uri(rec["author_pubkey"], rec["signature"]["canonical_storage_path"])
            assert parse_common_knowledge_uri(expected_uri).schema_version == sv
            sig_digest = verify_public_record_signature(rec, fetched_uri=expected_uri)
            assert sig_digest == verify_fetched_public_record(rec, fetched_uri=expected_uri) == record_canonical_blake3(rec)
            records[fname], digests[fname], uris[fname] = rec, sig_digest, expected_uri
            verified_count += 1

        exp_rec = records["experiment_record.json"]
        rel_rec = records["release_record.json"]
        att_rec = records["reproduction_attestation.json"]
        assert exp_rec["project_record_blake3"] == digests["project_record.json"]
        assert rel_rec["project_record_blake3"] == digests["project_record.json"]

        if "dataset_manifest.json" in records:
            ds_rec = records["dataset_manifest.json"]
            ds_canon = canonicalize_jcs(ds_rec)
            ds_ref = exp_rec["dataset_manifest_ref"]
            assert ds_ref["record_blake3"] == ds_ref["blake3"] == digests["dataset_manifest.json"] == blake3.blake3(ds_canon).hexdigest()
            assert ds_ref["sha256"] == hashlib.sha256(ds_canon).hexdigest()
            assert ds_ref["byte_length"] == len(ds_canon) == 4737
            assert ds_ref["dataset_urn"] == ds_rec["dataset_urn"]

        if "checkpoint_manifest.json" in records:
            ckpt = records["checkpoint_manifest.json"]
            ds_b3 = exp_rec["dataset_manifest_ref"]["record_blake3"]
            assert ckpt["project_record_blake3"] == digests["project_record.json"]
            assert ckpt["experiment_record_blake3"] == digests["experiment_record.json"]
            assert ckpt["dataset_manifest_blake3"] == ds_b3
            assert ckpt["data_stream_cursor"]["dataset_manifest_blake3"] == ds_b3
            assert rel_rec["dataset_manifest_blake3"] == ds_b3
            assert rel_rec["experiment_record_blake3"] == digests["experiment_record.json"]
            assert rel_rec["source_checkpoint_blake3"] == digests["checkpoint_manifest.json"]
            assert rel_rec["source_bundle_merkle_blake3"] == ckpt["bundle_merkle_blake3"]
            assert att_rec["target_record_blake3"] == digests["checkpoint_manifest.json"]
            assert att_rec["target_bundle_merkle_blake3"] == ckpt["bundle_merkle_blake3"]
            supp = rel_rec["supporting_attestations"]
            assert len(supp) == 1
            assert supp[0]["attestation_record_blake3"] == digests["reproduction_attestation.json"]
            assert supp[0]["attestation_uri"] == uris["reproduction_attestation.json"]
            assert supp[0]["verifier_pubkey"] == att_rec["author_pubkey"]
        else:
            assert att_rec["target_record_blake3"] == digests["release_record.json"]
            assert att_rec["target_bundle_merkle_blake3"] == rel_rec["bundle_merkle_blake3"]

    assert verified_count == 10

    # Negative proof 1: tamper a non-path field and recompute payload_blake3 so verification reaches Ed25519.
    valid_rec = loads_strict_ijson((PROOFS_DIR / "exp1-150m-wan/project_record.json").read_text(encoding="utf-8"))
    tampered_body = copy.deepcopy(valid_rec)
    tampered_body["description"] = "tampered description"
    unsigned = {k: v for k, v in tampered_body.items() if k != "signature"}
    tampered_body["signature"]["payload_blake3"] = blake3.blake3(canonicalize_jcs(unsigned)).hexdigest()
    with pytest.raises(CryptoContractError, match="Ed25519 signature verification failed"):
        verify_public_record_signature(tampered_body)

    # Negative proof 2: flip one bit in canonical Ed25519 scalar S (canonical unpadded Base64url) on unmodified payload.
    tampered_sig = copy.deepcopy(valid_rec)
    raw_sig = bytearray(decode_canonical_ed25519_sig(tampered_sig["signature"]["sig"]))
    raw_sig[32] ^= 0x01
    tampered_sig["signature"]["sig"] = base64.urlsafe_b64encode(bytes(raw_sig)).rstrip(b"=").decode("ascii")
    with pytest.raises(CryptoContractError, match="Ed25519 signature verification failed"):
        verify_public_record_signature(tampered_sig)


def _assert_release_artifact_file(entry: dict[str, Any], path: Path) -> bytes:
    raw = path.read_bytes()
    assert entry["blake3"] == blake3.blake3(raw).hexdigest()
    assert entry["sha256"] == hashlib.sha256(raw).hexdigest()
    assert entry["byte_length"] == len(raw)
    return raw


def test_published_sboms_and_evaluation_receipts_match_signed_records() -> None:
    exp1_dir = PROOFS_DIR / "exp1-150m-wan"
    exp1_sbom = exp1_dir / "cyclonedx-sbom.json"
    assert validate_cyclonedx_sbom(loads_strict_ijson(exp1_sbom.read_text(encoding="utf-8"))) == []
    exp1_sbom_b3 = blake3.blake3(exp1_sbom.read_bytes()).hexdigest()

    exp1_exp = loads_strict_ijson((exp1_dir / "experiment_record.json").read_text(encoding="utf-8"))
    exp1_rel = loads_strict_ijson((exp1_dir / "release_record.json").read_text(encoding="utf-8"))
    exp1_ckpt = loads_strict_ijson((exp1_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    exp1_att = loads_strict_ijson((exp1_dir / "reproduction_attestation.json").read_text(encoding="utf-8"))
    exp1_bench = loads_strict_ijson((exp1_dir / "benchmark_result.json").read_text(encoding="utf-8"))

    assert exp1_exp["code_pin"]["sbom_blake3"] == exp1_rel["sbom_blake3"] == exp1_ckpt["transitive_license_closure"]["sbom_blake3"] == exp1_sbom_b3
    assert exp1_bench["run_a_summary"]["dataset_manifest_blake3"] == exp1_exp["dataset_manifest_ref"]["record_blake3"]
    assert exp1_bench["run_a_summary"]["step_750_checkpoint_merkle"] == exp1_ckpt["bundle_merkle_blake3"]
    assert exp1_att["checks"]["continuation_test"]["step1_rel_loss_delta"] == 0
    assert exp1_att["checks"]["continuation_test"]["step1_abs_loss_delta"] == 0
    assert exp1_bench["parity_20step"]["metrics"]["step1_rel_loss_delta"] == 0.0
    assert exp1_bench["tokens_trained"] == exp1_ckpt["tokens_consumed"] == 393_216_000
    exp1_ckpt_files = {f["relative_path"]: f for f in exp1_ckpt["files"]}
    assert exp1_ckpt_files["outer_state.safetensors"]["tensor_count"] == 200
    assert exp1_ckpt_files["outer_state.safetensors"]["byte_length"] == 596_260_508
    assert exp1_bench["pool3_comparison"]["run_a_ppl"] == pytest.approx(31.9951, abs=1e-3)
    assert exp1_bench["pool3_comparison"]["run_b_ppl"] == pytest.approx(22.6029, abs=1e-3)
    assert exp1_bench["pool3_comparison"]["rel_ppl_gap_pct"] == pytest.approx(41.553, abs=1e-3)
    assert exp1_bench["pre_fix_stage2_baseline"]["pool3_run_a_ppl"] == pytest.approx(55.317, abs=1e-3)
    assert exp1_bench["run_a_summary"]["wire_compression_ratio"] == pytest.approx(27.4643, abs=1e-3)
    exp1_rounds = exp1_bench["run_a_summary"]["rounds"]
    assert len(exp1_rounds) == 6
    assert all(r["outer_nesterov_applied"] is True for r in exp1_rounds[:4])
    assert all(
        r["sparseloco_2d_aggregation"] == "coordinate_nonzero_token_weighted_mean"
        for r in exp1_rounds[4:]
    )
    exp1_evals = {e["metric"]: e["score"] for e in exp1_rel["evaluations"]}
    assert exp1_evals["perplexity"] == pytest.approx(exp1_bench["pool3_comparison"]["run_a_ppl"], rel=1e-12, abs=1e-12)
    assert exp1_evals["rel_ppl_gap_pct"] == pytest.approx(exp1_bench["pool3_comparison"]["rel_ppl_gap_pct"], rel=1e-6, abs=1e-6)
    exp1_trace = loads_strict_ijson((exp1_dir / "parity_reference_trace_751_770.json").read_text(encoding="utf-8"))
    assert len(exp1_trace) == 20 and exp1_trace[0]["global_step"] == 751 and exp1_trace[-1]["global_step"] == 770
    assert exp1_trace[0]["loss"] == pytest.approx(
        exp1_att["checks"]["continuation_test"]["reported_loss"], rel=1e-12, abs=1e-12
    )
    assert exp1_bench["parity_20step"]["gates"]["locators_verified"] is True
    assert exp1_bench["parity_20step"]["gates"]["A-V4-NEG_off_by_one"] is True
    assert {loc["scheme"]: loc["bytes_verified"] for loc in exp1_att["checks"]["locators_verified"]} == {
        "btih-v2": 8_348_884_166,
        "https": 8_348_884_166,
    }
    assert exp1_bench["parity_negative_controls"]["all_negative_controls_hard_failed"] is True
    exp1_art = {a["relative_path"]: a for a in exp1_rel["artifacts"]}
    _assert_release_artifact_file(exp1_art["meta/cyclonedx-sbom.json"], exp1_sbom)
    _assert_release_artifact_file(exp1_art["eval/benchmark_result.json"], exp1_dir / "benchmark_result.json")
    _assert_release_artifact_file(exp1_art["eval/parity_reference_trace_751_770.json"], exp1_dir / "parity_reference_trace_751_770.json")

    exp2_dir = PROOFS_DIR / "exp2-qwen3-coding-loop"
    exp2_sbom = exp2_dir / "sbom.cdx.json"
    assert validate_cyclonedx_sbom(loads_strict_ijson(exp2_sbom.read_text(encoding="utf-8"))) == []
    exp2_sbom_b3 = blake3.blake3(exp2_sbom.read_bytes()).hexdigest()
    exp2_exp = loads_strict_ijson((exp2_dir / "experiment_record.json").read_text(encoding="utf-8"))
    exp2_rel = loads_strict_ijson((exp2_dir / "release_record.json").read_text(encoding="utf-8"))

    assert exp2_exp["code_pin"]["sbom_blake3"] == exp2_rel["sbom_blake3"] == exp2_sbom_b3
    assert exp2_rel["release_kind"] == "documentation_bundle"
    exp2_art = {a["relative_path"]: a for a in exp2_rel["artifacts"]}
    _assert_release_artifact_file(exp2_art["sbom.cdx.json"], exp2_sbom)
    exp2_gate_bytes = _assert_release_artifact_file(exp2_art["eval/exp2_ol10_gate_report.json"], exp2_dir / "exp2_ol10_gate_report.json")
    exp2_readme_bytes = _assert_release_artifact_file(exp2_art["docs/README.md"], exp2_dir / "bundle_readme.md")
    exp2_gate = loads_strict_ijson(exp2_gate_bytes.decode("utf-8"))
    assert exp2_gate["ol10_gate"]["promoted"] is False
    assert exp2_gate["ol10_gate"]["failed_limbs"] == ["lora_latency_overhead_le_15pct"]
    assert exp2_gate["suite"]["total_tasks"] == 320
    assert "1,182" in exp2_readme_bytes.decode("utf-8")


def _load_drill_config(path: Path) -> DrillConfig:
    d = loads_strict_ijson(path.read_text(encoding="utf-8"))
    return DrillConfig(
        orig_coordinator_ipv4=str(d["orig_coordinator_ipv4"]),
        orig_homeserver_ipv4s=tuple(d["orig_homeserver_ipv4s"]),
        allowed_mirror_ipv4s=tuple(d["allowed_mirror_ipv4s"]),
        orig_coordinator_ipv6=d.get("orig_coordinator_ipv6"),
        orig_homeserver_ipv6s=tuple(d.get("orig_homeserver_ipv6s") or ()),
        allowed_mirror_ipv6s=tuple(d.get("allowed_mirror_ipv6s") or ()),
        orig_coordinator_domain=d.get("orig_coordinator_domain"),
        allowed_mirror_domains=tuple(d.get("allowed_mirror_domains") or ()),
        blocked_ipv4_extras=tuple(d.get("blocked_ipv4_extras") or ()),
        blocked_ipv6_extras=tuple(d.get("blocked_ipv6_extras") or ()),
        upstream_resolver_ipv4=str(d.get("upstream_resolver_ipv4", "127.0.0.53")),
        disable_ipv6=bool(d.get("disable_ipv6", False)),
        probe_v6_subnet=str(d.get("probe_v6_subnet", "fd00:c006::/64")),
    )


def test_track_c_all_seven_gates_and_canonical_sandbox_receipts_verify_offline() -> None:
    tc_dir = PROOFS_DIR / "track-c-credible-exit"
    manifest = loads_strict_ijson((tc_dir / "track-c-manifest.json").read_text(encoding="utf-8"))
    assert manifest["drill_run_nonce"] == TRACK_C_NONCE
    assert manifest["gates_passed"] == manifest["gates_total"] == 7
    assert manifest["signers"]["drill_runner"] == TRACK_C_RUNNER_PK
    assert manifest["signers"]["observer_approval"] == TRACK_C_OBSERVER_PK
    assert manifest["signers"]["c07_sandbox_verifier"] == TRACK_C_VERIFIER_PK

    expected_gate_ids = {f"C-0{i}" for i in range(1, 8)}
    committed_gate_ids = {gid for gid, meta in manifest["gates"].items() if meta.get("committed_file")}
    assert committed_gate_ids == expected_gate_ids

    bundle = loads_strict_ijson((tc_dir / manifest["bound_bundle_file"]).read_text(encoding="utf-8"))
    assert blake3.blake3(canonicalize_jcs(bundle)).hexdigest() == manifest["bound_bundle_jcs_blake3"]

    cfg_raw = loads_strict_ijson((tc_dir / manifest["drill_config_file"]).read_text(encoding="utf-8"))
    assert blake3.blake3(canonicalize_jcs(cfg_raw)).hexdigest() == manifest["drill_config_jcs_blake3"]
    cfg = _load_drill_config(tc_dir / manifest["drill_config_file"])

    c07_can = loads_strict_ijson((tc_dir / "c07_task_receipts_canonical.json").read_text(encoding="utf-8"))
    assert blake3.blake3(canonicalize_jcs(c07_can)).hexdigest() == manifest["gates"]["C-07"]["canonical_task_receipts_jcs_blake3"]
    c07_pin_b3 = manifest["gates"]["C-07"]["canonical_task_receipts_pin_blake3"]
    assert c07_pin_b3 == compute_c07_task_receipts_blake3(_flatten_c07_task_receipts(c07_can)) == TRACK_C_C07_PIN_B3

    # 1. Full end-to-end offline verify_drill_receipts verification of all 7/7 gates (C-01..C-07) + C-07 24/24 receipts.
    vr_kwargs: dict[str, Any] = {
        "config": cfg,
        "trusted_drill_runner_pubkeys": {TRACK_C_RUNNER_PK},
        "authorized_observer_pubkeys": {TRACK_C_OBSERVER_PK},
        "schemas_dir": SCHEMAS_DIR,
        "expected_drill_run_nonce": TRACK_C_NONCE,
        "allow_historical_replay": True,
        "c07_task_receipts": c07_can,
        "trusted_verifier_pubkeys": {TRACK_C_VERIFIER_PK},
        "expected_c07_task_receipts_blake3": c07_pin_b3,
    }

    scorecard = verify_drill_receipts(bundle, **vr_kwargs)
    assert scorecard.passed is True, f"verify_drill_receipts failed: {scorecard.errors}"
    assert scorecard.gates == {f"C-0{i}": True for i in range(1, 8)}
    assert scorecard.errors == {}

    # Negative proof on full bundle: tampering any gate field breaks verify_drill_receipts.
    tampered_bundle = copy.deepcopy(bundle)
    tampered_bundle["C-03"]["bt_https_byte_identical"] = False
    bad_scorecard = verify_drill_receipts(tampered_bundle, **vr_kwargs)
    assert bad_scorecard.passed is False

    # 2. Verify all 7/7 committed gate receipts + cross-check JCS BLAKE3 against bundle and manifest.
    # Note: standalone bound_c01_receipt.json is the compact view omitting the embedded host_isolation_attestation
    # object (referenced by host_isolation_attestation_blake3); its gate_signature covers the full bundled C-01.
    c01_b3 = manifest["gates"]["C-01"]["bundled_jcs_blake3"]
    host_iso_b3 = manifest["host_isolation_attestations_jcs_blake3"]["clean_exit"]
    loaded_gates: dict[str, dict[str, Any]] = {}
    for gid in sorted(expected_gate_ids):
        entry = manifest["gates"][gid]
        rec = loads_strict_ijson((tc_dir / entry["committed_file"]).read_text(encoding="utf-8"))
        rec_b3 = blake3.blake3(canonicalize_jcs(rec)).hexdigest()
        if gid == "C-01":
            assert rec_b3 == entry["standalone_jcs_blake3"]
            assert blake3.blake3(canonicalize_jcs(bundle["C-01"])).hexdigest() == c01_b3
            ok, err = _verify_gate_signature("C-01", bundle["C-01"], {TRACK_C_RUNNER_PK})
            assert ok and err is None, f"C-01 bundle verification failed: {err}"
            assert rec == {k: v for k, v in bundle["C-01"].items() if k != "host_isolation_attestation"}
            assert blake3.blake3(canonicalize_jcs(bundle["C-01"]["host_isolation_attestation"])).hexdigest() == host_iso_b3
        else:
            ok, err = _verify_gate_signature(gid, rec, {TRACK_C_RUNNER_PK})
            assert ok and err is None, f"{gid} verification failed: {err}"
            assert rec_b3 == entry["bundled_jcs_blake3"]
            assert blake3.blake3(canonicalize_jcs(bundle[gid])).hexdigest() == entry["bundled_jcs_blake3"]
            assert rec["c01_attestation_blake3"] == c01_b3
        assert rec["rehearsal_mode"] is False
        assert rec["drill_run_nonce"] == TRACK_C_NONCE
        assert rec["host_isolation_attestation_blake3"] == host_iso_b3
        loaded_gates[gid] = rec

    tampered_c03 = copy.deepcopy(loaded_gates["C-03"])
    tampered_c03["bt_https_byte_identical"] = False
    ok_bad, _ = _verify_gate_signature("C-03", tampered_c03, {TRACK_C_RUNNER_PK})
    assert ok_bad is False

    # 3. Verify C-06 observer digest, pinned_commit bindings, and OperatorForkApproval signature + tampered-signature proof.
    c06 = loaded_gates["C-06"]
    assert c06["observer_host_isolation_attestation_blake3"] == manifest["host_isolation_attestations_jcs_blake3"]["observer"]
    assert c06["record_chain"]["new_checkpoint"]["code_commit_sha"] == manifest["pinned_commit"]
    assert c06["record_chain"]["new_release"]["code_commit_sha"] == manifest["pinned_commit"]

    obs_app = loads_strict_ijson((tc_dir / "c06_observer_approval.json").read_text(encoding="utf-8"))
    assert blake3.blake3(canonicalize_jcs(obs_app)).hexdigest() == manifest["gates"]["C-06"]["observer_approval_jcs_blake3"]
    assert obs_app["observer_pubkey"] == TRACK_C_OBSERVER_PK
    assert obs_app["observer_state_before"] == "PAUSED" and obs_app["observer_state_after"] == "FORKED"
    assert obs_app["explicit_operator_approval"] is True and obs_app["silent_paykit_transfer"] is False
    assert obs_app["synonym_relays_used"] is False
    unsigned_app = {k: v for k, v in obs_app.items() if k != "signature"}
    ed25519_verify_strict(
        z32_decode(TRACK_C_OBSERVER_PK, 32),
        decode_canonical_ed25519_sig(obs_app["signature"]["sig"]),
        OPERATOR_APPROVAL_SIG_DOMAIN + canonicalize_jcs(unsigned_app),
    )
    tampered_app = {**unsigned_app, "observer_state_after": "PAUSED"}
    with pytest.raises(CryptoContractError):
        ed25519_verify_strict(
            z32_decode(TRACK_C_OBSERVER_PK, 32),
            decode_canonical_ed25519_sig(obs_app["signature"]["sig"]),
            OPERATOR_APPROVAL_SIG_DOMAIN + canonicalize_jcs(tampered_app),
        )

    # 4. Verify 24/24 closed-world C-07 SandboxReceipt records verbatim + cross-check C-07 summary + multi_ctx + tampered proof.
    ctx4096, multi_ctx = c07_can["ctx_4096"], c07_can["multi_ctx"]
    assert len(ctx4096) == 20 and len(multi_ctx) == 4

    for rec in [*ctx4096, *multi_ctx]:
        verified = verify_sandbox_receipt(rec, trusted_verifier_pubkeys={TRACK_C_VERIFIER_PK})
        assert verified["verified_by_verifier"] is True and verified["cleanup_ok"] is True

    c07 = loaded_gates["C-07"]
    c07_summary = manifest["c07_summary"]
    assert len(ctx4096) == c07_summary["ctx_4096_tasks"] == 20
    assert len(multi_ctx) == c07_summary["multi_ctx_probes"] == 4
    assert len(ctx4096) + len(multi_ctx) == c07_summary["canonical_sandbox_receipts_verified"] == 24
    assert sum(1 for r in ctx4096 if r["passed"]) == c07["smoke_pass_count"] == c07_summary["clean_exit_pass_count"] == 10
    assert sum(1 for r in ctx4096 if r["passed"] and r["task_id"].startswith("pb-as-ts-")) == c07["ts_pubky_testnet_pass_count"] == c07_summary["ts_pass_count"] == 8
    assert sum(1 for r in ctx4096 if r["passed"] and r["task_id"].startswith("pb-as-rs-")) == c07["rust_pure_cpu_pass_count"] == c07_summary["rust_pass_count"] == 2
    assert c07["published_pass_count"] == c07_summary["published_pass_count"] == 9
    assert abs(c07["smoke_pass_delta"]) == c07_summary["abs_pass_delta"] == 1

    by_task = {r["task_id"]: r for r in ctx4096}
    exact_matches = 0
    for row in c07["per_task_summary_4096"]:
        rec = by_task[row["task_id"]]
        assert rec["passed"] == row["passed"]
        assert rec["candidate_patch_sha256"] == row["candidate_patch_sha256"]
        assert rec["assertions_run"] == row["assertions_run"]
        assert rec["candidate_exit_code"] == row["candidate_exit_code"]
        if row["passed"] == bool(row["published"]):
            exact_matches += 1
    assert exact_matches == c07_summary["exact_task_matches"] == 19

    # Cross-check multi-context probes against bound_c07_receipt.json.
    multi_by_key = {(r["task_id"], r["context_length"], r["passed"]) for r in multi_ctx}
    assert len(c07["multi_ctx_results"]) == 4
    for row in c07["multi_ctx_results"]:
        assert (row["task_id"], row["ctx"], row["passed"]) in multi_by_key

    tampered_sbx = copy.deepcopy(ctx4096[0])
    tampered_sbx["passed"] = not tampered_sbx["passed"]
    with pytest.raises(SandboxSecurityError):
        verify_sandbox_receipt(tampered_sbx, trusted_verifier_pubkeys={TRACK_C_VERIFIER_PK})
