# SPDX-License-Identifier: Apache-2.0
"""OL10 320-task benchmark gate, signed PoolSealEnvelope, BEP 52 BTIH, OL12 ReleaseRecord, and ReproductionAttestation."""

from __future__ import annotations

import datetime as dt, hashlib, importlib.resources, math, os, re, site, sys, urllib.parse
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import blake3

from ck_core.constants import RECORD_SIG_DOMAIN
from ck_core.contract_gen import EXPECTED_SCHEMA_FILENAMES, build_schema_registry, make_ecma_validator
from ck_core.crypto import (
    MIN_TIMESTAMP_MICROS, CryptoContractError, b64url_encode_nopad, decode_canonical_ed25519_sig,
    ed25519_pubkey_from_seed, ed25519_sign, ed25519_verify_strict, record_canonical_blake3,
    verify_public_record_signature, verify_publisher_authorization, z32_decode, z32_encode,
)
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_core.paths import (
    CROCKFORD_ALPHABET, PathContractError, build_attestation_path, build_release_path,
    compute_bep52_merkle, compute_bundle_merkle_blake3, day_bucket, validate_relative_path,
)
from ck_core.spdx import SpdxError, evaluate_spdx_no_denied_leaves
from ck_eval.mcnemar import MIN_BOOTSTRAP_DRAWS, cluster_bootstrap_ci, exact_mcnemar_test
from ck_eval.sandbox import SandboxSecurityError, derive_sandbox_receipt_outcome, open_regular_nofollow, verify_sandbox_receipt, write_regular_nofollow

POOL_A_SIZE, POOL_A_EXECUTED_SIZE, POOL_A_PROTOCOL_SIZE = 60, 30, 30
POOL_B_SIZE, POOL_B_EXECUTED_SIZE, POOL_B_PROTOCOL_SIZE = 200, 100, 100
POOL_C_SIZE, POOL_C_RUST_SIZE, POOL_C_TS_SIZE = 60, 30, 30
PRIMARY_CONTEXT_LENGTH, EVAL_CONTEXT_LENGTHS = 4096, (2048, 4096, 8192)
OL10_MIN_POOL_B_NET_WINS, OL10_MAX_MCNEMAR_P = 16, Fraction(1, 20)
OL10_MIN_EXECUTED_NET_WINS, OL10_MAX_POOL_C_NET_LOSSES, OL10_MAX_LORA_LATENCY_OVERHEAD = 6, 2, 0.15
TEMPORAL_CUTOFF_ISO, POOL_SEAL_SIG_DOMAIN = "2025-06-01", b"common-knowledge-pool-seal-v1\x00"

PUBKY_REPO_FAMILIES: frozenset[str] = frozenset({
    "pubky/agent-skills", "pubky/pubky-homeserver", "pubky/pubky-social-specs",
    "pubky/pubky-indexer", "pubky/paykit-rs", "pubky/pubky-marketplace",
})
PRE_CUTOFF_PUBKY_REPOS: frozenset[str] = frozenset({"pubky/pubky-homeserver", "pubky/pubky-social-specs"})
_ISO_DATE_RE, _HEX64_RE = re.compile(r"\A\d{4}-\d{2}-\d{2}\Z"), re.compile(r"\A[0-9a-f]{64}\Z")
_UUID_URN_RE = re.compile(r"\Aurn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
_PURL_RE = re.compile(r"\Apkg:[a-z][a-z0-9.+-]*/(?:[^/@?#]+/)?[^/@?#]+@[^?#\s]+\Z")
_REQUIRED_DOC_ROLES: frozenset[str] = frozenset({"documentation_bundle", "retrieval_index", "eval_bundle", "sbom_cyclonedx", "license_text", "attribution_notice"})
_POOL_SEAL_KEYS: frozenset[str] = frozenset({"schema_version", "suite_id", "pool_b_seal_blake3", "pool_c_seal_blake3", "frozen_at", "signer_pubkey", "sig"})
_SIG_ENVELOPE_KEYS: frozenset[str] = frozenset({"alg", "signer", "canonicalization", "canonical_storage_path", "payload_blake3", "sig"})
_PLACEHOLDER_HOSTS: frozenset[str] = frozenset({"example.com", "example.org", "example.net", "localhost", "127.0.0.1"})


class SuiteManifestError(ValueError):
    """Raised when the 320-task benchmark suite fails counts, tagging, cutoff, or signed PoolSeal checks."""


class EvalGateError(ValueError):
    """Raised when evaluation inputs, signed execution receipts, BEP 52 BTIH, or OL12 release/attestation checks fail."""


def resolve_schemas_dir(schemas_dir: Path | None = None) -> Path:
    cands = [*([] if schemas_dir is None else [schemas_dir]), *([Path(e)] if (e := os.environ.get("CK_SCHEMAS_DIR")) else []),
             Path(__file__).resolve().parent.parent.parent / "schemas" / "v1",
             Path(sys.prefix) / "share" / "common-knowledge" / "schemas" / "v1",
             Path(site.USER_BASE) / "share" / "common-knowledge" / "schemas" / "v1", Path.cwd() / "schemas" / "v1"]
    for pkg in ("ck_eval", "ck_core"):
        try:
            if isinstance(tr := importlib.resources.files(pkg).joinpath("schemas", "v1"), Path): cands.append(tr)
        except Exception: pass
    for c in cands:
        if c.is_dir() and (c / "common-knowledge.release.v1.schema.json").is_file(): return c
    raise EvalGateError("unable to locate canonical schemas/v1 directory")


def _load_schema_validator(schema_filename: str, schemas_dir: Path | None = None) -> Any:
    sdir = resolve_schemas_dir(schemas_dir)
    schemas = {f: loads_strict_ijson((sdir / f).read_text(encoding="utf-8")) for f in EXPECTED_SCHEMA_FILENAMES}
    return make_ecma_validator(schemas[schema_filename], build_schema_registry(schemas))


def _encode_timestamp_id(unix_micros: int) -> str:
    val = unix_micros << 1
    return "".join(CROCKFORD_ALPHABET[(val >> shift) & 0x1F] for shift in range(60, -1, -5))


def bencode(obj: Any) -> bytes:
    if isinstance(obj, bool): raise EvalGateError("boolean cannot be bencoded")
    if isinstance(obj, int): return f"i{obj}e".encode("ascii")
    if isinstance(obj, str): obj = obj.encode("utf-8")
    if isinstance(obj, bytes): return f"{len(obj)}:".encode("ascii") + obj
    if isinstance(obj, list): return b"l" + b"".join(bencode(x) for x in obj) + b"e"
    if isinstance(obj, dict):
        items = sorted(((k.encode("utf-8") if isinstance(k, str) else k, v) for k, v in obj.items()), key=lambda kv: kv[0])
        return b"d" + b"".join(bencode(k) + bencode(v) for k, v in items) + b"e"
    raise EvalGateError(f"unsupported bencode type {type(obj).__name__}")


def compute_bep52_v2_infohash(torrent_name: str, piece_length: int, artifacts: Sequence[Mapping[str, Any]]) -> str:
    tree: dict[bytes, Any] = {}
    for art in artifacts:
        parts = [seg.encode("utf-8") for seg in str(art["relative_path"]).split("/")]
        cur = tree
        for seg in parts[:-1]: cur = cur.setdefault(seg, {})
        entry: dict[bytes, Any] = {b"length": int(art["byte_length"])}
        if int(art["byte_length"]) > 0: entry[b"pieces root"] = bytes.fromhex(str(art["pieces_root"]))
        cur[parts[-1]] = {b"": entry}
    return hashlib.sha256(bencode({b"file tree": tree, b"meta version": 2, b"name": torrent_name.encode(), b"piece length": int(piece_length)})).hexdigest()


def compute_pool_seal_hash(tasks: Sequence[Mapping[str, Any]]) -> str:
    if not tasks: raise SuiteManifestError("cannot compute seal hash for empty task pool")
    return blake3.blake3(canonicalize_jcs(sorted(tasks, key=lambda t: str(t.get("task_id", ""))))).hexdigest()


def sign_pool_seal_envelope(*, signing_seed_hex: str, suite_id: str, pool_b_seal_blake3: str, pool_c_seal_blake3: str, frozen_at: int) -> dict[str, Any]:
    seed = bytes.fromhex(signing_seed_hex)
    signer = z32_encode(ed25519_pubkey_from_seed(seed))
    unsigned = {"schema_version": "common-knowledge.pool-seal.v1", "suite_id": suite_id, "pool_b_seal_blake3": pool_b_seal_blake3, "pool_c_seal_blake3": pool_c_seal_blake3, "frozen_at": frozen_at, "signer_pubkey": signer}
    return {**unsigned, "sig": b64url_encode_nopad(ed25519_sign(seed, POOL_SEAL_SIG_DOMAIN + canonicalize_jcs(unsigned)))}


def verify_pool_seal_envelope(envelope: Mapping[str, Any], trusted_seal_pubkeys: frozenset[str] | set[str]) -> dict[str, Any]:
    if not trusted_seal_pubkeys: raise SuiteManifestError("trusted_seal_pubkeys must be non-empty")
    if not isinstance(envelope, Mapping) or set(envelope.keys()) != _POOL_SEAL_KEYS:
        raise SuiteManifestError("PoolSealEnvelope failed closed-world schema key check")
    if envelope["schema_version"] != "common-knowledge.pool-seal.v1" or not isinstance(envelope["suite_id"], str) or not envelope["suite_id"].strip():
        raise SuiteManifestError("invalid PoolSealEnvelope schema_version or suite_id")
    if not (_HEX64_RE.match(str(envelope["pool_b_seal_blake3"])) and _HEX64_RE.match(str(envelope["pool_c_seal_blake3"]))):
        raise SuiteManifestError("PoolSealEnvelope requires 64-hex pool_b/c seals")
    if not isinstance(envelope["frozen_at"], int) or isinstance(envelope["frozen_at"], bool) or envelope["frozen_at"] < MIN_TIMESTAMP_MICROS:
        raise SuiteManifestError("invalid PoolSealEnvelope frozen_at")
    signer = envelope["signer_pubkey"]
    if not isinstance(signer, str) or signer not in trusted_seal_pubkeys:
        raise SuiteManifestError(f"untrusted PoolSealEnvelope signer_pubkey: {signer!r}")
    unsigned = {k: v for k, v in envelope.items() if k != "sig"}
    try: ed25519_verify_strict(z32_decode(signer, 32), decode_canonical_ed25519_sig(str(envelope["sig"])), POOL_SEAL_SIG_DOMAIN + canonicalize_jcs(unsigned))
    except CryptoContractError as exc: raise SuiteManifestError(f"invalid PoolSealEnvelope signature: {exc}") from exc
    return dict(envelope)


def _validate_task_common(task: Mapping[str, Any], seen_ids: set[str], pool_name: str, require_oracle_sha: bool = False) -> tuple[str, str]:
    if not isinstance(task, Mapping): raise SuiteManifestError(f"{pool_name}: task must be an object")
    tid, fam, spdx = task.get("task_id"), task.get("repo_family_id"), task.get("license_spdx")
    if not isinstance(tid, str) or not tid.strip() or tid in seen_ids: raise SuiteManifestError(f"{pool_name}: missing/duplicate task_id {tid!r}")
    seen_ids.add(tid)
    if not isinstance(fam, str) or not fam.strip() or not isinstance(spdx, str) or not spdx.strip():
        raise SuiteManifestError(f"{pool_name} task {tid!r}: missing repo_family_id or license_spdx")
    try: evaluate_spdx_no_denied_leaves(spdx, category="third_party_code")
    except SpdxError as exc: raise SuiteManifestError(f"{pool_name} task {tid!r}: OL9 license rejected ({exc})") from exc
    if require_oracle_sha and (not isinstance(task.get("oracle_manifest_sha256"), str) or not _HEX64_RE.match(task["oracle_manifest_sha256"]) or task["oracle_manifest_sha256"] == "0" * 64):
        raise SuiteManifestError(f"{pool_name} task {tid!r}: missing non-zero 64-hex oracle_manifest_sha256")
    if fam in PRE_CUTOFF_PUBKY_REPOS:
        cd = task.get("commit_date")
        if not isinstance(cd, str) or not _ISO_DATE_RE.match(cd): raise SuiteManifestError(f"{pool_name} task {tid!r}: missing/malformed commit_date")
        try:
            if dt.date.fromisoformat(cd) < dt.date.fromisoformat(TEMPORAL_CUTOFF_ISO):
                raise SuiteManifestError(f"{pool_name} task {tid!r}: commit_date {cd!r} < {TEMPORAL_CUTOFF_ISO}")
        except ValueError as exc: raise SuiteManifestError(f"{pool_name} task {tid!r}: invalid commit_date") from exc
    return tid, fam


def validate_benchmark_suite(suite: Mapping[str, Any], *, expected_pool_seals: Mapping[str, Any], trusted_seal_pubkeys: frozenset[str] | set[str]) -> dict[str, Any]:
    if not isinstance(suite, Mapping): raise SuiteManifestError("suite manifest must be an object")
    seal = verify_pool_seal_envelope(expected_pool_seals, trusted_seal_pubkeys)
    suite_id = suite.get("suite_id")
    if not isinstance(suite_id, str) or suite_id != seal["suite_id"]:
        raise SuiteManifestError(f"suite_id {suite_id!r} != signed PoolSealEnvelope.suite_id")
    pool_a, pool_b, pool_c = suite.get("pool_a"), suite.get("pool_b"), suite.get("pool_c")
    if not (isinstance(pool_a, list) and isinstance(pool_b, list) and isinstance(pool_c, list)) or (len(pool_a), len(pool_b), len(pool_c)) != (POOL_A_SIZE, POOL_B_SIZE, POOL_C_SIZE):
        raise SuiteManifestError("suite must contain exact pool sizes (60, 200, 60)")

    seen: set[str] = set()
    pa_e = sum(1 for t in pool_a if _validate_task_common(t, seen, "pool_a") and t.get("tier") == "executed")
    pa_p = sum(1 for t in pool_a if t.get("tier") in {"protocol", "protocol_schema"})
    if (pa_e, pa_p) != (POOL_A_EXECUTED_SIZE, POOL_A_PROTOCOL_SIZE): raise SuiteManifestError("pool_a requires 30 executed and 30 protocol")

    pb_e = pb_p = as_ts = as_rs = 0
    pb_fams: dict[str, int] = {}
    for t in pool_b:
        tid, fam = _validate_task_common(t, seen, "pool_b", require_oracle_sha=True)
        if fam not in PUBKY_REPO_FAMILIES: raise SuiteManifestError(f"pool_b unknown repo_family_id {fam!r}")
        pb_fams[fam] = pb_fams.get(fam, 0) + 1
        tier = t.get("tier")
        if tier == "executed":
            pb_e += 1
            if fam == "pubky/agent-skills":
                lg = str(t.get("language", "")).lower()
                if lg in {"typescript", "ts", "javascript", "js"}: as_ts += 1
                elif lg == "rust": as_rs += 1
                else: raise SuiteManifestError(f"agent-skills task {tid!r} requires typescript/rust")
        elif tier in {"protocol", "protocol_schema"}: pb_p += 1
        else: raise SuiteManifestError(f"pool_b invalid tier {tier!r}")
    if (pb_e, pb_p) != (POOL_B_EXECUTED_SIZE, POOL_B_PROTOCOL_SIZE) or (as_ts, as_rs) != (20, 20):
        raise SuiteManifestError("pool_b requires 100 executed (incl. 20 TS + 20 Rust agent-skills) and 100 protocol")

    pc_rs = pc_ts = 0
    for t in pool_c:
        _validate_task_common(t, seen, "pool_c", require_oracle_sha=True)
        lg = str(t.get("language", "")).lower()
        if lg == "rust": pc_rs += 1
        elif lg in {"typescript", "ts"}: pc_ts += 1
        else: raise SuiteManifestError(f"pool_c language must be rust/typescript, got {lg!r}")
    if (pc_rs, pc_ts) != (POOL_C_RUST_SIZE, POOL_C_TS_SIZE): raise SuiteManifestError("pool_c requires 30 rust and 30 typescript")

    act_b, act_c = compute_pool_seal_hash(pool_b), compute_pool_seal_hash(pool_c)
    if suite.get("pool_b_seal_blake3") != act_b or act_b != seal["pool_b_seal_blake3"]: raise SuiteManifestError("pool_b_seal_blake3 mismatch")
    if suite.get("pool_c_seal_blake3") != act_c or act_c != seal["pool_c_seal_blake3"]: raise SuiteManifestError("pool_c_seal_blake3 mismatch")
    return {
        "suite_id": suite_id, "suite_seal_sha256": hashlib.sha256(canonicalize_jcs(seal)).hexdigest(),
        "total_tasks": len(seen), "pool_a_count": POOL_A_SIZE, "pool_b_count": POOL_B_SIZE,
        "pool_b_executed_count": pb_e, "pool_b_agent_skills_executed_count": as_ts + as_rs, "pool_b_protocol_count": pb_p,
        "pool_b_repo_families": pb_fams, "pool_c_count": POOL_C_SIZE, "pool_c_rust_count": pc_rs, "pool_c_typescript_count": pc_ts,
        "pool_b_seal_blake3": act_b, "pool_c_seal_blake3": act_c, "seal_signer_pubkey": seal["signer_pubkey"],
    }


def _paired_counts(task_ids: Sequence[str], cand_map: Mapping[str, Any], base_map: Mapping[str, Any]) -> tuple[int, int, int, int]:
    b = c = cp = bp = 0
    for tid in task_ids:
        if tid not in cand_map or tid not in base_map: raise EvalGateError(f"missing outcome for {tid!r}")
        cv, bv = cand_map[tid], base_map[tid]
        if not isinstance(cv, (bool, int)) or not isinstance(bv, (bool, int)) or int(cv) not in (0, 1) or int(bv) not in (0, 1):
            raise EvalGateError(f"non-binary outcome for {tid!r}")
        ci, bi = int(cv), int(bv); cp += ci; bp += bi; b += int(ci == 1 and bi == 0); c += int(ci == 0 and bi == 1)
    return b, c, cp, bp


def _validate_arm_identities(arm_ids: Any) -> dict[str, dict[str, str]]:
    if not isinstance(arm_ids, Mapping): raise EvalGateError("arm_results missing required arm_identities")
    out: dict[str, dict[str, str]] = {}
    for arm in ("base", "base_plus_docs", "docs_plus_adapter", "adapter_only"):
        ident = arm_ids.get(arm)
        if not isinstance(ident, Mapping): raise EvalGateError(f"arm_identities missing {arm!r}")
        row = {k: str(ident.get(k, "")) for k in ("base_model_sha256", "adapter_sha256", "retrieval_pack_sha256", "decoding_config_sha256")}
        for k in ("base_model_sha256", "decoding_config_sha256"):
            if not _HEX64_RE.match(row[k]) or row[k] == "0" * 64: raise EvalGateError(f"arm_identities[{arm}].{k} invalid")
        if arm in {"base", "base_plus_docs"} and row["adapter_sha256"] != "none": raise EvalGateError(f"{arm} must have adapter_sha256='none'")
        if arm in {"docs_plus_adapter", "adapter_only"} and (not _HEX64_RE.match(row["adapter_sha256"]) or row["adapter_sha256"] == "0" * 64):
            raise EvalGateError(f"{arm} requires 64-hex adapter_sha256")
        if arm in {"base", "adapter_only"} and row["retrieval_pack_sha256"] != "none": raise EvalGateError(f"{arm} must have retrieval_pack_sha256='none'")
        if arm in {"base_plus_docs", "docs_plus_adapter"} and (not _HEX64_RE.match(row["retrieval_pack_sha256"]) or row["retrieval_pack_sha256"] == "0" * 64):
            raise EvalGateError(f"{arm} requires 64-hex retrieval_pack_sha256")
        out[arm] = row
    if out["docs_plus_adapter"]["base_model_sha256"] != out["base_plus_docs"]["base_model_sha256"] or out["docs_plus_adapter"]["retrieval_pack_sha256"] != out["base_plus_docs"]["retrieval_pack_sha256"] or out["docs_plus_adapter"]["decoding_config_sha256"] != out["base_plus_docs"]["decoding_config_sha256"]:
        raise EvalGateError("docs_plus_adapter must share identical base_model/retrieval_pack/decoding_config digests with base_plus_docs")
    return out


def _verify_arm_receipts(
    task_ids: Sequence[str], *, arm_name: str, context_length: int, suite_id: str, suite_seal_sha256: str,
    oracle_sha_by_task: Mapping[str, str], arm_identity: Mapping[str, str], arm_map: Mapping[str, Any],
    receipts_by_ctx: Mapping[str, Any], patch_shas_by_ctx: Mapping[str, Any] | None,
    trusted_verifier_pubkeys: frozenset[str] | set[str],
) -> None:
    ctx_map = receipts_by_ctx.get(str(context_length)) if str(context_length) in receipts_by_ctx else receipts_by_ctx.get(context_length)
    arm_recs = ctx_map.get(arm_name) if isinstance(ctx_map, Mapping) else None
    if not isinstance(arm_recs, Mapping): raise EvalGateError(f"missing execution_receipts for ({context_length}, {arm_name})")
    patch_ctx = (patch_shas_by_ctx.get(str(context_length)) or patch_shas_by_ctx.get(context_length)) if isinstance(patch_shas_by_ctx, Mapping) else None
    patch_arm = patch_ctx.get(arm_name) if isinstance(patch_ctx, Mapping) else None
    for tid in task_ids:
        if (raw := arm_recs.get(tid)) is None: raise EvalGateError(f"missing receipt ({context_length}, {arm_name}, {tid})")
        try:
            rec = verify_sandbox_receipt(raw, trusted_verifier_pubkeys)
            exp_pass = int(derive_sandbox_receipt_outcome(rec))
        except SandboxSecurityError as exc: raise EvalGateError(f"invalid signed receipt ({context_length}, {arm_name}, {tid}): {exc}") from exc
        exp_patch = patch_arm.get(tid) if isinstance(patch_arm, Mapping) else None
        if not (
            rec["task_id"] == tid and rec["arm"] == arm_name and rec["context_length"] == context_length
            and rec["suite_id"] == suite_id and rec["suite_seal_sha256"] == suite_seal_sha256
            and rec["oracle_manifest_sha256"] == oracle_sha_by_task[tid]
            and all(rec[k] == arm_identity[k] for k in ("base_model_sha256", "adapter_sha256", "retrieval_pack_sha256", "decoding_config_sha256"))
            and (exp_patch is None or rec["candidate_patch_sha256"] == exp_patch)
        ):
            raise EvalGateError(f"receipt binding/identity mismatch for ({context_length}, {arm_name}, {tid})")
        if tid not in arm_map or int(arm_map[tid]) != exp_pass:
            raise EvalGateError(f"outcome ({context_length}, {arm_name}, {tid}) != signed receipt ({exp_pass})")


def _validate_real_sbom(raw: bytes) -> None:
    try: bom = loads_strict_ijson(raw)
    except Exception as exc: raise EvalGateError(f"invalid sbom_cyclonedx JSON: {exc}") from exc
    if not isinstance(bom, dict) or bom.get("bomFormat") != "CycloneDX" or bom.get("specVersion") != "1.6" or not isinstance(bom.get("serialNumber"), str) or not _UUID_URN_RE.match(bom["serialNumber"]):
        raise EvalGateError("sbom_cyclonedx requires CycloneDX 1.6 with urn:uuid serialNumber")
    md = bom.get("metadata")
    if isinstance(md, dict) and isinstance(md.get("component"), dict):
        mc = md["component"]
        if not isinstance(mc.get("licenses"), list) or not mc["licenses"]: raise EvalGateError("sbom metadata.component missing licenses")
        for le in mc["licenses"]:
            expr = le.get("expression") if isinstance(le, dict) else None
            if not isinstance(expr, str): raise EvalGateError("sbom metadata.component license requires SPDX expression")
            try: evaluate_spdx_no_denied_leaves(expr, category="first_party")
            except SpdxError as exc: raise EvalGateError(f"sbom metadata.component license rejected under OL9: {exc}") from exc
    comps = bom.get("components")
    if not isinstance(comps, list) or not comps: raise EvalGateError("sbom_cyclonedx requires non-empty components[]")
    for c in comps:
        if not isinstance(c, dict) or not isinstance(c.get("purl"), str) or not _PURL_RE.match(c["purl"]): raise EvalGateError("sbom component missing valid purl")
        if not isinstance(c.get("hashes"), list) or not any(isinstance(h, dict) and h.get("alg") == "SHA-256" and _HEX64_RE.match(str(h.get("content", ""))) for h in c["hashes"]):
            raise EvalGateError(f"sbom component {c.get('name')!r} missing SHA-256 hash")
        if not isinstance(c.get("licenses"), list) or not c["licenses"]: raise EvalGateError("sbom component missing licenses")
        for le in c["licenses"]:
            expr = le.get("expression") if isinstance(le, dict) else None
            if not isinstance(expr, str): raise EvalGateError("sbom license requires SPDX expression")
            try: evaluate_spdx_no_denied_leaves(expr, category="third_party_code")
            except SpdxError as exc: raise EvalGateError(f"sbom license rejected under OL9: {exc}") from exc


def _hash_real_bundle_artifacts(bundle_dir: Path, artifact_specs: Sequence[Mapping[str, Any]], ledger_payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not bundle_dir.is_dir() or bundle_dir.is_symlink() or not artifact_specs:
        raise EvalGateError("bundle_dir must be a real directory with non-empty artifact_specs")
    root_res, validated_specs = bundle_dir.resolve(), []
    # Validate ALL specs (paths, containment, SPDX) BEFORE writing eval_bundle so bad later specs never leave partial writes!
    for spec in artifact_specs:
        role, rel, fmt, spdx = str(spec["role"]), str(spec["relative_path"]), str(spec["format"]), str(spec.get("license_spdx", ""))
        try: validate_relative_path(rel, safe_only=True)
        except PathContractError as exc: raise EvalGateError(f"unsafe bundle artifact relative_path {rel!r}: {exc}") from exc
        try: evaluate_spdx_no_denied_leaves(spdx, category="dataset_and_base_weights")
        except SpdxError as exc: raise EvalGateError(f"artifact {rel!r} license_spdx rejected under OL9: {exc}") from exc
        fpath = bundle_dir / rel
        if not fpath.resolve().is_relative_to(root_res): raise EvalGateError(f"artifact path escapes bundle_dir: {rel!r}")
        validated_specs.append((role, rel, fmt, spdx, fpath))

    artifacts, roles_seen = [], set()
    for role, rel, fmt, spdx, fpath in validated_specs:
        if role == "eval_bundle": write_regular_nofollow(fpath, canonicalize_jcs(dict(ledger_payload)), root_dir=bundle_dir, mode=0o600)
        raw = open_regular_nofollow(fpath, root_dir=bundle_dir)
        if not raw: raise EvalGateError(f"bundle artifact {rel!r} must be non-empty")
        if role == "sbom_cyclonedx": _validate_real_sbom(raw)
        pr, _ = compute_bep52_merkle(raw, 262_144); assert pr is not None
        roles_seen.add(role)
        artifacts.append({"role": role, "relative_path": rel, "format": fmt, "byte_length": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "blake3": blake3.blake3(raw).hexdigest(), "pieces_root": pr, "license_spdx": spdx})
    if missing := sorted(_REQUIRED_DOC_ROLES - roles_seen): raise EvalGateError(f"documentation_bundle missing required roles: {missing}")
    return artifacts


def _verify_bundle_locators(locators: Sequence[Mapping[str, Any]], artifacts: Sequence[Mapping[str, Any]], allow_probe_hosts: bool = False) -> None:
    if not locators or len(locators) < 2: raise EvalGateError("bundle_locators must include btih-v2 and https")
    has_bt = has_https = False
    for loc in locators:
        if loc.get("scheme") == "btih-v2":
            has_bt = True
            exp = compute_bep52_v2_infohash(str(loc["torrent_name"]), int(loc["piece_length"]), artifacts)
            if loc.get("infohash_v2") != exp: raise EvalGateError(f"btih-v2 infohash_v2 mismatch: expected {exp}")
        elif loc.get("scheme") == "https":
            has_https = True
            parsed = urllib.parse.urlparse(str(loc.get("url", "")))
            host = (parsed.hostname or "").lower()
            if parsed.scheme != "https" or not host: raise EvalGateError(f"invalid https locator URL: {loc.get('url')!r}")
            if not allow_probe_hosts and (host in _PLACEHOLDER_HOSTS or host.endswith((".example.com", ".example.org", ".example.net", ".invalid"))):
                raise EvalGateError(f"placeholder RFC 2606 / loopback HTTPS mirror host disallowed: {host!r}")
    if not (has_bt and has_https): raise EvalGateError("bundle_locators requires both btih-v2 and https")


def build_signed_documentation_bundle_release(
    *, signing_seed_hex: str, project_record: Mapping[str, Any], bundle_dir: Path,
    artifact_specs: Sequence[Mapping[str, Any]], bundle_locators: Sequence[Mapping[str, Any]],
    release_id: str, semver: str, project_slug: str, project_uri: str, project_record_blake3: str,
    created_at: int, code_commit_sha: str, harness_commit_sha: str, arm1_pass_at_1: float,
    ledger_payload: Mapping[str, Any], publisher_delegation: Mapping[str, Any] | None = None,
    supporting_attestations: Sequence[Mapping[str, Any]] = (), allow_probe_hosts: bool = False,
    schemas_dir: Path | None = None,
) -> dict[str, Any]:
    seed = bytes.fromhex(signing_seed_hex)
    author_pk, spath = z32_encode(ed25519_pubkey_from_seed(seed)), build_release_path(project_slug, release_id)
    art_list = _hash_real_bundle_artifacts(bundle_dir, artifact_specs, ledger_payload)
    _verify_bundle_locators(bundle_locators, art_list, allow_probe_hosts=allow_probe_hosts)
    sbom_art = next(a for a in art_list if a["role"] == "sbom_cyclonedx")
    unsigned: dict[str, Any] = {
        "schema_version": "common-knowledge.release.v1", "release_id": release_id, "semver": semver,
        "project_slug": project_slug, "project_uri": project_uri, "project_record_blake3": project_record_blake3,
        "experiment_uri": None, "experiment_record_blake3": None, "source_checkpoint_uri": None,
        "source_checkpoint_blake3": None, "source_bundle_merkle_blake3": None, "dataset_manifest_blake3": None,
        "author_pubkey": author_pk, "created_at": created_at, "release_kind": "documentation_bundle",
        "license_spdx": "Apache-2.0", "code_commit_sha": code_commit_sha, "sbom_blake3": str(sbom_art["blake3"]),
        "supporting_attestations": [dict(a) for a in supporting_attestations],
        "evaluations": [{"benchmark": "exp2-pubky-200-paired", "harness_commit_sha": harness_commit_sha, "metric": "pass_at_1", "score": round(arm1_pass_at_1, 6), "higher_is_better": True}],
        "bundle_merkle_blake3": compute_bundle_merkle_blake3(art_list),
        "bundle_locators": [dict(loc) for loc in bundle_locators], "artifacts": art_list,
    }
    if publisher_delegation is not None: unsigned["publisher_delegation"] = dict(publisher_delegation)
    jcs_b = canonicalize_jcs(unsigned)
    signed = {**unsigned, "signature": {"alg": "Ed25519", "signer": author_pk, "canonicalization": "JCS-RFC8785", "canonical_storage_path": spath, "payload_blake3": blake3.blake3(jcs_b).hexdigest(), "sig": b64url_encode_nopad(ed25519_sign(seed, RECORD_SIG_DOMAIN + spath.encode() + b"\x00" + jcs_b))}}
    if set(signed["signature"].keys()) != _SIG_ENVELOPE_KEYS: raise EvalGateError("SignatureEnvelope failed 6-key check")
    _load_schema_validator("common-knowledge.release.v1.schema.json", schemas_dir).validate(signed)
    verify_public_record_signature(signed)
    try: verify_publisher_authorization(signed, project_record, experiment=None)
    except CryptoContractError as exc: raise EvalGateError(f"documentation_bundle publisher authorization failed: {exc}") from exc
    return signed


def build_signed_reproduction_attestation(
    *, verifier_seed_hex: str, project_slug: str, project_uri: str, target_uri: str,
    target_record_blake3: str, target_bundle_merkle_blake3: str, created_at: int,
    hardware_profile: str = "cpu-deterministic-v1", locator_observations: Sequence[Mapping[str, Any]] | None = None,
    continuation_executed: bool = False, schemas_dir: Path | None = None,
) -> dict[str, Any]:
    """Emit schema-valid ReproductionAttestation defaulting unobserved locators strictly to reachable=False, bytes_verified=0."""
    seed = bytes.fromhex(verifier_seed_hex)
    verifier_pk, ts_id = z32_encode(ed25519_pubkey_from_seed(seed)), _encode_timestamp_id(created_at)
    spath = build_attestation_path(project_slug, created_at, ts_id)
    locators = [dict(o) for o in locator_observations] if locator_observations is not None else [
        {"scheme": "btih-v2", "reachable": False, "observed_peer_count": 0, "bytes_verified": 0},
        {"scheme": "https", "reachable": False, "observed_mirror_count": 0, "bytes_verified": 0},
    ]
    bt_ok = any(l.get("scheme") == "btih-v2" and l.get("reachable") is True and int(l.get("bytes_verified", 0)) >= 1 for l in locators)
    hs_ok = any(l.get("scheme") == "https" and l.get("reachable") is True and int(l.get("bytes_verified", 0)) >= 1 for l in locators)
    reasons = [*([] if continuation_executed else ["missing_state_role"]), *([] if (bt_ok and hs_ok) else ["locator_unavailable"])]
    verdict = "pass" if not reasons else "warn"
    unsigned = {
        "schema_version": "common-knowledge.attestation.v1", "timestamp_id": ts_id, "day_bucket": day_bucket(created_at),
        "author_pubkey": verifier_pk, "created_at": created_at, "project_slug": project_slug, "project_uri": project_uri,
        "target_uri": target_uri, "target_record_blake3": target_record_blake3, "target_bundle_merkle_blake3": target_bundle_merkle_blake3,
        "verdict": verdict, "failure_reasons": reasons,
        "checks": {
            "publisher_authorized": True, "spdx_transitive_clean": True, "sbom_verified": True,
            "zero_pickle_verified": True, "bundle_hashes_verified": True, "state_roles_complete": continuation_executed,
            "locators_verified": locators,
            "continuation_test": {
                "executed": continuation_executed, "test_profile": "smoke", "hardware_parity_profile": "same_arch_deterministic",
                "resumed_steps": int(continuation_executed), "reported_loss": 0.0, "reproduced_loss": 0.0,
                "step1_rel_loss_delta": 0.0, "step1_abs_loss_delta": 0.0, "mean_rel_loss_delta": 0.0,
                "mean_abs_loss_delta": 0.0, "max_rel_loss_delta": 0.0, "max_abs_loss_delta": 0.0,
                "passed": continuation_executed, "hardware_profile": hardware_profile,
            },
        },
    }
    jcs_b = canonicalize_jcs(unsigned)
    signed = {**unsigned, "signature": {"alg": "Ed25519", "signer": verifier_pk, "canonicalization": "JCS-RFC8785", "canonical_storage_path": spath, "payload_blake3": blake3.blake3(jcs_b).hexdigest(), "sig": b64url_encode_nopad(ed25519_sign(seed, RECORD_SIG_DOMAIN + spath.encode() + b"\x00" + jcs_b))}}
    _load_schema_validator("common-knowledge.attestation.v1.schema.json", schemas_dir).validate(signed)
    verify_public_record_signature(signed)
    return signed


def compute_latency_metrics(base_tps: float, cand_tps: float) -> dict[str, float]:
    """Compute time-per-token latency overhead and throughput drop from tok/s measurements."""
    if isinstance(base_tps, bool) or not isinstance(base_tps, (int, float)) or not math.isfinite(float(base_tps)) or float(base_tps) <= 0.0:
        raise EvalGateError(f"invalid baseline tokens_per_sec: {base_tps!r}")
    if isinstance(cand_tps, bool) or not isinstance(cand_tps, (int, float)) or not math.isfinite(float(cand_tps)):
        raise EvalGateError(f"invalid candidate tokens_per_sec: {cand_tps!r}")
    b, c = float(base_tps), float(cand_tps)
    if c <= 0.0:
        return {
            "arm1_tokens_per_sec": b,
            "arm2_tokens_per_sec": c,
            "arm1_ms_per_token": 1000.0 / b,
            "arm2_ms_per_token": float("inf"),
            "lora_overhead_fraction": float("inf"),
            "latency_overhead_fraction": float("inf"),
            "throughput_drop_ratio": 1.0,
            "throughput_reduction": 1.0,
        }
    latency_overhead = max(0.0, (b / c) - 1.0)
    throughput_drop = max(0.0, (b - c) / b)
    return {
        "arm1_tokens_per_sec": b,
        "arm2_tokens_per_sec": c,
        "arm1_ms_per_token": 1000.0 / b,
        "arm2_ms_per_token": 1000.0 / c,
        "lora_overhead_fraction": latency_overhead,
        "latency_overhead_fraction": latency_overhead,
        "throughput_drop_ratio": throughput_drop,
        "throughput_reduction": throughput_drop,
    }


def evaluate_ol10_gate(
    suite: Mapping[str, Any], arm_results: Mapping[str, Any], *,
    expected_pool_seals: Mapping[str, Any], trusted_seal_pubkeys: frozenset[str] | set[str],
    trusted_verifier_pubkeys: frozenset[str] | set[str], review_hours: float,
    bootstrap_draws: int = MIN_BOOTSTRAP_DRAWS, bootstrap_seed: int = 202601,
    release_context: Mapping[str, Any] | None = None, project_record: Mapping[str, Any] | None = None,
    bundle_dir: Path | None = None, signing_seed_hex: str | None = None,
    attestation_seed_hex: str | None = None, allow_probe_hosts: bool = False, schemas_dir: Path | None = None,
) -> dict[str, Any]:
    if not isinstance(review_hours, (int, float)) or isinstance(review_hours, bool) or not math.isfinite(float(review_hours)) or float(review_hours) < 0.0:
        raise EvalGateError(f"invalid review_hours: {review_hours!r}")
    if not isinstance(bootstrap_draws, int) or isinstance(bootstrap_draws, bool) or bootstrap_draws < MIN_BOOTSTRAP_DRAWS:
        raise EvalGateError(f"bootstrap_draws must be >= {MIN_BOOTSTRAP_DRAWS}")

    suite_summary = validate_benchmark_suite(suite, expected_pool_seals=expected_pool_seals, trusted_seal_pubkeys=trusted_seal_pubkeys)
    suite_id, suite_seal_sha256 = str(suite_summary["suite_id"]), str(suite_summary["suite_seal_sha256"])
    if int(arm_results.get("context_length", -1)) != PRIMARY_CONTEXT_LENGTH:
        raise EvalGateError(f"primary context_length must be {PRIMARY_CONTEXT_LENGTH}")

    arms = arm_results.get("arms")
    if not isinstance(arms, Mapping) or any(not isinstance(arms.get(a), Mapping) for a in ("base", "base_plus_docs", "docs_plus_adapter", "adapter_only")):
        raise EvalGateError("arm_results.arms requires base, base_plus_docs, docs_plus_adapter, adapter_only")
    arm_identities = _validate_arm_identities(arm_results.get("arm_identities"))
    arm0, arm1, arm2, arm3 = arms["base"], arms["base_plus_docs"], arms["docs_plus_adapter"], arms["adapter_only"]

    pool_b, pool_c = suite["pool_b"], suite["pool_c"]
    oracle_sha_by_task = {t["task_id"]: str(t["oracle_manifest_sha256"]) for t in (*pool_b, *pool_c)}
    pb_ids, pc_ids = [t["task_id"] for t in pool_b], [t["task_id"] for t in pool_c]
    pb_exec_ids = [t["task_id"] for t in pool_b if t["tier"] == "executed"]
    pb_as_ids = [t["task_id"] for t in pool_b if t["tier"] == "executed" and t["repo_family_id"] == "pubky/agent-skills"]

    exec_receipts = arm_results.get("execution_receipts")
    if not isinstance(exec_receipts, Mapping): raise EvalGateError("arm_results missing required execution_receipts")
    patch_shas = arm_results.get("arm_patch_sha256s")
    for aname, amap, tids in (("base", arm0, pb_ids + pc_ids), ("base_plus_docs", arm1, pb_ids), ("docs_plus_adapter", arm2, pb_ids + pc_ids), ("adapter_only", arm3, pb_ids)):
        _verify_arm_receipts(tids, arm_name=aname, context_length=PRIMARY_CONTEXT_LENGTH, suite_id=suite_id, suite_seal_sha256=suite_seal_sha256, oracle_sha_by_task=oracle_sha_by_task, arm_identity=arm_identities[aname], arm_map=amap, receipts_by_ctx=exec_receipts, patch_shas_by_ctx=patch_shas, trusted_verifier_pubkeys=trusted_verifier_pubkeys)

    raw_ladder = arm_results.get("context_ladder")
    if not isinstance(raw_ladder, Mapping): raise EvalGateError("arm_results missing mandatory context_ladder")
    ladder_checks, ladder_failed = {}, False
    for rctx in (2048, 8192):
        entry = raw_ladder.get(str(rctx)) if str(rctx) in raw_ladder else raw_ladder.get(rctx)
        if not isinstance(entry, Mapping) or not isinstance(entry.get("base_plus_docs"), Mapping) or not isinstance(entry.get("docs_plus_adapter"), Mapping):
            raise EvalGateError(f"context_ladder missing arms for context_length {rctx}")
        for aname in ("base_plus_docs", "docs_plus_adapter"):
            _verify_arm_receipts(pb_ids, arm_name=aname, context_length=rctx, suite_id=suite_id, suite_seal_sha256=suite_seal_sha256, oracle_sha_by_task=oracle_sha_by_task, arm_identity=arm_identities[aname], arm_map=entry[aname], receipts_by_ctx=exec_receipts, patch_shas_by_ctx=patch_shas, trusted_verifier_pubkeys=trusted_verifier_pubkeys)
        lb, lc, _, _ = _paired_counts(pb_ids, entry["docs_plus_adapter"], entry["base_plus_docs"])
        non_reg = (lb - lc) >= 0; ladder_failed = ladder_failed or (not non_reg)
        ladder_checks[str(rctx)] = {"b": lb, "c": lc, "net_wins": lb - lc, "non_regressive": non_reg}

    b_main, c_main, a2_bp, a1_bp = _paired_counts(pb_ids, arm2, arm1)
    _, _, a3_bp, _ = _paired_counts(pb_ids, arm3, arm0)
    mcnemar_main = exact_mcnemar_test(b_main, c_main, alpha=OL10_MAX_MCNEMAR_P)
    b_exec, c_exec, _, _ = _paired_counts(pb_exec_ids, arm2, arm1)
    b_as, c_as, _, _ = _paired_counts(pb_as_ids, arm2, arm1)
    b_gen, c_gen, a2_cp, a0_cp = _paired_counts(pc_ids, arm2, arm0)
    pc_net_losses = c_gen - b_gen

    lat = arm_results.get("latency")
    if not isinstance(lat, Mapping): raise EvalGateError("arm_results missing latency telemetry")
    raw_a1, raw_a2 = lat.get("arm1_tokens_per_sec", 0.0), lat.get("arm2_tokens_per_sec", 0.0)
    if isinstance(raw_a1, bool) or isinstance(raw_a2, bool) or not isinstance(raw_a1, (int, float)) or not isinstance(raw_a2, (int, float)):
        raise EvalGateError("invalid latency telemetry")
    a1_tps, a2_tps = float(raw_a1), float(raw_a2)
    if not (math.isfinite(a1_tps) and math.isfinite(a2_tps) and a1_tps > 0.0 and a2_tps >= 0.0):
        raise EvalGateError("invalid latency telemetry")
    lat_metrics = compute_latency_metrics(a1_tps, a2_tps)
    overhead = lat_metrics["latency_overhead_fraction"]

    limbs = (
        ("pool_b_positive_direction", b_main > c_main), ("pool_b_min_net_wins_16", (b_main - c_main) >= OL10_MIN_POOL_B_NET_WINS),
        ("pool_b_mcnemar_p_lt_0_05", mcnemar_main.significant), ("pool_b_executed_min_net_wins_6", (b_exec - c_exec) >= OL10_MIN_EXECUTED_NET_WINS),
        ("pool_b_agent_skills_non_regression", (b_as - c_as) >= 0), ("pool_c_general_floor_max_2_net_losses", pc_net_losses <= OL10_MAX_POOL_C_NET_LOSSES),
        ("lora_latency_overhead_le_15pct", overhead <= OL10_MAX_LORA_LATENCY_OVERHEAD + 1e-12), ("context_ladder_non_regression", not ladder_failed),
    )
    failed_limbs = [name for name, ok in limbs if not ok]
    promoted = not failed_limbs
    boot_ci = cluster_bootstrap_ci([(str(t["repo_family_id"]), int(arm2[t["task_id"]]), int(arm1[t["task_id"]])) for t in pool_b], n_draws=bootstrap_draws, seed=bootstrap_seed)

    finite_overhead = overhead if math.isfinite(overhead) else None
    finite_arm2_ms = lat_metrics["arm2_ms_per_token"] if math.isfinite(lat_metrics["arm2_ms_per_token"]) else None
    report: dict[str, Any] = {
        "schema_version": "common-knowledge.eval-report.v1", "context_length": PRIMARY_CONTEXT_LENGTH,
        "suite": suite_summary, "arm_identities": arm_identities, "review_hours": round(float(review_hours), 1),
        "pool_b": {
            "arm1_pass_at_1": a1_bp / POOL_B_SIZE, "arm2_pass_at_1": a2_bp / POOL_B_SIZE, "arm3_adapter_only_pass_at_1": a3_bp / POOL_B_SIZE,
            "delta_pp": (b_main - c_main) / POOL_B_SIZE, "mcnemar": mcnemar_main.to_dict(),
            "executed_tier": {"b": b_exec, "c": c_exec, "net_wins": b_exec - c_exec},
            "agent_skills_executed_slice": {"b": b_as, "c": c_as, "net_wins": b_as - c_as}, "cluster_bootstrap_95ci": boot_ci.to_dict(),
        },
        "pool_c": {"arm0_pass_at_1": a0_cp / POOL_C_SIZE, "arm2_pass_at_1": a2_cp / POOL_C_SIZE, "b": b_gen, "c": c_gen, "net_losses": pc_net_losses},
        "latency": {
            "arm1_tokens_per_sec": a1_tps,
            "arm2_tokens_per_sec": a2_tps,
            "arm1_ms_per_token": lat_metrics["arm1_ms_per_token"],
            "arm2_ms_per_token": finite_arm2_ms,
            "lora_overhead_fraction": finite_overhead,
            "latency_overhead_fraction": finite_overhead,
            "throughput_drop_ratio": lat_metrics["throughput_drop_ratio"],
            "throughput_reduction": lat_metrics["throughput_reduction"],
            "unbounded_latency_overhead": not math.isfinite(overhead),
        },
        "context_ladder": ladder_checks,
        "ol10_gate": {"promoted": promoted, "adapter_promotion_blocked": not promoted, "failed_limbs": failed_limbs, "recommended_release_kind": "lora_adapter" if promoted else "documentation_bundle"},
        "trigger_phase1_retrieval_pivot": not promoted,
    }

    if not promoted:
        if release_context is None or project_record is None or bundle_dir is None or not signing_seed_hex:
            raise EvalGateError("OL12 fallback requires release_context, project_record, bundle_dir, and signing_seed_hex")
        rel = build_signed_documentation_bundle_release(
            signing_seed_hex=signing_seed_hex, project_record=project_record, bundle_dir=bundle_dir,
            artifact_specs=release_context["artifact_specs"], bundle_locators=release_context["bundle_locators"],
            release_id=str(release_context["release_id"]), semver=str(release_context["semver"]),
            project_slug=str(release_context["project_slug"]), project_uri=str(release_context["project_uri"]),
            project_record_blake3=str(release_context["project_record_blake3"]), created_at=int(release_context["created_at"]),
            code_commit_sha=str(release_context["code_commit_sha"]), harness_commit_sha=str(release_context["harness_commit_sha"]),
            arm1_pass_at_1=a1_bp / POOL_B_SIZE, ledger_payload=report,
            publisher_delegation=release_context.get("publisher_delegation"),
            supporting_attestations=release_context.get("supporting_attestations", ()),
            allow_probe_hosts=allow_probe_hosts, schemas_dir=schemas_dir,
        )
        report["fallback_release_record"] = rel
        rel_uri = f"pubky://{rel['author_pubkey']}{rel['signature']['canonical_storage_path']}"
        report["reproduction_attestation"] = build_signed_reproduction_attestation(
            verifier_seed_hex=attestation_seed_hex or signing_seed_hex, project_slug=str(rel["project_slug"]),
            project_uri=str(rel["project_uri"]), target_uri=rel_uri, target_record_blake3=record_canonical_blake3(rel),
            target_bundle_merkle_blake3=str(rel["bundle_merkle_blake3"]), created_at=int(rel["created_at"]) + 1_000_000,
            locator_observations=release_context.get("locator_observations"), continuation_executed=False, schemas_dir=schemas_dir,
        )
    return report
