#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single machine-readable contract generator (ck-contract-gen) for Common Knowledge v1."""

from __future__ import annotations

import argparse, copy, json, re, shutil, subprocess, sys
from pathlib import Path
from typing import Any, Iterator, Sequence

from jsonschema import Draft202012Validator, ValidationError
from jsonschema.validators import extend as extend_validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from ck_core.constants import DATASET_AND_BASE_WEIGHTS_SPDX, FIRST_PARTY_SPDX, PUBLIC_DOMAIN_PROVENANCE, THIRD_PARTY_CODE_SPDX
from ck_core.jcs import loads_strict_ijson

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SPEC_REL, DEFAULT_SCHEMAS_REL, DEFAULT_VECTORS_REL = Path("docs/spec/common-knowledge-v1.md"), Path("schemas/v1"), Path("vectors/v1")
DEFAULT_SPEC_V1_1_REL, DEFAULT_SCHEMAS_V1_1_REL = Path("docs/spec/common-knowledge-v1.1.md"), Path("schemas/v1.1")

EXPECTED_SCHEMA_FILENAMES: tuple[str, ...] = (
    "common-knowledge.common.v1.schema.json", "common-knowledge.project.v1.schema.json",
    "common-knowledge.experiment.v1.schema.json", "common-knowledge.dataset.v1.schema.json",
    "common-knowledge.checkpoint.v1.schema.json", "common-knowledge.contribution.v1.schema.json",
    "common-knowledge.attestation.v1.schema.json", "common-knowledge.release.v1.schema.json",
    "common-knowledge.fork.v1.schema.json", "common-knowledge.metadata-torrent.v1.schema.json",
    "common-knowledge.priv.node_policy.v1.schema.json", "common-knowledge.priv.sponsor_allowances.v1.schema.json",
    "common-knowledge.priv.fsm_state.v1.schema.json",
)
EXPECTED_V1_1_SCHEMA_FILENAMES: tuple[str, ...] = (
    "common-knowledge.key-rotation.v1.1.schema.json",
    "common-knowledge.key-delegation.v1.1.schema.json",
)
FIXED_WIDTH_BOUNDS: dict[str, tuple[int, int]] = {
    "PubkyId": (52, 52), "TimestampId": (13, 13), "HashId": (26, 26), "SlugId": (1, 64),
    "StepBucket": (13, 13), "DayBucket": (9, 9), "DeviceId": (16, 64), "Hex64": (64, 64),
    "CommitSha40": (40, 40), "CanonicalEd25519Sig": (86, 86), "PaykitAppId": (26, 26),
}
TEST_SEEDS: dict[str, dict[str, str]] = {
    "coordinator": {"seed_hex": "11" * 32, "pubkey_z32": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"},
    "authorized_delegate": {"seed_hex": "22" * 32, "pubkey_z32": "wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay"},
    "volunteer_contributor": {"seed_hex": "33" * 32, "pubkey_z32": "n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y"},
    "independent_verifier": {"seed_hex": "44" * 32, "pubkey_z32": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry"},
    "fork_coordinator": {"seed_hex": "55" * 32, "pubkey_z32": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby"},
    "coordinator_paykit_app": {"seed_hex": "66" * 32, "pubkey_z32": "g14p1bbtk5fs5uam7cfn11pzksqjedjm3ps57dnuig3or68dw7dy", "pubkey_hex": "34b4d9043156cb6dcf0beb0a2949b7559c940d2bcb6dbe8c53a9b30278e3a746", "app_id_z32": "67bga5nc4uyqnhmzopjqwhaiho"},
    "fork_paykit_app": {"seed_hex": "77" * 32, "pubkey_z32": "3bj44dac4k5bumijfuzcj9kswjgsjgqiou881jm6ez87orh5cnuo", "pubkey_hex": "c853ad0f0cd2b619aea92ceec4fd56a24d6499d584ce79257e45cfd8139b60a7", "app_id_z32": "j1jhnkfes7ptm7a1q7om57qath"},
}


class ContractGenError(RuntimeError):
    """Raised when schema extraction, invariant verification, or parity check fails."""


def ecma262_pattern_to_python(pattern: str) -> str:
    """Translate ECMA-262 unescaped ^ and $ anchors outside [...] to Python \\A and \\Z (rejecting trailing \\n)."""
    out: list[str] = []
    in_class = False
    i, n = 0, len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\" and i + 1 < n:
            out.append(pattern[i : i + 2])
            i += 2
            continue
        if ch == "[" and not in_class:
            in_class = True
            out.append(ch)
        elif ch == "]" and in_class:
            in_class = False
            out.append(ch)
        elif ch == "^" and not in_class:
            out.append(r"\A")
        elif ch == "$" and not in_class:
            out.append(r"\Z")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _ecma_pattern_validator(validator: Any, pat: str, instance: Any, schema: Any) -> Iterator[ValidationError]:
    if not validator.is_type(instance, "string"):
        return
    if not re.search(ecma262_pattern_to_python(pat), instance):
        yield ValidationError(f"{instance!r} does not match ECMA-262 pattern {pat!r}")


EcmaDraft202012Validator = extend_validator(Draft202012Validator, {"pattern": _ecma_pattern_validator})


def make_ecma_validator(schema: dict[str, Any], registry: Registry[Any]) -> Any:
    """Construct a Draft 2020-12 validator with exact ECMA-262 $ end-of-string semantics."""
    return EcmaDraft202012Validator(schema, registry=registry)


def extract_json_blocks_strict(spec_path: Path) -> list[tuple[str, Any]]:
    text = spec_path.read_text(encoding="utf-8")
    heading, in_json, buf, blocks = "", False, [], []
    for line in text.splitlines():
        if not in_json and line.startswith("#"):
            heading = line.strip()
        if not in_json and line.strip() == "```json":
            in_json, buf = True, []
        elif in_json and line.strip() == "```":
            in_json = False
            blocks.append((heading, loads_strict_ijson("\n".join(buf))))
        elif in_json:
            buf.append(line)
    if in_json:
        raise ContractGenError(f"unclosed ```json block in {spec_path}")
    return blocks


def _collect_patterns(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        if isinstance(obj.get("pattern"), str):
            out.add(obj["pattern"])
        for v in obj.values():
            _collect_patterns(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_patterns(item, out)


def build_schema_registry(schemas: dict[str, dict[str, Any]]) -> Registry[Any]:
    return Registry().with_resources(
        [(s["$id"], Resource.from_contents(s, default_specification=DRAFT202012)) for s in schemas.values()]
    )


def _apply_fixed_width_bounds(common_schema: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(common_schema)
    defs = out["$defs"]
    for name, (min_len, max_len) in FIXED_WIDTH_BOUNDS.items():
        if name in defs:
            defs[name]["minLength"] = min_len
            defs[name]["maxLength"] = max_len
    return out


def verify_schema_invariants(schemas: dict[str, dict[str, Any]]) -> None:
    if tuple(schemas.keys()) != EXPECTED_SCHEMA_FILENAMES:
        raise ContractGenError(f"schema filename set mismatch: {tuple(schemas.keys())}")
    for fname, schema in schemas.items():
        Draft202012Validator.check_schema(schema)
        if schema.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
            raise ContractGenError(f"{fname}: must declare Draft 2020-12 $schema")

    common = schemas["common-knowledge.common.v1.schema.json"]
    cdefs = common["$defs"]
    if (
        tuple(cdefs["FirstPartyCodeAndWeightsSpdx"]["enum"]) != FIRST_PARTY_SPDX
        or tuple(cdefs["ThirdPartyCodeSpdx"]["enum"]) != THIRD_PARTY_CODE_SPDX
        or tuple(cdefs["DatasetAndBaseWeightsSpdx"]["enum"]) != DATASET_AND_BASE_WEIGHTS_SPDX
        or tuple(cdefs["PublicDomainProvenance"]["enum"]) != PUBLIC_DOMAIN_PROVENANCE
    ):
        raise ContractGenError("common schema permissive SPDX enums drifted from constants")

    ds_props = schemas["common-knowledge.dataset.v1.schema.json"]["properties"]
    if "selection_provenance" not in ds_props or "selection_report_file" not in ds_props:
        raise ContractGenError("DatasetManifest schema missing OL11 selection_provenance / selection_report_file")
    for sname, key in (("common-knowledge.checkpoint.v1.schema.json", "files"), ("common-knowledge.release.v1.schema.json", "artifacts")):
        if "selection_report" not in schemas[sname]["properties"][key]["items"]["properties"]["role"]["enum"]:
            raise ContractGenError(f"{sname} role enum missing 'selection_report'")

    dep_req = schemas["common-knowledge.release.v1.schema.json"].get("dependentRequired", {})
    lineage = {"parent_release_uri", "parent_release_blake3", "parent_artifact_sha256"}
    for field in lineage:
        if set(dep_req.get(field, [])) != (lineage - {field}):
            raise ContractGenError(f"ReleaseRecord dependentRequired mismatch for {field!r}")

    patterns: set[str] = set()
    for schema in schemas.values():
        _collect_patterns(schema, patterns)
    for pat in sorted(patterns):
        re.compile(ecma262_pattern_to_python(pat))
    if node_bin := shutil.which("node"):
        proc = subprocess.run(
            [node_bin, "-e", "for (const p of JSON.parse(require('fs').readFileSync(0,'utf8'))) new RegExp(p,'u');"],
            input=json.dumps(sorted(patterns)), capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            raise ContractGenError(f"ECMA-262 regex check failed: {proc.stderr.strip()}")

    # Verify trailing '\n' is rejected by EcmaDraft202012Validator on all key string $defs.
    reg = build_schema_registry(schemas)
    cid = common["$id"]
    samples = {
        "CommitSha40": "a" * 40,
        "Hex64": "b" * 64,
        "RelativePath": "model/weights.safetensors",
        "RelativeSafePath": "model/weights.safetensors",
        "CanonicalStoragePath": "/pub/common-knowledge/v1/projects/demo-run.json",
        "SlugId": "demo-run",
        "DatasetUrn": f"urn:common-knowledge:dataset:{TEST_SEEDS['coordinator']['pubkey_z32']}/demo/B0TPH2V3XMW4TXR3NW030MQHT8",
    }
    for def_name, valid_val in samples.items():
        v = make_ecma_validator({"$ref": f"{cid}#/$defs/{def_name}"}, reg)
        v.validate(valid_val)
        if v.is_valid(valid_val + "\n"):
            raise ContractGenError(f"$defs/{def_name} falsely accepted trailing newline")


def extract_contracts_and_vectors(spec_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    blocks = extract_json_blocks_strict(spec_path)
    schemas: dict[str, dict[str, Any]] = {}
    public_records, private_records = [], []
    metadata_torrent, bep52_vectors, adversarial_vectors = None, None, None

    for heading, obj in blocks:
        if isinstance(obj, dict) and "$schema" in obj and "$id" in obj:
            schemas[str(obj["$id"]).rsplit("/", 1)[-1]] = obj
        elif isinstance(obj, dict) and "schema_version" in obj:
            sv = str(obj["schema_version"])
            if sv == "common-knowledge.metadata-torrent.v1":
                metadata_torrent = obj
            elif sv.startswith("common-knowledge.priv."):
                private_records.append(obj)
            elif sv.startswith("common-knowledge."):
                public_records.append(obj)
        elif isinstance(obj, list) and "6.20" in heading:
            bep52_vectors = obj
        elif isinstance(obj, dict) and "non_bmp_utf16_jcs" in obj:
            adversarial_vectors = obj

    if "common-knowledge.common.v1.schema.json" in schemas:
        schemas["common-knowledge.common.v1.schema.json"] = _apply_fixed_width_bounds(
            schemas["common-knowledge.common.v1.schema.json"]
        )
    ordered = {f: schemas[f] for f in EXPECTED_SCHEMA_FILENAMES if f in schemas}
    verify_schema_invariants(ordered)

    if len(public_records) != 16 or metadata_torrent is None or len(private_records) != 3 or not bep52_vectors or len(bep52_vectors) != 7 or adversarial_vectors is None:
        raise ContractGenError("incomplete golden/BEP52/adversarial vectors in common-knowledge-v1.md")

    return ordered, {
        "schema_version": "common-knowledge.golden-vectors.v1",
        "test_seeds": TEST_SEEDS,
        "public_records": public_records,
        "metadata_torrent_descriptor": metadata_torrent,
        "private_records": private_records,
        "bep52_vectors": bep52_vectors,
        "adversarial_vectors": adversarial_vectors,
    }


def _fmt(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def generate_or_check(spec_path: Path, schemas_dir: Path, vectors_dir: Path, check_only: bool = False) -> tuple[int, int]:
    schemas, vectors_bundle = extract_contracts_and_vectors(spec_path)
    vectors_path = vectors_dir / "golden-vectors.v1.json"
    n_examples = len(vectors_bundle["public_records"]) + 1 + len(vectors_bundle["private_records"])

    if check_only:
        if sorted(p.name for p in schemas_dir.glob("*.schema.json")) != sorted(EXPECTED_SCHEMA_FILENAMES):
            raise ContractGenError("schemas/v1 file set mismatch")
        for fname, schema in schemas.items():
            on_disk = schemas_dir / fname
            if loads_strict_ijson(on_disk.read_text(encoding="utf-8")) != schema or on_disk.read_text(encoding="utf-8") != _fmt(schema):
                raise ContractGenError(f"schema drift detected in {on_disk}")
        if not vectors_path.exists() or loads_strict_ijson(vectors_path.read_text(encoding="utf-8")) != vectors_bundle or vectors_path.read_text(encoding="utf-8") != _fmt(vectors_bundle):
            raise ContractGenError(f"golden vectors drift detected in {vectors_path}")
        return len(schemas), n_examples

    schemas_dir.mkdir(parents=True, exist_ok=True)
    vectors_dir.mkdir(parents=True, exist_ok=True)
    for fname, schema in schemas.items():
        (schemas_dir / fname).write_text(_fmt(schema), encoding="utf-8")
    vectors_path.write_text(_fmt(vectors_bundle), encoding="utf-8")
    return len(schemas), n_examples


def generate_or_check_v1_1(spec_v1_1_path: Path, schemas_v1_1_dir: Path, v1_schemas_dir: Path, check_only: bool = False) -> int:
    v1 = {f: loads_strict_ijson((v1_schemas_dir / f).read_text(encoding="utf-8")) for f in EXPECTED_SCHEMA_FILENAMES}
    schemas: dict[str, dict[str, Any]] = {}
    for _, obj in extract_json_blocks_strict(spec_v1_1_path):
        if isinstance(obj, dict) and obj.get("$schema") == "https://json-schema.org/draft/2020-12/schema":
            fn = str(obj.get("$id", "")).rsplit("/", 1)[-1]
            if fn in schemas: raise ContractGenError(f"duplicate v1.1 schema $id: {fn}")
            schemas[fn] = obj
    if tuple(schemas.keys()) != EXPECTED_V1_1_SCHEMA_FILENAMES: raise ContractGenError(f"v1.1 schema set mismatch: {tuple(schemas.keys())}")
    reg, patterns = build_schema_registry({**v1, **schemas}), set()
    for sc in schemas.values():
        Draft202012Validator.check_schema(sc); make_ecma_validator(sc, reg); _collect_patterns(sc, patterns)
    for pat in sorted(patterns): re.compile(ecma262_pattern_to_python(pat))
    if node_bin := shutil.which("node"):
        proc = subprocess.run([node_bin, "-e", "for (const p of JSON.parse(require('fs').readFileSync(0,'utf8'))) new RegExp(p,'u');"], input=json.dumps(sorted(patterns)), capture_output=True, text=True, check=False)
        if proc.returncode != 0: raise ContractGenError(f"ECMA-262 v1.1 regex check failed: {proc.stderr.strip()}")
    if check_only:
        if not schemas_v1_1_dir.exists() or sorted(p.name for p in schemas_v1_1_dir.glob("*.schema.json")) != sorted(EXPECTED_V1_1_SCHEMA_FILENAMES): raise ContractGenError("schemas/v1.1 file set mismatch")
        for fn, sc in schemas.items():
            if (schemas_v1_1_dir / fn).read_text(encoding="utf-8") != _fmt(sc): raise ContractGenError(f"v1.1 schema drift in {fn}")
        return len(schemas)
    schemas_v1_1_dir.mkdir(parents=True, exist_ok=True)
    for fn, sc in schemas.items(): (schemas_v1_1_dir / fn).write_text(_fmt(sc), encoding="utf-8")
    return len(schemas)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ck-contract-gen", description="Emit or verify Common Knowledge v1 and v1.1 schemas and golden vectors")
    p.add_argument("--spec", default=str(DEFAULT_REPO_ROOT / DEFAULT_SPEC_REL))
    p.add_argument("--schemas-dir", default=str(DEFAULT_REPO_ROOT / DEFAULT_SCHEMAS_REL))
    p.add_argument("--vectors-dir", default=str(DEFAULT_REPO_ROOT / DEFAULT_VECTORS_REL))
    p.add_argument("--spec-v1-1", default=str(DEFAULT_REPO_ROOT / DEFAULT_SPEC_V1_1_REL))
    p.add_argument("--schemas-v1-1-dir", default=str(DEFAULT_REPO_ROOT / DEFAULT_SCHEMAS_V1_1_REL))
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv)
    try:
        ns, ne = generate_or_check(Path(a.spec).resolve(), Path(a.schemas_dir).resolve(), Path(a.vectors_dir).resolve(), check_only=a.check)
        spec_v1_1 = Path(a.spec_v1_1).resolve()
        if not spec_v1_1.exists():
            raise ContractGenError(f"missing required v1.1 specification: {spec_v1_1}")
        ns11 = generate_or_check_v1_1(spec_v1_1, Path(a.schemas_v1_1_dir).resolve(), Path(a.schemas_dir).resolve(), check_only=a.check)
    except ContractGenError as exc:
        print(f"CONTRACT-GEN FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"CONTRACT-GEN {'VERIFIED' if a.check else 'GENERATED'}: {ns} v1 + {ns11} v1.1 Draft 2020-12 schemas and {ne} golden examples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
