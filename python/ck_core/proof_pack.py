# SPDX-License-Identifier: Apache-2.0
"""Offline single-artifact `ck verify` and generalized `ck proof pack` (build/verify) engine."""
from __future__ import annotations
import errno, hashlib, json, os, secrets, stat
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence
import blake3
from jsonschema import ValidationError
from ck_core.constants import BANNED_ARTIFACT_EXTENSIONS as _BAN, COMPACT_RECORD_MAX_BYTES as _CMAX, MANIFEST_RECORD_MAX_BYTES as _MMAX, PUBLIC_DOMAIN_SPDX as _PD
from ck_core.contract_gen import DEFAULT_REPO_ROOT as _ROOT, DEFAULT_SCHEMAS_REL as _S1, DEFAULT_SCHEMAS_V1_1_REL as _S11, EXPECTED_SCHEMA_FILENAMES as _F1, EXPECTED_V1_1_SCHEMA_FILENAMES as _F11, build_schema_registry as _mk_reg, make_ecma_validator as _mk_val
from ck_core.crypto import CryptoContractError, record_canonical_blake3 as _b3, verify_mirror_challenge_proof as _vmir, verify_public_record_signature as _vsig, verify_publisher_authorization as _vauth
from ck_core.jcs import JsonContractError, canonicalize_jcs as _cjcs, loads_strict_ijson as _lj
from ck_core.key_lifecycle import KeyAuthorityGraph, KeyLifecycleError, build_key_authority_graph as _bgraph, verify_dataset_role_profile as _vrole, verify_key_delegation_record as _vdel, verify_key_rotation_record as _vrot
from ck_core.paths import PathContractError, compute_bundle_merkle_blake3 as _merkle, compute_dataset_id as _dsid, compute_dataset_urn as _dsurn, validate_relative_path as _vrel
from ck_core.spdx import SpdxError, evaluate_spdx_no_denied_leaves as _espdx_strict
from ck_core.validators import ArtifactValidationError, reject_banned_magic_and_polyglots as _rmagic, validate_gguf_bytes as _vgguf, validate_safetensors_bytes as _vst, validate_tok16_bytes as _vtok
DEFAULT_MAX_VERIFY_BYTES, DEFAULT_MAX_BUNDLE_BYTES, _SVP, _SVE, _SVD, _SVC, _SVK, _SVA, _SVR, _SVF, _SVKR, _SVKD = (128 * 1024 * 1024, 16 * 1024 * 1024, *(f"common-knowledge.{x}" for x in ("project.v1", "experiment.v1", "dataset.v1", "checkpoint.v1", "contribution.v1", "attestation.v1", "release.v1", "fork.v1", "key-rotation.v1.1", "key-delegation.v1.1")))
_MSV, _TGS, _ATTR, _SYS, _PF, _PK, _TRAINED = frozenset({_SVD, _SVC, _SVR}), (_SVC, _SVR), frozenset({"CC-BY-3.0", "CC-BY-4.0", "ODC-By-1.0"}), frozenset({Path("/tmp"), Path("/var"), Path("/etc")}), frozenset({"records_bundle.jsonl", "proof_pack_manifest.json"}), frozenset({"schema_version", "record_count", "records_bundle_sha256", "records_bundle_blake3", "verification_order", "target_records", "artifact_digests", "key_lifecycle_summary"}), frozenset({"base_model", "fine_tuned_model", "lora_adapter", "quantized_gguf"})
_REFS, _PINS = ("project_uri", "experiment_uri", "genesis_checkpoint_uri", "parent_checkpoint_uri", "source_checkpoint_uri", "parent_release_uri", "parent_fork_uri", "target_uri", "parent_project_uri", "parent_experiment_uri", "new_project_uri", "new_experiment_uri", "new_checkpoint_uri"), (("project_uri", "project_record_blake3"), ("experiment_uri", "experiment_record_blake3"), ("genesis_checkpoint_uri", "genesis_checkpoint_blake3"), ("parent_fork_uri", "parent_fork_blake3"), ("parent_project_uri", "parent_project_blake3"), ("parent_experiment_uri", "parent_experiment_blake3"), ("parent_checkpoint_uri", "parent_checkpoint_blake3"), ("parent_checkpoint_uri", "parent_bundle_merkle_blake3"), ("source_checkpoint_uri", "source_checkpoint_blake3"), ("source_checkpoint_uri", "source_bundle_merkle_blake3"), ("parent_release_uri", "parent_release_blake3"), ("new_project_uri", "new_project_blake3"), ("new_experiment_uri", "new_experiment_blake3"), ("new_checkpoint_uri", "new_checkpoint_blake3"), ("target_uri", "target_record_blake3"), ("target_uri", "target_bundle_merkle_blake3"))
_NF = getattr(os, "O_NOFOLLOW", 0); _DF, _RF = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _NF, os.O_RDONLY | _NF | getattr(os, "O_NONBLOCK", 0)
_uri, _gsum, _oserr, _ceil, _no_sym = (lambda r: f"pubky://{r['author_pubkey']}{r['signature']['canonical_storage_path']}"), (lambda g: {"rotations": len(g.successor_of), "revoked_keys": len(g.revoked_from_key), "delegations": len(g.delegations_by_id), "revoked_delegations": len(g.revoked_delegations)}), (lambda e, l: VerifyValidationError(f"symlink disallowed: {l}") if e.errno in {errno.ELOOP, errno.EMLINK} else VerifyRuntimeError(f"IO error {l}: {e}")), (lambda r, n: _req(n <= (_MMAX if r.get("schema_version") in _MSV else _CMAX), "JSON record exceeds byte ceiling")), (lambda p: [_req(not _osc(str(a), a.is_symlink), f"symlink ancestor: {a}") for a in (p, *p.parents) if a not in _SYS])
class VerifyValidationError(ValueError): pass
class VerifyRuntimeError(OSError): pass
def _req(c: bool, m: str) -> None:
    if not c: raise VerifyValidationError(m)
def _dbw(lic: str, pd: str | None = None) -> None:
    try: _espdx_strict(lic, category="dataset_and_base_weights", public_domain_provenance=pd)
    except SpdxError:
        if pd is not None: raise
        _espdx_strict(lic, category="dataset_and_base_weights", public_domain_provenance="us_gov_work")
def _osc(l: str, fn: Any, *a: Any, **kw: Any) -> Any:
    try: return fn(*a, **kw)
    except OSError as e: raise _oserr(e, l) from e
def _open_chain(root: Path, parts: Sequence[str], *, create: bool = False) -> int:
    _no_sym(root); fd = _osc(str(root), os.open, root, _DF)
    try:
        for seg in parts:
            _req(bool(seg) and seg not in {".", ".."}, f"bad segment: {seg!r}")
            if create:
                try: os.mkdir(seg, 0o755, dir_fd=fd)
                except FileExistsError: pass
                except OSError as e: raise _oserr(e, seg) from e
            nxt = _osc(seg, os.open, seg, _DF, dir_fd=fd); os.close(fd); fd = nxt
        return fd
    except Exception: os.close(fd); raise
def _dir_leaf(path: Path, root_dir: Path | None, create: bool) -> tuple[int, str]:
    _no_sym(path)
    if root_dir is not None:
        try: rel = path.relative_to(root_dir)
        except ValueError as e: raise VerifyValidationError(f"escapes root: {path}") from e
        _req(bool(rel.parts), f"bad target: {path}"); return _open_chain(root_dir, rel.parts[:-1], create=create), rel.parts[-1]
    anc = path.parent
    while create and anc != anc.parent and not anc.exists(): anc = anc.parent
    return _open_chain(anc, path.parent.relative_to(anc).parts, create=create), path.name
def read_regular_nofollow_bounded(path: Path, *, root_dir: Path | None = None, max_bytes: int = DEFAULT_MAX_VERIFY_BYTES) -> bytes:
    dfd, leaf = _dir_leaf(path, root_dir, False)
    try: fd = _osc(str(path), os.open, leaf, _RF, dir_fd=dfd)
    finally: os.close(dfd)
    try:
        st = _osc(str(path), os.fstat, fd); _req(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size <= max_bytes, f"bad/oversized file: {path}"); out, tot = bytearray(), 0
        while (ch := _osc(str(path), os.read, fd, 65536)): tot += len(ch); _req(tot <= max_bytes, f"oversized: {path}"); out += ch
        return bytes(out)
    finally: os.close(fd)
def write_regular_nofollow(path: Path, data: bytes, *, root_dir: Path | None = None) -> None:
    dfd, leaf = _dir_leaf(path, root_dir, True); tmp = f".ck-tmp-{os.getpid()}-{secrets.token_hex(8)}"
    try:
        try: st = os.lstat(leaf, dir_fd=dfd); _req(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, f"bad target: {path}")
        except FileNotFoundError: pass
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NF, 0o644, dir_fd=dfd)
        try:
            mv = memoryview(data)
            while mv: mv = mv[os.write(fd, mv):]
            os.fsync(fd)
        finally: os.close(fd)
        os.replace(tmp, leaf, src_dir_fd=dfd, dst_dir_fd=dfd)
    except OSError as e:
        try: os.unlink(tmp, dir_fd=dfd)
        except OSError: pass
        raise _oserr(e, str(path)) from e
    finally: os.close(dfd)
def _scan_dir(root: Path, *, exact: frozenset[str] | None = None) -> None:
    def _w(dfd: int, pref: str) -> None:
        for nm in _osc(pref or str(root), os.listdir, dfd):
            rel = f"{pref}/{nm}" if pref else nm; st = _osc(rel, os.lstat, nm, dir_fd=dfd); _req(not stat.S_ISLNK(st.st_mode), f"symlink: {rel}")
            if stat.S_ISDIR(st.st_mode):
                _req(exact is None, f"extra dir: {rel}"); cfd = _osc(rel, os.open, nm, _DF, dir_fd=dfd)
                try: _w(cfd, rel)
                finally: os.close(cfd)
            else: _req(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and not any(nm.lower().endswith(e) for e in _BAN) and (exact is None or rel in exact), f"bad file: {rel}")
    rfd = _open_chain(root, ())
    try: _w(rfd, "")
    finally: os.close(rfd)
@lru_cache(maxsize=4)
def _load_schemas(rs: str) -> tuple[dict[str, dict[str, Any]], Any]: r = Path(rs); docs = {fn: json.loads((r / sub / fn).read_text(encoding="utf-8")) for sub, fns in ((_S1, _F1), (_S11, _F11)) for fn in fns if (r / sub / fn).exists()}; return docs, _mk_reg(docs)
def validate_record_schema_any(record: Mapping[str, Any], *, schemas_root: Path | None = None) -> None:
    sv, (sc, reg) = record.get("schema_version"), _load_schemas(str((schemas_root or _ROOT).resolve())); fn = f"{sv}.schema.json" if isinstance(sv, str) else ""; _req(fn in sc, f"unknown schema {sv!r}")
    try: _mk_val(sc[fn], reg).validate(record)
    except ValidationError as e: raise VerifyValidationError(f"schema {sv}: {e.message}") from e
def validate_record_spdx_any(r: Mapping[str, Any]) -> None:
    sv = r.get("schema_version")
    try:
        if sv in {_SVKR, _SVKD, _SVA}: return
        if sv == _SVP: pol = r["license_policy"]; _espdx_strict(r["code_repository"]["first_party_license_spdx"], category="first_party"); _espdx_strict(pol["first_party_code_and_weights_spdx"], category="first_party"); [_espdx_strict(x, category="third_party_code") for x in pol["third_party_code_spdx"]]; [_dbw(x) for x in pol["dataset_and_base_weights_spdx"]]
        elif sv == _SVE: _espdx_strict(r["license_spdx"], category="first_party"); _espdx_strict(r["code_pin"]["first_party_license_spdx"], category="first_party"); _dbw(r["model_architecture"]["base_model_license_spdx"])
        elif sv == _SVD:
            _dbw(r["aggregate_license_spdx"]); _dbw(r["tokenizer"]["license_spdx"])
            for sh in r["shards"]:
                pv = sh["provenance"]; pd, ex, lvs = pv.get("public_domain_provenance"), pv.get("license_expression"), pv.get("license_spdx_leaves")
                if ex is not None or lvs is not None: _req(isinstance(ex, str) and isinstance(lvs, list) and lvs == sorted(set(lvs)) and pv["license_spdx"] in lvs and ex == " AND ".join(lvs), "bad conjunctive shard"); _, ps = _espdx_strict(ex, category="dataset_and_base_weights", public_domain_provenance=pd); _req(ps == frozenset(lvs) and (not (ps & _ATTR) or (isinstance(pv.get("attribution_file_path"), str) and isinstance(pv.get("copyright_notice"), str))) and (not (ps & _PD) or pd is not None), "bad shard notice")
                else: _espdx_strict(pv["license_spdx"], category="dataset_and_base_weights", public_domain_provenance=pd)
        elif sv in _TGS: _espdx_strict(r["license_spdx"], category="first_party"); [_dbw(e["license_spdx"]) for e in r["files" if sv == _SVC else "artifacts"]]
        elif sv in {_SVK, _SVF}: _espdx_strict(r["license_spdx"], category="first_party")
        else: raise VerifyValidationError(f"unsupported schema {sv!r}")
    except (SpdxError, KeyError, TypeError) as e: raise VerifyValidationError(f"SPDX policy: {e}") from e
def verify_single_record_object(record: Mapping[str, Any], *, expected_pubkey: str | None = None, expected_storage_path: str | None = None, now_unix_us: int | None = None, authority_graph: KeyAuthorityGraph | None = None, schemas_root: Path | None = None) -> dict[str, Any]:
    _req(isinstance(record, Mapping), "record must be JSON object")
    try:
        validate_record_schema_any(record, schemas_root=schemas_root); sv, sp, au = str(record["schema_version"]), str(record["signature"]["canonical_storage_path"]), str(record["author_pubkey"]); _req(expected_storage_path is None or sp == expected_storage_path, "path mismatch"); u = f"pubky://{au}{sp}"
        rb3 = (_vrot if sv == _SVKR else _vdel if sv == _SVKD else _vsig)(record, fetched_uri=u, now_unix_us=now_unix_us); validate_record_spdx_any(record)
        if sv == _SVD: m = _merkle(record["shards"]); did = _dsid(au, record["project_slug"], m); _req(record["shards_merkle_blake3"] == m and record["dataset_id"] == did and record["dataset_urn"] == _dsurn(au, record["project_slug"], did), "DatasetManifest id mismatch"); _vrole(record)
        elif sv in _TGS: _req(_merkle(record["files" if sv == _SVC else "artifacts"]) == record["bundle_merkle_blake3"], "bundle_merkle_blake3 mismatch")
        elif sv == _SVK and record.get("kind") == "mirror_receipt": _vmir(record)
        if authority_graph is not None: res = authority_graph.resolve_record_authority(record, expected_principal=expected_pubkey); auth = {"mode": res.mode, "principal_pubkey": res.principal_pubkey, "signer_pubkey": res.signer_pubkey, "delegation_id": res.delegation_id, "rotation_seq": res.rotation_seq}
        else: _req(expected_pubkey is None or au == expected_pubkey, "author_pubkey mismatch"); auth = None
    except (CryptoContractError, KeyLifecycleError, PathContractError, JsonContractError, ArtifactValidationError) as e: raise VerifyValidationError(str(e)) from e
    return {"target_kind": "record", "schema_version": sv, "uri": u, "author_pubkey": au, "canonical_storage_path": sp, "record_blake3": rb3, "authority": auth}
def load_trust_bundle(path: Path, *, now_unix_us: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str], set[str]]:
    rots, dels, rec, anc = [], [], {}, set()
    try:
        text = read_regular_nofollow_bounded(path, max_bytes=DEFAULT_MAX_BUNDLE_BYTES).decode("utf-8", errors="strict").strip()
        for p in (() if not text else [_lj(ln, reject_unsafe_ints=True) for ln in text.splitlines() if ln.strip()] if path.suffix.lower() == ".jsonl" else [_lj(text, reject_unsafe_ints=True)]):
            items = p if isinstance(p, list) else [p] if (isinstance(p, dict) and p.get("schema_version") in {_SVKR, _SVKD}) else ([it for k in ("records", "rotations", "delegations") for it in p.get(k, ())] if isinstance(p, dict) else None); _req(items is not None, "invalid trust bundle")
            if isinstance(p, dict): rec.update({str(k): str(v) for k, v in p["recovery_keys"].items()}) if isinstance(p.get("recovery_keys"), dict) else None; anc.update(str(x) for x in p["pre_compromise_anchors"]) if isinstance(p.get("pre_compromise_anchors"), list) else None
            for it in items: sv = it.get("schema_version") if isinstance(it, dict) else None; _req(sv in {_SVKR, _SVKD}, f"bad trust entry: {sv!r}"); (rots if sv == _SVKR else dels).append(it)
    except (UnicodeDecodeError, JsonContractError) as e: raise VerifyValidationError(f"trust bundle: {e}") from e
    return rots, dels, rec, anc
def _verify_binary(path: Path, raw: bytes, vocab_size: int = 65_536) -> dict[str, Any]:
    low = path.name.lower(); _req(not any(low.endswith(e) for e in _BAN), f"banned ext: {path.name}")
    try: _rmagic(raw); kind, ex = ("safetensors", {"tensor_count": _vst(raw)["tensor_count"]}) if low.endswith(".safetensors") else ("gguf", {"version": (m := _vgguf(raw))["version"], "tensor_count": m["tensor_count"]}) if low.endswith(".gguf") else ("tok16", {"token_count": _vtok(raw, vocab_size)["token_count"]}) if low.endswith(".tok16") else ("artifact", {})
    except ArtifactValidationError as e: raise VerifyValidationError(str(e)) from e
    return {"target_kind": kind, "path": str(path), "byte_length": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "blake3": blake3.blake3(raw).hexdigest(), **ex}
def _topo_order(records: Sequence[dict[str, Any]]) -> tuple[list[str], dict[str, list[str]]]:
    by_u, by_b3 = {_uri(r): r for r in records}, {_b3(r): _uri(r) for r in records}; rot_n = {str(r["new_pubkey"]): _uri(r) for r in records if r.get("schema_version") == _SVKR and r.get("mode") == "rotate"}; del_d: dict[str, list[str]] = {}; [del_d.setdefault(str(r["delegate_pubkey"]), []).append(_uri(r)) for r in records if r.get("schema_version") == _SVKD]; dmap, ch, ind = {}, {u: [] for u in by_u}, {u: 0 for u in by_u}
    for u, r in by_u.items():
        ds: list[str] = []; add = lambda x: ds.append(x) if isinstance(x, str) and x in by_u and x != u and x not in ds else None; sv, au = r["schema_version"], r["author_pubkey"]; add(rot_n.get(au))
        if isinstance(r.get("ext"), Mapping) and isinstance(r["ext"].get("key_delegation_uri"), str): add(r["ext"]["key_delegation_uri"])
        elif au in del_d and sv not in {_SVKD, _SVKR}: [add(du) for du in del_d[au]]
        if sv == _SVKR: add(by_b3.get(r.get("prev_rotation_blake3")))
        elif sv == _SVKD: add(rot_n.get(r.get("issuer_pubkey")))
        else: [add(r.get(k)) for k in _REFS]; add(by_b3.get(r.get("dataset_manifest_blake3"))); add(by_b3.get(r["data_stream_cursor"].get("dataset_manifest_blake3")) if isinstance(r.get("data_stream_cursor"), Mapping) else None); add(r["dataset_manifest_ref"].get("manifest_uri") if isinstance(r.get("dataset_manifest_ref"), Mapping) else None); add(r["model_architecture"].get("base_model_uri") if isinstance(r.get("model_architecture"), Mapping) else None); [add(ic.get("contribution_uri")) for ic in r.get("included_contributions", ()) if isinstance(ic, Mapping)]; [add(a.get("attestation_uri")) for a in r.get("supporting_attestations", ()) if isinstance(a, Mapping)]; [add(fl.get("fork_uri")) for fl in r.get("fork_lineage", ()) if isinstance(fl, Mapping)]
        dmap[u] = ds; [ch[d].append(u) for d in ds]; ind[u] += len(ds)
    sk = lambda u: (str(by_u[u]["signature"]["canonical_storage_path"]).encode(), str(by_u[u]["author_pubkey"]).encode()); ready, order = sorted([u for u, dg in ind.items() if dg == 0], key=sk), []
    while ready:
        cur = ready.pop(0); order.append(cur)
        for c in ch[cur]:
            ind[c] -= 1
            if ind[c] == 0: ready.append(c); ready.sort(key=sk)
    _req(len(order) == len(by_u), "provenance DAG cycle"); return order, dmap
def _verify_pins(records: Sequence[dict[str, Any]], graph: KeyAuthorityGraph, now_us: int | None) -> None:
    by_u = {_uri(r): r for r in records}; digs = {u: _b3(r) for u, r in by_u.items()}; mrks = {u: (r.get("bundle_merkle_blake3") or r.get("shards_merkle_blake3")) for u, r in by_u.items() if r.get("bundle_merkle_blake3") or r.get("shards_merkle_blake3")}; ds_b3 = {digs[u] for u, r in by_u.items() if r["schema_version"] == _SVD}
    def _need(u: Any, lbl: str, sv: str | tuple[str, ...] | None = None) -> dict[str, Any]: _req(isinstance(u, str) and u in by_u, f"missing parent {lbl}: {u!r}"); rec = by_u[u]; _req(sv is None or ((rec["schema_version"] == sv) if isinstance(sv, str) else (rec["schema_version"] in sv)), f"bad parent {lbl}: {u!r}"); return rec
    def _dr(c: Mapping[str, Any], p: str) -> bool:
        try: return graph.resolve_record_authority(c, expected_principal=p).mode in {"direct", "rotated"}
        except KeyLifecycleError: return False
    def _auth_pks(c: Mapping[str, Any]) -> set[str]:
        try: return {str(c["author_pubkey"]), graph.resolve_record_authority(c).principal_pubkey}
        except KeyLifecycleError as e: raise VerifyValidationError(str(e)) from e
    def _vrel_sc(rel: Mapping[str, Any], ex: dict[str, Any] | None, seen: frozenset[str]) -> None:
        if rel.get("experiment_uri") is not None or rel.get("release_kind") in _TRAINED: _req(ex is not None, "trained ReleaseRecord requires experiment_uri"); sc_u = rel.get("source_checkpoint_uri"); sc = _need(sc_u, "source_checkpoint_uri", _SVC); exp_ds = ex["dataset_manifest_ref"]["record_blake3"] if isinstance(ex.get("dataset_manifest_ref"), Mapping) else None; rdmb = rel.get("dataset_manifest_blake3"); _req(rel.get("experiment_record_blake3") == digs[rel["experiment_uri"]] and sc["project_uri"] == rel["project_uri"] and sc["experiment_uri"] == rel["experiment_uri"] and sc["experiment_record_blake3"] == digs[rel["experiment_uri"]] and rel.get("source_checkpoint_blake3") == digs[sc_u] and rel.get("source_bundle_merkle_blake3") == mrks.get(sc_u) and (rdmb is None or (rdmb == exp_ds and rdmb == sc.get("dataset_manifest_blake3"))) and (rel.get("release_kind") not in _TRAINED or rdmb is not None), "ReleaseRecord source_checkpoint lineage mismatch")
        else: _req(rel.get("source_checkpoint_uri") is None and rel.get("source_checkpoint_blake3") is None and rel.get("source_bundle_merkle_blake3") is None, "untrained ReleaseRecord cannot carry source_checkpoint")
        if (pru := rel.get("parent_release_uri")) is not None: _req(pru not in seen and len(seen) < 8, "parent_release cycle/depth"); pl = _need(pru, "parent_release_uri", _SVR); _need(pl.get("project_uri"), "parent_release.project_uri", _SVP); _vrel_sc(pl, _need(pl.get("experiment_uri"), "parent_release.experiment_uri", _SVE) if pl.get("experiment_uri") is not None else None, seen | {pru})
    for u, r in by_u.items():
        [_req(isinstance(r.get(uk), str) and _need(r[uk], uk) is not None and r[hk] == (mrks.get(r[uk]) if "bundle_merkle" in hk else digs[r[uk]]), f"pin mismatch {u}:{hk}") for uk, hk in _PINS if r.get(hk) is not None]
        if r.get("parent_fork_uri") is not None: pfu = r["parent_fork_uri"]; pf = _need(pfu, "parent_fork_uri", _SVF); _req(r.get("parent_fork_blake3") == digs[pfu] and pf.get("new_project_uri") == u and pf.get("new_project_blake3") == digs[u], f"parent_fork mismatch {u}")
        if r.get("parent_release_uri") in by_u and isinstance(r.get("parent_artifact_sha256"), str): _req(r["parent_artifact_sha256"] in {a["sha256"] for a in by_u[r["parent_release_uri"]].get("artifacts", ())}, f"parent_artifact_sha256 mismatch {u}")
        if isinstance(dmr := r.get("dataset_manifest_ref"), Mapping): du = dmr.get("manifest_uri"); ds = _need(du, "dataset_manifest_ref.manifest_uri", _SVD); db = _cjcs(ds); _req(dmr.get("record_blake3") == digs[du] and dmr.get("dataset_urn") == ds.get("dataset_urn") and dmr.get("sha256") == hashlib.sha256(db).hexdigest() and dmr.get("blake3") == blake3.blake3(db).hexdigest() and dmr.get("byte_length") == len(db), f"dataset_manifest_ref mismatch {u}")
        if isinstance(dmb := r.get("dataset_manifest_blake3"), str): _req(dmb in ds_b3, f"missing DatasetManifest {dmb} for {u}")
        if isinstance(dsc := r.get("data_stream_cursor"), Mapping) and isinstance(cdmb := dsc.get("dataset_manifest_blake3"), str): _req(cdmb in ds_b3 and (dmb is None or cdmb == dmb), f"data_stream_cursor dataset mismatch {u}")
        for ic in r.get("included_contributions", ()): _req(isinstance(ic, Mapping), f"bad included_contributions {u}"); cu = ic.get("contribution_uri"); cr = _need(cu, "included_contributions.contribution_uri", _SVK); _req(ic.get("contribution_record_blake3") == digs[cu] and ic.get("contributor_pubkey") in _auth_pks(cr) and isinstance(cr.get("artifact"), Mapping) and ic.get("artifact_blake3") == cr["artifact"].get("blake3") and cr.get("project_uri") == r.get("project_uri") and cr.get("experiment_uri") == r.get("experiment_uri"), f"included_contributions mismatch {u}")
        tgt_u = r.get("source_checkpoint_uri") if (r.get("experiment_uri") is not None or r.get("release_kind") in _TRAINED) else u
        for a in r.get("supporting_attestations", ()): _req(isinstance(a, Mapping) and isinstance(tgt_u, str) and tgt_u in digs, f"bad supporting_attestations {u}"); au = a.get("attestation_uri"); ar = _need(au, "supporting_attestations.attestation_uri", _SVA); _req(a.get("attestation_record_blake3") == digs[au] and a.get("verifier_pubkey") in _auth_pks(ar) and ar.get("project_uri") == r.get("project_uri") and ar.get("target_uri") == tgt_u and ar.get("target_record_blake3") == digs[tgt_u] and (mrks.get(tgt_u) is None or ar.get("target_bundle_merkle_blake3") == mrks.get(tgt_u)), f"att mismatch {u}")
        sv = r["schema_version"]
        if sv == _SVE:
            pr = _need(r.get("project_uri"), "project_uri", _SVP); _req(r.get("project_slug") == pr.get("project_slug") and _dr(r, str(pr["author_pubkey"])), f"unauthorized ExperimentRecord {u}"); ma = r.get("model_architecture") if isinstance(r.get("model_architecture"), Mapping) else {}
            if (bm_u := ma.get("base_model_uri")) is not None: _need(bm_u, "base_model_uri", _TGS); _req(ma.get("base_model_blake3") == digs[bm_u], f"base_model_blake3 mismatch {u}")
            if (gc_u := r.get("genesis_checkpoint_uri")) is not None: _need(gc_u, "genesis_checkpoint_uri", _SVC); _req(r.get("genesis_checkpoint_blake3") == digs[gc_u], f"genesis_checkpoint_blake3 mismatch {u}")
        elif sv == _SVF:
            pp, pe, pc, np, ne, nc = _need(r.get("parent_project_uri"), "parent_project_uri", _SVP), _need(r.get("parent_experiment_uri"), "parent_experiment_uri", _SVE), _need(r.get("parent_checkpoint_uri"), "parent_checkpoint_uri", _SVC), _need(r.get("new_project_uri"), "new_project_uri", _SVP), _need(r.get("new_experiment_uri"), "new_experiment_uri", _SVE), _need(r.get("new_checkpoint_uri"), "new_checkpoint_uri", _SVC); fl_r = []
            for fl in r.get("fork_lineage", ()): _req(isinstance(fl, Mapping), f"bad fork_lineage {u}"); flu = fl.get("fork_uri"); anc = _need(flu, "fork_lineage.fork_uri", _SVF); _req(flu != u and fl.get("fork_record_blake3") == digs[flu], f"fork_lineage mismatch {u}"); fl_r.append((flu, anc))
            _req(len({fu for fu, _ in fl_r}) == len(fl_r) and all(fl_r[i + 1][1]["parent_project_uri"] == fl_r[i][1]["new_project_uri"] for i in range(len(fl_r) - 1)) and (not fl_r or fl_r[-1][1]["new_project_uri"] == r["parent_project_uri"]) and (pp.get("parent_fork_uri") is None or (bool(fl_r) and fl_r[-1][0] == pp["parent_fork_uri"])), f"fork_lineage chain mismatch {u}")
            _req(r["parent_project_uri"] != r["new_project_uri"] and r.get("parent_project_slug") == pp.get("project_slug") and r.get("parent_global_step") == pc.get("global_step") and _dr(r, str(np["author_pubkey"])) and pc["project_uri"] == r["parent_project_uri"] and pc["experiment_uri"] == r["parent_experiment_uri"] and pc["experiment_record_blake3"] == digs[r["parent_experiment_uri"]] and nc["project_uri"] == r["new_project_uri"] and nc["experiment_uri"] == r["new_experiment_uri"] and nc["experiment_record_blake3"] == digs[r["new_experiment_uri"]] and nc.get("parent_checkpoint_uri") == r["parent_checkpoint_uri"] and nc.get("parent_checkpoint_blake3") == digs[r["parent_checkpoint_uri"]], f"invalid ForkRecord lineage {u}")
        elif sv == _SVK:
            pr, ex = _need(r.get("project_uri"), "project_uri", _SVP), _need(r.get("experiment_uri"), "experiment_uri", _SVE); _req(r.get("project_slug") == pr.get("project_slug") and r.get("experiment_id") == ex.get("experiment_id") and ex.get("project_uri") == r.get("project_uri"), f"ContributionRecord parent mismatch {u}")
            if r.get("kind") == "gradient_step": pc_u = r.get("parent_checkpoint_uri"); pc = _need(pc_u, "parent_checkpoint_uri", _SVC); _req(pc["project_uri"] == r["project_uri"] and pc["experiment_uri"] == r["experiment_uri"] and pc["experiment_record_blake3"] == digs[r["experiment_uri"]] and r.get("parent_checkpoint_blake3") == digs[pc_u] and r.get("parent_bundle_merkle_blake3") == mrks.get(pc_u), f"gradient_step checkpoint lineage mismatch {u}")
            elif r.get("kind") in {"eval_result", "mirror_receipt"}: tg = _need(r.get("target_uri"), "target_uri", _TGS); _req(tg["project_uri"] == r["project_uri"] and (tg.get("experiment_uri") is None or (tg["experiment_uri"] == r["experiment_uri"] and tg["experiment_record_blake3"] == digs[r["experiment_uri"]])), f"ContributionRecord target lineage mismatch {u}")
        elif sv == _SVA: pr, tg = _need(r.get("project_uri"), "project_uri", _SVP), _need(r.get("target_uri"), "target_uri", _TGS); _req(tg["project_uri"] == r["project_uri"] and r.get("project_slug") == pr.get("project_slug"), f"AttestationRecord target mismatch {u}")
        elif sv in _TGS:
            pr, ex, pc, pl = _need(r.get("project_uri"), "project_uri", _SVP), (_need(r.get("experiment_uri"), "experiment_uri", _SVE) if (sv == _SVC or r.get("experiment_uri") is not None) else None), (_need(r["parent_checkpoint_uri"], "parent_checkpoint_uri", _SVC) if r.get("parent_checkpoint_uri") is not None else None), (_need(r["parent_release_uri"], "parent_release_uri", _SVR) if r.get("parent_release_uri") is not None else None)
            if sv == _SVC: exp_ds = ex["dataset_manifest_ref"]["record_blake3"] if isinstance(ex, Mapping) and isinstance(ex.get("dataset_manifest_ref"), Mapping) else None; dsc = r.get("data_stream_cursor") if isinstance(r.get("data_stream_cursor"), Mapping) else {}; _req(r.get("dataset_manifest_blake3") == exp_ds and (dsc.get("dataset_manifest_blake3") is None or dsc.get("dataset_manifest_blake3") == exp_ds), f"checkpoint dataset pin mismatch {u}")
            if sv == _SVR: _vrel_sc(r, ex, frozenset({u}))
            fk = pc is not None and pc["project_uri"] != r["project_uri"]; pp, pe = (_need(pc["project_uri"], "parent_project_uri", _SVP), _need(pc["experiment_uri"], "parent_experiment_uri", _SVE)) if fk else (None, None); lp, le = (_need(pl["project_uri"], "parent_release.project_uri", _SVP) if (pl and pl["project_uri"] != r["project_uri"]) else None), (_need(pl["experiment_uri"], "parent_release.experiment_uri", _SVE) if (pl and pl.get("experiment_uri") is not None) else None)
            try: _vauth(r, pr, ex, parent_checkpoint=pc, allow_cross_project_fork_anchor=fk, now_unix_us=now_us, parent_project=pp, parent_experiment=pe, parent_release=pl, parent_release_project=lp, parent_release_experiment=le, key_graph=graph)
            except CryptoContractError as e: raise VerifyValidationError(f"publisher auth {u}: {e}") from e
def _verify_artifacts(records: Sequence[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    _req(not root.is_symlink() and root.is_dir(), f"bad artifact_root: {root}"); out, seen = [], set()
    for r in records:
        sv = r["schema_version"]
        for e in list(r.get("files" if sv == _SVC else "artifacts" if sv == _SVR else "shards" if sv == _SVD else "", ())) + ([r[k] for k in ("attribution_notice_file", "selection_report_file") if isinstance(r.get(k), Mapping)] if sv == _SVD else []):
            rel = str(e["relative_path"]); _vrel(rel, safe_only=True); inf = _verify_binary(root / rel, read_regular_nofollow_bounded(root / rel, root_dir=root)); _req(inf["byte_length"] == int(e["byte_length"]) and inf["sha256"] == e["sha256"] and inf["blake3"] == e["blake3"], f"artifact mismatch {rel}")
            if rel not in seen: seen.add(rel); out.append({"relative_path": rel, "byte_length": inf["byte_length"], "sha256": inf["sha256"], "blake3": inf["blake3"]})
    return sorted(out, key=lambda d: d["relative_path"].encode("utf-8"))
def _build_graph(records: Sequence[dict[str, Any]], tb: Path | None, now_us: int | None) -> KeyAuthorityGraph:
    tr, td, rk, an = load_trust_bundle(tb, now_unix_us=now_us) if tb else ([], [], {}, set())
    try: return _bgraph([*tr, *[r for r in records if r.get("schema_version") == _SVKR]], [*td, *[r for r in records if r.get("schema_version") == _SVKD]], recovery_keys=rk, pre_compromise_anchors=an, now_unix_us=now_us)
    except (CryptoContractError, PathContractError, JsonContractError) as e: raise VerifyValidationError(str(e)) from e
def _parse_bundle_lines(raw: bytes) -> list[dict[str, Any]]:
    recs, pk = [], None
    try:
        for i, ln in enumerate(l for l in raw.decode("utf-8", errors="strict").splitlines() if l.strip()): lb = ln.encode("utf-8"); _req(len(lb) <= _MMAX, f"line {i} oversized"); r = _lj(ln, reject_unsafe_ints=True); _req(isinstance(r, dict) and isinstance(r.get("signature"), Mapping) and isinstance(r["signature"].get("canonical_storage_path"), str) and isinstance(r.get("author_pubkey"), str), f"line {i} bad envelope"); _ceil(r, len(lb)); kb = (r["signature"]["canonical_storage_path"].encode(), r["author_pubkey"].encode()); _req(pk is None or kb > pk, "bundle unsorted/dup"); pk = kb; recs.append(r)
    except (UnicodeDecodeError, JsonContractError) as e: raise VerifyValidationError(f"bundle: {e}") from e
    _req(bool(recs), "empty records_bundle.jsonl"); return recs
def _load_json(path: Path, *, root_dir: Path | None = None, max_bytes: int = _MMAX) -> tuple[dict[str, Any], bytes]:
    raw = read_regular_nofollow_bounded(path, root_dir=root_dir, max_bytes=max_bytes)
    try: obj = _lj(raw, reject_unsafe_ints=True)
    except JsonContractError as e: raise VerifyValidationError(f"bad I-JSON {path}: {e}") from e
    _req(isinstance(obj, dict), f"{path} must be JSON object"); return obj, raw
def build_proof_pack(record_paths: Sequence[Path], out_path: Path, *, artifact_root: Path | None = None, trust_bundle_path: Path | None = None, now_unix_us: int | None = None, schemas_root: Path | None = None) -> dict[str, Any]:
    _req(bool(record_paths), "at least one --record required"); recs = [(r, _ceil(r, len(raw)))[0] for r, raw in (_load_json(rp) for rp in record_paths)]; graph, items, seen = _build_graph(recs, trust_bundle_path, now_unix_us), [], set()
    for r in recs: verify_single_record_object(r, now_unix_us=now_unix_us, authority_graph=graph, schemas_root=schemas_root); k = (str(r["signature"]["canonical_storage_path"]), str(r["author_pubkey"])); _req(k not in seen, f"dup URI: {_uri(r)}"); seen.add(k); items.append(((k[0].encode(), k[1].encode()), r, _cjcs(r)))
    _verify_pins(recs, graph, now_unix_us); order, _ = _topo_order(recs); arts = _verify_artifacts(recs, artifact_root) if artifact_root is not None else []; items.sort(key=lambda it: it[0]); bb = b"".join(ln + b"\n" for _, _, ln in items)
    man = {"schema_version": "ck-proof-pack-v1", "record_count": len(recs), "records_bundle_sha256": hashlib.sha256(bb).hexdigest(), "records_bundle_blake3": blake3.blake3(bb).hexdigest(), "verification_order": order, "target_records": [{"uri": _uri(r), "schema_version": r["schema_version"], "record_blake3": _b3(r)} for _, r, _ in items], "artifact_digests": arts, "key_lifecycle_summary": _gsum(graph)}
    if out_path.suffix.lower() == ".jsonl": write_regular_nofollow(out_path, bb)
    else:
        _no_sym(out_path); anc = out_path
        while anc != anc.parent and not anc.exists(): anc = anc.parent
        os.close(_open_chain(anc, out_path.relative_to(anc).parts, create=True)); write_regular_nofollow(out_path / "records_bundle.jsonl", bb, root_dir=out_path); write_regular_nofollow(out_path / "proof_pack_manifest.json", (json.dumps(man, indent=2, sort_keys=True) + "\n").encode(), root_dir=out_path)
    return man
def verify_proof_pack(bundle_path: Path, *, artifact_root: Path | None = None, trust_bundle_path: Path | None = None, expected_root_pubkey: str | None = None, now_unix_us: int | None = None, schemas_root: Path | None = None) -> dict[str, Any]:
    _no_sym(bundle_path); mo: dict[str, Any] | None = None
    if not bundle_path.exists(): raise VerifyRuntimeError(f"missing proof pack: {bundle_path}")
    if bundle_path.is_dir():
        _scan_dir(bundle_path, exact=_PF); mp = bundle_path / "proof_pack_manifest.json"
        if mp.exists(): pm, _ = _load_json(mp, root_dir=bundle_path, max_bytes=DEFAULT_MAX_BUNDLE_BYTES); _req(set(pm) == _PK and pm.get("schema_version") == "ck-proof-pack-v1", "invalid manifest"); mo = pm
        raw = read_regular_nofollow_bounded(bundle_path / "records_bundle.jsonl", root_dir=bundle_path, max_bytes=DEFAULT_MAX_BUNDLE_BYTES)
    else: raw = read_regular_nofollow_bounded(bundle_path, max_bytes=DEFAULT_MAX_BUNDLE_BYTES)
    sha, b3 = hashlib.sha256(raw).hexdigest(), blake3.blake3(raw).hexdigest(); _req(mo is None or (mo.get("records_bundle_sha256") == sha and mo.get("records_bundle_blake3") == b3), "manifest digest mismatch")
    recs = _parse_bundle_lines(raw); graph = _build_graph(recs, trust_bundle_path, now_unix_us); ver = [verify_single_record_object(r, now_unix_us=now_unix_us, authority_graph=graph, schemas_root=schemas_root) for r in recs]; _req(expected_root_pubkey is None or any(v["authority"] and v["authority"]["principal_pubkey"] == graph.root_of(expected_root_pubkey) for v in ver), f"no record for {expected_root_pubkey}")
    _verify_pins(recs, graph, now_unix_us); order, dmap = _topo_order(recs); et = [{"uri": v["uri"], "schema_version": v["schema_version"], "record_blake3": v["record_blake3"]} for v in ver]
    if mo is not None: decl = mo.get("verification_order"); _req(isinstance(decl, list) and all(isinstance(x, str) for x in decl), "bad verification_order"); pos = {u: i for i, u in enumerate(decl)}; _req(len(decl) == len(order) and set(decl) == set(order) and type(mo.get("record_count")) is int and mo.get("record_count") == len(recs) and not any(pos[d] >= pos[u] for u, ds in dmap.items() for d in ds) and mo.get("target_records") == et and mo.get("key_lifecycle_summary") == _gsum(graph) and isinstance(mo.get("artifact_digests"), list) and all(isinstance(d, Mapping) and set(d) == {"relative_path", "byte_length", "sha256", "blake3"} for d in mo["artifact_digests"]), "manifest mismatch")
    arts = _verify_artifacts(recs, artifact_root) if artifact_root is not None else []; _req(mo is None or artifact_root is None or mo["artifact_digests"] == arts, "artifact_digests mismatch")
    return {"target_kind": "proof_pack", "record_count": len(recs), "records_bundle_sha256": sha, "records_bundle_blake3": b3, "verification_order": mo["verification_order"] if mo else order, "records": ver, "artifacts_verified": len(arts), "key_lifecycle_summary": _gsum(graph)}
def verify_target(target: Path, *, expected_pubkey: str | None = None, expected_storage_path: str | None = None, trust_bundle_path: Path | None = None, now_unix_us: int | None = None, schemas_root: Path | None = None) -> dict[str, Any]:
    _no_sym(target)
    if not target.exists(): raise VerifyRuntimeError(f"missing target: {target}")
    if target.is_dir():
        if (target / "proof_pack_manifest.json").exists() or (target / "records_bundle.jsonl").exists(): return verify_proof_pack(target, trust_bundle_path=trust_bundle_path, expected_root_pubkey=expected_pubkey, now_unix_us=now_unix_us, schemas_root=schemas_root)
        _scan_dir(target); mf = next((target / c for c in ("checkpoint_manifest.json", "release_record.json", "dataset_manifest.json", "manifest.json") if (target / c).exists()), None); _req(mf is not None, f"no manifest in {target}"); mr, mraw = _load_json(mf, root_dir=target); _ceil(mr, len(mraw)); emb = target / "meta" / "records_bundle.jsonl"
        erecs = _parse_bundle_lines(read_regular_nofollow_bounded(emb, root_dir=target, max_bytes=DEFAULT_MAX_BUNDLE_BYTES)) if emb.exists() else []
        allr = [*erecs, mr]; graph = _build_graph(allr, trust_bundle_path, now_unix_us); ev = [verify_single_record_object(r, now_unix_us=now_unix_us, authority_graph=graph, schemas_root=schemas_root) for r in erecs]; rr = verify_single_record_object(mr, expected_pubkey=expected_pubkey, expected_storage_path=expected_storage_path, now_unix_us=now_unix_us, authority_graph=graph, schemas_root=schemas_root); _req(not any(r["record_blake3"] == rr["record_blake3"] or r["uri"] == rr["uri"] for r in ev), "embedded bundle cycle"); _verify_pins(allr, graph, now_unix_us); _topo_order(allr)
        return {"target_kind": "directory", "manifest_file": mf.name, "manifest": rr, "artifacts_verified": len(_verify_artifacts([mr], target)), "embedded_records_bundle": len(ev)}
    low = target.name.lower()
    if low.endswith(".jsonl"): return verify_proof_pack(target, trust_bundle_path=trust_bundle_path, expected_root_pubkey=expected_pubkey, now_unix_us=now_unix_us, schemas_root=schemas_root)
    if low.endswith(".json"): r, raw = _load_json(target); _ceil(r, len(raw)); return verify_single_record_object(r, expected_pubkey=expected_pubkey, expected_storage_path=expected_storage_path, now_unix_us=now_unix_us, authority_graph=_build_graph([], trust_bundle_path, now_unix_us) if trust_bundle_path else None, schemas_root=schemas_root)
    return _verify_binary(target, read_regular_nofollow_bounded(target))
