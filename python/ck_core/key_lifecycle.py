# SPDX-License-Identifier: Apache-2.0
"""Additive v1.1 key lifecycle (KeyRotationRecord, KeyDelegationRecord) and DatasetManifest roles."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
import re
from typing import Any, Mapping, Sequence
import blake3
from ck_core.constants import ALLOWED_DELEGATED_RECORD_TYPES, DATASET_ROLES, KEY_DELEGATION_COUNTERSIG_DOMAIN, KEY_ROTATION_NEW_KEY_DOMAIN, MAX_AUTHORITY_GRAPH_DELEGATIONS, MAX_AUTHORITY_GRAPH_ROTATIONS, MAX_KEY_DELEGATION_TTL_MICROS, MAX_ROTATION_CHAIN_DEPTH, RECORD_SIG_DOMAIN
from ck_core.crypto import MAX_SAFE_TIMESTAMP_MICROS, MIN_TIMESTAMP_MICROS, CryptoContractError, _check_compact_sig_meta, _is_int, b64url_encode_nopad, ed25519_pubkey_from_seed, ed25519_sign, ed25519_verify_strict, record_canonical_blake3, verify_public_record_signature, z32_decode, z32_encode
from ck_core.jcs import JsonContractError, assert_ijson_safe_integers, canonicalize_jcs
from ck_core.paths import PUBKY_ID_RE, SLUG_ID_RE, TIMESTAMP_ID_RE, build_key_delegation_path, build_key_rotation_path, parse_common_knowledge_uri
_H64, _DOC = re.compile(r"\A[0-9a-f]{64}\Z"), (".md", ".txt", ".rst", ".html", ".json", ".jsonl")
_ROT_REQ, _DEL_REQ, _ORC_REQ = frozenset("schema_version rotation_id seq prev_rotation_blake3 mode created_at author_pubkey old_pubkey new_pubkey effective_at revoked_from recovery_pubkey revoked_delegation_id new_key_signature signature".split()), frozenset("schema_version delegation_id created_at author_pubkey issuer_pubkey delegate_pubkey allowed_record_types not_before expires_at project_uri experiment_uri delegate_signature signature".split()), frozenset("suite_id task_count oracle_manifest_sha256 oracle_manifest_blake3 sealed_pool_digest_sha256 allow_network".split())
_ROT_B, _DEL_B = ("schema_version", "rotation_id", "seq", "old_pubkey", "new_pubkey", "effective_at"), ("schema_version", "delegation_id", "issuer_pubkey", "delegate_pubkey", "allowed_record_types", "not_before", "expires_at", "project_uri", "experiment_uri")
SCHEMA_TO_RECORD_TYPE: dict[str, str] = {"common-knowledge.project.v1": "ProjectRecord", "common-knowledge.experiment.v1": "ExperimentRecord", "common-knowledge.dataset.v1": "DatasetManifest", "common-knowledge.checkpoint.v1": "CheckpointManifest", "common-knowledge.contribution.v1": "ContributionRecord", "common-knowledge.attestation.v1": "ReproductionAttestation", "common-knowledge.release.v1": "ReleaseRecord", "common-knowledge.fork.v1": "ForkRecord", "common-knowledge.key-rotation.v1.1": "KeyRotationRecord", "common-knowledge.key-delegation.v1.1": "KeyDelegationRecord"}
class KeyLifecycleError(CryptoContractError): """Raised when a v1.1 key lifecycle or role profile invariant fails."""
_pk, _h64, _us = (lambda v: isinstance(v, str) and bool(PUBKY_ID_RE.match(v))), (lambda v: isinstance(v, str) and bool(_H64.match(v))), (lambda v: _is_int(v) and MIN_TIMESTAMP_MICROS <= v <= MAX_SAFE_TIMESTAMP_MICROS)
def _ok(c: bool, m: str) -> None:
    if not c: raise KeyLifecycleError(m)
def _assert_safe(rec: Mapping[str, Any]) -> None:
    try: assert_ijson_safe_integers(rec)
    except JsonContractError as exc: raise KeyLifecycleError(str(exc)) from exc
_csig = lambda s, dom, b: {"alg": "Ed25519", "canonicalization": "JCS-RFC8785", "signer": z32_encode(ed25519_pubkey_from_seed(s)), "sig": b64url_encode_nopad(ed25519_sign(s, dom + canonicalize_jcs(b)))}
def _sign_rec(seed: bytes, rec: dict[str, Any], path: str) -> dict[str, Any]: jcs = canonicalize_jcs(rec); return {**rec, "signature": {"alg": "Ed25519", "canonicalization": "JCS-RFC8785", "signer": z32_encode(ed25519_pubkey_from_seed(seed)), "canonical_storage_path": path, "payload_blake3": blake3.blake3(jcs).hexdigest(), "sig": b64url_encode_nopad(ed25519_sign(seed, RECORD_SIG_DOMAIN + path.encode() + b"\x00" + jcs))}}
def sign_key_rotation_record(*, rotation_id: str, seq: int, prev_rotation_blake3: str | None, mode: str, created_at: int, signer_seed: bytes, old_pubkey: str, new_key_seed: bytes | None = None, effective_at: int | None = None, revoked_from: int | None = None, recovery_pubkey: str | None = None, revoked_delegation_id: str | None = None, reason: str | None = None, ext: dict[str, Any] | None = None) -> dict[str, Any]:
    np = z32_encode(ed25519_pubkey_from_seed(new_key_seed)) if new_key_seed is not None else None; rec: dict[str, Any] = {"schema_version": "common-knowledge.key-rotation.v1.1", "rotation_id": rotation_id, "seq": seq, "prev_rotation_blake3": prev_rotation_blake3, "mode": mode, "created_at": created_at, "author_pubkey": z32_encode(ed25519_pubkey_from_seed(signer_seed)), "old_pubkey": old_pubkey, "new_pubkey": np, "effective_at": effective_at, "revoked_from": revoked_from, "recovery_pubkey": recovery_pubkey, "revoked_delegation_id": revoked_delegation_id, "new_key_signature": None, **({"reason": reason} if reason is not None else {}), **({"ext": ext} if ext is not None else {})}
    _assert_safe(rec)
    if mode == "rotate": _ok(new_key_seed is not None and np is not None, "rotate needs new_key_seed"); rec["new_key_signature"] = _csig(new_key_seed, KEY_ROTATION_NEW_KEY_DOMAIN, {k: rec[k] for k in _ROT_B})
    s = _sign_rec(signer_seed, rec, build_key_rotation_path(rotation_id)); verify_key_rotation_record(s, now_unix_us=created_at); return s
def sign_key_delegation_record(*, delegation_id: str, created_at: int, issuer_seed: bytes, delegate_seed: bytes, allowed_record_types: Sequence[str], not_before: int, expires_at: int, project_uri: str | None = None, experiment_uri: str | None = None, ext: dict[str, Any] | None = None) -> dict[str, Any]:
    iss, dl = z32_encode(ed25519_pubkey_from_seed(issuer_seed)), z32_encode(ed25519_pubkey_from_seed(delegate_seed)); rec: dict[str, Any] = {"schema_version": "common-knowledge.key-delegation.v1.1", "delegation_id": delegation_id, "created_at": created_at, "author_pubkey": iss, "issuer_pubkey": iss, "delegate_pubkey": dl, "allowed_record_types": list(allowed_record_types), "not_before": not_before, "expires_at": expires_at, "project_uri": project_uri, "experiment_uri": experiment_uri, "delegate_signature": None, **({"ext": ext} if ext is not None else {})}
    _assert_safe(rec)
    rec["delegate_signature"] = _csig(delegate_seed, KEY_DELEGATION_COUNTERSIG_DOMAIN, {k: rec[k] for k in _DEL_B}); s = _sign_rec(issuer_seed, rec, build_key_delegation_path(delegation_id)); verify_key_delegation_record(s, now_unix_us=created_at); return s
def verify_key_rotation_record(rec: Mapping[str, Any], *, fetched_uri: str | None = None, now_unix_us: int | None = None) -> str:
    _assert_safe(rec)
    _ok(isinstance(rec, Mapping) and _ROT_REQ <= set(rec) <= (_ROT_REQ | {"reason", "ext"}) and rec["schema_version"] == "common-knowledge.key-rotation.v1.1", "KeyRotationRecord keys")
    b3 = verify_public_record_signature(rec, fetched_uri=fetched_uri, now_unix_us=now_unix_us); seq, mode, cat, au, old, np = rec["seq"], rec["mode"], rec["created_at"], rec["author_pubkey"], rec["old_pubkey"], rec["new_pubkey"]
    _ok(_us(cat) and _is_int(seq) and 1 <= seq <= 1_000_000 and _pk(old) and ((seq == 1 and rec["prev_rotation_blake3"] is None) or (seq > 1 and _h64(rec["prev_rotation_blake3"]))) and ("reason" not in rec or (isinstance(rec["reason"], str) and 1 <= len(rec["reason"]) <= 512)) and ("ext" not in rec or isinstance(rec["ext"], Mapping)), "invalid KeyRotationRecord")
    if mode == "rotate": _ok(au == old and _pk(np) and np != old and _us(rec["effective_at"]) and rec["effective_at"] >= cat and rec["revoked_from"] is None and rec["revoked_delegation_id"] is None and (rec["recovery_pubkey"] is None or (_pk(rec["recovery_pubkey"]) and rec["recovery_pubkey"] not in {old, np})), "invalid rotate"); ed25519_verify_strict(z32_decode(np, 32), _check_compact_sig_meta(rec["new_key_signature"], np, "new_key_signature"), KEY_ROTATION_NEW_KEY_DOMAIN + canonicalize_jcs({k: rec[k] for k in _ROT_B}))
    elif mode == "revoke": _ok(all(rec[k] is None for k in ("new_pubkey", "effective_at", "recovery_pubkey", "revoked_delegation_id", "new_key_signature")) and _us(rec["revoked_from"]) and isinstance(rec.get("reason"), str) and bool(rec["reason"]), "invalid revoke")
    elif mode == "revoke_delegation":
        _ok(au == old and all(rec[k] is None for k in ("new_pubkey", "effective_at", "recovery_pubkey", "new_key_signature")) and isinstance(rec["revoked_delegation_id"], str) and bool(TIMESTAMP_ID_RE.match(rec["revoked_delegation_id"])) and _us(rec["revoked_from"]) and isinstance(rec.get("reason"), str) and bool(rec["reason"]), "invalid revoke_delegation")
        if isinstance(ext := rec.get("ext"), Mapping):
            if ext.get("revoked_delegation_uri") is not None: _ok(isinstance(ext["revoked_delegation_uri"], str), "bad uri"); dp = parse_common_knowledge_uri(ext["revoked_delegation_uri"]); _ok(dp.schema_version == "common-knowledge.key-delegation.v1.1" and dp.params.get("delegation_id") == rec["revoked_delegation_id"], "uri mismatch")
            if ext.get("revoked_delegation_blake3") is not None: _ok(_h64(ext["revoked_delegation_blake3"]), "bad blake3")
            if ext.get("revocation_target_blake3") is not None: _ok(_h64(ext["revocation_target_blake3"]), "bad blake3")
    else: raise KeyLifecycleError(f"unsupported mode {mode!r}")
    return b3
def verify_key_delegation_record(rec: Mapping[str, Any], *, fetched_uri: str | None = None, now_unix_us: int | None = None) -> str:
    _assert_safe(rec)
    _ok(isinstance(rec, Mapping) and _DEL_REQ <= set(rec) <= (_DEL_REQ | {"ext"}) and rec["schema_version"] == "common-knowledge.key-delegation.v1.1", "KeyDelegationRecord keys")
    b3 = verify_public_record_signature(rec, fetched_uri=fetched_uri, now_unix_us=now_unix_us); iss, dl, al, nb, ex, cat = rec["issuer_pubkey"], rec["delegate_pubkey"], rec["allowed_record_types"], rec["not_before"], rec["expires_at"], rec["created_at"]
    _ok(_us(cat) and rec["author_pubkey"] == iss and _pk(iss) and _pk(dl) and iss != dl and isinstance(al, list) and 1 <= len(al) <= 2 and len(set(al)) == len(al) and all(isinstance(rt, str) and rt in ALLOWED_DELEGATED_RECORD_TYPES for rt in al) and _us(nb) and _us(ex) and nb <= ex and (ex - nb) <= MAX_KEY_DELEGATION_TTL_MICROS and cat <= ex and ("ext" not in rec or isinstance(rec["ext"], Mapping)), "invalid KeyDelegationRecord"); ps = None
    if rec["project_uri"] is not None: pp = parse_common_knowledge_uri(rec["project_uri"]); _ok(pp.schema_version == "common-knowledge.project.v1", "bad project_uri"); ps = pp.params["project_slug"]
    if rec["experiment_uri"] is not None: _ok(rec["project_uri"] is not None, "experiment_uri needs project_uri"); ep = parse_common_knowledge_uri(rec["experiment_uri"]); _ok(ep.schema_version == "common-knowledge.experiment.v1" and ep.params["project_slug"] == ps, "bad experiment_uri")
    ed25519_verify_strict(z32_decode(dl, 32), _check_compact_sig_meta(rec["delegate_signature"], dl, "delegate_signature"), KEY_DELEGATION_COUNTERSIG_DOMAIN + canonicalize_jcs({k: rec[k] for k in _DEL_B})); return b3
def verify_dataset_role_profile(manifest: Mapping[str, Any]) -> None:
    role, suite = manifest.get("dataset_role", "training_corpus"), manifest.get("eval_oracle_suite"); _ok(isinstance(role, str) and role in DATASET_ROLES, f"bad role {role!r}")
    if role == "eval_oracle_suite": _ok(isinstance(suite, Mapping) and _ORC_REQ <= set(suite) <= (_ORC_REQ | {"retrieval_index_sha256"}) and isinstance(suite["suite_id"], str) and bool(SLUG_ID_RE.match(suite["suite_id"])) and _is_int(suite["task_count"]) and 1 <= suite["task_count"] <= 1_000_000 and suite["allow_network"] is False and all(_h64(suite[k]) for k in ("oracle_manifest_sha256", "oracle_manifest_blake3", "sealed_pool_digest_sha256")) and ("retrieval_index_sha256" not in suite or _h64(suite["retrieval_index_sha256"])), "bad eval_oracle_suite")
    else: _ok(suite is None, "eval_oracle_suite forbidden")
    if role == "documentation_bundle": _ok(isinstance(manifest.get("shards"), Sequence) and any(isinstance(s, Mapping) and isinstance(s.get("relative_path"), str) and s["relative_path"].lower().endswith(_DOC) for s in manifest["shards"]), "doc shard required")
    if role == "selection_report": _ok(isinstance(manifest.get("selection_report_file"), Mapping), "selection_report_file required")
@dataclass(frozen=True)
class AuthorityResolution: mode: str; principal_pubkey: str; signer_pubkey: str; delegation_id: str | None = None; rotation_seq: int = 0
@dataclass
class KeyAuthorityGraph:
    root_of_key: dict[str, str] = field(default_factory=dict); successor_of: dict[str, tuple[str, int, int, str]] = field(default_factory=dict); effective_from_key: dict[str, tuple[int, int]] = field(default_factory=dict); revoked_from_key: dict[str, int] = field(default_factory=dict); root_compromise_cutoff: dict[str, int] = field(default_factory=dict); recovery_keys: dict[str, str] = field(default_factory=dict); delegations_by_id: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict); delegations_by_uri: dict[str, dict[str, Any]] = field(default_factory=dict); delegations_by_delegate: dict[str, list[dict[str, Any]]] = field(default_factory=dict); revoked_delegations: dict[tuple[str, str], list[tuple[int, str | None, str | None]]] = field(default_factory=dict); verified_rotations: dict[str, tuple[str, str, int]] = field(default_factory=dict); auth_rev_dels: set[str] = field(default_factory=set); pre_compromise_anchors: set[str] = field(default_factory=set)
    def root_of(self, pubkey: str) -> str: return self.root_of_key.get(pubkey, pubkey)
    def _active(self, pk: str, cat: int, b3: str) -> int:
        if pk in self.revoked_from_key: _ok(cat < self.revoked_from_key[pk] and b3 in self.pre_compromise_anchors, "signer revoked")
        if pk in self.successor_of: _ok(cat < self.successor_of[pk][1], "signer superseded")
        if pk in self.effective_from_key: _ok(cat >= self.effective_from_key[pk][0], "successor premature"); return self.effective_from_key[pk][1]
        return 0
    def _cdel(self, d: Mapping[str, Any], r: Mapping[str, Any], rt: str, b3: str, er: str | None) -> AuthorityResolution:
        _ok(rt in ALLOWED_DELEGATED_RECORD_TYPES, f"delegation forbids {rt}"); au, cat, ir, did, db3 = r["author_pubkey"], r["created_at"], self.root_of(d["issuer_pubkey"]), d["delegation_id"], record_canonical_blake3(d)
        _ok(d["delegate_pubkey"] == au and (er is None or ir == er) and rt in d["allowed_record_types"] and d["not_before"] <= cat <= d["expires_at"] and (d["project_uri"] is None or r.get("project_uri") == d["project_uri"]) and (d["experiment_uri"] is None or r.get("experiment_uri") == d["experiment_uri"]), "delegation mismatch")
        if (ir, did) in self.revoked_delegations:
            duri = f"pubky://{d['author_pubkey']}{d['signature']['canonical_storage_path']}"; ms = [rv for rv, du, db in self.revoked_delegations[(ir, did)] if (du is None or du == duri) and (db is None or db == db3)]
            if ms: mrf = min(ms); _ok(cat < mrf and mrf > d["not_before"] and b3 in self.pre_compromise_anchors, "delegation revoked")
        self._active(d["issuer_pubkey"], d["created_at"], db3); self._active(au, cat, b3)
        if ir in self.root_compromise_cutoff: _ok(cat < self.root_compromise_cutoff[ir] and b3 in self.pre_compromise_anchors, "lineage compromised")
        return AuthorityResolution("delegated", ir, au, did, 0)
    def _tdels(self, au: str, r: Mapping[str, Any], rt: str, b3: str, er: str | None) -> AuthorityResolution:
        _ok(rt in ALLOWED_DELEGATED_RECORD_TYPES, f"delegation forbids {rt}"); last: Exception | None = None
        for d in self.delegations_by_delegate.get(au, ()):
            try: return self._cdel(d, r, rt, b3, er)
            except KeyLifecycleError as exc: last = exc
        raise last or KeyLifecycleError("no matching delegation")
    def resolve_record_authority(self, record: Mapping[str, Any], *, expected_principal: str | None = None) -> AuthorityResolution:
        rt = SCHEMA_TO_RECORD_TYPE.get(str(record.get("schema_version"))); _ok(rt is not None, "bad schema_version"); au, cat, b3, er, ext = str(record["author_pubkey"]), int(record["created_at"]), record_canonical_blake3(record), (self.root_of(expected_principal) if expected_principal is not None else None), record.get("ext")
        if rt == "KeyRotationRecord" and b3 in self.verified_rotations:
            rr, rm, rseq = self.verified_rotations[b3]; _ok(er is None or rr == er, "rotation principal mismatch")
            if rm == "rotate" and au in self.revoked_from_key: _ok(cat < self.revoked_from_key[au] and b3 in self.pre_compromise_anchors, "revoked rotation signer")
            elif rm == "revoke_delegation": self._active(au, cat, b3); _ok(b3 in self.auth_rev_dels, "unauthorized revoke_delegation")
            return AuthorityResolution("direct" if au == rr else "rotated", rr, au, None, rseq)
        if isinstance(ext, Mapping) and ext.get("key_delegation_uri") is not None: _ok(rt in ALLOWED_DELEGATED_RECORD_TYPES, f"delegation forbids {rt}"); d = self.delegations_by_uri.get(ext["key_delegation_uri"]) if isinstance(ext["key_delegation_uri"], str) else None; _ok(d is not None, "key_delegation_uri not found"); return self._cdel(d, record, rt, b3, er)
        ar = self.root_of(au)
        if er is not None: return AuthorityResolution("direct" if au == expected_principal else "rotated", er, au, None, self._active(au, cat, b3)) if ar == er else self._tdels(au, record, rt, b3, er)
        if au in self.delegations_by_delegate and rt in ALLOWED_DELEGATED_RECORD_TYPES:
            try: return self._tdels(au, record, rt, b3, None)
            except KeyLifecycleError: pass
        return AuthorityResolution("direct" if au == ar else "rotated", ar, au, None, self._active(au, cat, b3))
def build_key_authority_graph(rotations: Sequence[Mapping[str, Any]] = (), delegations: Sequence[Mapping[str, Any]] = (), *, recovery_keys: Mapping[str, str] | None = None, pre_compromise_anchors: Sequence[str] | set[str] | None = None, now_unix_us: int | None = None) -> KeyAuthorityGraph:
    _ok(len(rotations) <= MAX_AUTHORITY_GRAPH_ROTATIONS and len(delegations) <= MAX_AUTHORITY_GRAPH_DELEGATIONS, "graph budget exceeded"); g = KeyAuthorityGraph(pre_compromise_anchors=set(pre_compromise_anchors or ()))
    for k, v in (recovery_keys or {}).items(): _ok(_pk(k) and _pk(v) and k != v, "bad recovery_keys"); g.recovery_keys[k] = v
    ver = {verify_key_rotation_record(r, now_unix_us=now_unix_us): dict(r) for r in rotations}; s_rs, s_1, used, meta, rcat, dep, pend_rd = set(), set(), set(), {}, {}, {}, []
    for b3, rot in sorted(ver.items(), key=lambda kv: (kv[1]["mode"] != "rotate", kv[1]["seq"], kv[1]["created_at"], kv[0])):
        seq, mode, old, au = rot["seq"], rot["mode"], rot["old_pubkey"], rot["author_pubkey"]
        if seq == 1: root, pe, pmode = g.root_of(old), None, None
        else: pr, pm = ver.get(rot["prev_rotation_blake3"]), meta.get(rot["prev_rotation_blake3"]); _ok(pr is not None and pm is not None and pr["seq"] + 1 == seq and (pm[2] == "rotate" if mode == "rotate" else pm[2] != "revoke") and old == (pr["new_pubkey"] if pm[2] == "rotate" else pr["old_pubkey"]) and (pm[0], seq) not in s_rs, "bad rotation chain"); root, pe, pmode = pm[0], pm[1], pm[2]; s_rs.add((root, seq))
        if mode == "rotate":
            np, eff, dn = rot["new_pubkey"], rot["effective_at"], dep.get(root, 0) + 1; _ok(dn <= MAX_ROTATION_CHAIN_DEPTH and (seq > 1 or (root, "r") not in s_1) and old not in g.successor_of and np not in used and np not in g.root_of_key and (pe is None or eff >= pe), "rotation fork/cycle/depth/eff")
            if seq == 1: s_1.add((root, "r"))
            dep[root], g.root_of_key[old], g.root_of_key[np], g.successor_of[old], g.effective_from_key[np], rcat[old] = dn, root, root, (np, eff, seq, b3), (eff, seq), rot["created_at"]; used.update((old, np)); meta[b3] = (root, eff, "rotate")
            if rot["recovery_pubkey"] is not None: g.recovery_keys[np] = rot["recovery_pubkey"]
        else:
            rf = rot["revoked_from"]; g.root_of_key.setdefault(old, root); meta[b3] = (root, pe, mode)
            if mode == "revoke": _ok((seq > 1 or (root, "k", old) not in s_1) and (au == old or g.recovery_keys.get(old) == au), "bad revoke"); s_1.add((root, "k", old)) if seq == 1 else None; g.revoked_from_key[old] = min(rf, g.revoked_from_key[old]) if old in g.revoked_from_key else rf
            else:
                did, ext = rot["revoked_delegation_id"], rot.get("ext") if isinstance(rot.get("ext"), Mapping) else {}; ru = ext.get("revoked_delegation_uri") if isinstance(ext.get("revoked_delegation_uri"), str) else None; rb = ext.get("revoked_delegation_blake3") if isinstance(ext.get("revoked_delegation_blake3"), str) else (ext.get("revocation_target_blake3") if isinstance(ext.get("revocation_target_blake3"), str) else None); s1k = (root, "d", did, ru or "", rb or ""); _ok(seq > 1 or s1k not in s_1, "dup revoke_delegation"); s_1.add(s1k) if seq == 1 else None; _ok(ru is None or g.root_of(parse_common_knowledge_uri(ru).owner_pubkey) == root, "cross-root revoked_delegation_uri"); pend_rd.append((b3, root, au, rot["created_at"], did, rf, ru, rb, rot["prev_rotation_blake3"] if pmode == "revoke_delegation" else None))
        g.verified_rotations[b3] = (root, mode, seq)
    q = deque(g.revoked_from_key.items())
    while q:
        old, rt = q.popleft()
        if old in g.successor_of and (s := g.successor_of[old]) and (rcat.get(old, s[1]) >= rt or s[1] >= rt or s[3] not in g.pre_compromise_anchors) and (s[0] not in g.revoked_from_key or min(rt, s[1]) < g.revoked_from_key[s[0]]): pt = min(rt, s[1]); g.revoked_from_key[s[0]] = pt; q.append((s[0], pt))
    for pk, rt in g.revoked_from_key.items(): r = g.root_of(pk); g.root_compromise_cutoff[r] = min(rt, g.root_compromise_cutoff[r]) if r in g.root_compromise_cutoff else rt
    for b3, root, au, cat, did, rf, ru, rb, prd in pend_rd:
        if g.root_of(au) != root or (prd is not None and prd not in g.auth_rev_dels): continue
        try: g._active(au, cat, b3)
        except KeyLifecycleError: continue
        g.auth_rev_dels.add(b3); g.revoked_delegations.setdefault((root, did), []).append((rf, ru, rb))
    d_keys, v_dels = set(), []
    for d in delegations: verify_key_delegation_record(d, now_unix_us=now_unix_us); dd = dict(d); d_keys.add(dd["delegate_pubkey"]); v_dels.append((f"pubky://{dd['author_pubkey']}{dd['signature']['canonical_storage_path']}", dd))
    for u, dd in v_dels: _ok(dd["issuer_pubkey"] not in d_keys, "transitive delegation"); dk = (g.root_of(dd["issuer_pubkey"]), dd["delegation_id"]); _ok(dk not in g.delegations_by_id or g.delegations_by_id[dk] == dd, "dup delegation_id"); g.delegations_by_id[dk] = g.delegations_by_uri[u] = dd; g.delegations_by_delegate.setdefault(dd["delegate_pubkey"], []).append(dd)
    return g
