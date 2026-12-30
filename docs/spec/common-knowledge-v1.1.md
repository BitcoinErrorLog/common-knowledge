<!-- SPDX-License-Identifier: Apache-2.0 -->
# Common Knowledge Protocol v1.1: Key Lifecycle, Offline Verification CLI, and Additive Profile Hooks
**Status:** Draft 1.1 (strictly additive over `common-knowledge-v1.md`; all 13 `v1` schemas and 20 golden vectors remain byte-for-byte valid).
## 1. Unified CLI Contract (`ck-cli-output-v1`) and Offline Subcommands
- `ck` (Python) and `ck-core` (Rust) accept `--json` (stopping before `--` or `--eval-cmd` values) and emit one JCS object on stdout: `{"schema_version":"ck-cli-output-v1","ok":bool,"command":str,"exit_code":int,"result":obj|null,"error":null|{"code":str,"message":str}}` (`0` ok, `2` validation, `3` usage, `4` runtime/IO).
- `ck verify <target> [--pubkey <z32>] [--storage-path <path>] [--trust-bundle <file>] [--now-unix-us <int>] [--json]`: offline zero-network verification of single `v1`/`v1.1` JSON record, `.safetensors`/`.gguf`/`.tok16` binary, `records_bundle.jsonl`, or checkpoint/release/dataset/proof-pack dir (`O_NOFOLLOW`, `st_nlink==1`, bounded reads, zero banned extensions, outer-vs-embedded cross-check, cycle rejection).
- `ck proof pack build --record <file>... --out <dir-or-jsonl> [--artifact-root <dir>] [--trust-bundle <file>] [--now-unix-us <int>] [--json]` and `ck proof pack verify <bundle-dir-or-jsonl> [--artifact-root <dir>] [--trust-bundle <file>] [--pubkey <z32>] [--now-unix-us <int>] [--json]`: verifies records, `KeyAuthorityGraph`, full parent closure, DAG order, BLAKE3 pins, and optional artifacts, writing `records_bundle.jsonl` and `proof_pack_manifest.json` (`ck-proof-pack-v1`).
## 2. Additive `DatasetManifest` Roles (OL12 / OL24)
Optional `dataset_role` defaults to `training_corpus`; enum `["training_corpus","eval_oracle_suite","documentation_bundle","selection_report"]`. `eval_oracle_suite` requires `eval_oracle_suite` (`suite_id`, `task_count` in `1..=1000000`, `oracle_manifest_sha256`, `oracle_manifest_blake3`, `sealed_pool_digest_sha256`, `allow_network: false`, optional `retrieval_index_sha256`), forbidden otherwise; `documentation_bundle` requires a `.md`/`.txt`/`.rst`/`.html`/`.json`/`.jsonl` shard; `selection_report` requires `selection_report_file`. Indexers expose Perspective AST `dataset_role` filter.
## 3. Key Lifecycle Protocol (`v1.1`) and Authority Truth Table
- Paths: `/pub/common-knowledge/v1/keys/rotations/<TimestampId>.json` (`common-knowledge.key-rotation.v1.1`), `/pub/common-knowledge/v1/keys/delegations/<TimestampId>.json` (`common-knowledge.key-delegation.v1.1`). Domains: `common-knowledge-key-rotation-new-key-v1.1\0` over JCS(`schema_version,rotation_id,seq,old_pubkey,new_pubkey,effective_at`); `common-knowledge-key-delegation-v1.1\0` over JCS(`schema_version,delegation_id,issuer_pubkey,delegate_pubkey,allowed_record_types,not_before,expires_at,project_uri,experiment_uri`).
- Delegation bounds: `expires_at - not_before <= 7_776_000_000_000` us (90d); `allowed_record_types` in `["ContributionRecord","ReproductionAttestation"]` (all 8 others forbidden); non-transitive; delegation revocations keyed by `(issuer_root, delegation_id)` plus optional `ext.revoked_delegation_uri`/`revoked_delegation_blake3`.
- Chain, authority, & DoS bounds: monotonic `seq >= 1` (`seq==1` has `prev_rotation_blake3==null`, unique per `(root,seq)`), monotonic `effective_at`, no cycles/equivocation/key-reuse, no chaining after `revoke`, `O(N)` worklist forward compromise propagation unless in `pre_compromise_anchors`, delegate supersession, root-lineage compromise cutoff across predecessor delegations, bounds `4096` rotations / `4096` delegations / depth `<= 64`, `ExperimentRecord.author_pubkey` must match `ProjectRecord.author_pubkey` or planned rotation (never delegation).
| Case | State / Scope | Outcome |
|---|---|---|
| T1 / T2 / T3 | Active root; rotated `K2` `>= effective_at` / `< effective_at` | ACCEPT (`direct`) / ACCEPT (`rotated`) / REJECT |
| T4 / T5 | Rotated-out `K1` `>= effective_at` / `< effective_at` | REJECT / ACCEPT (`direct`) |
| T6 / T7 | Bad `new_key_signature`; self-rotation, cycle, fork, or non-monotonic `seq` | REJECT |
| T8 / T9 / T10 / T11 | `revoke` `>= revoked_from`; spoofed revoke; `< revoked_from` unanchored / anchored | REJECT / REJECT / REJECT / ACCEPT |
| T12 / T13 / T14 / T15 / T16 | Valid delegation / expired or >90d / 8 forbidden types / OOB, revoked, transitive / unauthorized `ExperimentRecord` | ACCEPT (`delegated`) / REJECT / REJECT / REJECT / REJECT |
## 4. Canonical Draft 2020-12 JSON Schemas (`schemas/v1.1/`)
### `common-knowledge.key-rotation.v1.1.schema.json`
```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1.1/common-knowledge.key-rotation.v1.1.schema.json",
  "title": "KeyRotationRecord", "type": "object", "additionalProperties": false,
  "$defs": { "CompactSig": { "type": "object", "additionalProperties": false, "required": ["alg", "signer", "canonicalization", "sig"], "properties": { "alg": { "const": "Ed25519" }, "signer": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/PubkyId" }, "canonicalization": { "const": "JCS-RFC8785" }, "sig": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/CanonicalEd25519Sig" } } } },
  "required": ["schema_version", "rotation_id", "seq", "prev_rotation_blake3", "mode", "created_at", "author_pubkey", "old_pubkey", "new_pubkey", "effective_at", "revoked_from", "recovery_pubkey", "revoked_delegation_id", "new_key_signature", "signature"],
  "properties": {
    "schema_version": { "const": "common-knowledge.key-rotation.v1.1" },
    "rotation_id": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/TimestampId" },
    "seq": { "type": "integer", "minimum": 1, "maximum": 1000000 },
    "prev_rotation_blake3": { "type": ["string", "null"], "pattern": "^[0-9a-f]{64}$" },
    "mode": { "enum": ["rotate", "revoke", "revoke_delegation"] },
    "created_at": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/UnixMicros" },
    "author_pubkey": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/PubkyId" },
    "old_pubkey": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/PubkyId" },
    "new_pubkey": { "type": ["string", "null"], "pattern": "^[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]$" },
    "effective_at": { "type": ["integer", "null"], "minimum": 1727740800000000, "maximum": 9007199254740991 },
    "revoked_from": { "type": ["integer", "null"], "minimum": 1727740800000000, "maximum": 9007199254740991 },
    "recovery_pubkey": { "type": ["string", "null"], "pattern": "^[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]$" },
    "revoked_delegation_id": { "type": ["string", "null"], "pattern": "^[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]$" },
    "new_key_signature": { "oneOf": [{ "type": "null" }, { "$ref": "#/$defs/CompactSig" }] },
    "reason": { "type": "string", "minLength": 1, "maxLength": 512 },
    "ext": { "type": "object", "additionalProperties": true },
    "signature": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/SignatureEnvelope" }
  },
  "allOf": [
    { "if": { "properties": { "mode": { "const": "rotate" } } }, "then": { "properties": { "new_pubkey": { "type": "string" }, "effective_at": { "type": "integer", "minimum": 1727740800000000, "maximum": 9007199254740991 }, "revoked_from": { "type": "null" }, "new_key_signature": { "$ref": "#/$defs/CompactSig" } } }, "else": { "required": ["reason"], "properties": { "new_pubkey": { "type": "null" }, "effective_at": { "type": "null" }, "revoked_from": { "type": "integer", "minimum": 1727740800000000, "maximum": 9007199254740991 }, "recovery_pubkey": { "type": "null" }, "new_key_signature": { "type": "null" } } } },
    { "if": { "properties": { "mode": { "const": "revoke_delegation" } } }, "then": { "properties": { "revoked_delegation_id": { "type": "string" } } }, "else": { "properties": { "revoked_delegation_id": { "type": "null" } } } },
    { "if": { "properties": { "seq": { "const": 1 } } }, "then": { "properties": { "prev_rotation_blake3": { "type": "null" } } }, "else": { "properties": { "prev_rotation_blake3": { "type": "string" } } } }
  ]
}
```
### `common-knowledge.key-delegation.v1.1.schema.json`
```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1.1/common-knowledge.key-delegation.v1.1.schema.json",
  "title": "KeyDelegationRecord", "type": "object", "additionalProperties": false,
  "required": ["schema_version", "delegation_id", "created_at", "author_pubkey", "issuer_pubkey", "delegate_pubkey", "allowed_record_types", "not_before", "expires_at", "project_uri", "experiment_uri", "delegate_signature", "signature"],
  "properties": {
    "schema_version": { "const": "common-knowledge.key-delegation.v1.1" },
    "delegation_id": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/TimestampId" },
    "created_at": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/UnixMicros" },
    "author_pubkey": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/PubkyId" },
    "issuer_pubkey": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/PubkyId" },
    "delegate_pubkey": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/PubkyId" },
    "allowed_record_types": { "type": "array", "minItems": 1, "maxItems": 2, "uniqueItems": true, "items": { "enum": ["ContributionRecord", "ReproductionAttestation"] } },
    "not_before": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/UnixMicros" },
    "expires_at": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/UnixMicros" },
    "project_uri": { "oneOf": [{ "type": "null" }, { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri" }] },
    "experiment_uri": { "oneOf": [{ "type": "null" }, { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri" }] },
    "delegate_signature": { "$ref": "common-knowledge.key-rotation.v1.1.schema.json#/$defs/CompactSig" },
    "ext": { "type": "object", "additionalProperties": true },
    "signature": { "$ref": "../v1/common-knowledge.common.v1.schema.json#/$defs/SignatureEnvelope" }
  },
  "allOf": [{ "if": { "properties": { "experiment_uri": { "type": "string" } } }, "then": { "properties": { "project_uri": { "type": "string" } } } }]
}
```
