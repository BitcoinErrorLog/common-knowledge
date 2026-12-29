<!-- SPDX-License-Identifier: Apache-2.0 -->

# Common Knowledge v1 Core Wire Profile

- **Status:** Concise v1 Wire Reference (Additive Implementer Profile)
- **Complete Normative Specification:** [`common-knowledge-v1.md`](common-knowledge-v1.md) (authoritative Phase 0 specification; whenever any edge case is omitted here, `common-knowledge-v1.md` governs)
- **Machine-Readable Contracts:** [`schemas/v1/`](../../schemas/v1/common-knowledge.common.v1.schema.json) (13 Draft 2020-12 JSON Schemas) and [`vectors/v1/golden-vectors.v1.json`](../../vectors/v1/golden-vectors.v1.json) (20 golden vectors, 49 BLAKE3 cross-record pins)
- **Companion References:** [`pubky-pkarr-architecture-grounding.md`](pubky-pkarr-architecture-grounding.md), [`common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md), [`decisions.md`](../decisions.md) (`OL0` through `OL21`)

This document extracts the minimal, self-contained wire protocol needed to build an independent clean-room verifier, publisher, indexer, or AI-agent client for Common Knowledge v1 in any language without wading through experiment harnesses or operational runbooks.

---

## 1. Core Identifiers, URI Grammar, and Path Safety

| Identifier | Wire Format / Grammar | Normative Rule |
|---|---|---|
| `PubkyId` | 52-char lowercase z-base-32: `^[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]$` | Raw 32-byte Ed25519 public key. Never emit the 57-char display prefix `pubky<z32>` on the wire. |
| `TimestampId` | 13-char uppercase Crockford Base32: `^[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]$` | Encodes unsigned 64-bit UNIX microseconds (`val << 1` into 65 bits); decoded microseconds MUST equal record `created_at` and lie in `[1727740800000000, now + 7200000000]`. |
| `HashId` | 26-char uppercase Crockford Base32: `^[0-9A-HJKMNP-TV-Z]{25}[048CGMRW]$` | Encodes the first 16 bytes of a domain-separated BLAKE3 digest (`val << 2` into 130 bits). |
| `SlugId` | `^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$` | Lowercase ASCII kebab-case (`1` to `64` bytes). |
| `StepBucket` | `^s[0-9]{12}$` | Fixed 12-digit zero-padded bucket `s{(step // 500) * 500:012d}` (`step` is `global_step` for `CheckpointManifest` and `target_step` for `ContributionRecord`). |
| `DayBucket` | `^d[0-9]{8}$` | Fixed 8-digit UTC calendar day `dYYYYMMDD` derived from `created_at`. |
| `CommonKnowledgeUri` | `pubky://<PubkyId><canonical_storage_path>` | Total URI `<= 1,024` UTF-8 code points; `canonical_storage_path` `<= 964` UTF-8 bytes; every path segment `<= 255` UTF-8 bytes. |

**Path Safety (`RelativePath` / `RelativeSafePath`):** Reject empty sets, `.`, `..`, `//`, leading or trailing `/`, `\`, `%`, `?`, `#`, ASCII control characters, Unicode whitespace, trailing dots or spaces on segments, Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1` through `COM9`, `LPT1` through `LPT9`), exact duplicates, ASCII case-fold collisions, and Unicode NFC/NFD collisions within any bundle.

**Homeserver Addressing (`pubky-homeserver` `v0.20.0`):** Resolve `_pubky.<z32>` via [PKARR](https://github.com/pubky/pkarr) (`BEP 44` over Mainline DHT), inspect `GET /info` for `"path-addressed-storage"`, address records at `https://_pubky.<z32>/storage/<z32><percent_encoded_path>`, verify the quoted 44-char standard Base64 BLAKE3 `ETag` against fetched bytes, and paginate directories with `limit=1000` and exclusive `cursor` (never assuming a single page holds an entire bucket).

---

## 2. The 8 Public Record Types (`/pub/common-knowledge/v1/`)

| # | Record | `schema_version` | Client Size Cap | Canonical Storage Path Template | Path-to-Body Fields Checked |
|---|---|---|---:|---|---|
| 1 | `ProjectRecord` | `common-knowledge.project.v1` | 64 KiB | `/pub/common-knowledge/v1/projects/{projectSlug}.json` | `project_slug` |
| 2 | `ExperimentRecord` | `common-knowledge.experiment.v1` | 64 KiB | `/pub/common-knowledge/v1/experiments/{projectSlug}/{experimentId}.json` | `project_slug`, `experiment_id` |
| 3 | `DatasetManifest` | `common-knowledge.dataset.v1` | 512 KiB | `/pub/common-knowledge/v1/datasets/{projectSlug}/{datasetId}.json` | `project_slug`, `dataset_id` |
| 4 | `CheckpointManifest` | `common-knowledge.checkpoint.v1` | 512 KiB | `/pub/common-knowledge/v1/checkpoints/{projectSlug}/{experimentId}/{stepBucket}/{checkpointId}.json` | `project_slug`, `experiment_id`, `step_bucket`, `checkpoint_id` |
| 5 | `ContributionRecord` | `common-knowledge.contribution.v1` | 64 KiB | `/pub/common-knowledge/v1/contributions/{projectSlug}/{experimentId}/{stepBucket}/{timestampId}.json` | `project_slug`, `experiment_id`, `step_bucket`, `timestamp_id` |
| 6 | `ReproductionAttestation` | `common-knowledge.attestation.v1` | 64 KiB | `/pub/common-knowledge/v1/attestations/{projectSlug}/{dayBucket}/{timestampId}.json` | `project_slug`, `day_bucket`, `timestamp_id` |
| 7 | `ReleaseRecord` | `common-knowledge.release.v1` | 512 KiB | `/pub/common-knowledge/v1/releases/{projectSlug}/{releaseId}.json` | `project_slug`, `release_id` |
| 8 | `ForkRecord` | `common-knowledge.fork.v1` | 64 KiB | `/pub/common-knowledge/v1/forks/{parentProjectSlug}/{timestampId}.json` | `parent_project_slug`, `timestamp_id` |

**Dataset Identity Derivation:**
- `dataset_id` MUST equal `HashId(BLAKE3(b"common-knowledge-dataset-id-v1\x00" || utf8(author_pubkey) || b"\x00" || utf8(project_slug) || b"\x00" || raw_32B(shards_merkle_blake3))[0..16])`.
- `dataset_urn` MUST equal `urn:common-knowledge:dataset:{author_pubkey}/{project_slug}/{dataset_id}`.
- Datasets exceeding `512 KiB` ship over bulk `BEP 52` + `BEP 19` storage while preserving identical embedded signatures and `canonical_storage_path` bindings.

**Release Kinds:** `ReleaseRecord` supports both trained model/adapter releases (`experiment_uri` non-null) and retrieval/documentation releases (`release_kind == "documentation_bundle"`, `experiment_uri == null`, per `OL12`). Optional quantized-copy parent lineage (`parent_release_uri`, `parent_release_blake3`, `parent_artifact_sha256`, per `OL11`) requires full publisher authorization on the referenced parent release.

---

## 3. Canonicalization, Signatures, and Hash Pinning

Every public record embeds a top-level `signature` object:

```json
{
  "alg": "Ed25519",
  "signer": "<52-char PubkyId>",
  "canonicalization": "JCS-RFC8785",
  "canonical_storage_path": "/pub/common-knowledge/v1/projects/<projectSlug>.json",
  "payload_blake3": "<64-char lowercase hex BLAKE3(utf8(jcs_without_signature))>",
  "sig": "<86-char unpadded Base64url; 86th char in [AEIMQUYcgkosw048]>"
}
```

### Mandatory Verification Steps (All Languages)

1. **Strict I-JSON (RFC 7493):** Reject duplicate object keys at any nesting depth, UTF-8 BOM, unpaired surrogates, `NaN`/`Infinity`/`-Infinity`, and numbers overflowing IEEE 754 binary64. Enforce full-string ECMA-262 regex anchors (`\A...\Z`, rejecting trailing `\n`).
2. **RFC 8785 JCS:** Strip top-level `"signature"`, serialize remaining object with UTF-16 code-unit key order, compact separators, and ECMAScript number formatting, and assert `BLAKE3(jcs_bytes).hex() == signature.payload_blake3`.
3. **Domain-Separated Signing Preimages:**
   - Public records: `b"common-knowledge-record-v1\x00" || utf8(signature.canonical_storage_path) || b"\x00" || utf8(jcs_without_signature)`
   - `PublisherDelegation`: `b"common-knowledge-delegation-v1\x00" || utf8(JCS(delegation_without_coordinator_signature))`
   - `MetadataTorrentDescriptor`: `b"common-knowledge-metadata-torrent-v1\x00" || utf8(JCS(descriptor_without_publisher_signature))`
4. **Canonical Base64url and Strict RFC 8032 Ed25519:** Confirm `sig` is 86 characters ending in `[AEIMQUYcgkosw048]`, decode-then-reencode matches verbatim, and verify with strict RFC 8032 (`verify_strict`, rejecting `S >= L`, small-order public keys including identity, and small-order `R`).
5. **Host and Path Binding:** Confirm `signature.signer == record.author_pubkey`, fetched URI `<host> == record.author_pubkey`, fetched `<path> == signature.canonical_storage_path`, all template parameters match body fields, `step_bucket` equals `s{(global_step // 500) * 500:012d}` for `CheckpointManifest` and `s{(target_step // 500) * 500:012d}` for `ContributionRecord`, `day_bucket` equals `d{UTC_YYYYMMDD(created_at)}` for `ReproductionAttestation`, and decoded `TimestampId == created_at`.
6. **Cross-Record Digests (`*_record_blake3`):** Computed over the complete signed record: `BLAKE3(utf8(JCS(full_signed_record_including_signature)))`.

---

## 4. Publisher Authorization and Two-Stage Ingestion

Signature validity proves only author identity; it never grants write authority over a project or experiment.

- **`ExperimentRecord` Authority:** `experiment.author_pubkey == project.author_pubkey` and `experiment.project_record_blake3` matches the verified `ProjectRecord`.
- **`CheckpointManifest` Authority:** Accepted ONLY IF signed directly by `experiment.coordinator_pubkey` (with `publisher_delegation` omitted), OR accompanied by a valid 7-binding `PublisherDelegation` with `"checkpoint"` in `allowed_roles`.
- **`ReleaseRecord` Authority:** Accepted ONLY IF:
  - Signed directly by `project.author_pubkey` (valid for both trained releases and `documentation_bundle` releases) OR by `experiment.coordinator_pubkey` when `release.experiment_uri` is non-null (with `publisher_delegation` omitted), OR
  - Accompanied by a valid 7-binding `PublisherDelegation` with `"release"` in `allowed_roles` (`coordinator_pubkey == experiment.coordinator_pubkey` when `release.experiment_uri != null`, or `project.author_pubkey` when `release.experiment_uri == null`).
- **7 Mandatory `PublisherDelegation` Bindings:** (1) `coordinator_pubkey` matches the authoritative coordinator or project key, (2) `delegate_pubkey == record.author_pubkey`, (3) `project_uri` and `project_record_blake3` match, (4) `experiment_uri` and `experiment_record_blake3` match (exact type equality, never conflating absent with `null`), (5) required role (`"checkpoint"` or `"release"`) in `allowed_roles`, (6) `not_before <= record.created_at <= expires_at` (plus local `revokedDelegationIds` filtering where configured: enforced in `packages/ck-indexer` today and queued for Python/Rust `ck-core` parity), and (7) strict RFC 8032 verification of `coordinator_signature`.
- **Two-Stage Ingestion Gate:**
  - **Stage 1 (Auth & Authority):** Records failing I-JSON, signature, path binding, or publisher authorization are dropped silently and MUST NEVER trigger `P_hard_violation`.
  - **Stage 2 (Authorized Content & Monotonicity):** Stage-1 authorized checkpoints/releases that fail schema, `RelativeSafePath`, `OL9` SPDX, SBOM, zero-`pickle`, or monotonicity/equivocation checks classify as `P_hard_violation = true`.
- **Untrusted Discovery & Social Tags (`OL11`, `OL13`):** `/pub/social/v1/tags/`, `pubky-nexus`, Nexus Scout, and `pubky/pinakes` are strictly untrusted discovery hints. They NEVER authorize code execution, bypass local verification, satisfy `AUTO_FOLLOW_QUORUM` alone, or trigger `P_hard_violation`.

---

## 5. Three-Ring `OL9` SPDX Allowlists and Zero-`pickle` Format Rules

| Ring | Allowlist | Hard-Rejected Categories |
|---|---|---|
| **Ring 1 (First-Party Core & Produced Weights)** | `Apache-2.0` (`SPDX-License-Identifier: Apache-2.0`) | Any vendored non-`Apache-2.0` source in core packages. |
| **Ring 2A (`third_party_code_spdx`, 16 items)** | `Apache-2.0`, `MIT`, `MIT-0`, `BSD-1-Clause`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`, `CC0-1.0`, `Unlicense` | `MPL-2.0`, `GPL-*`, `LGPL-*`, `AGPL-*`, `SSPL-*`, `EPL-*`, `CDDL-*`, `BUSL-*`, Intel MKL ISSL, `OpenRAIL*`, `LicenseRef-*`, `NOASSERTION`, `UNLICENSED`, proprietary blobs. |
| **Ring 2B (`dataset_and_base_weights_spdx`, 12 items)** | `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0` (public-domain sources require `public_domain_provenance` in `{us_gov_work, copyright_expired, cc0_dedication, pdm_1_0}`) | `CC-BY-NC-*`, `CC-BY-SA-*`, `CC-BY-ND-*`, `ODbL-*`, `GFDL-*`, custom restrictive model licenses (`Llama-*`, `Gemma-*`, `Meta-*`). |
| **Ring 3 (`common-knowledge-accel-*`)** | Out-of-tree dynamic accelerator plugins outside core lockfiles/containers | Zero `nvidia-*` CUDA/NVML wheels inside default lockfiles, containers, or Credible-Exit bundles. |

**Zero-`pickle` Boundary:** Complete 21 banned extensions everywhere (case-insensitive, matching `RelativeSafePath` in [`schemas/v1/common-knowledge.common.v1.schema.json`](../../schemas/v1/common-knowledge.common.v1.schema.json)): `.pkl`, `.pickle`, `.pt`, `.pth`, `.ckpt`, `.bin`, `.tar`, `.gz`, `.bz2`, `.xz`, `.zst`, `.zip`, `.whl`, `.joblib`, `.dill`, `.cloudpickle`, `.npz`, `.so`, `.dll`, `.dylib`, `.exe`. Reject ZIP, TAR, GZIP, ZSTD, ELF, Mach-O, PE, WASM, and Python pickle (binary protocols 2 through 5 and executable ASCII protocol 0/1 `INST`/`REDUCE`/`GLOBAL`) polyglots before loading. Permitted formats: structurally validated `.safetensors` (header `2 <= N <= 104,857,600`, no duplicate keys, depth `<= 4`, `<= 65,536` tensors, finite values), `.gguf` (version 2/3, no duplicate keys/tensors, valid alignment/types), `.tok16` (`uint16_le`, valid `vocab_size` bounds), `.parquet`, strict I-JSON `.json`/`.jsonl`, and unpacked UTF-8 text roles (`source_file`, `license_text`, `attribution_notice`, `sbom_cyclonedx`, `retrieval_index`, `selection_report`, `documentation_bundle`, `model_card`). Every checkpoint and release pins a CycloneDX 1.6 JSON SBOM (`sbom_blake3`).

---

## 6. Bulk Artifact Distribution (`BEP 52` + `BEP 19` + `bundle_merkle_blake3`)

- **Per-File Merkle (`pieces_root`):** Standard BitTorrent v2 (`BEP 52`) 16 KiB (`16,384 B`) SHA-256 leaf Merkle tree per file; tail blocks pad with zero-hash sibling leaves per BEP 52; `btih_v2 = SHA-256(bencode(info))` (32 bytes / 64 lowercase hex).
- **Bundle Digest (`bundle_merkle_blake3`):** Check path collision invariants, sort all file entries by raw UTF-8 byte order of `relative_path`, serialize each entry as the exact tab-delimited line `"{relative_path}\t{byte_length}\t{sha256}\t{blake3}\n"`, concatenate all lines as UTF-8 bytes, and compute one single `BLAKE3` digest (`64`-char lowercase hex).
- **Single-DHT Ownership (`crates/ck-dht`):** One wire-compatible `CkDhtNode` UDP actor (wire-interoperable with upstream `pubky/mainline` `AsyncDht`) handles both `BEP 44` PKARR DNS packets and `BEP 5` `get_peers`/`announce_peer` on `btih_v2[0..20]`. BitTorrent transfer engines (`libtorrent`) MUST run with `enable_dht = false`, `enable_upnp = false`, `enable_natpmp = false`, and `enable_lsd = false`, receiving peers from `ck-dht`.
- **Mandatory `BEP 19` HTTPS WebSeeds:** Multi-file mirrors end with `/` and serve each file at `<mirror_url_with_slash><info["name"]>/<relative_path>`. Clients MUST enforce `https://`, DNS-resolved IP pinning against SSRF (rejecting loopback, RFC 1918, link-local, ULA, CGNAT, and cross-scheme redirects), HTTP `206 Partial Content` + `Content-Range` + `ETag` continuity, and atomic promotion only after all file digests and `bundle_merkle_blake3` match.
- **Offline Records Fallback:** `MetadataTorrentDescriptor` (`common-knowledge.metadata-torrent.v1`, `piece_length = 16384`) announces on Mainline DHT topic `SHA-256(b"common-knowledge-project-dht-v1\x00" || utf8(project_uri))[0..20]` and pairs with deterministic HTTPS mirrors at `strip_trailing_slash(base_url) + canonical_storage_path`. Verify `publisher_signature` and publisher authorization BEFORE dialing any peer or URL.

---

## 7. Private `:rwe` State and 4-State Credible-Exit FSM

- **Private Paths (`/priv/common-knowledge/v1/`):** Per-device `policies/{deviceId}/node-policy.json.enc`, `policies/{deviceId}/sponsor-allowances.json.enc`, `state/{projectSlug}/{deviceId}.json.enc`, and native `createIndexSealer` index shards under `index/8/g<tag>/...`.
- **AEAD Envelope (`common-knowledge-priv-aes256gcm/v1`):** Per-path key via `derive_for_path(full_path)`, `AES-256-GCM` with fresh 12-byte CSPRNG nonce, versioned AAD `"common-knowledge-priv-aes256gcm/v1|" + owner_z32 + "|" + full_storage_path`, binary prefix `b"ck-priv-v1\x00"`, and hard `2^32 - 1` write ceiling before rotating to `/{deviceId}-{epoch}.json.enc`.
- **Anti-Rollback & Sticky Multi-Device Merge (Normative Section 2.4):**
  1. Each device anchors `(state_seq, state_blake3, hard_violation_locked)` in a local OS WAL (`write-temp-fsync-rename`) and rejects remote homeserver rollbacks.
  2. Across peer devices for the same `(project_uri, experiment_uri)`: verified `FORKED` (carrying a non-null verified `fork_target_uri`) strictly dominates all non-`FORKED` states (`HEALTHY`, `WARNING`, `PAUSED`) regardless of `local_checkpoint_seq` or `hard_violation_locked` (preventing lagging devices from un-forking a voluntarily forked device). Leaving `FORKED` requires an explicit higher-epoch operator re-anchor. If two peer devices are both in `FORKED` with distinct non-null `fork_target_uri` values `U1` and `U2`, break ties deterministically using strictly `PrivateFsmState` fields by selecting `min(U1, U2)` (the lexicographically smallest `fork_target_uri`) and surfacing an operator conflict alert.
  3. If no peer is `FORKED`, `hard_violation_locked` merges by sticky logical OR (forcing `PAUSED` when `true`).
  4. Only when no peer is `FORKED` and `hard_violation_locked == false` does higher verified `local_checkpoint_seq` win, breaking equal-seq ties by `PAUSED > WARNING > HEALTHY`.
- **4-State FSM Summary (`HEALTHY`, `WARNING`, `PAUSED`, `FORKED` + orthogonal `local_connectivity`):**
  - `P_hard_violation == true`: latches `hard_violation_locked = true`, enters `PAUSED` immediately, sets `allowance_end_deadline_unix_ms = hard_violation_detected_at_unix_ms + 300000` (5-minute emergency ceiling).
  - Operator-approved `ForkRecord` or verified `AUTO_FOLLOW_QUORUM` (in `PAUSED`, disabled by default): enters terminal `FORKED`, emits `paykit.allowance_end` for parent (never auto-transfers sponsor allowances), and spawns a fresh FSM on `(new_project_uri, new_experiment_uri)`.
  - `AUTO_FOLLOW_QUORUM` (Normative Section 8.3): requires passing, signed `ReproductionAttestation` records strictly bound to `fork.new_checkpoint_uri` (`target_uri`, `target_record_blake3`, `target_bundle_merkle_blake3`, verified dual locators, verified parity series) achieving WoT score `>= 4` with at least one `hop 1` attestor (`hop 1` weight `2`, `hop 2` weight `1`, capped at 1 per identity and 1 hop-2 per homeserver domain). Social tags (`ck-fork-ok`) alone NEVER authorize auto-fork (`OL11`).
  - `WARNING` grace timeout (`now_mono >= warning_deadline`) evaluates strictly before stability-window recovery (`P_stable_healthy`). `local_connectivity == OFFLINE` freezes timers without emitting negative records.

---

## 8. Minimal Clean-Room Conformance Checklist

An independent v1 implementation is wire-conformant when it passes all five gates:

1. Validates all 13 schemas in [`schemas/v1/`](../../schemas/v1/common-knowledge.common.v1.schema.json) with ECMA-262 full-string patterns and duplicate-key-rejecting I-JSON.
2. Verifies all 20 golden vectors, 16 public record signatures, 2 `PublisherDelegation` certificates, 1 `MetadataTorrentDescriptor`, 1 mirror challenge proof, and all 49 cross-record BLAKE3 pins in [`vectors/v1/golden-vectors.v1.json`](../../vectors/v1/golden-vectors.v1.json), while rejecting all 24 negative conformance cases in [`tests/test_contracts_and_vectors.py`](../../tests/test_contracts_and_vectors.py).
3. Matches all 7 `BEP 52` Merkle golden vectors (`0` through `524,289` bytes) and `BEP 19` multi-file URL + SSRF IP-pinning rules in [`common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md).
4. Passes the `OL9` Three-Ring SPDX allowlist + zero-`pickle` format validation tests (including all 21 banned extensions, ASCII/binary pickle polyglots, and GGUF/safetensors header caps).
5. Implements the 4-state Credible-Exit FSM with sticky `FORKED` and sticky `hard_violation_locked` multi-device merges, local WAL anti-rollback protection, and `fork.new_checkpoint_uri`-bound `AUTO_FOLLOW_QUORUM`.
