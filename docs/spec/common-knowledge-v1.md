<!-- SPDX-License-Identifier: Apache-2.0 -->

# Common Knowledge v1 Protocol Specification

**Status:** Draft v1.3 (Phase 0 Round 2 Remediated + `OL11`/`OL13` Aligned, Implementation-Ready)
**Repository:** `BitcoinErrorLog/common-knowledge` (`Apache-2.0`)
**Unified CLI:** `ck` (`ck fit`, `ck lora`, `ck diloco`, `ck parity`, `ck eval-sandbox`, `ck scrub`, `ck merge`)
**Pubky Namespaces:** `/pub/common-knowledge/v1/` (public manifests) and `/priv/common-knowledge/v1/` (encrypted per-device policy, FSM state, and saved index)
**Governing Decisions:** [decisions.md](../decisions.md) (`OL0` through `OL21`)
**Sibling Specifications:** [core-wire-profile-v1.md](core-wire-profile-v1.md), [pubky-pkarr-architecture-grounding.md](pubky-pkarr-architecture-grounding.md), [common-knowledge-runtime-p2p.md](common-knowledge-runtime-p2p.md), [phase-0-harnesses.md](phase-0-harnesses.md), [project-context.md](../project-context.md), [common-knowledge-phase-0.plan.md](../../plans/common-knowledge-phase-0.plan.md)
**Historical Note (`OL2`):** Formerly named Mixup during early Phase 0 drafting; all normative paths, schemas, and signatures in v1 use `common-knowledge` exclusively.

---

## 0. Scope, Invariants, and Verified Upstream Baseline

Common Knowledge is Synonym's 100 percent permissive open-source Independent Intelligence protocol for decentralized model training, verification, and credible-exit model hosting. Every layer builds on sovereign Pubky identities, Pubky Homeservers, BitTorrent Mainline DHT (`pkarr` and `mainline`), BitTorrent v2 (`BEP 52`) plus `BEP 19` HTTPS mirrors, and Paykit v0.2 sponsorships, with zero centralized gatekeepers and zero proprietary dependencies.

### 0.1 Hard Protocol Invariants

1. **Three-Ring 100 Percent Permissive Open-Source Boundary (`OL0`, `OL4`, `OL9`):** Every artifact is governed by machine-enforced per-category SPDX allowlists (Section 3.1): Ring 1 first-party code and weights (`Apache-2.0`), Ring 2A consumed third-party code (`Apache-2.0`, `MIT`, `MIT-0`, `BSD-1-Clause`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`, `CC0-1.0`, `Unlicense`), Ring 2B datasets and base weights (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0` plus mandatory `public_domain_provenance` codes), and Ring 3 out-of-tree optional hardware acceleration plugins (`common-knowledge-accel-*`). There is no `research-nc` tier: `MPL-2.0`, `GPL-*`, `LGPL-*`, `AGPL-*`, `SSPL-*`, `EPL-*`, `CDDL-*`, `BUSL-*` (explicitly never `BSL-*`), `CC-BY-NC-*`, `CC-BY-SA-*`, `CC-BY-ND-*`, `ODbL-*`, `UNLICENSED`, and proprietary licenses fail schema and client validation outright.
2. **Zero `pickle` and Strictly Validated Artifact Formats:** Python `pickle`, unsafe `torch.load`, `.pkl`, `.pickle`, `.pt`, `.pth`, `.bin`, `.tar`, `.gz`, `.zip`, `.whl`, and archive polyglots are banned everywhere. Only structurally validated `.safetensors`, `.gguf`, `.json`, `.jsonl`, `.parquet`, `.tok16` (`uint16_le` token shards), and unpacked UTF-8 text roles (`source_file`, `license_text`, `attribution_notice`, `sbom_cyclonedx`, `retrieval_index`, `selection_report`) with pinned SHA-256, BLAKE3, and per-file BEP 52 `pieces_root` digests are allowed.
3. **BitTorrent v2 (`BEP 52`) plus HTTPS (`BEP 19`) Canonical Locators (`OL1`, `OL5`):** Bulk artifact transfer mandates BitTorrent v2 (`btih-v2` / `btmh` over Mainline DHT `btih_v2[0..20]`) paired with interchangeable `https` `BEP 19` web-seed and HTTP Range mirrors. Common Knowledge v1 has zero Tether/QVAC dependency and zero Holepunch/Hypercore (`pear://`, `hyperdrive`, `hyperblob`) requirement.
4. **Offline-Verifiable Authorized Credible Exit (`OL3`, `OL6`, `V1-P0-01`):** Every `/pub/common-knowledge/v1/` record embeds an Ed25519 signature over RFC 8785 JCS and its canonical storage path (`b"common-knowledge-record-v1\x00"`), and checkpoints and releases require strict publisher authorization (`ExperimentRecord.coordinator_pubkey` or a valid non-expired `PublisherDelegation` cert). Credible-exit bundles are self-contained, shipping model/optimizer/residual/cursor/RNG states together with unpacked source code, CycloneDX 1.6 SBOM, `LICENSE`, `NOTICE`, `ATTRIBUTIONS.jsonl`, and `records_bundle.jsonl`.
5. **No Native Token and Honest Paykit v0.2 / Dispatch Boundary (`OL8`, `PG-P1-05`):** Common Knowledge defines no native token and no per-gradient micropayment loop. Static public endpoint discovery and unrequested payments read `/pub/pubky-dispatch/v1/identity.json` and `/pub/pubky-dispatch/v1/apps/<app_id>.json` directly from Pubky Homeservers without Dispatch uptime, while interactive requests, recurring billing, and Allowances use Paykit v0.2 over Pubky Dispatch (`dispatch.staging.pubky.app` on `regtest`/`signet` in Phase 0; `mainnet` gated behind Track C). Common Knowledge owns zero Dispatch protocol extensions.

### 0.2 Verified Upstream Compatibility Baseline

| Upstream Repository | Pinned Baseline | Verified Wire Constants and Operational Rules |
| --- | --- | --- |
| `pubky/pkarr` | `pkarr` `9.0.0` (`ff0ee2e`) | 52-char z-base-32 Ed25519 pubkey (final char `y` or `o`), BEP 44 `SignedPacket` max 1,000 B DNS / 1,104 B wire / 1,072 B relay, `_pubky` RR TTL `3,600 s`, relay default rate limit `2 req/s` (`pkarr-relay` `0.6.4`), relays `pkarr.pubky.app` and `pkarr.pubky.org` |
| `pubky/mainline` | `mainline` `8.0.1` (`f362949`) | Single-actor Mainline DHT wire contract supporting BEP 5 (`find_node`, `get_peers`, `announce_peer`, compact `nodes`), BEP 32 (`nodes6`), BEP 43 (`ro=1`), and BEP 44 (`get`/`put`); 20-byte `Id` (`btih_v2[0..20]` for BEP 52). Ring 1 `crates/ck-dht` provides a Rust 1.83 MSRV wire-compatible clean-room implementation because upstream `mainline` `8.0.1` requires Rust 1.85+/edition2024 |
| `pubky/pubky-homeserver` | `v0.20.0` (`a6ec75b4`, canonical SDK baseline; `0.18.0` legacy lane only) | Path-addressed `https://_pubky.<z32>/storage/<z32><path>` (`GET /info`), `StoragePath` max 255 B segment / 972 B raw (964 B under Common Knowledge URI ceiling), `DEFAULT_MAX_LIST_LIMIT = 1000`, quoted 44-char standard Base64 BLAKE3 `ETag`, `FILE_METADATA_SIZE = 256` B, `max_concurrent_uploads_per_user_per_replica = 4`, streaming PUT (no hard `~100 MiB` server cap), `/events-stream` numeric Postgres `BIGINT` cursors (`0 <= c <= i64::MAX`, max 50 users, max 5 paths, `live` incompatible with `reverse`), `:rwe` `signedApprovalV1` HPKE RFC 9180 + HKDF-SHA-256 |
| `pubky/pubky-social-specs` | `v1.0.0` (`7682986`) | Canonical `pubky://<z32>/<path>` grammar, 13-char Crockford `TimestampId`, 26-char Crockford `HashId`, `buildTag` (`AllowedSchemes::Universal`, max 1,024 code points, never `/priv/`), `follows`, private `mutes`, `collection` posts (max 100 items) |
| `pubky/pubky-indexer` | `@synonymdev/pubky-indexer` `0.3.0` (`75c7afc`) | Zero-dep core, pluggable `Domain<D>`, 50-user / 1,000-event batching, `homeserverConcurrency = 6`, `savedBudgetBytes = 8 MB` (20 MB Homegate tier), `createIndexSealer` (`AES-256-GCM`), WebDAV `LOCK` / `UNLOCK` |
| `pubky/paykit-rs` | `v0.2.0-rc1` (`73316bf`) | Homeserver discovery at `/pub/pubky-dispatch/v1/identity.json` and `/pub/pubky-dispatch/v1/apps/<26-char-z32-app_id>.json`, `PaymentEndpointIdentifier` Table Version 1 (19 normative BTC/LN asset/unit/network entries), `PaymentAmount` (`Decimal`, max 18 fraction digits), `PaymentRequest`, `PaymentProof`, `PaymentReceipt`, Allowances; `routed-fill-v1` is informative/experimental only |

---

## 1. Pubky and PKARR Transport, URI Grammar, Rate Limits, and Quota Management

### 1.1 Canonical Identifiers, Path Ceilings, and Chronology Rules

1. **`PubkyId`:** Exact 52-character lowercase z-base-32 Ed25519 public key (`^[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]$`). Emit raw `.z32()` strings everywhere in JSON, paths, and query parameters; never emit the 57-character display prefix `pubky<z32>`.
2. **`TimestampId` and Multi-Writer Coordination (`V1-P2-07`, `V1-P3-03`):** 13-character uppercase Crockford Base32 (`^[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]$`) encoding big-endian unsigned 64-bit UNIX microseconds (`val << 1` into 65 bits). Valid values MUST satisfy `1727740800000000 <= ts <= now + 7200000000`.
   - **Chronology invariant:** Decoded `TimestampId` microseconds MUST equal the record's `created_at` field exactly, and `updated_at >= created_at` MUST hold wherever `updated_at` is present.
   - **Multi-writer collision prevention:** Because Pubky homeservers lack conditional `If-Match` PUTs, any identity writing from multiple devices or after a restart MUST observe the latest directory entry (`GET .../?reverse=true&limit=1`), compute `ts = max(now_micros, observed_latest_micros + 1)`, and coordinate shared collections via WebDAV `LOCK`/`UNLOCK` (or per-writer sharded paths for `/priv/` state) with automatic retry on `423 Locked`.
3. **`HashId`:** 26-character uppercase Crockford Base32 (`^[0-9A-HJKMNP-TV-Z]{25}[048CGMRW]$`) of the first 16 bytes of a domain-separated BLAKE3 digest (`val << 2` into 130 bits).
4. **`SlugId`:** Lowercase ASCII kebab-case matching `^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$` (1 to 64 bytes).
5. **`StepBucket` (`V1-P2-08`):** Fixed 12-digit zero-padded string `s{(step // 500) * 500:012d}` (for example `s000000000000`, `s000000000500`), preserving Postgres `COLLATE "C"` reverse lexical ordering across steps `0` through `999,999,999,999`.
6. **`DayBucket` (`V1-P2-08`):** Fixed 8-digit UTC calendar day `d{YYYYMMDD}` (for example `d20261220`) computed deterministically from the UTC date of `created_at`, keeping attestation buckets strictly bounded and lexicographically sortable.
7. **Combined `964 B` Storage Path / `1,024` Char URI Ceiling (`V1-P3-02`, `V1-P2-02`, `PG-P2-07`):**
   - `CommonKnowledgeUri` has form `pubky://<52-char-PubkyId><canonical_storage_path>`. Because `len("pubky://") + 52 = 60` bytes and `pubky-social-specs` v1.0.0 caps referenced URIs at `1,024` UTF-8 code points, every `canonical_storage_path` MUST be **at most `964` UTF-8 bytes** (well inside `pubky-homeserver`'s `972 B` raw `StoragePath` ceiling), with each segment at most `255` UTF-8 bytes.
   - Canonical URI and `RelativePath` parsers MUST reject `.`, `..`, `//`, leading or trailing `/`, `\`, `%`, `?`, `#`, ASCII control chars, Unicode whitespace, trailing dots or spaces on segments, Windows-reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1` through `COM9`, `LPT1` through `LPT9`, case-insensitive with or without extension), exact duplicate paths, ASCII case-fold collisions, and Unicode NFC/NFD normalization collisions across files in the same bundle.

### 1.2 Homeserver Transport, PKARR Cache/Rate Budgets, and 20 MB Homegate Retention Policy

1. **Canonical HTTP Endpoint (`PG-P2-04`):** Target `pubky` SDK **`0.20.0`** as the canonical baseline (`0.18.0` retained only as a legacy compatibility lane). Resolve `_pubky.<owner_z32>` via PKARR, feature-detect `"path-addressed-storage"` via `GET /info`, and address records at `https://_pubky.<owner_z32>/storage/<owner_z32><percent_encoded_path>`. Verify RFC 7250 Raw Public Key TLS 1.3 or fall back to ICANN HTTPS per `TransportResolver`. Send `If-None-Match` with the quoted 44-char standard Base64 BLAKE3 `ETag` and verify fetched bytes against the expected BLAKE3 digest.
2. **PKARR TTL and Relay Rate Limits (`PG-P2-02`):**
   - **Cache TTL:** Honor the clamped signed `_pubky` DNS RR TTL (`3,600 s` = 1 hour default, matching `pubky-homeserver` and SDK `DEFAULT_STALE_AFTER`), never a hardcoded 6-hour stale cache. On transient relay errors retry with exponential backoff from 1 minute up to 1 hour.
   - **Relay rate budget:** Default client token bucket to **`2 req/s`** per PKARR relay (matching `pkarr-relay` `0.6.4` `RateLimiterConfig::default()`), raising above `2 req/s` only when explicitly configured for a known higher-quota operator and backing off immediately on HTTP `429` + `Retry-After`.
   - **Homeserver `/events-stream`:** Poll at most `1 req/s` per homeserver, batch up to `50` users (`MAX_EVENT_STREAM_USERS = 50`) and at most `5` path prefixes (`MAX_EVENT_STREAM_PATHS = 5`), use decimal Postgres `BIGINT` cursors (`0 <= c <= 9223372036854775807`), and never combine `live=true` with `reverse=true`.
3. **Record Size Ceilings and Upload Concurrency (`PG-P1-09`, `PG-P2-03`):**
   - Note that `pubky-homeserver` streaming `PUT` has no server-hardcoded `~100 MiB` body limit; Common Knowledge enforces strict client-side record byte ceilings instead: **`64 KiB` (`65,536 B`)** for compact records (`ProjectRecord`, `ExperimentRecord`, `ContributionRecord`, `ReproductionAttestation`, `ForkRecord`) and **`512 KiB` (`524,288 B`)** for `DatasetManifest`, `CheckpointManifest`, and `ReleaseRecord`. Larger `DatasetManifest` files are stored in bulk BEP 52 + HTTPS storage referenced by their curator-bound `DatasetUrn` and exact SHA-256/BLAKE3.
   - Limit concurrent writes to at most **`4`** per user per homeserver (`max_concurrent_uploads_per_user_per_replica = 4`), accounting for `FILE_METADATA_SIZE = 256` bytes per entry.
4. **Origin 20 MB Homegate Quota Reservation and Byte-Adaptive Retention Policy (`V1-P1-08`):**
   - Active writers operating on a 20 MB (`20,000,000 B`) Homegate tier MUST partition quota defensively: **`8,000,000 B`** reserved for `@synonymdev/pubky-indexer` saved index (`/priv/common-knowledge/v1/index/8/`), **`2,000,000 B`** reserved for `/priv/common-knowledge/v1/{policies,state}/`, and **`10,000,000 B`** reserved for `/pub/common-knowledge/v1/` (accounting for `256 B` `FILE_METADATA_SIZE` per entry).
   - **Deterministic Byte-Adaptive Rolling Retention:** Cap active Common Knowledge public records at **`B_budget = 8,000,000 B`** (`80%` of the `10,000,000 B` public partition, preserving 2 MB headroom for concurrent writes and metadata overhead). Always pin on origin: the genesis `CheckpointManifest` (`checkpoint_seq == 0`), the latest verified clean checkpoint anchor, and active `ReleaseRecord` / `ForkRecord` anchors (`<= 4` pinned manifests totaling `B_pinned <= 2,100,000 B` even at max `512 KiB` size). Compute rolling checkpoint retention dynamically from measured on-origin record sizes (`measured_bytes = actual_json_bytes + 256`): **`N_keep = max(2, floor((B_budget - B_pinned) / max_measured_checkpoint_bytes))`**. Older superseded `CheckpointManifest` and `ContributionRecord` files beyond `N_keep` are pruned from the origin homeserver ONLY AFTER confirming full archival persistence across `>= min_mirrors_k` independent BEP 52 + BEP 19 mirrors (where complete history remains permanently available).
   - **Mandatory Tier Migration and HTTP `507` Recovery:** Coordinators MUST migrate to a Passport tier (`10 GB`, or `1 GiB` legacy Passport) or self-hosted homeserver BEFORE pinned anchors `B_pinned` exceed **`6,000,000 B`**, preventing `507` pruning deadlocks. On HTTP `507 Insufficient Storage`, pause publishing, do NOT advance `checkpoint_seq`, prune oldest non-pinned superseded public records down to `N_keep`, compact the saved index, and retry the PUT idempotently. High-frequency experiments (`cadence_sec < 600`) MUST run on a Passport or self-hosted homeserver tier.

---

## 2. Namespace Layout, Signatures, Publisher Authorization, and `:rwe` Private State

### 2.1 Canonical 8-Record Public Namespace (`/pub/common-knowledge/v1/`)

All eight public record types use one single canonical schema name, one sharded path template, and deterministic path/body field equality:

| # | Canonical Record Name | `schema_version` | Size Cap | Canonical Storage Path Template | Path Fields Checked Against Body |
| --- | --- | --- | ---: | --- | --- |
| 1 | `ProjectRecord` | `common-knowledge.project.v1` | 64 KiB | `/pub/common-knowledge/v1/projects/{projectSlug}.json` | `project_slug` |
| 2 | `ExperimentRecord` | `common-knowledge.experiment.v1` | 64 KiB | `/pub/common-knowledge/v1/experiments/{projectSlug}/{experimentId}.json` | `project_slug`, `experiment_id` |
| 3 | `DatasetManifest` | `common-knowledge.dataset.v1` | 512 KiB | `/pub/common-knowledge/v1/datasets/{projectSlug}/{datasetId}.json` | `project_slug`, `dataset_id` |
| 4 | `CheckpointManifest` | `common-knowledge.checkpoint.v1` | 512 KiB | `/pub/common-knowledge/v1/checkpoints/{projectSlug}/{experimentId}/{stepBucket}/{checkpointId}.json` | `project_slug`, `experiment_id`, `step_bucket`, `checkpoint_id` |
| 5 | `ContributionRecord` | `common-knowledge.contribution.v1` | 64 KiB | `/pub/common-knowledge/v1/contributions/{projectSlug}/{experimentId}/{stepBucket}/{timestampId}.json` | `project_slug`, `experiment_id`, `step_bucket`, `timestamp_id` |
| 6 | `ReproductionAttestation` | `common-knowledge.attestation.v1` | 64 KiB | `/pub/common-knowledge/v1/attestations/{projectSlug}/{dayBucket}/{timestampId}.json` | `project_slug`, `day_bucket`, `timestamp_id` |
| 7 | `ReleaseRecord` | `common-knowledge.release.v1` | 512 KiB | `/pub/common-knowledge/v1/releases/{projectSlug}/{releaseId}.json` | `project_slug`, `release_id` |
| 8 | `ForkRecord` | `common-knowledge.fork.v1` | 64 KiB | `/pub/common-knowledge/v1/forks/{parentProjectSlug}/{timestampId}.json` | `parent_project_slug`, `timestamp_id` |

**Dataset `dataset_id` Preimage and Bulk URN (`V1-P2-09`, `PG-P1-12`):**
- `dataset_id` MUST equal the 26-character Crockford `HashId` over `BLAKE3(b"common-knowledge-dataset-id-v1\x00" || utf8(author_pubkey) || b"\x00" || utf8(project_slug) || b"\x00" || raw_32B(shards_merkle_blake3))[0..16]`.
- Every `DatasetManifest` also carries its curator-bound `dataset_urn` equal to `urn:common-knowledge:dataset:{author_pubkey}/{project_slug}/{dataset_id}`. Even when a `DatasetManifest` exceeds `512 KiB` and is distributed exclusively over bulk BEP 52 + HTTPS rather than PUT onto a homeserver, its embedded signature still binds `canonical_storage_path = /pub/common-knowledge/v1/datasets/{project_slug}/{dataset_id}.json`, `author_pubkey`, and `dataset_urn`, keeping online and offline verification identical.

**Mandatory Sharded Listing and Cursor Pagination (`V1-P2-08`):**
- To locate the newest shard directory, issue `GET /storage/<owner>/pub/common-knowledge/v1/<collection>/<projectSlug>/.../?shallow=true&reverse=true&limit=10`.
- Because dense multi-contributor rounds or busy verifier days can exceed 1,000 entries inside a single bucket, clients MUST NEVER assume a single bucket fits in one response: ALWAYS loop with `limit=1000` and exclusive `cursor=<last_returned_entry_path>` until a page returns fewer than `limit` lines or HTTP `404`.

### 2.2 Locked Self-Authenticating Ed25519 Signature Envelope and Strict I-JSON Parsing

Every public record embeds a mandatory `signature` object (matching all sibling Common Knowledge specs byte-for-byte; closing `V1-P1-13`, `PG-P1-01`, `V1-P2-01`, `V1-P2-04`, `V1-P2-05`):

```json
{
  "alg": "Ed25519",
  "signer": "<52-char z-base-32 Ed25519 pubkey>",
  "canonicalization": "JCS-RFC8785",
  "canonical_storage_path": "/pub/common-knowledge/v1/projects/<projectSlug>.json",
  "payload_blake3": "<64-char hex BLAKE3(utf8(jcs_without_signature))>",
  "sig": "<86-char canonical Base64url with 86th char in [AEIMQUYcgkosw048]>"
}
```

**Normative Parsing, Signing, and Verification Algorithm:**
1. **Strict Duplicate-Key-Rejecting I-JSON Parsing (`V1-P2-01`):** Parse raw UTF-8 JSON using an RFC 7493 I-JSON parser that rejects duplicate object keys at every nesting depth (never last-writer-wins), rejects UTF-8 BOM, rejects unpaired surrogates, rejects `NaN`/`Infinity`/`-Infinity`, rejects numbers overflowing IEEE 754 binary64 (such as `1e400`), and enforces ECMA-262 full-string pattern matching (`\A...\z`, never Python `re.search`). Validate against the record's Draft 2020-12 JSON Schema BEFORE signing or accepting.
2. **RFC 8785 JCS Serialization:** Remove top-level `"signature"` and serialize the remaining object with RFC 8785 JCS (object keys sorted by **UTF-16 code units**, compact separators, ECMAScript `Number::toString` formatting). Verify `BLAKE3(jcs_bytes).hex() == signature.payload_blake3`.
3. **Locked Signing Preimage:** Construct exact bytes: `b"common-knowledge-record-v1\x00" || utf8(signature.canonical_storage_path) || b"\x00" || utf8(jcs_without_signature)`.
4. **Canonical Base64url (`V1-P2-04`):** `signature.sig` MUST be 86 unpadded Base64url characters whose 86th character lies in `[AEIMQUYcgkosw048]` (zero unused trailing padding bits) and MUST equal `base64url_nopad(decode(signature.sig))` verbatim.
5. **Strict RFC 8032 Ed25519 Verification (`V1-P2-05`):** Sign with `pkarr::Keypair::sign(&preimage)`. Verify across all languages using **strict RFC 8032** verification (`ed25519-dalek::VerifyingKey::verify_strict`), rejecting non-canonical `S >= L`, small-order public keys (including the identity point `0100...00`), and small-order `R` points.
6. **Author, Host, and Path/Body Binding (`V1-P2-02`):** Verify: (a) `signature.signer == record.author_pubkey`, (b) when fetched from `pubky://<host><path>`, `<host> == record.author_pubkey` AND `<path> == signature.canonical_storage_path`, (c) every path template parameter (`projectSlug`, `experimentId`, `datasetId`, `checkpointId`, `timestampId`, `stepBucket`, `dayBucket`, `releaseId`, `parentProjectSlug`) extracted from `canonical_storage_path` equals the corresponding body field, (d) `step_bucket == s{(step // 500) * 500:012d}` and `day_bucket == d{UTC_YYYYMMDD(created_at)}`, and (e) decoded `TimestampId == created_at`.
7. **Canonical Record Digest (`*_record_blake3`):** Whenever another record pins a signed record by hash (`project_record_blake3`, `experiment_record_blake3`, `parent_checkpoint_blake3`, `contribution_record_blake3`, `attestation_record_blake3`, `new_checkpoint_blake3`), the digest is `BLAKE3(utf8(JCS(full_signed_record_including_signature)))`.

### 2.3 Publisher Authorization and `PublisherDelegation` (`V1-P0-01`, `V1-P1-01`, `PG-P1-15`)

Signature validity proves only that `author_pubkey` signed its own record; it does NOT grant write authority over a project or experiment. Every node MUST enforce strict publisher authorization at ingestion BEFORE any record enters schema-error hard-violation accounting, the FSM, or the equivocation detector:

1. **`CheckpointManifest` Authority:** Accepted ONLY IF:
   - `checkpoint.author_pubkey == experiment.coordinator_pubkey` (with `publisher_delegation` omitted), OR
   - `checkpoint.publisher_delegation` is present, passes `PublisherDelegation` schema validation, has `coordinator_pubkey == experiment.coordinator_pubkey`, `delegate_pubkey == checkpoint.author_pubkey`, `project_uri == checkpoint.project_uri`, `project_record_blake3 == checkpoint.project_record_blake3`, `experiment_uri == checkpoint.experiment_uri`, `experiment_record_blake3 == checkpoint.experiment_record_blake3`, `"checkpoint" in allowed_roles`, `not_before <= checkpoint.created_at <= expires_at`, AND its `coordinator_signature` verifies via strict RFC 8032 Ed25519 (`verify_strict`) under `experiment.coordinator_pubkey` over `b"common-knowledge-delegation-v1\x00" || utf8(JCS(delegation_without_coordinator_signature))`.
   - In addition, every authorized checkpoint MUST satisfy monotonic `checkpoint_seq` (`0` for genesis with `global_step == 0` and null parent fields; `parent.checkpoint_seq + 1` and `global_step > parent.global_step` for every successor, with `parent_checkpoint_blake3` matching the authorized parent record's exact digest).
2. **`ReleaseRecord` Authority (Full Checkpoint-Equivalent Delegation Binding):** Accepted ONLY IF:
   - `release.author_pubkey == project.author_pubkey` (or `release.author_pubkey == experiment.coordinator_pubkey` when `release.experiment_uri` is non-null, with `publisher_delegation` omitted), OR
   - `release.publisher_delegation` is present, passes `PublisherDelegation` schema validation, and satisfies ALL seven binding checks: (a) `coordinator_pubkey` equals `experiment.coordinator_pubkey` (when `release.experiment_uri != null`) or `project.author_pubkey` (when `release.experiment_uri == null`, i.e., `documentation_bundle`), (b) **`delegate_pubkey == release.author_pubkey`** (blocking replay of any stolen or copied public delegation cert by another signer), (c) `project_uri == release.project_uri` AND `project_record_blake3 == release.project_record_blake3`, (d) `experiment_uri == release.experiment_uri` AND `experiment_record_blake3 == release.experiment_record_blake3` (both non-null for trained releases; both `null` for `documentation_bundle` releases), (e) `"release" in allowed_roles`, (f) `not_before <= release.created_at <= expires_at`, and (g) strict RFC 8032 Ed25519 (`verify_strict`) verification of `coordinator_signature` over `b"common-knowledge-delegation-v1\x00" || utf8(JCS(delegation_without_coordinator_signature))`.
3. **Hard Drop Rule and Pre-Schema Authorized Violation Order:** Any `CheckpointManifest` or `ReleaseRecord` failing I-JSON parsing, Ed25519 signature verification, or publisher authorization above is **dropped immediately before FSM ingestion** and MUST NEVER trigger `P_hard_violation`, equivocation lockouts, or state transitions. Conversely, once a `CheckpointManifest` or `ReleaseRecord` passes signature AND publisher authorization, nodes MUST run full schema validation (including `RelativeSafePath` extension bans and Three-Ring SPDX enums) and SBOM inspection inside the FSM so an authorized coordinator or delegate publishing a `.bin`/`.pkl` artifact or disallowed license STILL triggers `P_hard_violation`.
4. **Root `z-base-32` Key Compromise Blast Radius and `v1.1` Lifecycle Boundary:** In v1, keeping root `z-base-32` project/coordinator keys cold and delegating hot checkpoint/release publishing via time-bounded `PublisherDelegation` certificates limits hot-key compromise to `expires_at` (with local `revokedDelegationIds` filtering implemented in `packages/ck-indexer` and queued for Python/Rust `ck-core` parity), while root-key compromise or equivocation triggers `P_hard_violation` and community exit via `ForkRecord` under a fresh coordinator key. Common Knowledge v1 does NOT define an on-protocol signed voluntary key-rotation chain or discoverable key-revocation tombstone; signed `KeyRotationRecord`, revocation lists, and scoped attestation/contribution sub-key delegations are staged for additive `v1.1` (see [common-knowledge-runtime-p2p.md](common-knowledge-runtime-p2p.md) Section 3.7.2).

### 2.4 Private Namespace (`/priv/common-knowledge/v1/`), `:rwe` Preflight, and Anti-Rollback State

1. **5-Scope Compact Grant Profile and Exact `<= 2,048 B` Relay Preflight (`V1-P1-07`, `PG-P2-01`):** Request the compact 5-scope profile `"/pub/common-knowledge/v1/:rw,/priv/common-knowledge/v1/:rwe,/pub/social/v1/tags/:rw,/pub/social/v1/posts/:rw,/priv/social/v1/mutes/:rwe"` (omitting social scopes if social integration is disabled; including `/priv/social/v1/mutes/:rwe` whenever private mute filtering is active so the node can decrypt its own mutes) using `approvalFormat = "signedApprovalV1"` (`af=v1`, HPKE RFC 9180 Base mode). Never request root `/:rwe`. With `client_id = "common-knowledge.app"`, the sealed 5-scope `GrantApprovalEnvelope` measures **`1,401` bytes** (`647` bytes of headroom below `http-relay` 0.7's `2,048`-byte body limit; `1,388` bytes with `"ck.pubky.app"`, and `1,816` bytes even with a maximal 253-byte `client_id`). Never rely on scope count alone: signers MUST serialize and HPKE-seal the envelope and assert **`len(hpke_wire_bytes) <= 2,048`** as a mandatory preflight check before posting to any relay.
2. **Per-Device Private Storage Layout (`V1-P1-05`, `PG-P2-06`):**
   - `/priv/common-knowledge/v1/policies/{deviceId}/node-policy.json.enc` (`PrivateNodePolicy`)
   - `/priv/common-knowledge/v1/policies/{deviceId}/sponsor-allowances.json.enc` (`PrivateSponsorAllowances`)
   - `/priv/common-knowledge/v1/state/{projectSlug}/{deviceId}.json.enc` (`PrivateFsmState`)
   - `/priv/common-knowledge/v1/index/8/g<tag>/...` (`@synonymdev/pubky-indexer` native format v8)
   - **`createIndexSealer` Separation (`V1-P2-06`):** Files under `/priv/common-knowledge/v1/index/8/` use `@synonymdev/pubky-indexer`'s native `createIndexSealer` format (`AES-256-GCM`, 12-byte nonce prefix, `additionalData = relative_path`) and are NEVER double-wrapped in `common-knowledge-priv-aes256gcm/v1`.
3. **Normative AEAD Envelope (`common-knowledge-priv-aes256gcm/v1`, `V1-P2-06`):**
   - Derive the 32-byte per-file key via Pubky SDK `derive_for_path(full_path)` / `deriveCryptoKeyForPath(full_path)` (`pubky/hierarchical-keys/v1/*`, exact UTF-8, zero Unicode normalization). Never use `pubky_common::crypto::encrypt` (unauthenticated AAD).
   - Cipher: **`AES-256-GCM`** with fresh 12-byte CSPRNG nonce per write.
   - **Versioned AAD:** Exact UTF-8 bytes `"common-knowledge-priv-aes256gcm/v1|" + owner_z32 + "|" + full_storage_path`, binding format version, account, and storage path.
   - Binary wire format: `b"ck-priv-v1\x00"` (11 B) `|| nonce_12B || ciphertext || tag_16B`. JSON variant: `{ "enc": "common-knowledge-priv-aes256gcm/v1", "nonce": "<16-char b64url>", "ct": "<b64url(ct || tag_16B)>" }`.
   - **Hard Nonce Write Ceiling (`V1-P2-06`):** Enforce a hard conservative ceiling of **`2^32 - 1` (`4,294,967,295`)** writes per static path key (at `2^32` random 96-bit nonces the collision probability is `~1.16e-10`; the 50 percent birthday bound is `~2^48.23`). Track `nonce_write_counter` inside the state payload and rotate to a fresh epoch path (`/{deviceId}-{epoch}.json.enc`) well before reaching `2^32 - 1`.
   - Always pass `cache: "no-store"` on browser `/priv/` reads, and never overwrite an existing file if AEAD decryption fails.
   - **Homeserver Metadata Boundary:** `:rwe` `AES-256-GCM` protects payload confidentiality, authenticity, and storage-path binding, but homeserver operators still observe `/priv/` path prefixes, ciphertext byte sizes, write/read timestamps, and public social graph edges (see [common-knowledge-runtime-p2p.md](common-knowledge-runtime-p2p.md) Section 3.7.1).
4. **Anti-Rollback and Multi-Device Sticky-Lock CRDT Merge (`V1-P1-05`):**
   - Because homeservers lack `If-Match` conditional PUTs, each device writes exclusively to its own `{deviceId}` path (preventing cross-device silent overwrite) and persists a local OS WAL anchor (`write-temp-fsync-rename`) storing `(state_seq, state_blake3, hard_violation_locked)`. On boot or sync, if a remote homeserver serves a lower `state_seq` or broken `prev_state_blake3` chain for this device, reject the remote copy as a homeserver rollback attack and alert the operator.
   - **Sticky `FORKED` Terminality and Peer-Device Merge Precedence:** When merging peer devices `{deviceId_1 .. deviceId_n}` for the same `(project_uri, experiment_uri)`:
     1. **Verified `FORKED` strictly dominates all non-`FORKED` states:** Once ANY peer device has entered `FORKED` backed by a non-null `fork_target_uri` referencing a verified `ForkRecord` (authorized via explicit operator approval or verified `AUTO_FOLLOW_QUORUM` before entering `FORKED`), `FORKED` is terminal and sticky for the parent subscription regardless of whether `hard_violation_locked` is `true` or `false` and regardless of whether another lagging or still-syncing peer device reports a higher `local_checkpoint_seq` in `HEALTHY`, `WARNING`, or `PAUSED`. Stale or higher-`local_checkpoint_seq` non-`FORKED` snapshots MUST NEVER revert a `FORKED` device back to `HEALTHY`, `WARNING`, or `PAUSED`; leaving `FORKED` on the parent project requires an explicit operator re-anchor at a fresh higher-epoch state path (`/{deviceId}-{epoch}.json.enc`) or a new subscription. If two peer devices entered `FORKED` with distinct non-null `fork_target_uri` values `U1` and `U2`, break ties deterministically using strictly `PrivateFsmState` fields by choosing `min(U1, U2)` (the lexicographically smallest `fork_target_uri`, guaranteeing associative, commutative, idempotent offline merge convergence without requiring out-of-band timestamps), while surfacing an operator conflict alert.
     2. **Sticky `hard_violation_locked`:** `hard_violation_locked` merges via sticky logical OR (once `true` on any device with valid `hard_violation_evidence_blake3`, it never clears). Whenever no device is in verified `FORKED` and `hard_violation_locked == true`, the merged state MUST remain `PAUSED`.
     3. **Unlocked non-`FORKED` states (`HEALTHY`, `WARNING`, `PAUSED`):** Only when NO peer device is in verified `FORKED` and `hard_violation_locked == false` does higher verified `local_checkpoint_seq` win; at equal `local_checkpoint_seq`, severity order `PAUSED > WARNING > HEALTHY` wins deterministically. Use WebDAV `LOCK`/`UNLOCK` whenever updating shared coordinator files.
5. **Unsalted Private-Answer Hash Ban (`OL11`):** Public records under `/pub/common-knowledge/v1/` MUST NEVER publish unsalted cryptographic hashes over private prompts, private user data, or held-out evaluation answers (low-entropy answers remain brute-force reversible). Keep private prompts and holdouts strictly local or encrypted under `/priv/common-knowledge/v1/`, and run `ck scrub --preview` before publishing any public record.

---

## 3. Three-Ring SPDX Provenance (`OL9`) and Hardened Zero-`pickle` Format Validators

### 3.1 Three-Ring SPDX License Registry and CycloneDX 1.6 SBOM Closure (`OL9`, `V1-P1-10`, `PG-P1-08`)

All Common Knowledge schemas, CI gates, and verifiers enforce one unified three-ring license boundary:

| Ring / Category | Machine-Enforced SPDX Allowlist | Mandatory Provenance / Packaging Rules |
| --- | --- | --- |
| **Ring 1 (`first_party_code_and_weights_spdx`)** | `Apache-2.0` | All first-party code, specs, schemas, CLIs (`BitcoinErrorLog/common-knowledge`), and trained model weights/adapters carry `SPDX-License-Identifier: Apache-2.0`. Zero non-`Apache-2.0` vendored source in core packages. |
| **Ring 2A (`third_party_code_spdx`)** | `Apache-2.0`, `MIT`, `MIT-0`, `BSD-1-Clause`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`, `CC0-1.0`, `Unlicense` | Consumed open-source runtime/build/bundled dependencies linked via lockfile + **CycloneDX 1.6 JSON SBOM** (`sbom_blake3`) + `THIRD_PARTY_NOTICES`. Boost `BSL-1.0`, `MIT-0`, `BSD-1-Clause`, `PostgreSQL`, `PSF-2.0`, `curl`, `CC0-1.0`, and `Unlicense` are explicitly allowed (`OL9`). |
| **Ring 2B (`dataset_and_base_weights_spdx`)** | `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0` | Affirmative per-document provenance required (`affirmative_per_doc_verified: true`). Public-domain sources (`CC0-1.0`, `PDM-1.0`, `Unlicense`) MUST set `public_domain_provenance` (`us_gov_work`, `copyright_expired`, `cc0_dedication`, or `pdm_1_0`). Attribution licenses (`CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`) MUST ship per-document `ATTRIBUTIONS.jsonl` and `copyright_notice`. |
| **Ring 3 (`common-knowledge-accel-*` Plugin Boundary)** | Out-of-tree dynamic runtime plugin outside `BitcoinErrorLog/common-knowledge` | Default lockfiles, containers, SBOMs, and Credible-Exit bundles remain 100 percent pure permissive open source (CPU, Metal, Vulkan, open `llama.cpp`) with zero `nvidia-*` CUDA/NVML wheels or proprietary blobs. Optional host vendor GPU bridges live solely in separate out-of-tree `common-knowledge-accel-*` packages. |

**SPDX Expression Parsing and Hard Denylist:**
- Compound expressions in CycloneDX SBOMs, `GGUF` `general.license` headers, catalog filters, and public record license gates MUST be parsed by a real SPDX 2.2 expression parser with **strict all-leaf category enforcement** (`evaluate_spdx_no_denied_leaves` / `evaluateSpdxNoDeniedLeaves`): EVERY leaf across ALL `AND` and `OR` branches MUST be syntactically valid (no `DocumentRef-*`, no `LicenseRef-*`, no disallowed `+` suffix), free of hard-denied identifiers, and present in the target category allowlist, and EVERY `WITH <exception>` node across all branches MUST match an explicitly allowlisted permissive pair (`Apache-2.0 WITH LLVM-exception`) whose base license is in the target category allowlist (`WITH` exceptions are prohibited in Ring 1 `first_party`, which permits pure `Apache-2.0` only). Dual-license `OR` expressions such as `MIT OR GPL-3.0-only`, `MIT OR MPL-2.0`, `MIT OR CC-BY-4.0` (in code), `MIT OR Apache-2.0 WITH LicenseRef-Evil`, `CC0-1.0 OR AGPL-3.0-only`, or Ring 1 `CC0-1.0 OR Apache-2.0` MUST fail closed across every SBOM, `GGUF`, catalog, and record validator. Low-level selected-branch helpers (`evaluate_spdx` / `evaluateSpdx`) remain reserved solely for upstream provenance-evidence inspection and low-level conformance vectors where a chosen permissive branch is recorded explicitly.
- **Hard Denylist (Zero `research-nc` Tier):** Reject `MPL-2.0` (including `tqdm`, `certifi`), `GPL-*`, `LGPL-*`, `AGPL-*`, `SSPL-*`, `EPL-*`, `CDDL-*`, `BUSL-*` (Business Source License; NEVER wildcard-block `BSL-*`), `CC-BY-NC-*`, `CC-BY-SA-*`, `CC-BY-ND-*`, `ODbL-*`, Intel MKL ISSL, `OpenRAIL*`, `RAIL-*`, custom model licenses (`Llama-*`, `Gemma-*`, `Meta-*`), `LicenseRef-*`, `UNLICENSED`, `Proprietary`, `NOASSERTION`, `NONE`, empty strings, and unknown identifiers.
- **Transitive Closure (`V1-P1-10`):** Every `ExperimentRecord.code_pin`, `CheckpointManifest`, and `ReleaseRecord` MUST pin a CycloneDX 1.6 JSON SBOM (`sbom_cyclonedx` role, `sbom_blake3`, and `CanonicalLocatorSet`). Verifiers parse every component in the SBOM and fail closed if any component lacks a license or fails `third_party_code_spdx`.

### 3.2 Hardened Zero-`pickle` Pre-Load Format Validators (`V1-P1-11`, `PG-P1-11`, `RP-P1-14`)

Before any runtime opens a downloaded artifact, the standalone pre-load inspector MUST run with zero ML library or `pickle` imports:

1. **Allowed Extensions and Banned Extensions:**
   - Allowed artifact extensions: `.safetensors`, `.gguf`, `.json`, `.jsonl`, `.parquet`, `.tok16`, plus unpacked UTF-8 files under roles `source_file`, `license_text`, `attribution_notice`, `sbom_cyclonedx`, `retrieval_index`, `selection_report`, `documentation_bundle`, `model_card`.
   - Banned extensions: `.pkl`, `.pickle`, `.pt`, `.pth`, `.ckpt`, `.bin`, `.tar`, `.gz`, `.bz2`, `.xz`, `.zst`, `.zip`, `.whl`, `.joblib`, `.dill`, `.cloudpickle`, `.npz`, `.so`, `.dll`, `.dylib`, `.exe`.
2. **Whole-File Integrity and Magic-Byte / Polyglot Rejection:**
   - Stream-verify exact `byte_length`, `sha256`, `blake3`, and per-file BEP 52 `pieces_root` BEFORE parsing.
   - Reject files starting with ZIP (`50 4B 03 04`, `50 4B 05 06`, `50 4B 07 08`), pickle protocols 0 to 5 (`80 02`..`80 05`, `(dp0`, `ccopy_reg`, `cposix`, `cos\n`, `cnt\n`), ELF (`7F 45 4C 46`), Mach-O, PE/MZ (`4D 5A`), WASM (`00 61 73 6D`), GZIP (`1F 8B`), ZSTD (`28 B5 2F FD`), or TAR (`ustar` at offset 257). Scan the last `min(file_size, 65557)` bytes for ZIP EOCD (`50 4B 05 06`) to defeat trailing-ZIP polyglots.
3. **Hardened `safetensors` Validator (`RP-P1-14`):**
   - Little-endian `u64` header length `2 <= N <= 104_857_600` (`100 MiB` hard cap, aligned verbatim with `common-knowledge-runtime-p2p.md` Gate 7; `16 MiB` default warning threshold), `8 + N <= file_size`.
   - Strict duplicate-key-rejecting UTF-8 JSON (no BOM, no `NaN`/`Infinity`, max nesting depth `<= 4`, max tensor count `<= 65_536`). Optional `__metadata__` is flat string-to-string `<= 65_536` bytes.
   - Allowed `dtype` enum (`BOOL`, `U8`, `I8`, `F8_E5M2`, `F8_E4M3`, `I16`, `U16`, `F16`, `BF16`, `I32`, `U32`, `F32`, `I64`, `U64`, `F64`), checked 128-bit `numel * bits / 8 == end - start`, sorted non-overlapping intervals covering `[0, file_size - 8 - N)` with zero gaps and zero trailing bytes.
   - **Mandatory Finite-Value Scan:** Scan all floating-point tensors (`F8_*`, `F16`, `BF16`, `F32`, `F64`) and reject any `NaN` or `+/-Inf` value before training, merging, or serving.
4. **Hardened `GGUF` Validator (`RP-P1-14`):**
   - Exact magic `47 47 55 46`, `version` in `{2, 3}` (`3` required for new exports), `tensor_count <= 65_536`, `metadata_kv_count <= 65_536`, total metadata `<= 67_108_864` B.
   - Reject duplicate metadata keys, duplicate tensor names, invalid UTF-8 strings, strings `> 1_048_576` B, arrays `> 1_048_576` elements, or unknown KV value types outside `0..=12`.
   - Require `general.architecture`; if `general.license` is present it MUST pass Section 3.1's SPDX expression parser; verify `general.alignment` is a power of 2 in `[32, 4096]`; verify every individual tensor's `ggml_type` is valid, compatible with `general.file_type`, and satisfies exact quantized block-size row divisibility; verify checked pre-allocation bounds, non-overlapping intervals, all padding bytes equal `0x00`, zero trailing bytes, and zero `NaN`/`+/-Inf` in floating tensors. Share one closed-world parser across preflight and load.
5. **Validated `.tok16` (`uint16_le` Token Shards, `PG-P1-11`):**
   - Require `byte_length % 2 == 0` AND `byte_length == 2 * token_count`. Stream-validate every `uint16_le` token ID satisfies `token_id < tokenizer.vocab_size`.
6. **Hardened `.jsonl`, `.parquet`, and Unpacked UTF-8 Profiles (`V1-P1-11`):**
   - `.jsonl`: strict UTF-8, max line size `4 MiB`, duplicate-key-rejecting I-JSON parsing per line against declared row schema (`ATTRIBUTIONS.jsonl`, `records_bundle.jsonl`, `selection_report.jsonl`, or corpus rows).
   - `.parquet`: verify `PAR1` magic at offset 0 and EOF-4, bounded Thrift footer `<= 64 MiB`, reject any custom pickled/Python metadata keys (such as `pandas` pickle extensions or opaque Python object extensions), allow primitive/UTF-8/list columns only, disable external URI hooks, and cap decompressed page expansion ratio at `<= 50x`.
   - Unpacked UTF-8 roles (`source_file`, `license_text`, `attribution_notice`, `sbom_cyclonedx`, `retrieval_index`, `selection_report`, `documentation_bundle`): strict valid UTF-8, zero NUL (`0x00`) bytes, zero executable/archive magic bytes, and canonical collision-free `RelativePath`.
7. **Runtime Prohibitions:** All first-party code and audited wrappers MUST forbid `pickle`, `torch.load` (including patching out upstream `.bin` fallbacks), `numpy.load(..., allow_pickle=True)`, `trust_remote_code=True`, and unpinned executable chat templates.

---

## 4. Canonical BitTorrent v2 (`BEP 52`) plus `BEP 19` HTTPS Locators and Self-Contained Exit Bundles

### 4.1 Canonical Locator Pair (`btih-v2` plus `https`) and BEP 52 Merkle Algorithm (`V1-P1-12`, `PG-P1-10`, `RP-P1-01..04`)

Every `CheckpointManifest`, `ReleaseRecord`, `ContributionRecord`, `DatasetManifest`, `ExperimentRecord.code_pin.source_bundle_locators`, and `ForkRecord.inherited_checkpoint_locators` MUST provide at least one `btih-v2` locator AND at least one `https` locator (zero Holepunch/Hypercore or Tether/QVAC dependency):

1. **BitTorrent v2 (`scheme: "btih-v2"`, BEP 52):**
   - `infohash_v2`: 64-char hex SHA-256 of bencoded v2 `info` dictionary. Mainline DHT `get_peers` and `announce_peer` calls use the truncated 20-byte `mainline::Id = infohash_v2[0..20]` on the node's sole DHT owner (`enable_dht = false` in `libtorrent`, announcing the explicit BitTorrent listen port, never the DHT UDP port).
   - `torrent_name`: deterministic root `info["name"]` (single segment matching `^(?!\.{1,2}$)[A-Za-z0-9._-]+$`).
   - `piece_length`: strict power of 2 in `[16384, 67108864]`.
   - **No Torrent-Wide Multi-File `pieces_root` (`V1-P1-12`, `RP-P1-04`):** Multi-file torrents (`is_multi_file: true`) MUST NOT set `single_file_pieces_root`; per-file BEP 52 `pieces_root` values live strictly on each non-empty entry in `files[]`, `artifacts[]`, or `shards[]` (and MUST be `null` for 0-byte files). Single-file non-empty torrents (`is_multi_file: false`) set `single_file_pieces_root`. Optional `torrent_manifest_uri` + `torrent_metainfo_sha256` lets direct HTTPS clients fetch the `.torrent` `piece layers` dictionary and verify every out-of-info layer against its in-info `pieces root` before peer transfers.
   - **Normative BEP 52 Merkle Reference Algorithm (`RP-P1-01`):**
     - Partition each non-empty file into `16,384`-byte blocks (`BLOCK_SIZE = 16384`) and hash each block with SHA-256. Let `blocks_per_piece = piece_length / 16384`.
     - **0-byte file:** `pieces_root = null`, omitted from `piece layers`.
     - **Files `<= 16,384` bytes:** `pieces_root = SHA-256(file_bytes)` (single leaf root, NEVER in `piece layers`).
     - **Single-piece files (`16,384 < size <= piece_length`):** Pad leaf hashes with `32` zero bytes (`0x00 * 32`) to the next power of 2 and hash pairwise upward; NEVER in `piece layers`.
     - **Multi-piece files (`size > piece_length`):** Group leaf hashes into chunks of `blocks_per_piece`. For the final tail piece, ALWAYS pad missing leaf slots with `0x00 * 32` up to **`blocks_per_piece`** (NEVER next power of 2 of the tail block count!), then hash pairwise to form each piece hash in `piece layers`. Above the piece layer, pad the list of piece hashes to the next power of 2 using `zero_piece_hash = merkle_root([0x00 * 32] * blocks_per_piece)` and hash pairwise to obtain `pieces_root`.
2. **BEP 19 Multi-File HTTPS Mirrors and Range Security (`RP-P1-02`, `RP-P1-03`):**
   - For multi-file torrents (`is_multi_file: true`), BEP 19 WebSeed mirrors MUST serve each file at `<mirror_base><info["name"]>/<relative_path>` (where `<mirror_base>` ends with `/` and `<info["name"]>` equals `torrent_name`). Single-file torrents map directly to the file URL.
   - **Mandatory HTTPS SSRF, `206`, ETag, and Resume Controls:** After EVERY DNS resolution and HTTP redirect (max 3 redirects), clients MUST verify the resolved target IP is public unicast (blocking loopback `127.0.0.0/8` / `::1`, RFC 1918, link-local `169.254.0.0/16` / `fe80::/10`, CGNAT `100.64.0.0/10`, ULA `fc00::/7`, multicast, unspecified, IPv4-mapped IPv6 private ranges, and cloud metadata IPs unless explicit operator flag `allow_private_ip_mirrors = true` is set for local testnets). Send `Accept-Encoding: identity` (reject any non-identity `Content-Encoding`), require HTTP `206 Partial Content` on every Range request (reject `200 OK` on nonzero offsets), assert exact `Content-Range` and `Content-Length` match, pin strong `ETag` via `If-Match`/`If-Range` (restarting cleanly on `412 Precondition Failed`), quarantine mirrors failing hash checks, and reverify incomplete resume bitmaps on crash recovery.

### 4.2 Self-Contained Credible-Exit Checkpoint Bundle and Calibrated Parity Matrix (`V1-P1-02`, `V1-P1-03`, `V1-P2-10`, `PG-P1-17`)

To guarantee standalone offline resumption on an outside machine with zero access to the original coordinator, homeserver, or Git forge, every `CheckpointManifest` MUST pin a complete, immutable multi-file bundle:

| File Role | Required When | Allowed Format | Purpose and Verification Invariant |
| --- | --- | --- | --- |
| `model_weights` | Always (except adapter-only runs using `lora_adapter`) | `safetensors` or `gguf` | Exact `byte_length`, `sha256`, `blake3`, per-file `pieces_root`, finite-value check |
| `outer_optimizer_state` | `outer_optimizer != "none"` | `safetensors` | Outer Nesterov/SGD momentum buffers across full parameter set |
| `inner_optimizer_state` | Active pretraining / fine-tuning | `safetensors` | Complete inner optimizer state across ALL `logical_worker_slots` (for example 4 slots for 4-worker DiLoCo) |
| `error_feedback_residuals` | `compression.error_feedback == true` | `safetensors` | Complete SparseLoCo / EF21 residual buffers across ALL `logical_worker_slots` |
| `data_stream_cursor` | Always | `json` | Exact locked `DataStreamCursor` schema (`schema_version: "1.0.0"`, `dataset_manifest_blake3`, `permutation_seed`, `global_step`, `global_tokens_consumed`, `global_batch_tokens`, `shard_index`, `byte_offset`, optional `parent_round_hash`, optional `worker_slot_cursors[]`) |
| `rng_state` | Always | `json` or `safetensors` | Pure non-pickled CPU/Philox/PCG64/MT19937 RNG states across all `logical_worker_slots` |
| `source_file` | Always | `utf8` | Unpacked training/evaluation source tree matching `code_commit_sha` (zero tarballs/archives) |
| `sbom_cyclonedx` | Always | `json` | CycloneDX 1.6 JSON SBOM matching `transitive_license_closure.sbom_blake3` |
| `license_text` | Always | `utf8` | Verbatim `LICENSE` file (`Apache-2.0`) |
| `attribution_notice` | Always | `utf8` or `jsonl` | `NOTICE`, `THIRD_PARTY_NOTICES`, and/or per-document `ATTRIBUTIONS.jsonl` |
| `records_bundle` | Always | `jsonl` | `meta/records_bundle.jsonl` carrying strictly **prior and referenced** canonical signed JCS JSON records (`ProjectRecord`, `ExperimentRecord`, `DatasetManifest`, parent `CheckpointManifest` when `checkpoint_seq > 0`, active `PublisherDelegation`, and referenced `ContributionRecord`s) sorted canonically by `canonical_storage_path`; MUST NEVER contain the current `CheckpointManifest` being signed (eliminating self-hash cycles; the current `CheckpointManifest` is served from `/pub/common-knowledge/v1/checkpoints/...`, BEP 19 `<mirror_base>/records/...`, and the `MetadataTorrentDescriptor` micro-torrent) |
| `retrieval_index` | Optional (mandatory for Experiment 2 doc/adapter releases) | `json` or `utf8` | Versioned BM25 retrieval CLI, deterministic index, chat/prompt template, and decoding config |
| `selection_report` | Optional (`OL11` dataset curation audit) | `jsonl` | Bulk `selection_report.jsonl` carried in `BEP 52`/`BEP 19` bundles (matching `DatasetManifest.selection_provenance.selection_report_sha256`), keeping origin homeserver JSON compact within Homegate's 20 MB quota |

**Derived / Quantized Release Parent Lineage (`OL11`, Section 5.8):** When publishing a derived or quantized `ReleaseRecord` (such as `quantized_gguf` quantized from a parent `base_model` or `fine_tuned_model` release), publishers MAY specify the optional 3-field parent lineage tuple (`parent_release_uri`, `parent_release_blake3`, `parent_artifact_sha256`). Enforced by JSON Schema `dependentRequired`: if any one of those three fields is present, all three MUST be present so clients can cryptographically trace the quantized weights back to the exact upstream release record and parent artifact digest.

**Single Canonical Bundle Merkle Digest (`bundle_merkle_blake3`, `PG-P1-10`):**
Sort all entries in `files[]` (or `artifacts[]` / `shards[]`) in ascending UTF-8 byte order by `relative_path` (rejecting duplicates, case-fold collisions, and NFC/NFD collisions). Format each entry as `"{relative_path}\t{byte_length}\t{sha256}\t{blake3}\n"`, concatenate all lines, and compute `BLAKE3` (32 bytes, lowercase hex). All sibling specs use `bundle_merkle_blake3` exclusively.

**Locked Cross-Spec Resume-Parity Matrix (`V1-P1-03`, `PG-P1-17`, `PG-P3-04`):**
- Exact recomputed formulas (clients MUST recompute and verify both across every evaluated step `t = 1..resumed_steps`):
  - `rel_delta(t) = abs(loss_repro(t) - loss_ref(t)) / max(abs(loss_ref(t)), 1e-8)` (zero-loss denominator guard `1e-8`)
  - `abs_delta(t) = abs(loss_repro(t) - loss_ref(t))`
- Launch-gate `test_profile: "launch_gate"` enforces **`resumed_steps >= 20`** (`t = 1..20`, enforced directly by JSON Schema conditional in Section 5.7, preserving all `logical_worker_slots` sequentially on 1 GPU if needed); quick `"smoke"` checks run `1 to 5` steps (never sufficient alone for Track C launch-gate certification).
- Normative hardware-class ceilings (verbatim across this spec and [phase-0-harnesses.md](phase-0-harnesses.md), enforced directly in JSON Schema):
  - **`"same_arch_deterministic"`:** Step-1 `rel <= 1.0e-5`, `abs <= 5.0e-5`; 20-step mean `rel <= 1.0e-4`, `abs <= 5.0e-4`; 20-step max `rel <= 5.0e-4`, `abs <= 2.0e-3`.
  - **`"heterogeneous_accel"`:** Step-1 `rel <= 2.0e-3`, `abs <= 1.0e-2`; 20-step mean `rel <= 5.0e-3`, `abs <= 2.0e-2`; 20-step max `rel <= 1.0e-2`, `abs <= 4.0e-2`.

---

## 5. JSON Schema (Draft 2020-12) Definitions

All Common Knowledge v1 public, metadata-torrent, and private records use JSON Schema Draft 2020-12 with closed-world `additionalProperties: false` on top-level objects, optional additive `ext` objects on public records, IEEE 754 safe integers (`<= 9007199254740991`), synced `OL9` Three-Ring SPDX enums (including `PostgreSQL`, `PSF-2.0`, and `curl`), `RelativeSafePath` banning unsafe extensions in artifact FileSets, locked `DataStreamCursor`, strict power-of-two `piece_length`, canonical 86-char Base64url signature bounds, conditional `if`/`then` invariants (including `launch_gate` `resumed_steps >= 20` and `phase_0_staging` Paykit network gates), and mandatory `CanonicalLocatorSet` (`btih-v2` plus `https`).

### 5.1 Shared Definitions (`common-knowledge.common.v1`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.common.v1.schema.json",
  "title": "Common Knowledge v1 Shared Definitions (common-knowledge.common.v1)",
  "$defs": {
    "PubkyId": {
      "type": "string",
      "pattern": "^[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]$"
    },
    "TimestampId": {
      "type": "string",
      "pattern": "^[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]$"
    },
    "HashId": {
      "type": "string",
      "pattern": "^[0-9A-HJKMNP-TV-Z]{25}[048CGMRW]$"
    },
    "SlugId": {
      "type": "string",
      "pattern": "^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$"
    },
    "StepBucket": {
      "type": "string",
      "pattern": "^s[0-9]{12}$"
    },
    "DayBucket": {
      "type": "string",
      "pattern": "^d[0-9]{8}$"
    },
    "DeviceId": {
      "type": "string",
      "pattern": "^[a-f0-9]{16,64}$"
    },
    "Uint53": {
      "type": "integer",
      "minimum": 0,
      "maximum": 9007199254740991
    },
    "Hex64": {
      "type": "string",
      "pattern": "^[0-9a-f]{64}$"
    },
    "CommitSha40": {
      "type": "string",
      "pattern": "^[0-9a-f]{40}$"
    },
    "UnixMicros": {
      "type": "integer",
      "minimum": 1727740800000000,
      "maximum": 9007199254740991
    },
    "SemVer2": {
      "type": "string",
      "maxLength": 128,
      "pattern": "^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)(?:-(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(?:\\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*)?(?:\\+[0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*)?$"
    },
    "CanonicalStoragePath": {
      "type": "string",
      "maxLength": 964,
      "pattern": "^/pub/common-knowledge/v1/(?:projects/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?|experiments/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]|datasets/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[0-9A-HJKMNP-TV-Z]{25}[048CGMRW]|checkpoints/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]/s[0-9]{12}/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]|contributions/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]/s[0-9]{12}/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]|attestations/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/d[0-9]{8}/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]|releases/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?|forks/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]|keys/rotations/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]|keys/delegations/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY])\\.json$"
    },
    "CommonKnowledgeUri": {
      "type": "string",
      "maxLength": 1024,
      "pattern": "^pubky://[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]/pub/common-knowledge/v1/(?:projects/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?|experiments/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]|datasets/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[0-9A-HJKMNP-TV-Z]{25}[048CGMRW]|checkpoints/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]/s[0-9]{12}/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]|contributions/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]/s[0-9]{12}/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]|attestations/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/d[0-9]{8}/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]|releases/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?|forks/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]|keys/rotations/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]|keys/delegations/[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY])\\.json$"
    },
    "DatasetUrn": {
      "type": "string",
      "maxLength": 256,
      "pattern": "^urn:common-knowledge:dataset:[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]/[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?/[0-9A-HJKMNP-TV-Z]{25}[048CGMRW]$"
    },
    "RelativePath": {
      "type": "string",
      "minLength": 1,
      "maxLength": 512,
      "pattern": "^(?!(?:.*/)?\\.{1,2}(?:/|$))[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$"
    },
    "RelativeSafePath": {
      "type": "string",
      "minLength": 1,
      "maxLength": 512,
      "pattern": "^(?!(?:.*/)?\\.{1,2}(?:/|$))(?!.*\\.(?:[pP][kK][lL]|[pP][iI][cC][kK][lL][eE]|[pP][tT]|[pP][tT][hH]|[cC][kK][pP][tT]|[bB][iI][nN]|[tT][aA][rR]|[gG][zZ]|[bB][zZ]2|[xX][zZ]|[zZ][sS][tT]|[zZ][iI][pP]|[wW][hH][lL]|[jJ][oO][bB][lL][iI][bB]|[dD][iI][lL][lL]|[cC][lL][oO][uU][dD][pP][iI][cC][kK][lL][eE]|[nN][pP][zZ]|[sS][oO]|[dD][lL][lL]|[dD][yY][lL][iI][bB]|[eE][xX][eE])$)[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$"
    },
    "HttpsUrl": {
      "type": "string",
      "maxLength": 2048,
      "pattern": "^https://[A-Za-z0-9.-]+(?::[1-9][0-9]{0,4})?(?:/[^\\s#@]*)?$"
    },
    "FirstPartyCodeAndWeightsSpdx": {
      "type": "string",
      "enum": [
        "Apache-2.0"
      ]
    },
    "ThirdPartyCodeSpdx": {
      "type": "string",
      "enum": [
        "Apache-2.0",
        "MIT",
        "MIT-0",
        "BSD-1-Clause",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "0BSD",
        "Zlib",
        "Unicode-3.0",
        "BSL-1.0",
        "PostgreSQL",
        "PSF-2.0",
        "curl",
        "CC0-1.0",
        "Unlicense"
      ]
    },
    "DatasetAndBaseWeightsSpdx": {
      "type": "string",
      "enum": [
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "0BSD",
        "Unlicense",
        "CC0-1.0",
        "PDM-1.0",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "ODC-By-1.0",
        "CDLA-Permissive-2.0"
      ]
    },
    "PublicDomainProvenance": {
      "type": "string",
      "enum": [
        "us_gov_work",
        "copyright_expired",
        "cc0_dedication",
        "pdm_1_0"
      ]
    },
    "CanonicalEd25519Sig": {
      "type": "string",
      "pattern": "^[A-Za-z0-9_-]{85}[AEIMQUYcgkosw048]$"
    },
    "SignatureEnvelope": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "alg",
        "signer",
        "canonicalization",
        "canonical_storage_path",
        "payload_blake3",
        "sig"
      ],
      "properties": {
        "alg": {
          "const": "Ed25519"
        },
        "signer": {
          "$ref": "#/$defs/PubkyId"
        },
        "canonicalization": {
          "const": "JCS-RFC8785"
        },
        "canonical_storage_path": {
          "$ref": "#/$defs/CanonicalStoragePath"
        },
        "payload_blake3": {
          "$ref": "#/$defs/Hex64"
        },
        "sig": {
          "$ref": "#/$defs/CanonicalEd25519Sig"
        }
      }
    },
    "DataStreamCursor": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "schema_version",
        "dataset_manifest_blake3",
        "permutation_seed",
        "global_step",
        "global_tokens_consumed",
        "global_batch_tokens",
        "shard_index",
        "byte_offset"
      ],
      "properties": {
        "schema_version": {
          "const": "1.0.0"
        },
        "dataset_manifest_blake3": {
          "$ref": "#/$defs/Hex64"
        },
        "permutation_seed": {
          "$ref": "#/$defs/Uint53"
        },
        "global_step": {
          "$ref": "#/$defs/Uint53"
        },
        "global_tokens_consumed": {
          "$ref": "#/$defs/Uint53"
        },
        "global_batch_tokens": {
          "type": "integer",
          "minimum": 1,
          "maximum": 9007199254740991
        },
        "shard_index": {
          "$ref": "#/$defs/Uint53"
        },
        "byte_offset": {
          "$ref": "#/$defs/Uint53"
        },
        "parent_round_hash": {
          "$ref": "#/$defs/Hex64"
        },
        "worker_slot_cursors": {
          "type": "array",
          "minItems": 1,
          "maxItems": 4096,
          "items": {
            "type": "object",
            "additionalProperties": false,
            "required": [
              "slot_index",
              "shard_index",
              "token_offset",
              "microbatches_assigned",
              "rng_state_blake3"
            ],
            "properties": {
              "slot_index": {
                "type": "integer",
                "minimum": 0,
                "maximum": 4095
              },
              "shard_index": {
                "$ref": "#/$defs/Uint53"
              },
              "token_offset": {
                "$ref": "#/$defs/Uint53"
              },
              "microbatches_assigned": {
                "type": "integer",
                "minimum": 1,
                "maximum": 9007199254740991
              },
              "rng_state_blake3": {
                "$ref": "#/$defs/Hex64"
              }
            }
          }
        }
      }
    },
    "BtihV2Locator": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "scheme",
        "infohash_v2",
        "torrent_name",
        "piece_length",
        "is_multi_file"
      ],
      "properties": {
        "scheme": {
          "const": "btih-v2"
        },
        "infohash_v2": {
          "$ref": "#/$defs/Hex64"
        },
        "torrent_name": {
          "type": "string",
          "minLength": 1,
          "maxLength": 128,
          "pattern": "^(?!\\.{1,2}$)[A-Za-z0-9._-]+$"
        },
        "piece_length": {
          "type": "integer",
          "enum": [
            16384,
            32768,
            65536,
            131072,
            262144,
            524288,
            1048576,
            2097152,
            4194304,
            8388608,
            16777216,
            33554432,
            67108864
          ]
        },
        "is_multi_file": {
          "type": "boolean"
        },
        "single_file_pieces_root": {
          "$ref": "#/$defs/Hex64"
        },
        "torrent_manifest_uri": {
          "$ref": "#/$defs/HttpsUrl"
        },
        "torrent_metainfo_sha256": {
          "$ref": "#/$defs/Hex64"
        },
        "magnet_uri": {
          "type": "string",
          "maxLength": 2048,
          "pattern": "^magnet:\\?xt=urn:btmh:1220[0-9a-f]{64}(?:&[^\\s]*)?$"
        },
        "trackers": {
          "type": "array",
          "maxItems": 16,
          "items": {
            "type": "string",
            "pattern": "^(?:https|udp)://[A-Za-z0-9.-]+(?::[1-9][0-9]{0,4})?(?:/[^\\s]*)?$",
            "maxLength": 512
          }
        },
        "web_seeds": {
          "type": "array",
          "maxItems": 16,
          "items": {
            "$ref": "#/$defs/HttpsUrl"
          }
        }
      },
      "allOf": [
        {
          "if": {
            "properties": {
              "is_multi_file": {
                "const": true
              }
            },
            "required": [
              "is_multi_file"
            ]
          },
          "then": {
            "not": {
              "required": [
                "single_file_pieces_root"
              ]
            }
          }
        },
        {
          "if": {
            "properties": {
              "is_multi_file": {
                "const": false
              }
            },
            "required": [
              "is_multi_file"
            ]
          },
          "then": {
            "required": [
              "single_file_pieces_root"
            ]
          }
        }
      ]
    },
    "HttpsLocator": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "scheme",
        "url",
        "supports_range",
        "bep19_webseed"
      ],
      "properties": {
        "scheme": {
          "const": "https"
        },
        "url": {
          "$ref": "#/$defs/HttpsUrl"
        },
        "supports_range": {
          "type": "boolean"
        },
        "bep19_webseed": {
          "type": "boolean"
        },
        "mirror_operator": {
          "$ref": "#/$defs/PubkyId"
        }
      }
    },
    "ExtensionLocator": {
      "type": "object",
      "required": [
        "scheme"
      ],
      "properties": {
        "scheme": {
          "type": "string",
          "pattern": "^[a-z0-9][a-z0-9-]{1,31}$",
          "not": {
            "enum": [
              "btih-v2",
              "https",
              "http",
              "file",
              "data",
              "ftp"
            ]
          }
        }
      },
      "additionalProperties": true
    },
    "CanonicalLocatorSet": {
      "type": "array",
      "minItems": 2,
      "maxItems": 32,
      "items": {
        "oneOf": [
          {
            "$ref": "#/$defs/BtihV2Locator"
          },
          {
            "$ref": "#/$defs/HttpsLocator"
          },
          {
            "$ref": "#/$defs/ExtensionLocator"
          }
        ]
      },
      "allOf": [
        {
          "contains": {
            "type": "object",
            "required": [
              "scheme"
            ],
            "properties": {
              "scheme": {
                "const": "btih-v2"
              }
            }
          }
        },
        {
          "contains": {
            "type": "object",
            "required": [
              "scheme"
            ],
            "properties": {
              "scheme": {
                "const": "https"
              }
            }
          }
        }
      ]
    },
    "PaykitAppId": {
      "type": "string",
      "pattern": "^[ybndrfg8ejkmcpqxot1uwisza345h769]{25}[acehorwy]$"
    },
    "PaykitEndpointIdentifier": {
      "type": "string",
      "minLength": 1,
      "maxLength": 64,
      "pattern": "^[A-Za-z0-9._-]+$",
      "not": {
        "enum": [
          ".",
          "..",
          "private"
        ]
      }
    },
    "PaykitTableV1EndpointIdentifier": {
      "type": "string",
      "enum": [
        "btc-lightning-bolt11",
        "btc-lightning-bolt12",
        "btc-lightning-lnurl",
        "btc-bitcoin-p2tr",
        "btc-bitcoin-p2wpkh",
        "btc-bitcoin-p2sh",
        "btc-bitcoin-p2pkh",
        "btc-testnet-p2tr",
        "btc-testnet-p2wpkh",
        "btc-testnet-p2sh",
        "btc-testnet-p2pkh",
        "btc-signet-p2tr",
        "btc-signet-p2wpkh",
        "btc-signet-p2sh",
        "btc-signet-p2pkh",
        "btc-regtest-p2tr",
        "btc-regtest-p2wpkh",
        "btc-regtest-p2sh",
        "btc-regtest-p2pkh"
      ]
    },
    "PaykitDecimal": {
      "type": "string",
      "maxLength": 64,
      "pattern": "^(?:[0-9]+(?:\\.[0-9]{0,18})?|\\.[0-9]{1,18})$"
    },
    "PaykitAmount": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "asset",
        "value"
      ],
      "properties": {
        "asset": {
          "type": "string",
          "pattern": "^[a-z0-9]{2,16}$"
        },
        "value": {
          "$ref": "#/$defs/PaykitDecimal"
        }
      }
    },
    "PaykitSponsorshipConfig": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "paykit_version",
        "payee_pubkey",
        "network_profile",
        "network_mode",
        "accepted_endpoint_identifiers"
      ],
      "properties": {
        "paykit_version": {
          "const": "0.2"
        },
        "payee_pubkey": {
          "$ref": "#/$defs/PubkyId"
        },
        "network_profile": {
          "type": "string",
          "enum": [
            "phase_0_staging",
            "post_track_c_production"
          ]
        },
        "network_mode": {
          "type": "string",
          "enum": [
            "regtest",
            "signet",
            "testnet",
            "mainnet"
          ]
        },
        "required_app_id": {
          "$ref": "#/$defs/PaykitAppId"
        },
        "accepted_endpoint_identifiers": {
          "type": "array",
          "minItems": 1,
          "maxItems": 19,
          "uniqueItems": true,
          "items": {
            "$ref": "#/$defs/PaykitTableV1EndpointIdentifier"
          }
        },
        "experimental_paykit_features": {
          "type": "array",
          "maxItems": 16,
          "uniqueItems": true,
          "items": {
            "type": "string",
            "minLength": 1,
            "maxLength": 64
          }
        },
        "public_endpoints": {
          "type": "object",
          "propertyNames": {
            "$ref": "#/$defs/PaykitEndpointIdentifier"
          },
          "additionalProperties": {
            "type": "string",
            "minLength": 1,
            "maxLength": 2048
          }
        },
        "allowance_policy_hint": {
          "type": "object",
          "additionalProperties": false,
          "required": [
            "suggested_period",
            "suggested_per_payment_amount",
            "suggested_period_cap_amount",
            "pause_on_non_healthy"
          ],
          "properties": {
            "suggested_period": {
              "type": "string",
              "enum": [
                "daily",
                "weekly",
                "monthly"
              ]
            },
            "suggested_per_payment_amount": {
              "$ref": "#/$defs/PaykitAmount"
            },
            "suggested_period_cap_amount": {
              "$ref": "#/$defs/PaykitAmount"
            },
            "pause_on_non_healthy": {
              "const": true
            }
          }
        }
      },
      "allOf": [
        {
          "if": {
            "properties": {
              "network_profile": {
                "const": "phase_0_staging"
              }
            },
            "required": [
              "network_profile"
            ]
          },
          "then": {
            "properties": {
              "network_mode": {
                "enum": [
                  "regtest",
                  "signet"
                ]
              },
              "accepted_endpoint_identifiers": {
                "items": {
                  "enum": [
                    "btc-lightning-bolt11",
                    "btc-lightning-bolt12",
                    "btc-lightning-lnurl",
                    "btc-signet-p2tr",
                    "btc-signet-p2wpkh",
                    "btc-signet-p2sh",
                    "btc-signet-p2pkh",
                    "btc-regtest-p2tr",
                    "btc-regtest-p2wpkh",
                    "btc-regtest-p2sh",
                    "btc-regtest-p2pkh"
                  ]
                }
              }
            }
          }
        }
      ]
    },
    "PublisherDelegation": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "schema_version",
        "delegation_id",
        "project_uri",
        "project_record_blake3",
        "experiment_uri",
        "experiment_record_blake3",
        "coordinator_pubkey",
        "delegate_pubkey",
        "allowed_roles",
        "not_before",
        "expires_at",
        "coordinator_signature"
      ],
      "properties": {
        "schema_version": {
          "const": "common-knowledge.delegation.v1"
        },
        "delegation_id": {
          "$ref": "#/$defs/TimestampId"
        },
        "project_uri": {
          "$ref": "#/$defs/CommonKnowledgeUri"
        },
        "project_record_blake3": {
          "$ref": "#/$defs/Hex64"
        },
        "experiment_uri": {
          "oneOf": [
            {
              "$ref": "#/$defs/CommonKnowledgeUri"
            },
            {
              "type": "null"
            }
          ]
        },
        "experiment_record_blake3": {
          "oneOf": [
            {
              "$ref": "#/$defs/Hex64"
            },
            {
              "type": "null"
            }
          ]
        },
        "coordinator_pubkey": {
          "$ref": "#/$defs/PubkyId"
        },
        "delegate_pubkey": {
          "$ref": "#/$defs/PubkyId"
        },
        "allowed_roles": {
          "type": "array",
          "minItems": 1,
          "maxItems": 2,
          "uniqueItems": true,
          "items": {
            "type": "string",
            "enum": [
              "checkpoint",
              "release"
            ]
          }
        },
        "not_before": {
          "$ref": "#/$defs/UnixMicros"
        },
        "expires_at": {
          "$ref": "#/$defs/UnixMicros"
        },
        "coordinator_signature": {
          "type": "object",
          "additionalProperties": false,
          "required": [
            "alg",
            "signer",
            "canonicalization",
            "sig"
          ],
          "properties": {
            "alg": {
              "const": "Ed25519"
            },
            "signer": {
              "$ref": "#/$defs/PubkyId"
            },
            "canonicalization": {
              "const": "JCS-RFC8785"
            },
            "sig": {
              "$ref": "#/$defs/CanonicalEd25519Sig"
            }
          }
        }
      },
      "allOf": [
        {
          "if": {
            "properties": {
              "allowed_roles": {
                "contains": {
                  "const": "checkpoint"
                }
              }
            },
            "required": [
              "allowed_roles"
            ]
          },
          "then": {
            "properties": {
              "experiment_uri": {
                "$ref": "#/$defs/CommonKnowledgeUri"
              },
              "experiment_record_blake3": {
                "$ref": "#/$defs/Hex64"
              }
            }
          }
        }
      ]
    },
    "EvaluationMetric": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "benchmark",
        "harness_commit_sha",
        "metric",
        "score",
        "higher_is_better"
      ],
      "properties": {
        "benchmark": {
          "type": "string",
          "minLength": 1,
          "maxLength": 128
        },
        "harness_commit_sha": {
          "$ref": "#/$defs/CommitSha40"
        },
        "metric": {
          "type": "string",
          "minLength": 1,
          "maxLength": 64
        },
        "score": {
          "type": "number"
        },
        "higher_is_better": {
          "type": "boolean"
        }
      }
    }
  }
}
```

### 5.2 `ProjectRecord` (`common-knowledge.project.v1`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.project.v1.schema.json",
  "title": "Common Knowledge ProjectRecord v1",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "project_slug",
    "name",
    "description",
    "created_at",
    "updated_at",
    "author_pubkey",
    "code_repository",
    "license_policy",
    "credible_exit_defaults",
    "signature"
  ],
  "properties": {
    "schema_version": {
      "const": "common-knowledge.project.v1"
    },
    "project_slug": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
    },
    "name": {
      "type": "string",
      "minLength": 1,
      "maxLength": 128
    },
    "description": {
      "type": "string",
      "minLength": 1,
      "maxLength": 4096
    },
    "created_at": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
    },
    "updated_at": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
    },
    "author_pubkey": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
    },
    "code_repository": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "url",
        "commit_sha",
        "first_party_license_spdx"
      ],
      "properties": {
        "url": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/HttpsUrl"
        },
        "commit_sha": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommitSha40"
        },
        "first_party_license_spdx": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/FirstPartyCodeAndWeightsSpdx"
        }
      }
    },
    "license_policy": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "first_party_code_and_weights_spdx",
        "third_party_code_spdx",
        "dataset_and_base_weights_spdx",
        "allow_non_commercial",
        "allow_pickle",
        "ring3_accel_plugin_isolated"
      ],
      "properties": {
        "first_party_code_and_weights_spdx": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/FirstPartyCodeAndWeightsSpdx"
        },
        "third_party_code_spdx": {
          "type": "array",
          "minItems": 1,
          "maxItems": 16,
          "uniqueItems": true,
          "items": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/ThirdPartyCodeSpdx"
          }
        },
        "dataset_and_base_weights_spdx": {
          "type": "array",
          "minItems": 1,
          "maxItems": 12,
          "uniqueItems": true,
          "items": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/DatasetAndBaseWeightsSpdx"
          }
        },
        "allow_non_commercial": {
          "const": false
        },
        "allow_pickle": {
          "const": false
        },
        "ring3_accel_plugin_isolated": {
          "const": true
        }
      }
    },
    "credible_exit_defaults": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "checkpoint_cadence_sec",
        "max_manifest_staleness_sec",
        "grace_window_sec",
        "min_independent_mirrors_k",
        "min_wot_attestations_m",
        "hardware_parity_profile",
        "max_step1_rel_loss_delta",
        "max_step1_abs_loss_delta",
        "max_20step_mean_rel_loss_delta",
        "max_20step_mean_abs_loss_delta",
        "max_20step_max_rel_loss_delta",
        "max_20step_max_abs_loss_delta"
      ],
      "properties": {
        "checkpoint_cadence_sec": {
          "type": "integer",
          "minimum": 60,
          "maximum": 604800
        },
        "max_manifest_staleness_sec": {
          "type": "integer",
          "minimum": 60,
          "maximum": 604800
        },
        "grace_window_sec": {
          "type": "integer",
          "minimum": 60,
          "maximum": 86400
        },
        "min_independent_mirrors_k": {
          "type": "integer",
          "minimum": 1,
          "maximum": 32
        },
        "min_wot_attestations_m": {
          "type": "integer",
          "minimum": 1,
          "maximum": 32
        },
        "hardware_parity_profile": {
          "type": "string",
          "enum": [
            "same_arch_deterministic",
            "heterogeneous_accel"
          ]
        },
        "max_step1_rel_loss_delta": {
          "type": "number",
          "exclusiveMinimum": 0,
          "maximum": 0.002
        },
        "max_step1_abs_loss_delta": {
          "type": "number",
          "exclusiveMinimum": 0,
          "maximum": 0.01
        },
        "max_20step_mean_rel_loss_delta": {
          "type": "number",
          "exclusiveMinimum": 0,
          "maximum": 0.005
        },
        "max_20step_mean_abs_loss_delta": {
          "type": "number",
          "exclusiveMinimum": 0,
          "maximum": 0.02
        },
        "max_20step_max_rel_loss_delta": {
          "type": "number",
          "exclusiveMinimum": 0,
          "maximum": 0.01
        },
        "max_20step_max_abs_loss_delta": {
          "type": "number",
          "exclusiveMinimum": 0,
          "maximum": 0.04
        }
      },
      "allOf": [
        {
          "if": {
            "properties": {
              "hardware_parity_profile": {
                "const": "same_arch_deterministic"
              }
            },
            "required": [
              "hardware_parity_profile"
            ]
          },
          "then": {
            "properties": {
              "max_step1_rel_loss_delta": {
                "maximum": 0.00001
              },
              "max_step1_abs_loss_delta": {
                "maximum": 0.00005
              },
              "max_20step_mean_rel_loss_delta": {
                "maximum": 0.0001
              },
              "max_20step_mean_abs_loss_delta": {
                "maximum": 0.0005
              },
              "max_20step_max_rel_loss_delta": {
                "maximum": 0.0005
              },
              "max_20step_max_abs_loss_delta": {
                "maximum": 0.002
              }
            }
          }
        }
      ]
    },
    "sponsorship": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PaykitSponsorshipConfig"
    },
    "parent_fork_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "parent_fork_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "ext": {
      "type": "object"
    },
    "signature": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SignatureEnvelope"
    }
  }
}
```

### 5.3 `ExperimentRecord` (`common-knowledge.experiment.v1`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.experiment.v1.schema.json",
  "title": "Common Knowledge ExperimentRecord v1",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "experiment_id",
    "project_slug",
    "project_uri",
    "project_record_blake3",
    "name",
    "created_at",
    "author_pubkey",
    "coordinator_pubkey",
    "training_mode",
    "model_architecture",
    "code_pin",
    "hyperparameters",
    "dataset_manifest_ref",
    "credible_exit",
    "license_spdx",
    "signature"
  ],
  "properties": {
    "schema_version": {
      "const": "common-knowledge.experiment.v1"
    },
    "experiment_id": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/TimestampId"
    },
    "project_slug": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
    },
    "project_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "project_record_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "name": {
      "type": "string",
      "minLength": 1,
      "maxLength": 128
    },
    "created_at": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
    },
    "author_pubkey": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
    },
    "coordinator_pubkey": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
    },
    "training_mode": {
      "type": "string",
      "enum": [
        "diloco",
        "streaming_diloco",
        "sparseloco",
        "lora_sft",
        "lora_rl",
        "pretrain_single_node",
        "eval_only"
      ]
    },
    "model_architecture": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "family",
        "parameter_count",
        "vocab_size",
        "context_length",
        "dtype",
        "base_model_license_spdx"
      ],
      "properties": {
        "family": {
          "type": "string",
          "minLength": 1,
          "maxLength": 64
        },
        "parameter_count": {
          "type": "integer",
          "minimum": 1,
          "maximum": 9007199254740991
        },
        "vocab_size": {
          "type": "integer",
          "minimum": 1,
          "maximum": 10000000
        },
        "context_length": {
          "type": "integer",
          "minimum": 1,
          "maximum": 10000000
        },
        "max_position_embeddings": {
          "type": "integer",
          "minimum": 1,
          "maximum": 10000000
        },
        "dtype": {
          "type": "string",
          "enum": [
            "bf16",
            "fp16",
            "fp32",
            "fp8_e4m3"
          ]
        },
        "base_model_uri": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        "base_model_blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "base_model_license_spdx": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/DatasetAndBaseWeightsSpdx"
        }
      }
    },
    "code_pin": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "repository_url",
        "commit_sha",
        "first_party_license_spdx",
        "lockfile_blake3",
        "sbom_format",
        "sbom_blake3",
        "source_bundle_locators"
      ],
      "properties": {
        "repository_url": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/HttpsUrl"
        },
        "commit_sha": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommitSha40"
        },
        "first_party_license_spdx": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/FirstPartyCodeAndWeightsSpdx"
        },
        "lockfile_blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "sbom_format": {
          "const": "cyclonedx-1.6-json"
        },
        "sbom_blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "container_digest_sha256": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "source_bundle_locators": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
        }
      }
    },
    "hyperparameters": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "inner_optimizer",
        "inner_steps_h",
        "outer_optimizer",
        "outer_lr",
        "outer_momentum",
        "inner_lr",
        "logical_worker_slots",
        "global_batch_tokens",
        "total_steps",
        "compression"
      ],
      "properties": {
        "inner_optimizer": {
          "type": "string",
          "enum": [
            "adamw",
            "sgd",
            "muon"
          ]
        },
        "inner_steps_h": {
          "type": "integer",
          "minimum": 1,
          "maximum": 1000000
        },
        "outer_optimizer": {
          "type": "string",
          "enum": [
            "nesterov",
            "sgd",
            "none"
          ]
        },
        "outer_lr": {
          "type": "number",
          "minimum": 0
        },
        "outer_momentum": {
          "type": "number",
          "minimum": 0,
          "maximum": 1
        },
        "inner_lr": {
          "type": "number",
          "exclusiveMinimum": 0
        },
        "logical_worker_slots": {
          "type": "integer",
          "minimum": 1,
          "maximum": 4096
        },
        "global_batch_tokens": {
          "type": "integer",
          "minimum": 1,
          "maximum": 9007199254740991
        },
        "total_steps": {
          "type": "integer",
          "minimum": 1,
          "maximum": 9007199254740991
        },
        "compression": {
          "type": "object",
          "additionalProperties": false,
          "required": [
            "scheme",
            "error_feedback"
          ],
          "properties": {
            "scheme": {
              "type": "string",
              "enum": [
                "none",
                "sparseloco_topk",
                "ef21_topk",
                "quant_int8",
                "quant_fp8"
              ]
            },
            "topk_ratio": {
              "type": "number",
              "exclusiveMinimum": 0,
              "maximum": 1
            },
            "error_feedback": {
              "type": "boolean"
            }
          },
          "allOf": [
            {
              "if": {
                "properties": {
                  "scheme": {
                    "enum": [
                      "sparseloco_topk",
                      "ef21_topk"
                    ]
                  }
                },
                "required": [
                  "scheme"
                ]
              },
              "then": {
                "required": [
                  "topk_ratio"
                ]
              }
            },
            {
              "if": {
                "properties": {
                  "scheme": {
                    "const": "none"
                  }
                },
                "required": [
                  "scheme"
                ]
              },
              "then": {
                "properties": {
                  "error_feedback": {
                    "const": false
                  }
                }
              }
            }
          ]
        }
      }
    },
    "dataset_manifest_ref": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "manifest_uri",
        "dataset_urn",
        "record_blake3",
        "sha256",
        "blake3",
        "byte_length",
        "locators"
      ],
      "properties": {
        "manifest_uri": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        "dataset_urn": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/DatasetUrn"
        },
        "record_blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "sha256": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "byte_length": {
          "type": "integer",
          "minimum": 1,
          "maximum": 9007199254740991
        },
        "locators": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
        }
      }
    },
    "genesis_checkpoint_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "genesis_checkpoint_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "credible_exit": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "checkpoint_cadence_sec",
        "max_manifest_staleness_sec",
        "checkpoint_cadence_steps",
        "grace_window_sec",
        "min_independent_mirrors_k",
        "min_wot_attestations_m",
        "required_state_roles",
        "hardware_parity_profile",
        "max_step1_rel_loss_delta",
        "max_step1_abs_loss_delta",
        "max_20step_mean_rel_loss_delta",
        "max_20step_mean_abs_loss_delta",
        "max_20step_max_rel_loss_delta",
        "max_20step_max_abs_loss_delta"
      ],
      "properties": {
        "checkpoint_cadence_sec": {
          "type": "integer",
          "minimum": 60,
          "maximum": 604800
        },
        "max_manifest_staleness_sec": {
          "type": "integer",
          "minimum": 60,
          "maximum": 604800
        },
        "checkpoint_cadence_steps": {
          "type": "integer",
          "minimum": 1,
          "maximum": 1000000
        },
        "grace_window_sec": {
          "type": "integer",
          "minimum": 60,
          "maximum": 86400
        },
        "min_independent_mirrors_k": {
          "type": "integer",
          "minimum": 1,
          "maximum": 32
        },
        "min_wot_attestations_m": {
          "type": "integer",
          "minimum": 1,
          "maximum": 32
        },
        "hardware_parity_profile": {
          "type": "string",
          "enum": [
            "same_arch_deterministic",
            "heterogeneous_accel"
          ]
        },
        "max_step1_rel_loss_delta": {
          "type": "number",
          "exclusiveMinimum": 0,
          "maximum": 0.002
        },
        "max_step1_abs_loss_delta": {
          "type": "number",
          "exclusiveMinimum": 0,
          "maximum": 0.01
        },
        "max_20step_mean_rel_loss_delta": {
          "type": "number",
          "exclusiveMinimum": 0,
          "maximum": 0.005
        },
        "max_20step_mean_abs_loss_delta": {
          "type": "number",
          "exclusiveMinimum": 0,
          "maximum": 0.02
        },
        "max_20step_max_rel_loss_delta": {
          "type": "number",
          "exclusiveMinimum": 0,
          "maximum": 0.01
        },
        "max_20step_max_abs_loss_delta": {
          "type": "number",
          "exclusiveMinimum": 0,
          "maximum": 0.04
        },
        "required_state_roles": {
          "type": "array",
          "minItems": 7,
          "uniqueItems": true,
          "items": {
            "type": "string",
            "enum": [
              "model_weights",
              "outer_optimizer_state",
              "inner_optimizer_state",
              "error_feedback_residuals",
              "data_stream_cursor",
              "rng_state",
              "lora_adapter",
              "source_file",
              "sbom_cyclonedx",
              "license_text",
              "attribution_notice",
              "records_bundle",
              "retrieval_index",
              "selection_report"
            ]
          },
          "allOf": [
            {
              "contains": {
                "const": "data_stream_cursor"
              }
            },
            {
              "contains": {
                "const": "rng_state"
              }
            },
            {
              "contains": {
                "const": "source_file"
              }
            },
            {
              "contains": {
                "const": "sbom_cyclonedx"
              }
            },
            {
              "contains": {
                "const": "license_text"
              }
            },
            {
              "contains": {
                "const": "attribution_notice"
              }
            },
            {
              "contains": {
                "const": "records_bundle"
              }
            }
          ]
        }
      },
      "allOf": [
        {
          "if": {
            "properties": {
              "hardware_parity_profile": {
                "const": "same_arch_deterministic"
              }
            },
            "required": [
              "hardware_parity_profile"
            ]
          },
          "then": {
            "properties": {
              "max_step1_rel_loss_delta": {
                "maximum": 0.00001
              },
              "max_step1_abs_loss_delta": {
                "maximum": 0.00005
              },
              "max_20step_mean_rel_loss_delta": {
                "maximum": 0.0001
              },
              "max_20step_mean_abs_loss_delta": {
                "maximum": 0.0005
              },
              "max_20step_max_rel_loss_delta": {
                "maximum": 0.0005
              },
              "max_20step_max_abs_loss_delta": {
                "maximum": 0.002
              }
            }
          }
        }
      ]
    },
    "license_spdx": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/FirstPartyCodeAndWeightsSpdx"
    },
    "ext": {
      "type": "object"
    },
    "signature": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SignatureEnvelope"
    }
  }
}
```

### 5.4 `DatasetManifest` (`common-knowledge.dataset.v1`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.dataset.v1.schema.json",
  "title": "Common Knowledge DatasetManifest v1",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "dataset_id",
    "project_slug",
    "dataset_urn",
    "name",
    "created_at",
    "author_pubkey",
    "aggregate_license_spdx",
    "allow_non_commercial",
    "tokenizer",
    "deterministic_order",
    "total_shards",
    "total_tokens",
    "total_bytes",
    "shards_merkle_blake3",
    "attribution_notice_file",
    "shards",
    "signature"
  ],
  "properties": {
    "schema_version": {
      "const": "common-knowledge.dataset.v1"
    },
    "dataset_id": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/HashId"
    },
    "project_slug": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
    },
    "dataset_urn": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/DatasetUrn"
    },
    "name": {
      "type": "string",
      "minLength": 1,
      "maxLength": 128
    },
    "created_at": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
    },
    "author_pubkey": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
    },
    "aggregate_license_spdx": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/DatasetAndBaseWeightsSpdx"
    },
    "allow_non_commercial": {
      "const": false
    },
    "tokenizer": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "name",
        "format",
        "vocab_size",
        "license_spdx",
        "sha256",
        "blake3",
        "pieces_root",
        "byte_length",
        "locators"
      ],
      "properties": {
        "name": {
          "type": "string",
          "minLength": 1,
          "maxLength": 128
        },
        "format": {
          "const": "json"
        },
        "vocab_size": {
          "type": "integer",
          "minimum": 1,
          "maximum": 10000000
        },
        "license_spdx": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/DatasetAndBaseWeightsSpdx"
        },
        "sha256": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "pieces_root": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "byte_length": {
          "type": "integer",
          "minimum": 1,
          "maximum": 9007199254740991
        },
        "locators": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
        }
      }
    },
    "deterministic_order": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "permutation_algorithm",
        "permutation_seed",
        "packing_mode",
        "sequence_length"
      ],
      "properties": {
        "permutation_algorithm": {
          "type": "string",
          "enum": [
            "feistel_blake3_v1",
            "philox4x32_v1",
            "sequential"
          ]
        },
        "permutation_seed": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
        },
        "packing_mode": {
          "type": "string",
          "enum": [
            "concat_eos",
            "padded",
            "document_masked"
          ]
        },
        "sequence_length": {
          "type": "integer",
          "minimum": 1,
          "maximum": 10000000
        }
      }
    },
    "total_shards": {
      "type": "integer",
      "minimum": 1,
      "maximum": 1000000
    },
    "total_tokens": {
      "type": "integer",
      "minimum": 1,
      "maximum": 9007199254740991
    },
    "total_bytes": {
      "type": "integer",
      "minimum": 1,
      "maximum": 9007199254740991
    },
    "shards_merkle_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "dataset_role": { "type": "string", "enum": ["training_corpus", "eval_oracle_suite", "documentation_bundle", "selection_report"] },
    "eval_oracle_suite": {
      "type": "object", "additionalProperties": false,
      "required": ["suite_id", "task_count", "oracle_manifest_sha256", "oracle_manifest_blake3", "sealed_pool_digest_sha256", "allow_network"],
      "properties": {
        "suite_id": { "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId" },
        "task_count": { "type": "integer", "minimum": 1, "maximum": 1000000 },
        "oracle_manifest_sha256": { "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64" },
        "oracle_manifest_blake3": { "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64" },
        "sealed_pool_digest_sha256": { "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64" },
        "allow_network": { "const": false },
        "retrieval_index_sha256": { "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64" }
      }
    },
    "selection_provenance": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "rule_summary",
        "quarantined_conflict_count",
        "review_hours",
        "selection_report_sha256"
      ],
      "properties": {
        "rule_summary": {
          "type": "string",
          "minLength": 1,
          "maxLength": 2048
        },
        "quarantined_conflict_count": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
        },
        "review_hours": {
          "type": "number",
          "minimum": 0,
          "maximum": 1000000
        },
        "selection_report_sha256": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        }
      }
    },
    "selection_report_file": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "relative_path",
        "format",
        "byte_length",
        "sha256",
        "blake3",
        "pieces_root",
        "locators"
      ],
      "properties": {
        "relative_path": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/RelativeSafePath"
        },
        "format": {
          "const": "jsonl"
        },
        "byte_length": {
          "type": "integer",
          "minimum": 1,
          "maximum": 9007199254740991
        },
        "sha256": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "pieces_root": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "locators": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
        }
      }
    },
    "attribution_notice_file": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "relative_path",
        "format",
        "byte_length",
        "sha256",
        "blake3",
        "pieces_root"
      ],
      "properties": {
        "relative_path": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/RelativeSafePath"
        },
        "format": {
          "const": "jsonl"
        },
        "byte_length": {
          "type": "integer",
          "minimum": 1,
          "maximum": 9007199254740991
        },
        "sha256": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "pieces_root": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        }
      }
    },
    "shards": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "shard_index",
          "relative_path",
          "format",
          "byte_length",
          "record_count",
          "token_count",
          "sha256",
          "blake3",
          "pieces_root",
          "provenance",
          "locators"
        ],
        "properties": {
          "shard_index": {
            "type": "integer",
            "minimum": 0,
            "maximum": 1000000
          },
          "relative_path": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/RelativeSafePath"
          },
          "format": {
            "type": "string",
            "enum": [
              "jsonl",
              "parquet",
              "tok16"
            ]
          },
          "byte_length": {
            "type": "integer",
            "minimum": 1,
            "maximum": 9007199254740991
          },
          "record_count": {
            "type": "integer",
            "minimum": 1,
            "maximum": 9007199254740991
          },
          "token_count": {
            "type": "integer",
            "minimum": 1,
            "maximum": 9007199254740991
          },
          "sha256": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "pieces_root": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "provenance": {
            "type": "object",
            "additionalProperties": false,
            "required": [
              "source_name",
              "source_url",
              "snapshot_identifier",
              "license_spdx",
              "affirmative_per_doc_verified",
              "pii_scrubbed"
            ],
            "properties": {
              "source_name": {
                "type": "string",
                "minLength": 1,
                "maxLength": 128
              },
              "source_url": {
                "$ref": "common-knowledge.common.v1.schema.json#/$defs/HttpsUrl"
              },
              "snapshot_identifier": {
                "type": "string",
                "minLength": 1,
                "maxLength": 128
              },
              "license_spdx": {
                "$ref": "common-knowledge.common.v1.schema.json#/$defs/DatasetAndBaseWeightsSpdx"
              },
              "license_spdx_leaves": {
                "type": "array",
                "minItems": 1,
                "maxItems": 16,
                "uniqueItems": true,
                "items": {
                  "$ref": "common-knowledge.common.v1.schema.json#/$defs/DatasetAndBaseWeightsSpdx"
                }
              },
              "license_expression": {
                "type": "string",
                "minLength": 1,
                "maxLength": 256,
                "pattern": "^(?:0BSD|Apache-2\\.0|BSD-2-Clause|BSD-3-Clause|CC-BY-3\\.0|CC-BY-4\\.0|CC0-1\\.0|CDLA-Permissive-2\\.0|MIT|ODC-By-1\\.0|PDM-1\\.0|Unlicense)(?: AND (?:0BSD|Apache-2\\.0|BSD-2-Clause|BSD-3-Clause|CC-BY-3\\.0|CC-BY-4\\.0|CC0-1\\.0|CDLA-Permissive-2\\.0|MIT|ODC-By-1\\.0|PDM-1\\.0|Unlicense))*$"
              },
              "public_domain_provenance": {
                "$ref": "common-knowledge.common.v1.schema.json#/$defs/PublicDomainProvenance"
              },
              "attribution_file_path": {
                "$ref": "common-knowledge.common.v1.schema.json#/$defs/RelativeSafePath"
              },
              "copyright_notice": {
                "type": "string",
                "minLength": 1,
                "maxLength": 512
              },
              "filtering_pipeline_commit": {
                "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommitSha40"
              },
              "affirmative_per_doc_verified": {
                "const": true
              },
              "pii_scrubbed": {
                "type": "boolean"
              }
            },
            "dependentRequired": {
              "license_spdx_leaves": [
                "license_expression"
              ],
              "license_expression": [
                "license_spdx_leaves"
              ]
            },
            "allOf": [
              {
                "if": {
                  "anyOf": [
                    {
                      "properties": {
                        "license_spdx": {
                          "enum": [
                            "CC0-1.0",
                            "PDM-1.0",
                            "Unlicense"
                          ]
                        }
                      },
                      "required": [
                        "license_spdx"
                      ]
                    },
                    {
                      "properties": {
                        "license_spdx_leaves": {
                          "contains": {
                            "enum": [
                              "CC0-1.0",
                              "PDM-1.0",
                              "Unlicense"
                            ]
                          }
                        }
                      },
                      "required": [
                        "license_spdx_leaves"
                      ]
                    }
                  ]
                },
                "then": {
                  "required": [
                    "public_domain_provenance"
                  ]
                }
              },
              {
                "if": {
                  "anyOf": [
                    {
                      "properties": {
                        "license_spdx": {
                          "enum": [
                            "CC-BY-3.0",
                            "CC-BY-4.0",
                            "ODC-By-1.0"
                          ]
                        }
                      },
                      "required": [
                        "license_spdx"
                      ]
                    },
                    {
                      "properties": {
                        "license_spdx_leaves": {
                          "contains": {
                            "enum": [
                              "CC-BY-3.0",
                              "CC-BY-4.0",
                              "ODC-By-1.0"
                            ]
                          }
                        }
                      },
                      "required": [
                        "license_spdx_leaves"
                      ]
                    }
                  ]
                },
                "then": {
                  "required": [
                    "attribution_file_path",
                    "copyright_notice"
                  ]
                }
              }
            ]
          },
          "locators": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
          }
        }
      }
    },
    "ext": {
      "type": "object"
    },
    "signature": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SignatureEnvelope"
    }
  },
  "allOf": [
    { "if": { "properties": { "dataset_role": { "const": "eval_oracle_suite" } }, "required": ["dataset_role"] }, "then": { "required": ["eval_oracle_suite"] }, "else": { "not": { "required": ["eval_oracle_suite"] } } },
    { "if": { "properties": { "dataset_role": { "const": "selection_report" } }, "required": ["dataset_role"] }, "then": { "required": ["selection_report_file"] } }
  ]
}
```

### 5.5 `CheckpointManifest` (`common-knowledge.checkpoint.v1`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.checkpoint.v1.schema.json",
  "title": "Common Knowledge CheckpointManifest v1",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "checkpoint_id",
    "project_slug",
    "project_uri",
    "project_record_blake3",
    "experiment_id",
    "experiment_uri",
    "experiment_record_blake3",
    "author_pubkey",
    "created_at",
    "checkpoint_seq",
    "global_step",
    "step_bucket",
    "outer_round",
    "tokens_consumed",
    "parent_checkpoint_uri",
    "parent_checkpoint_blake3",
    "parent_bundle_merkle_blake3",
    "included_contributions",
    "license_spdx",
    "transitive_license_closure",
    "dataset_manifest_blake3",
    "code_commit_sha",
    "metrics",
    "data_stream_cursor",
    "rng_state_summary",
    "bundle_merkle_blake3",
    "bundle_locators",
    "files",
    "signature"
  ],
  "properties": {
    "schema_version": {
      "const": "common-knowledge.checkpoint.v1"
    },
    "checkpoint_id": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/TimestampId"
    },
    "project_slug": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
    },
    "project_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "project_record_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "experiment_id": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/TimestampId"
    },
    "experiment_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "experiment_record_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "author_pubkey": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
    },
    "publisher_delegation": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PublisherDelegation"
    },
    "created_at": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
    },
    "checkpoint_seq": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
    },
    "global_step": {
      "type": "integer",
      "minimum": 0,
      "maximum": 999999999999
    },
    "step_bucket": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/StepBucket"
    },
    "outer_round": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
    },
    "tokens_consumed": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
    },
    "parent_checkpoint_uri": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        {
          "type": "null"
        }
      ]
    },
    "parent_checkpoint_blake3": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        {
          "type": "null"
        }
      ]
    },
    "parent_bundle_merkle_blake3": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        {
          "type": "null"
        }
      ]
    },
    "included_contributions": {
      "type": "array",
      "maxItems": 4096,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "contribution_uri",
          "contribution_record_blake3",
          "contributor_pubkey",
          "artifact_blake3"
        ],
        "properties": {
          "contribution_uri": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
          },
          "contribution_record_blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "contributor_pubkey": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
          },
          "artifact_blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          }
        }
      }
    },
    "license_spdx": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/FirstPartyCodeAndWeightsSpdx"
    },
    "transitive_license_closure": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "first_party_spdx",
        "third_party_code_spdx_set",
        "dataset_and_base_weights_spdx_set",
        "sbom_blake3"
      ],
      "properties": {
        "first_party_spdx": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/FirstPartyCodeAndWeightsSpdx"
        },
        "third_party_code_spdx_set": {
          "type": "array",
          "minItems": 1,
          "uniqueItems": true,
          "items": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/ThirdPartyCodeSpdx"
          }
        },
        "dataset_and_base_weights_spdx_set": {
          "type": "array",
          "minItems": 1,
          "uniqueItems": true,
          "items": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/DatasetAndBaseWeightsSpdx"
          }
        },
        "sbom_blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        }
      }
    },
    "dataset_manifest_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "code_commit_sha": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommitSha40"
    },
    "metrics": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "train_loss",
        "outer_lr",
        "inner_lr"
      ],
      "properties": {
        "train_loss": {
          "type": "number",
          "minimum": 0
        },
        "val_loss": {
          "type": "number",
          "minimum": 0
        },
        "grad_norm": {
          "type": "number",
          "minimum": 0
        },
        "outer_lr": {
          "type": "number",
          "minimum": 0
        },
        "inner_lr": {
          "type": "number",
          "exclusiveMinimum": 0
        }
      }
    },
    "data_stream_cursor": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/DataStreamCursor"
    },
    "rng_state_summary": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "format",
        "file_path",
        "cross_device_deterministic",
        "seed_base"
      ],
      "properties": {
        "format": {
          "type": "string",
          "enum": [
            "json",
            "safetensors"
          ]
        },
        "file_path": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/RelativeSafePath"
        },
        "cross_device_deterministic": {
          "type": "boolean"
        },
        "seed_base": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
        }
      }
    },
    "bundle_merkle_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "bundle_locators": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
    },
    "files": {
      "type": "array",
      "minItems": 7,
      "maxItems": 4096,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "role",
          "relative_path",
          "format",
          "byte_length",
          "sha256",
          "blake3",
          "pieces_root",
          "license_spdx"
        ],
        "properties": {
          "role": {
            "type": "string",
            "enum": [
              "model_weights",
              "outer_optimizer_state",
              "inner_optimizer_state",
              "error_feedback_residuals",
              "data_stream_cursor",
              "rng_state",
              "lora_adapter",
              "tokenizer",
              "config",
              "eval_bundle",
              "source_file",
              "sbom_cyclonedx",
              "license_text",
              "attribution_notice",
              "records_bundle",
              "retrieval_index",
              "selection_report"
            ]
          },
          "relative_path": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/RelativeSafePath"
          },
          "format": {
            "type": "string",
            "enum": [
              "safetensors",
              "gguf",
              "json",
              "jsonl",
              "parquet",
              "tok16",
              "utf8"
            ]
          },
          "byte_length": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
          },
          "sha256": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "pieces_root": {
            "oneOf": [
              {
                "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
              },
              {
                "type": "null"
              }
            ]
          },
          "license_spdx": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/DatasetAndBaseWeightsSpdx"
          },
          "tensor_count": {
            "type": "integer",
            "minimum": 1,
            "maximum": 65536
          },
          "locators": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
          }
        },
        "allOf": [
          {
            "if": {
              "properties": {
                "byte_length": {
                  "const": 0
                }
              },
              "required": [
                "byte_length"
              ]
            },
            "then": {
              "properties": {
                "pieces_root": {
                  "type": "null"
                }
              }
            }
          },
          {
            "if": {
              "properties": {
                "byte_length": {
                  "minimum": 1
                }
              },
              "required": [
                "byte_length"
              ]
            },
            "then": {
              "properties": {
                "pieces_root": {
                  "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
                }
              }
            }
          }
        ]
      },
      "allOf": [
        {
          "contains": {
            "type": "object",
            "required": [
              "role"
            ],
            "properties": {
              "role": {
                "const": "data_stream_cursor"
              }
            }
          }
        },
        {
          "contains": {
            "type": "object",
            "required": [
              "role"
            ],
            "properties": {
              "role": {
                "const": "rng_state"
              }
            }
          }
        },
        {
          "contains": {
            "type": "object",
            "required": [
              "role"
            ],
            "properties": {
              "role": {
                "const": "source_file"
              }
            }
          }
        },
        {
          "contains": {
            "type": "object",
            "required": [
              "role"
            ],
            "properties": {
              "role": {
                "const": "sbom_cyclonedx"
              }
            }
          }
        },
        {
          "contains": {
            "type": "object",
            "required": [
              "role"
            ],
            "properties": {
              "role": {
                "const": "license_text"
              }
            }
          }
        },
        {
          "contains": {
            "type": "object",
            "required": [
              "role"
            ],
            "properties": {
              "role": {
                "const": "attribution_notice"
              }
            }
          }
        },
        {
          "contains": {
            "type": "object",
            "required": [
              "role"
            ],
            "properties": {
              "role": {
                "const": "records_bundle"
              }
            }
          }
        }
      ]
    },
    "ext": {
      "type": "object"
    },
    "signature": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SignatureEnvelope"
    }
  },
  "allOf": [
    {
      "if": {
        "properties": {
          "checkpoint_seq": {
            "const": 0
          }
        },
        "required": [
          "checkpoint_seq"
        ]
      },
      "then": {
        "properties": {
          "global_step": {
            "const": 0
          },
          "parent_checkpoint_uri": {
            "type": "null"
          },
          "parent_checkpoint_blake3": {
            "type": "null"
          },
          "parent_bundle_merkle_blake3": {
            "type": "null"
          }
        }
      }
    },
    {
      "if": {
        "properties": {
          "checkpoint_seq": {
            "minimum": 1
          }
        },
        "required": [
          "checkpoint_seq"
        ]
      },
      "then": {
        "properties": {
          "parent_checkpoint_uri": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
          },
          "parent_checkpoint_blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "parent_bundle_merkle_blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          }
        }
      }
    }
  ]
}
```

### 5.6 `ContributionRecord` (`common-knowledge.contribution.v1`, Discriminated Union)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.contribution.v1.schema.json",
  "title": "Common Knowledge ContributionRecord v1 (Discriminated Union)",
  "oneOf": [
    {
      "title": "ContributionRecord: gradient_step",
      "type": "object",
      "additionalProperties": false,
      "required": [
        "schema_version",
        "timestamp_id",
        "author_pubkey",
        "project_slug",
        "project_uri",
        "experiment_id",
        "experiment_uri",
        "created_at",
        "step_bucket",
        "target_step",
        "kind",
        "license_spdx",
        "signature",
        "parent_checkpoint_uri",
        "parent_checkpoint_blake3",
        "parent_bundle_merkle_blake3",
        "base_step",
        "worker_slot",
        "inner_steps_completed",
        "tokens_processed",
        "local_train_loss",
        "compression",
        "artifact",
        "hardware_attestation"
      ],
      "properties": {
        "schema_version": {
          "const": "common-knowledge.contribution.v1"
        },
        "timestamp_id": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/TimestampId"
        },
        "author_pubkey": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
        },
        "project_slug": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
        },
        "project_uri": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        "experiment_id": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/TimestampId"
        },
        "experiment_uri": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        "created_at": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
        },
        "step_bucket": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/StepBucket"
        },
        "target_step": {
          "type": "integer",
          "minimum": 0,
          "maximum": 999999999999
        },
        "license_spdx": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/FirstPartyCodeAndWeightsSpdx"
        },
        "ext": {
          "type": "object"
        },
        "signature": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/SignatureEnvelope"
        },
        "kind": {
          "const": "gradient_step"
        },
        "parent_checkpoint_uri": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        "parent_checkpoint_blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "parent_bundle_merkle_blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "base_step": {
          "type": "integer",
          "minimum": 0,
          "maximum": 999999999999
        },
        "worker_slot": {
          "type": "integer",
          "minimum": 0,
          "maximum": 4095
        },
        "inner_steps_completed": {
          "type": "integer",
          "minimum": 1,
          "maximum": 1000000
        },
        "tokens_processed": {
          "type": "integer",
          "minimum": 1,
          "maximum": 9007199254740991
        },
        "local_train_loss": {
          "type": "number",
          "minimum": 0
        },
        "compression": {
          "type": "object",
          "additionalProperties": false,
          "required": [
            "scheme"
          ],
          "properties": {
            "scheme": {
              "type": "string",
              "enum": [
                "none",
                "sparseloco_topk",
                "ef21_topk",
                "quant_int8",
                "quant_fp8"
              ]
            },
            "topk_ratio": {
              "type": "number",
              "exclusiveMinimum": 0,
              "maximum": 1
            },
            "nonzero_elements": {
              "type": "integer",
              "minimum": 1,
              "maximum": 9007199254740991
            }
          },
          "allOf": [
            {
              "if": {
                "properties": {
                  "scheme": {
                    "enum": [
                      "sparseloco_topk",
                      "ef21_topk"
                    ]
                  }
                },
                "required": [
                  "scheme"
                ]
              },
              "then": {
                "required": [
                  "topk_ratio",
                  "nonzero_elements"
                ]
              }
            }
          ]
        },
        "artifact": {
          "type": "object",
          "additionalProperties": false,
          "required": [
            "relative_path",
            "format",
            "byte_length",
            "sha256",
            "blake3",
            "pieces_root",
            "locators"
          ],
          "properties": {
            "relative_path": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/RelativeSafePath"
            },
            "format": {
              "type": "string",
              "enum": [
                "safetensors",
                "gguf"
              ]
            },
            "byte_length": {
              "type": "integer",
              "minimum": 1,
              "maximum": 9007199254740991
            },
            "sha256": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
            },
            "blake3": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
            },
            "pieces_root": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
            },
            "locators": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
            }
          }
        },
        "hardware_attestation": {
          "type": "object",
          "additionalProperties": false,
          "required": [
            "accelerator",
            "precision",
            "wall_time_sec"
          ],
          "properties": {
            "accelerator": {
              "type": "string",
              "minLength": 1,
              "maxLength": 128
            },
            "precision": {
              "type": "string",
              "enum": [
                "bf16",
                "fp16",
                "fp32",
                "fp8_e4m3"
              ]
            },
            "wall_time_sec": {
              "type": "number",
              "exclusiveMinimum": 0
            }
          }
        }
      }
    },
    {
      "title": "ContributionRecord: eval_result",
      "type": "object",
      "additionalProperties": false,
      "required": [
        "schema_version",
        "timestamp_id",
        "author_pubkey",
        "project_slug",
        "project_uri",
        "experiment_id",
        "experiment_uri",
        "created_at",
        "step_bucket",
        "target_step",
        "kind",
        "license_spdx",
        "signature",
        "target_uri",
        "target_record_blake3",
        "target_bundle_merkle_blake3",
        "evaluations",
        "artifact",
        "hardware_attestation"
      ],
      "properties": {
        "schema_version": {
          "const": "common-knowledge.contribution.v1"
        },
        "timestamp_id": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/TimestampId"
        },
        "author_pubkey": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
        },
        "project_slug": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
        },
        "project_uri": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        "experiment_id": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/TimestampId"
        },
        "experiment_uri": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        "created_at": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
        },
        "step_bucket": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/StepBucket"
        },
        "target_step": {
          "type": "integer",
          "minimum": 0,
          "maximum": 999999999999
        },
        "license_spdx": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/FirstPartyCodeAndWeightsSpdx"
        },
        "ext": {
          "type": "object"
        },
        "signature": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/SignatureEnvelope"
        },
        "kind": {
          "const": "eval_result"
        },
        "target_uri": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        "target_record_blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "target_bundle_merkle_blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "evaluations": {
          "type": "array",
          "minItems": 1,
          "maxItems": 256,
          "items": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/EvaluationMetric"
          }
        },
        "artifact": {
          "type": "object",
          "additionalProperties": false,
          "required": [
            "relative_path",
            "format",
            "byte_length",
            "sha256",
            "blake3",
            "pieces_root",
            "locators"
          ],
          "properties": {
            "relative_path": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/RelativeSafePath"
            },
            "format": {
              "type": "string",
              "enum": [
                "json",
                "jsonl"
              ]
            },
            "byte_length": {
              "type": "integer",
              "minimum": 1,
              "maximum": 9007199254740991
            },
            "sha256": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
            },
            "blake3": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
            },
            "pieces_root": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
            },
            "locators": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
            }
          }
        },
        "hardware_attestation": {
          "type": "object",
          "additionalProperties": false,
          "required": [
            "accelerator",
            "precision",
            "wall_time_sec"
          ],
          "properties": {
            "accelerator": {
              "type": "string",
              "minLength": 1,
              "maxLength": 128
            },
            "precision": {
              "type": "string",
              "enum": [
                "bf16",
                "fp16",
                "fp32",
                "q4_0",
                "q8_0"
              ]
            },
            "wall_time_sec": {
              "type": "number",
              "exclusiveMinimum": 0
            }
          }
        }
      }
    },
    {
      "title": "ContributionRecord: mirror_receipt",
      "type": "object",
      "additionalProperties": false,
      "required": [
        "schema_version",
        "timestamp_id",
        "author_pubkey",
        "project_slug",
        "project_uri",
        "experiment_id",
        "experiment_uri",
        "created_at",
        "step_bucket",
        "target_step",
        "kind",
        "license_spdx",
        "signature",
        "target_uri",
        "target_record_blake3",
        "target_bundle_merkle_blake3",
        "mirror_operator",
        "served_locators",
        "total_bytes_hosted",
        "bep52_challenge_proof"
      ],
      "properties": {
        "schema_version": {
          "const": "common-knowledge.contribution.v1"
        },
        "timestamp_id": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/TimestampId"
        },
        "author_pubkey": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
        },
        "project_slug": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
        },
        "project_uri": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        "experiment_id": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/TimestampId"
        },
        "experiment_uri": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        "created_at": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
        },
        "step_bucket": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/StepBucket"
        },
        "target_step": {
          "type": "integer",
          "minimum": 0,
          "maximum": 999999999999
        },
        "license_spdx": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/FirstPartyCodeAndWeightsSpdx"
        },
        "ext": {
          "type": "object"
        },
        "signature": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/SignatureEnvelope"
        },
        "kind": {
          "const": "mirror_receipt"
        },
        "target_uri": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        "target_record_blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "target_bundle_merkle_blake3": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        "mirror_operator": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
        },
        "served_locators": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
        },
        "total_bytes_hosted": {
          "type": "integer",
          "minimum": 1,
          "maximum": 9007199254740991
        },
        "bep52_challenge_proof": {
          "type": "object",
          "additionalProperties": false,
          "required": [
            "challenger_pubkey",
            "challenge_nonce",
            "target_record_blake3",
            "endpoint_uri",
            "issued_at",
            "expires_at",
            "challenger_signature",
            "challenged_file_path",
            "block_index",
            "block_byte_length",
            "block_sha256",
            "block_blake3",
            "merkle_audit_path",
            "verified_at"
          ],
          "properties": {
            "challenger_pubkey": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
            },
            "challenge_nonce": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
            },
            "target_record_blake3": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
            },
            "endpoint_uri": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/HttpsUrl"
            },
            "issued_at": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
            },
            "expires_at": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
            },
            "challenger_signature": {
              "type": "object",
              "additionalProperties": false,
              "required": [
                "alg",
                "signer",
                "canonicalization",
                "sig"
              ],
              "properties": {
                "alg": {
                  "const": "Ed25519"
                },
                "signer": {
                  "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
                },
                "canonicalization": {
                  "const": "JCS-RFC8785"
                },
                "sig": {
                  "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalEd25519Sig"
                }
              }
            },
            "challenged_file_path": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/RelativeSafePath"
            },
            "block_index": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
            },
            "block_byte_length": {
              "type": "integer",
              "minimum": 1,
              "maximum": 16384
            },
            "block_sha256": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
            },
            "block_blake3": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
            },
            "merkle_audit_path": {
              "type": "array",
              "maxItems": 64,
              "items": {
                "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
              }
            },
            "verified_at": {
              "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
            }
          }
        }
      }
    }
  ]
}
```

### 5.7 `ReproductionAttestation` (`common-knowledge.attestation.v1`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.attestation.v1.schema.json",
  "title": "Common Knowledge ReproductionAttestation v1",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "timestamp_id",
    "day_bucket",
    "author_pubkey",
    "created_at",
    "project_slug",
    "project_uri",
    "target_uri",
    "target_record_blake3",
    "target_bundle_merkle_blake3",
    "verdict",
    "failure_reasons",
    "checks",
    "signature"
  ],
  "properties": {
    "schema_version": {
      "const": "common-knowledge.attestation.v1"
    },
    "timestamp_id": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/TimestampId"
    },
    "day_bucket": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/DayBucket"
    },
    "author_pubkey": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
    },
    "created_at": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
    },
    "project_slug": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
    },
    "project_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "target_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "target_record_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "target_bundle_merkle_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "verdict": {
      "type": "string",
      "enum": [
        "pass",
        "warn",
        "hard_fail"
      ]
    },
    "failure_reasons": {
      "type": "array",
      "uniqueItems": true,
      "items": {
        "type": "string",
        "enum": [
          "license_violation",
          "sbom_violation",
          "pickle_detected",
          "hash_mismatch",
          "missing_state_role",
          "locator_unavailable",
          "loss_divergence",
          "equivocation_detected",
          "unauthorized_publisher",
          "schema_invalid"
        ]
      }
    },
    "checks": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "publisher_authorized",
        "spdx_transitive_clean",
        "sbom_verified",
        "zero_pickle_verified",
        "bundle_hashes_verified",
        "state_roles_complete",
        "locators_verified",
        "continuation_test"
      ],
      "properties": {
        "publisher_authorized": {
          "type": "boolean"
        },
        "spdx_transitive_clean": {
          "type": "boolean"
        },
        "sbom_verified": {
          "type": "boolean"
        },
        "zero_pickle_verified": {
          "type": "boolean"
        },
        "bundle_hashes_verified": {
          "type": "boolean"
        },
        "state_roles_complete": {
          "type": "boolean"
        },
        "locators_verified": {
          "type": "array",
          "minItems": 1,
          "items": {
            "type": "object",
            "additionalProperties": false,
            "required": [
              "scheme",
              "reachable",
              "bytes_verified"
            ],
            "properties": {
              "scheme": {
                "type": "string",
                "enum": [
                  "btih-v2",
                  "https"
                ]
              },
              "reachable": {
                "type": "boolean"
              },
              "observed_peer_count": {
                "type": "integer",
                "minimum": 0,
                "maximum": 100000
              },
              "observed_mirror_count": {
                "type": "integer",
                "minimum": 0,
                "maximum": 1000
              },
              "bytes_verified": {
                "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
              }
            }
          }
        },
        "continuation_test": {
          "type": "object",
          "additionalProperties": false,
          "required": [
            "executed",
            "test_profile",
            "hardware_parity_profile",
            "resumed_steps",
            "reported_loss",
            "reproduced_loss",
            "step1_rel_loss_delta",
            "step1_abs_loss_delta",
            "mean_rel_loss_delta",
            "mean_abs_loss_delta",
            "max_rel_loss_delta",
            "max_abs_loss_delta",
            "passed",
            "hardware_profile"
          ],
          "properties": {
            "executed": {
              "type": "boolean"
            },
            "test_profile": {
              "type": "string",
              "enum": [
                "smoke",
                "launch_gate"
              ]
            },
            "hardware_parity_profile": {
              "type": "string",
              "enum": [
                "same_arch_deterministic",
                "heterogeneous_accel"
              ]
            },
            "resumed_steps": {
              "type": "integer",
              "minimum": 0,
              "maximum": 1000000
            },
            "reported_loss": {
              "type": "number",
              "minimum": 0
            },
            "reproduced_loss": {
              "type": "number",
              "minimum": 0
            },
            "step1_rel_loss_delta": {
              "type": "number",
              "minimum": 0
            },
            "step1_abs_loss_delta": {
              "type": "number",
              "minimum": 0
            },
            "mean_rel_loss_delta": {
              "type": "number",
              "minimum": 0
            },
            "mean_abs_loss_delta": {
              "type": "number",
              "minimum": 0
            },
            "max_rel_loss_delta": {
              "type": "number",
              "minimum": 0
            },
            "max_abs_loss_delta": {
              "type": "number",
              "minimum": 0
            },
            "passed": {
              "type": "boolean"
            },
            "hardware_profile": {
              "type": "string",
              "minLength": 1,
              "maxLength": 128
            }
          },
          "allOf": [
            {
              "if": {
                "properties": {
                  "executed": {
                    "const": true
                  },
                  "test_profile": {
                    "const": "launch_gate"
                  }
                },
                "required": [
                  "executed",
                  "test_profile"
                ]
              },
              "then": {
                "properties": {
                  "resumed_steps": {
                    "minimum": 20
                  }
                }
              }
            },
            {
              "if": {
                "properties": {
                  "passed": {
                    "const": true
                  },
                  "hardware_parity_profile": {
                    "const": "same_arch_deterministic"
                  }
                },
                "required": [
                  "passed",
                  "hardware_parity_profile"
                ]
              },
              "then": {
                "properties": {
                  "step1_rel_loss_delta": {
                    "maximum": 0.00001
                  },
                  "step1_abs_loss_delta": {
                    "maximum": 0.00005
                  },
                  "mean_rel_loss_delta": {
                    "maximum": 0.0001
                  },
                  "mean_abs_loss_delta": {
                    "maximum": 0.0005
                  },
                  "max_rel_loss_delta": {
                    "maximum": 0.0005
                  },
                  "max_abs_loss_delta": {
                    "maximum": 0.002
                  }
                }
              }
            },
            {
              "if": {
                "properties": {
                  "passed": {
                    "const": true
                  },
                  "hardware_parity_profile": {
                    "const": "heterogeneous_accel"
                  }
                },
                "required": [
                  "passed",
                  "hardware_parity_profile"
                ]
              },
              "then": {
                "properties": {
                  "step1_rel_loss_delta": {
                    "maximum": 0.002
                  },
                  "step1_abs_loss_delta": {
                    "maximum": 0.01
                  },
                  "mean_rel_loss_delta": {
                    "maximum": 0.005
                  },
                  "mean_abs_loss_delta": {
                    "maximum": 0.02
                  },
                  "max_rel_loss_delta": {
                    "maximum": 0.01
                  },
                  "max_abs_loss_delta": {
                    "maximum": 0.04
                  }
                }
              }
            }
          ]
        }
      }
    },
    "ext": {
      "type": "object"
    },
    "signature": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SignatureEnvelope"
    }
  },
  "allOf": [
    {
      "if": {
        "properties": {
          "verdict": {
            "const": "pass"
          }
        },
        "required": [
          "verdict"
        ]
      },
      "then": {
        "properties": {
          "failure_reasons": {
            "maxItems": 0
          },
          "checks": {
            "properties": {
              "publisher_authorized": {
                "const": true
              },
              "spdx_transitive_clean": {
                "const": true
              },
              "sbom_verified": {
                "const": true
              },
              "zero_pickle_verified": {
                "const": true
              },
              "bundle_hashes_verified": {
                "const": true
              },
              "state_roles_complete": {
                "const": true
              },
              "locators_verified": {
                "allOf": [
                  {
                    "contains": {
                      "type": "object",
                      "required": [
                        "scheme",
                        "reachable",
                        "bytes_verified"
                      ],
                      "properties": {
                        "scheme": {
                          "const": "btih-v2"
                        },
                        "reachable": {
                          "const": true
                        },
                        "bytes_verified": {
                          "minimum": 1
                        }
                      }
                    }
                  },
                  {
                    "contains": {
                      "type": "object",
                      "required": [
                        "scheme",
                        "reachable",
                        "bytes_verified"
                      ],
                      "properties": {
                        "scheme": {
                          "const": "https"
                        },
                        "reachable": {
                          "const": true
                        },
                        "bytes_verified": {
                          "minimum": 1
                        }
                      }
                    }
                  }
                ]
              },
              "continuation_test": {
                "properties": {
                  "executed": {
                    "const": true
                  },
                  "passed": {
                    "const": true
                  },
                  "resumed_steps": {
                    "minimum": 1
                  }
                }
              }
            }
          }
        }
      }
    },
    {
      "if": {
        "properties": {
          "verdict": {
            "enum": [
              "warn",
              "hard_fail"
            ]
          }
        },
        "required": [
          "verdict"
        ]
      },
      "then": {
        "properties": {
          "failure_reasons": {
            "minItems": 1
          }
        }
      }
    }
  ]
}
```

### 5.8 `ReleaseRecord` (`common-knowledge.release.v1`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.release.v1.schema.json",
  "title": "Common Knowledge ReleaseRecord v1",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "release_id",
    "semver",
    "project_slug",
    "project_uri",
    "project_record_blake3",
    "author_pubkey",
    "created_at",
    "release_kind",
    "license_spdx",
    "code_commit_sha",
    "sbom_blake3",
    "supporting_attestations",
    "evaluations",
    "bundle_merkle_blake3",
    "bundle_locators",
    "artifacts",
    "signature"
  ],
  "properties": {
    "schema_version": {
      "const": "common-knowledge.release.v1"
    },
    "release_id": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
    },
    "semver": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SemVer2"
    },
    "project_slug": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
    },
    "project_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "project_record_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "experiment_uri": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        {
          "type": "null"
        }
      ]
    },
    "experiment_record_blake3": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        {
          "type": "null"
        }
      ]
    },
    "source_checkpoint_uri": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        {
          "type": "null"
        }
      ]
    },
    "source_checkpoint_blake3": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        {
          "type": "null"
        }
      ]
    },
    "source_bundle_merkle_blake3": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        {
          "type": "null"
        }
      ]
    },
    "dataset_manifest_blake3": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        {
          "type": "null"
        }
      ]
    },
    "parent_release_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "parent_release_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "parent_artifact_sha256": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "author_pubkey": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
    },
    "publisher_delegation": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PublisherDelegation"
    },
    "created_at": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
    },
    "release_kind": {
      "type": "string",
      "enum": [
        "base_model",
        "fine_tuned_model",
        "lora_adapter",
        "quantized_gguf",
        "dataset_release",
        "documentation_bundle"
      ]
    },
    "license_spdx": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/FirstPartyCodeAndWeightsSpdx"
    },
    "code_commit_sha": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommitSha40"
    },
    "sbom_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "supporting_attestations": {
      "type": "array",
      "maxItems": 128,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "attestation_uri",
          "attestation_record_blake3",
          "verifier_pubkey"
        ],
        "properties": {
          "attestation_uri": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
          },
          "attestation_record_blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "verifier_pubkey": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
          }
        }
      }
    },
    "evaluations": {
      "type": "array",
      "maxItems": 256,
      "items": {
        "$ref": "common-knowledge.common.v1.schema.json#/$defs/EvaluationMetric"
      }
    },
    "bundle_merkle_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "bundle_locators": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
    },
    "artifacts": {
      "type": "array",
      "minItems": 3,
      "maxItems": 1024,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "role",
          "relative_path",
          "format",
          "byte_length",
          "sha256",
          "blake3",
          "pieces_root",
          "license_spdx"
        ],
        "properties": {
          "role": {
            "type": "string",
            "enum": [
              "model_weights",
              "lora_adapter",
              "quantized_weights",
              "tokenizer",
              "config",
              "model_card",
              "eval_bundle",
              "documentation_bundle",
              "retrieval_index",
              "source_file",
              "sbom_cyclonedx",
              "license_text",
              "attribution_notice",
              "records_bundle",
              "selection_report"
            ]
          },
          "relative_path": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/RelativeSafePath"
          },
          "format": {
            "type": "string",
            "enum": [
              "safetensors",
              "gguf",
              "json",
              "jsonl",
              "parquet",
              "tok16",
              "utf8"
            ]
          },
          "quantization": {
            "type": "string",
            "minLength": 1,
            "maxLength": 32
          },
          "byte_length": {
            "type": "integer",
            "minimum": 1,
            "maximum": 9007199254740991
          },
          "sha256": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "pieces_root": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "license_spdx": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/DatasetAndBaseWeightsSpdx"
          },
          "locators": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
          }
        }
      },
      "allOf": [
        {
          "contains": {
            "type": "object",
            "required": [
              "role"
            ],
            "properties": {
              "role": {
                "const": "license_text"
              }
            }
          }
        },
        {
          "contains": {
            "type": "object",
            "required": [
              "role"
            ],
            "properties": {
              "role": {
                "const": "attribution_notice"
              }
            }
          }
        },
        {
          "contains": {
            "type": "object",
            "required": [
              "role"
            ],
            "properties": {
              "role": {
                "const": "sbom_cyclonedx"
              }
            }
          }
        }
      ]
    },
    "sponsorship": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PaykitSponsorshipConfig"
    },
    "ext": {
      "type": "object"
    },
    "signature": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SignatureEnvelope"
    }
  },
  "dependentRequired": {
    "parent_release_uri": [
      "parent_release_blake3",
      "parent_artifact_sha256"
    ],
    "parent_release_blake3": [
      "parent_release_uri",
      "parent_artifact_sha256"
    ],
    "parent_artifact_sha256": [
      "parent_release_uri",
      "parent_release_blake3"
    ]
  },
  "allOf": [
    {
      "if": {
        "properties": {
          "release_kind": {
            "enum": [
              "base_model",
              "fine_tuned_model",
              "lora_adapter",
              "quantized_gguf"
            ]
          }
        },
        "required": [
          "release_kind"
        ]
      },
      "then": {
        "required": [
          "experiment_uri",
          "experiment_record_blake3",
          "source_checkpoint_uri",
          "source_checkpoint_blake3",
          "source_bundle_merkle_blake3",
          "dataset_manifest_blake3"
        ],
        "properties": {
          "experiment_uri": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
          },
          "experiment_record_blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "source_checkpoint_uri": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
          },
          "source_checkpoint_blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "source_bundle_merkle_blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "dataset_manifest_blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          }
        }
      }
    },
    {
      "if": {
        "properties": {
          "release_kind": {
            "const": "documentation_bundle"
          }
        },
        "required": [
          "release_kind"
        ]
      },
      "then": {
        "properties": {
          "artifacts": {
            "allOf": [
              {
                "contains": {
                  "type": "object",
                  "required": [
                    "role"
                  ],
                  "properties": {
                    "role": {
                      "const": "documentation_bundle"
                    }
                  }
                }
              },
              {
                "contains": {
                  "type": "object",
                  "required": [
                    "role"
                  ],
                  "properties": {
                    "role": {
                      "const": "eval_bundle"
                    }
                  }
                }
              }
            ]
          }
        }
      }
    }
  ]
}
```

### 5.9 `ForkRecord` (`common-knowledge.fork.v1`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.fork.v1.schema.json",
  "title": "Common Knowledge ForkRecord v1",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "timestamp_id",
    "created_at",
    "author_pubkey",
    "parent_project_slug",
    "parent_project_uri",
    "parent_project_blake3",
    "parent_experiment_uri",
    "parent_experiment_blake3",
    "parent_checkpoint_uri",
    "parent_checkpoint_blake3",
    "parent_bundle_merkle_blake3",
    "parent_global_step",
    "fork_lineage",
    "new_project_uri",
    "new_project_blake3",
    "new_experiment_uri",
    "new_experiment_blake3",
    "new_checkpoint_uri",
    "new_checkpoint_blake3",
    "reason_code",
    "rationale",
    "inherited_checkpoint_locators",
    "license_spdx",
    "signature"
  ],
  "properties": {
    "schema_version": {
      "const": "common-knowledge.fork.v1"
    },
    "timestamp_id": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/TimestampId"
    },
    "created_at": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
    },
    "author_pubkey": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
    },
    "parent_project_slug": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
    },
    "parent_project_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "parent_project_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "parent_experiment_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "parent_experiment_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "parent_checkpoint_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "parent_checkpoint_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "parent_bundle_merkle_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "parent_global_step": {
      "type": "integer",
      "minimum": 0,
      "maximum": 999999999999
    },
    "fork_lineage": {
      "type": "array",
      "maxItems": 64,
      "uniqueItems": true,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "fork_uri",
          "fork_record_blake3"
        ],
        "properties": {
          "fork_uri": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
          },
          "fork_record_blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          }
        }
      }
    },
    "new_project_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "new_project_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "new_experiment_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "new_experiment_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "new_checkpoint_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "new_checkpoint_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "reason_code": {
      "type": "string",
      "enum": [
        "coordinator_stalled",
        "license_violation",
        "pickle_violation",
        "equivocation",
        "governance_disagreement",
        "hyperparameter_branch",
        "infrastructure_outage",
        "credible_exit_drill"
      ]
    },
    "rationale": {
      "type": "string",
      "minLength": 1,
      "maxLength": 2048
    },
    "inherited_checkpoint_locators": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalLocatorSet"
    },
    "license_spdx": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/FirstPartyCodeAndWeightsSpdx"
    },
    "sponsorship": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PaykitSponsorshipConfig"
    },
    "ext": {
      "type": "object"
    },
    "signature": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SignatureEnvelope"
    }
  }
}
```

### 5.10 `MetadataTorrentDescriptor` (`common-knowledge.metadata-torrent.v1`)

**Normative Signing Preimage, Pre-Network Verification, and HTTPS Records URL Rule:**
- **Exact Signing Preimage:** `b"common-knowledge-metadata-torrent-v1\x00" || utf8(JCS(descriptor_without_publisher_signature))`, where `descriptor_without_publisher_signature` is the parsed JSON object with only the top-level `"publisher_signature"` property removed and serialized via RFC 8785 JCS. `publisher_signature.sig` is an 86-character canonical unpadded Base64url encoding (`CanonicalEd25519Sig`, 86th char in `[AEIMQUYcgkosw048]`) of the 64 raw Ed25519 signature bytes.
- **Mandatory Pre-Network Verification:** Before dialing `btih_v2`, fetching `.torrent` metainfo, or requesting any URL in `https_records_base_urls`, verifiers MUST: (1) validate strict duplicate-key-rejecting I-JSON against this schema and assert `publisher_signature.signer == publisher_pubkey`, `project_dht_topic_hex == SHA-256(b"common-knowledge-project-dht-v1\x00" || utf8(project_uri))[0..20].hex()`, and strictly ascending unique `records[].canonical_storage_path`, (2) verify `publisher_pubkey` is authorized for `project_uri` under Section 2.3 (matching `ProjectRecord.author_pubkey`, `ExperimentRecord.coordinator_pubkey`, or a valid non-expired `PublisherDelegation` delegate; untrusted third-party publishers are rejected), and (3) verify `publisher_signature.sig` against `publisher_pubkey` using strict RFC 8032 Ed25519 (`verify_strict`). Drop invalid or unauthorized descriptors immediately without touching the network and never trigger `P_hard_violation`.
- **Deterministic HTTPS Records URL Concatenation:** For each `base_url` in `https_records_base_urls` (for example `https://mirror-a.example.org/ck/records/`) and each entry `r` in `records[]` (whose `canonical_storage_path` begins with `/pub/common-knowledge/v1/...`), strip any trailing `/` from `base_url` to obtain `base_no_slash` and concatenate `base_no_slash + r.canonical_storage_path` (equivalently `base_no_slash + "/" + strip_leading_slash(r.canonical_storage_path)`). The signed descriptor itself is served at `base_no_slash + "/" + torrent_name + ".descriptor.json"`, and optional BEP 52 `.torrent` metainfo at `base_no_slash + "/" + torrent_name + ".torrent"`.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.metadata-torrent.v1.schema.json",
  "title": "Common Knowledge MetadataTorrentDescriptor v1",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "project_slug",
    "project_uri",
    "project_dht_topic_hex",
    "publisher_pubkey",
    "created_at",
    "btih_v2",
    "torrent_name",
    "piece_length",
    "https_records_base_urls",
    "records",
    "publisher_signature"
  ],
  "properties": {
    "schema_version": {
      "const": "common-knowledge.metadata-torrent.v1"
    },
    "project_slug": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
    },
    "project_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "project_dht_topic_hex": {
      "type": "string",
      "pattern": "^[0-9a-f]{40}$"
    },
    "publisher_pubkey": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
    },
    "created_at": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
    },
    "btih_v2": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "torrent_name": {
      "type": "string",
      "minLength": 1,
      "maxLength": 128,
      "pattern": "^(?!\\.{1,2}$)[A-Za-z0-9._-]+$"
    },
    "piece_length": {
      "const": 16384
    },
    "https_records_base_urls": {
      "type": "array",
      "minItems": 1,
      "maxItems": 16,
      "items": {
        "$ref": "common-knowledge.common.v1.schema.json#/$defs/HttpsUrl"
      }
    },
    "records": {
      "type": "array",
      "minItems": 1,
      "maxItems": 4096,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "canonical_storage_path",
          "author_pubkey",
          "byte_length",
          "sha256",
          "blake3",
          "pieces_root"
        ],
        "properties": {
          "canonical_storage_path": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalStoragePath"
          },
          "author_pubkey": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
          },
          "byte_length": {
            "type": "integer",
            "minimum": 1,
            "maximum": 524288
          },
          "sha256": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "blake3": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          },
          "pieces_root": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
          }
        }
      }
    },
    "publisher_signature": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "alg",
        "signer",
        "canonicalization",
        "sig"
      ],
      "properties": {
        "alg": {
          "const": "Ed25519"
        },
        "signer": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
        },
        "canonicalization": {
          "const": "JCS-RFC8785"
        },
        "sig": {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CanonicalEd25519Sig"
        }
      }
    }
  }
}
```

### 5.11 Private Payload: `PrivateNodePolicy` (`common-knowledge.priv.node_policy.v1`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.priv.node_policy.v1.schema.json",
  "title": "Common Knowledge PrivateNodePolicy v1",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "device_id",
    "updated_at",
    "state_seq",
    "min_mirrors_k_floor",
    "min_wot_attestations_m_floor",
    "max_verifier_hops",
    "exclude_self_attestation",
    "auto_fork_mode",
    "auto_fork_quorum_score",
    "max_upload_kbps",
    "allow_seeding",
    "allow_private_ip_mirrors"
  ],
  "properties": {
    "schema_version": {
      "const": "common-knowledge.priv.node_policy.v1"
    },
    "device_id": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/DeviceId"
    },
    "updated_at": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
    },
    "state_seq": {
      "type": "integer",
      "minimum": 1,
      "maximum": 9007199254740991
    },
    "min_mirrors_k_floor": {
      "type": "integer",
      "minimum": 1,
      "maximum": 32
    },
    "min_wot_attestations_m_floor": {
      "type": "integer",
      "minimum": 1,
      "maximum": 32
    },
    "max_verifier_hops": {
      "type": "integer",
      "minimum": 1,
      "maximum": 2
    },
    "exclude_self_attestation": {
      "type": "boolean"
    },
    "auto_fork_mode": {
      "type": "string",
      "enum": [
        "manual_only",
        "auto_follow_quorum"
      ]
    },
    "auto_fork_quorum_score": {
      "type": "integer",
      "minimum": 2,
      "maximum": 100
    },
    "max_upload_kbps": {
      "type": "integer",
      "minimum": 0,
      "maximum": 100000000
    },
    "allow_seeding": {
      "type": "boolean"
    },
    "allow_private_ip_mirrors": {
      "type": "boolean"
    },
    "trusted_seed_pubkeys": {
      "type": "array",
      "maxItems": 256,
      "uniqueItems": true,
      "items": {
        "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
      }
    },
    "local_excluded_pubkeys": {
      "type": "array",
      "maxItems": 1024,
      "uniqueItems": true,
      "items": {
        "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
      }
    }
  }
}
```

### 5.12 Private Payload: `PrivateSponsorAllowances` (`common-knowledge.priv.sponsor_allowances.v1`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.priv.sponsor_allowances.v1.schema.json",
  "title": "Common Knowledge PrivateSponsorAllowances v1",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "device_id",
    "updated_at",
    "state_seq",
    "allowances"
  ],
  "properties": {
    "schema_version": {
      "const": "common-knowledge.priv.sponsor_allowances.v1"
    },
    "device_id": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/DeviceId"
    },
    "updated_at": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
    },
    "state_seq": {
      "type": "integer",
      "minimum": 1,
      "maximum": 9007199254740991
    },
    "allowances": {
      "type": "array",
      "maxItems": 128,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "allowance_id",
          "project_uri",
          "experiment_uri",
          "bound_payee_pubkey",
          "bound_network_mode",
          "bound_asset",
          "max_per_payment_sats",
          "max_total_sats_per_period",
          "max_executions_per_period",
          "period",
          "lifetime_sats_cap",
          "allowance_expires_at",
          "pause_on_non_healthy",
          "allowance_end_after_pause_sec"
        ],
        "properties": {
          "allowance_id": {
            "type": "string",
            "pattern": "^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
          },
          "project_uri": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
          },
          "experiment_uri": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
          },
          "bound_payee_pubkey": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/PubkyId"
          },
          "bound_network_mode": {
            "type": "string",
            "enum": [
              "regtest",
              "signet",
              "testnet",
              "mainnet"
            ]
          },
          "bound_asset": {
            "const": "btc"
          },
          "max_per_payment_sats": {
            "type": "integer",
            "minimum": 1,
            "maximum": 9007199254740991
          },
          "max_total_sats_per_period": {
            "type": "integer",
            "minimum": 1,
            "maximum": 9007199254740991
          },
          "max_executions_per_period": {
            "type": "integer",
            "minimum": 1,
            "maximum": 1000
          },
          "period": {
            "type": "string",
            "enum": [
              "daily",
              "weekly",
              "monthly"
            ]
          },
          "lifetime_sats_cap": {
            "type": "integer",
            "minimum": 1,
            "maximum": 9007199254740991
          },
          "allowance_expires_at": {
            "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
          },
          "pause_on_non_healthy": {
            "const": true
          },
          "allowance_end_after_pause_sec": {
            "type": "integer",
            "minimum": 60,
            "maximum": 2592000
          }
        }
      }
    }
  }
}
```

### 5.13 Private Payload: `PrivateFsmState` (`common-knowledge.priv.fsm_state.v1`)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://common-knowledge.pubky.org/schemas/v1/common-knowledge.priv.fsm_state.v1.schema.json",
  "title": "Common Knowledge PrivateFsmState v1",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema_version",
    "device_id",
    "project_slug",
    "project_uri",
    "experiment_uri",
    "state_seq",
    "prev_state_blake3",
    "updated_at",
    "fsm_state",
    "hard_violation_locked",
    "local_connectivity",
    "local_checkpoint_seq",
    "local_step",
    "last_verified_checkpoint_uri",
    "last_verified_checkpoint_blake3",
    "last_verified_bundle_merkle_blake3",
    "warning_deadline_unix_ms",
    "pause_started_unix_ms",
    "allowance_end_deadline_unix_ms",
    "healthy_since_unix_ms",
    "nonce_write_counter"
  ],
  "properties": {
    "schema_version": {
      "const": "common-knowledge.priv.fsm_state.v1"
    },
    "device_id": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/DeviceId"
    },
    "project_slug": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/SlugId"
    },
    "project_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "experiment_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "state_seq": {
      "type": "integer",
      "minimum": 1,
      "maximum": 9007199254740991
    },
    "prev_state_blake3": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        {
          "type": "null"
        }
      ]
    },
    "updated_at": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/UnixMicros"
    },
    "fsm_state": {
      "type": "string",
      "enum": [
        "HEALTHY",
        "WARNING",
        "PAUSED",
        "FORKED"
      ]
    },
    "hard_violation_locked": {
      "type": "boolean"
    },
    "hard_violation_evidence_blake3": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
        },
        {
          "type": "null"
        }
      ]
    },
    "local_connectivity": {
      "type": "string",
      "enum": [
        "ONLINE",
        "OFFLINE"
      ]
    },
    "local_checkpoint_seq": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
    },
    "local_step": {
      "type": "integer",
      "minimum": 0,
      "maximum": 999999999999
    },
    "last_verified_checkpoint_uri": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
    },
    "last_verified_checkpoint_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "last_verified_bundle_merkle_blake3": {
      "$ref": "common-knowledge.common.v1.schema.json#/$defs/Hex64"
    },
    "warning_deadline_unix_ms": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
        },
        {
          "type": "null"
        }
      ]
    },
    "pause_started_unix_ms": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
        },
        {
          "type": "null"
        }
      ]
    },
    "allowance_end_deadline_unix_ms": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
        },
        {
          "type": "null"
        }
      ]
    },
    "healthy_since_unix_ms": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/Uint53"
        },
        {
          "type": "null"
        }
      ]
    },
    "fork_target_uri": {
      "oneOf": [
        {
          "$ref": "common-knowledge.common.v1.schema.json#/$defs/CommonKnowledgeUri"
        },
        {
          "type": "null"
        }
      ]
    },
    "nonce_write_counter": {
      "type": "integer",
      "minimum": 1,
      "maximum": 4294967295
    }
  }
}
```

---

## 6. Canonical Signed Golden Vectors, BEP 52 Vectors, and Adversarial Conformance Vectors

### 6.1 Reproducible TEST-ONLY RFC 8032 Seeds and Paykit `app_signing_pubkey` Derivations (`V1-P3-05`)

**WARNING: TEST-ONLY SEEDS.** Every 32-byte RFC 8032 Ed25519 private seed below exists strictly for cross-language conformance testing (Rust, Python, TypeScript). NEVER use these keys in production. Paykit 26-char `z-base-32` AppIds are derived verbatim as `z32_encode_16(BLAKE3(app_signing_pubkey_32B)[0..16])` from the dedicated Paykit app signing keys below.

| Role | TEST-ONLY 32-Byte RFC 8032 Seed (Hex) | Derived `PubkyId` (`z-base-32`) | Raw Ed25519 `app_signing_pubkey` (Hex) / Derived Paykit `AppId` |
| --- | --- | --- | --- |
| Coordinator | `1111111111111111111111111111111111111111111111111111111111111111` | `4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o` | Paykit AppId `67bga5nc4uyqnhmzopjqwhaiho` (from `coordinator_paykit_app` below) |
| Authorized Delegate | `2222222222222222222222222222222222222222222222222222222222222222` | `wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay` | N/A |
| Volunteer Contributor (and Mirror Challenger) | `3333333333333333333333333333333333333333333333333333333333333333` | `n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y` | N/A |
| Independent Verifier (and Mirror Operator) | `4444444444444444444444444444444444444444444444444444444444444444` | `47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry` | N/A |
| Fork Coordinator | `5555555555555555555555555555555555555555555555555555555555555555` | `a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby` | Paykit AppId `j1jhnkfes7ptm7a1q7om57qath` (from `fork_paykit_app` below) |
| `coordinator_paykit_app` | `6666666666666666666666666666666666666666666666666666666666666666` | `g14p1bbtk5fs5uam7cfn11pzksqjedjm3ps57dnuig3or68dw7dy` | pubkey `34b4d9043156cb6dcf0beb0a2949b7559c940d2bcb6dbe8c53a9b30278e3a746`, AppId `67bga5nc4uyqnhmzopjqwhaiho` |
| `fork_paykit_app` | `7777777777777777777777777777777777777777777777777777777777777777` | `3bj44dac4k5bumijfuzcj9kswjgsjgqiou881jm6ez87orh5cnuo` | pubkey `c853ad0f0cd2b619aea92ceec4fd56a24d6499d584ce79257e45cfd8139b60a7`, AppId `j1jhnkfes7ptm7a1q7om57qath` |

### 6.2 `ProjectRecord`

Canonical URI: `pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json`

```json
{
  "schema_version": "common-knowledge.project.v1",
  "project_slug": "olmicro-150m-diloco",
  "name": "Olmicro 150M DiLoCo Open Run",
  "description": "100 percent permissive open-source 149,059,584-parameter language model trained with SparseLoCo and self-contained credible-exit checkpoints.",
  "created_at": 1797768000000000,
  "updated_at": 1797768000000000,
  "author_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
  "code_repository": {
    "url": "https://github.com/BitcoinErrorLog/common-knowledge",
    "commit_sha": "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c",
    "first_party_license_spdx": "Apache-2.0"
  },
  "license_policy": {
    "first_party_code_and_weights_spdx": "Apache-2.0",
    "third_party_code_spdx": [
      "Apache-2.0",
      "MIT",
      "BSD-2-Clause",
      "BSD-3-Clause",
      "ISC",
      "0BSD",
      "Zlib",
      "Unicode-3.0",
      "BSL-1.0",
      "PostgreSQL",
      "PSF-2.0",
      "curl"
    ],
    "dataset_and_base_weights_spdx": [
      "Apache-2.0",
      "MIT",
      "BSD-2-Clause",
      "BSD-3-Clause",
      "0BSD",
      "Unlicense",
      "CC0-1.0",
      "PDM-1.0",
      "CC-BY-3.0",
      "CC-BY-4.0",
      "ODC-By-1.0",
      "CDLA-Permissive-2.0"
    ],
    "allow_non_commercial": false,
    "allow_pickle": false,
    "ring3_accel_plugin_isolated": true
  },
  "credible_exit_defaults": {
    "checkpoint_cadence_sec": 3600,
    "max_manifest_staleness_sec": 3600,
    "grace_window_sec": 1800,
    "min_independent_mirrors_k": 3,
    "min_wot_attestations_m": 2,
    "hardware_parity_profile": "heterogeneous_accel",
    "max_step1_rel_loss_delta": 0.002,
    "max_step1_abs_loss_delta": 0.01,
    "max_20step_mean_rel_loss_delta": 0.005,
    "max_20step_mean_abs_loss_delta": 0.02,
    "max_20step_max_rel_loss_delta": 0.01,
    "max_20step_max_abs_loss_delta": 0.04
  },
  "sponsorship": {
    "paykit_version": "0.2",
    "payee_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
    "network_profile": "phase_0_staging",
    "network_mode": "regtest",
    "required_app_id": "67bga5nc4uyqnhmzopjqwhaiho",
    "accepted_endpoint_identifiers": [
      "btc-regtest-p2tr",
      "btc-lightning-bolt12",
      "btc-lightning-bolt11"
    ],
    "allowance_policy_hint": {
      "suggested_period": "weekly",
      "suggested_per_payment_amount": {
        "asset": "btc",
        "value": "0.0005"
      },
      "suggested_period_cap_amount": {
        "asset": "btc",
        "value": "0.002"
      },
      "pause_on_non_healthy": true
    }
  },
  "signature": {
    "alg": "Ed25519",
    "signer": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
    "payload_blake3": "4fab1c4caafbb1f89fa0516290839fa174016f935fa38b97ea706c2408bd7784",
    "sig": "LIKri-HXdgY0CWSbaA1BcnLdbufVwVfaxn7OLOgxpMSre1ClEn8IrFw_AdWOVwM-vdIHdNngYWtNaf6ZkfBWAQ"
  }
}
```

### 6.3 `DatasetManifest` (`.tok16` plus `.parquet` plus `public_domain_provenance`)

Canonical URI: `pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/datasets/olmicro-150m-diloco/B0TPH2V3XMW4TXR3NW030MQHT8.json`

```json
{
  "schema_version": "common-knowledge.dataset.v1",
  "dataset_id": "B0TPH2V3XMW4TXR3NW030MQHT8",
  "project_slug": "olmicro-150m-diloco",
  "dataset_urn": "urn:common-knowledge:dataset:4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/olmicro-150m-diloco/B0TPH2V3XMW4TXR3NW030MQHT8",
  "name": "common-knowledge-open-corpus-v1",
  "created_at": 1797768300000000,
  "author_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
  "aggregate_license_spdx": "ODC-By-1.0",
  "allow_non_commercial": false,
  "tokenizer": {
    "name": "ck-bpe-32k-v1",
    "format": "json",
    "vocab_size": 32768,
    "license_spdx": "Apache-2.0",
    "sha256": "69a328db73e05ce1d445cf191a8f30817409ac300028303a21e00789d6c86187",
    "blake3": "b6eee54b7f5f30b201a0c4ad9f84a4fb1439c4e0470de6b121f38406bc1089f8",
    "pieces_root": "02ad989b636ea24884075fab8199ae3a179c71039f53787027cea0b49f84aa73",
    "byte_length": 2184960,
    "locators": [
      {
        "scheme": "btih-v2",
        "infohash_v2": "51fba7c287ba6ac71cf65dedfb8a2a8bb0cc2d205ef6b83ff3b07172e653e727",
        "torrent_name": "ck-bpe-32k-v1.json",
        "piece_length": 262144,
        "is_multi_file": false,
        "single_file_pieces_root": "02ad989b636ea24884075fab8199ae3a179c71039f53787027cea0b49f84aa73",
        "magnet_uri": "magnet:?xt=urn:btmh:122051fba7c287ba6ac71cf65dedfb8a2a8bb0cc2d205ef6b83ff3b07172e653e727&dn=ck-bpe-32k-v1.json",
        "web_seeds": [
          "https://mirror-a.example.org/ck/tokenizers/ck-bpe-32k-v1.json"
        ]
      },
      {
        "scheme": "https",
        "url": "https://mirror-a.example.org/ck/tokenizers/ck-bpe-32k-v1.json",
        "supports_range": true,
        "bep19_webseed": true,
        "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
      }
    ]
  },
  "deterministic_order": {
    "permutation_algorithm": "feistel_blake3_v1",
    "permutation_seed": 20261220,
    "packing_mode": "concat_eos",
    "sequence_length": 2048
  },
  "total_shards": 2,
  "total_tokens": 52428800,
  "total_bytes": 186646528,
  "shards_merkle_blake3": "b75f397454989904ec3c20eefba1bc0aca3c86705ed44d8187d1cdcbae3c7e50",
  "selection_provenance": {
    "rule_summary": "Permissive OL9 corpus shards with affirmative per-document provenance; Case C conflicting records quarantined prior to tokenization.",
    "quarantined_conflict_count": 3,
    "review_hours": 4.5,
    "selection_report_sha256": "0b7e40f122b0b83f8bb4095cdaef0f9f388ed7d2cd2b757cc98ffac3e575eccc"
  },
  "selection_report_file": {
    "relative_path": "meta/selection_report.jsonl",
    "format": "jsonl",
    "byte_length": 32768,
    "sha256": "0b7e40f122b0b83f8bb4095cdaef0f9f388ed7d2cd2b757cc98ffac3e575eccc",
    "blake3": "9d23c1c3caf0eb0fa08064c9e6643209b44fd98cd0734f1a8d3f3fbc08063d81",
    "pieces_root": "fb11cb857eba3c48184d0ebf984403184be77254bcf1a5489ab47552dd282393",
    "locators": [
      {
        "scheme": "btih-v2",
        "infohash_v2": "686effb6e3ee95a7a05d1c70ce961d6bf4cb2c8e473df77381a1cea3469b4545",
        "torrent_name": "ck-open-corpus-v1",
        "piece_length": 4194304,
        "is_multi_file": true,
        "magnet_uri": "magnet:?xt=urn:btmh:1220686effb6e3ee95a7a05d1c70ce961d6bf4cb2c8e473df77381a1cea3469b4545&dn=ck-open-corpus-v1",
        "web_seeds": [
          "https://mirror-a.example.org/ck/datasets/"
        ]
      },
      {
        "scheme": "https",
        "url": "https://mirror-a.example.org/ck/datasets/ck-open-corpus-v1/meta/selection_report.jsonl",
        "supports_range": true,
        "bep19_webseed": true,
        "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
      }
    ]
  },
  "attribution_notice_file": {
    "relative_path": "meta/ATTRIBUTIONS.jsonl",
    "format": "jsonl",
    "byte_length": 65536,
    "sha256": "7827410d52f12c3533bba8c86317fbe816ff06ec2f4ffd9b0d3d78341f8ae930",
    "blake3": "0e9b713210231c063fe16e77597717c897bf75f71039af9908583d92aebc7ea6",
    "pieces_root": "c756c80f653888496bfa22988f0b82e193a8a59eff1604eca37b37365847d828"
  },
  "shards": [
    {
      "shard_index": 0,
      "relative_path": "shards/shard-000000.tok16",
      "format": "tok16",
      "byte_length": 52428800,
      "record_count": 12800,
      "token_count": 26214400,
      "sha256": "0c776ee96f2aa28cb00b38ad2c2b48e27e2085e996a89704ab39eca4d8823a49",
      "blake3": "73f1431c6e22ae1dd7886b9c37c2371cb204179a4e2cf25ff398a6459c469644",
      "pieces_root": "6e3d55f63cd8eae7a526c51ca608bb8669f7bca3a6d1080fbdfd45276933ea59",
      "provenance": {
        "source_name": "us-gov-public-domain-corpus",
        "source_url": "https://data.example.org/common-pile-v0.1/us-gov-2026-10",
        "snapshot_identifier": "2026-10-pd-v1",
        "license_spdx": "PDM-1.0",
        "public_domain_provenance": "us_gov_work",
        "filtering_pipeline_commit": "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
        "affirmative_per_doc_verified": true,
        "pii_scrubbed": true
      },
      "locators": [
        {
          "scheme": "btih-v2",
          "infohash_v2": "686effb6e3ee95a7a05d1c70ce961d6bf4cb2c8e473df77381a1cea3469b4545",
          "torrent_name": "ck-open-corpus-v1",
          "piece_length": 4194304,
          "is_multi_file": true,
          "torrent_manifest_uri": "https://mirror-a.example.org/ck/datasets/ck-open-corpus-v1.torrent",
          "torrent_metainfo_sha256": "ddffb48ad826dae10f5e25c19315d1830e2aa82144c902e7aab9843c5fc17ba4",
          "magnet_uri": "magnet:?xt=urn:btmh:1220686effb6e3ee95a7a05d1c70ce961d6bf4cb2c8e473df77381a1cea3469b4545&dn=ck-open-corpus-v1",
          "web_seeds": [
            "https://mirror-a.example.org/ck/datasets/"
          ]
        },
        {
          "scheme": "https",
          "url": "https://mirror-a.example.org/ck/datasets/ck-open-corpus-v1/shards/shard-000000.tok16",
          "supports_range": true,
          "bep19_webseed": true,
          "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
        }
      ]
    },
    {
      "shard_index": 1,
      "relative_path": "shards/shard-000001.parquet",
      "format": "parquet",
      "byte_length": 134217728,
      "record_count": 65536,
      "token_count": 26214400,
      "sha256": "2317a8b11ca4f7436a8608764c02f2ffd72321dd6227c7c3de8a647dec5b81b1",
      "blake3": "80e39a67469d7626d95a4685beedc037aa82986e2cb22923bc31d998443484cc",
      "pieces_root": "6d57e923e6bcbf82cfda761f548e4ea8028f886d57461aef66dcdd6935763e17",
      "provenance": {
        "source_name": "common-pile-ccby-subset",
        "source_url": "https://data.example.org/common-pile-v0.1/ccby-2026-10",
        "snapshot_identifier": "2026-10-ccby-v1",
        "license_spdx": "CC-BY-4.0",
        "attribution_file_path": "meta/ATTRIBUTIONS.jsonl",
        "copyright_notice": "Per-document CC-BY-4.0 attributions recorded in meta/ATTRIBUTIONS.jsonl",
        "filtering_pipeline_commit": "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
        "affirmative_per_doc_verified": true,
        "pii_scrubbed": true
      },
      "locators": [
        {
          "scheme": "btih-v2",
          "infohash_v2": "686effb6e3ee95a7a05d1c70ce961d6bf4cb2c8e473df77381a1cea3469b4545",
          "torrent_name": "ck-open-corpus-v1",
          "piece_length": 4194304,
          "is_multi_file": true,
          "torrent_manifest_uri": "https://mirror-a.example.org/ck/datasets/ck-open-corpus-v1.torrent",
          "torrent_metainfo_sha256": "ddffb48ad826dae10f5e25c19315d1830e2aa82144c902e7aab9843c5fc17ba4",
          "magnet_uri": "magnet:?xt=urn:btmh:1220686effb6e3ee95a7a05d1c70ce961d6bf4cb2c8e473df77381a1cea3469b4545&dn=ck-open-corpus-v1",
          "web_seeds": [
            "https://mirror-a.example.org/ck/datasets/"
          ]
        },
        {
          "scheme": "https",
          "url": "https://mirror-a.example.org/ck/datasets/ck-open-corpus-v1/shards/shard-000001.parquet",
          "supports_range": true,
          "bep19_webseed": true,
          "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
        }
      ]
    }
  ],
  "signature": {
    "alg": "Ed25519",
    "signer": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/datasets/olmicro-150m-diloco/B0TPH2V3XMW4TXR3NW030MQHT8.json",
    "payload_blake3": "73bab4a2b96ef62d087dfc97b5426b910d8e1eb5b46872f0cfd425923428b890",
    "sig": "OsSghb7x98_vQexEmPRQeDn0Mg2p9xHBv2Jh4F4FDovghxMmdhFIJBtszbb01N-edCPLoqc-J58xpFWaT16mAw"
  }
}
```

### 6.4 `ExperimentRecord`

Canonical URI: `pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json`

```json
{
  "schema_version": "common-knowledge.experiment.v1",
  "experiment_id": "003663WYSAB00",
  "project_slug": "olmicro-150m-diloco",
  "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "project_record_blake3": "d06caa2390ad5781a502f9033a313ffd7cde3752a78e6909c0d8469c2d3bbdd5",
  "name": "olmicro-150m-sparseloco-h500",
  "created_at": 1797768600000000,
  "author_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
  "coordinator_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
  "training_mode": "sparseloco",
  "model_architecture": {
    "family": "olmicro-qk-norm",
    "parameter_count": 149059584,
    "vocab_size": 32768,
    "context_length": 2048,
    "max_position_embeddings": 2048,
    "dtype": "bf16",
    "base_model_license_spdx": "Apache-2.0"
  },
  "code_pin": {
    "repository_url": "https://github.com/BitcoinErrorLog/common-knowledge",
    "commit_sha": "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c",
    "first_party_license_spdx": "Apache-2.0",
    "lockfile_blake3": "ca549709a1a7aec697f295a58a96025d9703554f305a84702d5ce39c2f8be979",
    "sbom_format": "cyclonedx-1.6-json",
    "sbom_blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb",
    "source_bundle_locators": [
      {
        "scheme": "btih-v2",
        "infohash_v2": "9c28980d80239cdf6745ec54256f52334c2021f32efd09d145776e740745d633",
        "torrent_name": "ck-source-1f2e3d4c",
        "piece_length": 262144,
        "is_multi_file": true,
        "magnet_uri": "magnet:?xt=urn:btmh:12209c28980d80239cdf6745ec54256f52334c2021f32efd09d145776e740745d633&dn=ck-source-1f2e3d4c",
        "web_seeds": [
          "https://mirror-a.example.org/ck/source/"
        ]
      },
      {
        "scheme": "https",
        "url": "https://mirror-a.example.org/ck/source/ck-source-1f2e3d4c/",
        "supports_range": true,
        "bep19_webseed": true,
        "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
      }
    ]
  },
  "hyperparameters": {
    "inner_optimizer": "adamw",
    "inner_steps_h": 500,
    "outer_optimizer": "nesterov",
    "outer_lr": 0.7,
    "outer_momentum": 0.9,
    "inner_lr": 0.0003,
    "logical_worker_slots": 4,
    "global_batch_tokens": 524288,
    "total_steps": 6000,
    "compression": {
      "scheme": "sparseloco_topk",
      "topk_ratio": 0.03125,
      "error_feedback": true
    }
  },
  "dataset_manifest_ref": {
    "manifest_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/datasets/olmicro-150m-diloco/B0TPH2V3XMW4TXR3NW030MQHT8.json",
    "dataset_urn": "urn:common-knowledge:dataset:4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/olmicro-150m-diloco/B0TPH2V3XMW4TXR3NW030MQHT8",
    "record_blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
    "sha256": "110f92cc6a43da18ba157ee1e63ea82ffe0a930d85c51cf2a53dde981fa7eb24",
    "blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
    "byte_length": 7041,
    "locators": [
      {
        "scheme": "btih-v2",
        "infohash_v2": "17b4272f58313b9fccf9baf703834b9f93b741babde51469378cfb74d13ae8e8",
        "torrent_name": "B0TPH2V3XMW4TXR3NW030MQHT8.json",
        "piece_length": 16384,
        "is_multi_file": false,
        "single_file_pieces_root": "110f92cc6a43da18ba157ee1e63ea82ffe0a930d85c51cf2a53dde981fa7eb24",
        "magnet_uri": "magnet:?xt=urn:btmh:122017b4272f58313b9fccf9baf703834b9f93b741babde51469378cfb74d13ae8e8&dn=B0TPH2V3XMW4TXR3NW030MQHT8.json",
        "web_seeds": [
          "https://mirror-a.example.org/ck/datasets/B0TPH2V3XMW4TXR3NW030MQHT8.json"
        ]
      },
      {
        "scheme": "https",
        "url": "https://mirror-a.example.org/ck/datasets/B0TPH2V3XMW4TXR3NW030MQHT8.json",
        "supports_range": true,
        "bep19_webseed": true,
        "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
      }
    ]
  },
  "credible_exit": {
    "checkpoint_cadence_sec": 3600,
    "max_manifest_staleness_sec": 3600,
    "checkpoint_cadence_steps": 500,
    "grace_window_sec": 1800,
    "min_independent_mirrors_k": 3,
    "min_wot_attestations_m": 2,
    "hardware_parity_profile": "heterogeneous_accel",
    "max_step1_rel_loss_delta": 0.002,
    "max_step1_abs_loss_delta": 0.01,
    "max_20step_mean_rel_loss_delta": 0.005,
    "max_20step_mean_abs_loss_delta": 0.02,
    "max_20step_max_rel_loss_delta": 0.01,
    "max_20step_max_abs_loss_delta": 0.04,
    "required_state_roles": [
      "model_weights",
      "outer_optimizer_state",
      "inner_optimizer_state",
      "error_feedback_residuals",
      "data_stream_cursor",
      "rng_state",
      "source_file",
      "sbom_cyclonedx",
      "license_text",
      "attribution_notice",
      "records_bundle"
    ]
  },
  "license_spdx": "Apache-2.0",
  "signature": {
    "alg": "Ed25519",
    "signer": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
    "payload_blake3": "4d9865ce194c772857f61341543f524eb26f2ab19260857d2d9fac07793c1b3f",
    "sig": "x4dG_mZ90NOOV5TPSazKDZnDQiHNriMmasKVwTG_4y04ImFsbnK4ucYnwors_Elsl0OhXKcgjk3EgyZXGSxfDg"
  }
}
```

### 6.5 Standalone Genesis `CheckpointManifest` (`checkpoint_seq: 0`, `global_step: 0`)

Canonical URI: `pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000000/003663Y2HQE00.json`

*Note on parameter tensor precision:* Published wire/release `safetensors` checkpoints in these golden examples store `BF16` weights (`149,059,584 * 2 B = 298,119,168 B` payload plus JSON header), whereas [`phase-0-harnesses.md`](phase-0-harnesses.md) Section 2.8 records `596,238,336 B` (`149,059,584 * 4 B`) as the in-training `FP32` master parameter tensor footprint.

```json
{
  "schema_version": "common-knowledge.checkpoint.v1",
  "checkpoint_id": "003663Y2HQE00",
  "project_slug": "olmicro-150m-diloco",
  "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "project_record_blake3": "d06caa2390ad5781a502f9033a313ffd7cde3752a78e6909c0d8469c2d3bbdd5",
  "experiment_id": "003663WYSAB00",
  "experiment_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
  "experiment_record_blake3": "aee0fc6253f1b557abc745cf11a4d4ccf4216de3d10993208ef148038ee03961",
  "author_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
  "created_at": 1797769200000000,
  "checkpoint_seq": 0,
  "global_step": 0,
  "step_bucket": "s000000000000",
  "outer_round": 0,
  "tokens_consumed": 0,
  "parent_checkpoint_uri": null,
  "parent_checkpoint_blake3": null,
  "parent_bundle_merkle_blake3": null,
  "included_contributions": [],
  "license_spdx": "Apache-2.0",
  "transitive_license_closure": {
    "first_party_spdx": "Apache-2.0",
    "third_party_code_spdx_set": [
      "Apache-2.0",
      "MIT",
      "BSD-3-Clause",
      "BSL-1.0",
      "PostgreSQL",
      "PSF-2.0",
      "curl"
    ],
    "dataset_and_base_weights_spdx_set": [
      "Apache-2.0",
      "PDM-1.0",
      "CC-BY-4.0",
      "ODC-By-1.0"
    ],
    "sbom_blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb"
  },
  "dataset_manifest_blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
  "code_commit_sha": "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c",
  "metrics": {
    "train_loss": 10.3972,
    "outer_lr": 0.7,
    "inner_lr": 0.0003
  },
  "data_stream_cursor": {
    "schema_version": "1.0.0",
    "dataset_manifest_blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
    "permutation_seed": 20261220,
    "global_step": 0,
    "global_tokens_consumed": 0,
    "global_batch_tokens": 524288,
    "shard_index": 0,
    "byte_offset": 0,
    "worker_slot_cursors": [
      {
        "slot_index": 0,
        "shard_index": 0,
        "token_offset": 0,
        "microbatches_assigned": 16,
        "rng_state_blake3": "e9aec6a7662b333c7d2b8c8562576b539698a78028330ae78e230476edac7e23"
      },
      {
        "slot_index": 1,
        "shard_index": 0,
        "token_offset": 0,
        "microbatches_assigned": 16,
        "rng_state_blake3": "2a357923f1936594d53a054e22f20da6603cdd899896971466dcba988bc52d7c"
      },
      {
        "slot_index": 2,
        "shard_index": 0,
        "token_offset": 0,
        "microbatches_assigned": 16,
        "rng_state_blake3": "ab60f39a3a14a34d5ef9db2057645bed0c0cefd608d5f54278c2d5d1ad30a573"
      },
      {
        "slot_index": 3,
        "shard_index": 0,
        "token_offset": 0,
        "microbatches_assigned": 16,
        "rng_state_blake3": "551bfee1e94137f163d8f92c3d654a2cda76e179667b3cb9a4fa8faa8f024d31"
      }
    ]
  },
  "rng_state_summary": {
    "format": "json",
    "file_path": "state/rng-state-4slots.json",
    "cross_device_deterministic": true,
    "seed_base": 20261220
  },
  "bundle_merkle_blake3": "0e57f02d1cea274df4dde1f7a22fc6d456bf0edb73c5330009356e1dc2ac9697",
  "bundle_locators": [
    {
      "scheme": "btih-v2",
      "infohash_v2": "74a153a674c8a92b95fe6e5245f5f2eb3f21db2db0ca88502a00fe14fe551c28",
      "torrent_name": "olmicro-150m-step-000000000000",
      "piece_length": 16777216,
      "is_multi_file": true,
      "torrent_manifest_uri": "https://mirror-a.example.org/ck/checkpoints/olmicro-150m-step-000000000000.torrent",
      "torrent_metainfo_sha256": "c121569b8cae33fa29adde4c25d2f33550cfd489dd9b7d01f9d03bcc66b9a110",
      "magnet_uri": "magnet:?xt=urn:btmh:122074a153a674c8a92b95fe6e5245f5f2eb3f21db2db0ca88502a00fe14fe551c28&dn=olmicro-150m-step-000000000000",
      "web_seeds": [
        "https://mirror-a.example.org/ck/checkpoints/"
      ]
    },
    {
      "scheme": "https",
      "url": "https://mirror-a.example.org/ck/checkpoints/olmicro-150m-step-000000000000/",
      "supports_range": true,
      "bep19_webseed": true,
      "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
    }
  ],
  "files": [
    {
      "role": "model_weights",
      "relative_path": "model/weights-00001-of-00001.safetensors",
      "format": "safetensors",
      "byte_length": 298119168,
      "sha256": "887b6f6c7f347bad026b571f6da1c3756a88fde51728a2f867ed27c15a1130a5",
      "blake3": "44966b3a6e402c02b213573035d7cde850fc5ec85a640be477f8d66a84663608",
      "pieces_root": "144075f23093556b1c1123577ba6a9da6020822529090c74cc3cb487eaf22ab8",
      "license_spdx": "Apache-2.0",
      "tensor_count": 200
    },
    {
      "role": "outer_optimizer_state",
      "relative_path": "optimizer/outer-nesterov.safetensors",
      "format": "safetensors",
      "byte_length": 596238336,
      "sha256": "87ad8c7a77dc13be5e1b2363b0551e801be823f80c97d852d6021910b90e07dd",
      "blake3": "60c00bf31a5da7628aef1dcb7ad09e55e5c0e6b805587f721bf11d27e8dbef9c",
      "pieces_root": "250d43ae85a922183edc2c390f450bbaf42c13270b3aa0fb35abb647af6463fe",
      "license_spdx": "Apache-2.0",
      "tensor_count": 200
    },
    {
      "role": "inner_optimizer_state",
      "relative_path": "optimizer/inner-adamw-4slots.safetensors",
      "format": "safetensors",
      "byte_length": 4769906688,
      "sha256": "69abd8877224f6736687cfdb60303f12b9deebd16d5b8b4fe090e8681d27f914",
      "blake3": "376c37871a5547791482ea1316727e64d8e8c237ede0879bf2eb0b7b2e08b114",
      "pieces_root": "e98ff8a5697f3eaea0888001f055d51ec17801d19f66c2bd122b5a74323b3684",
      "license_spdx": "Apache-2.0",
      "tensor_count": 800
    },
    {
      "role": "error_feedback_residuals",
      "relative_path": "optimizer/sparseloco-residuals-4slots.safetensors",
      "format": "safetensors",
      "byte_length": 2384461824,
      "sha256": "eb3e8b5042ac4cdaf4154c64438e6b126c19c43651d259494e99cc444863fb3a",
      "blake3": "0d00287bb4e8c90fd999788edaa5604587ff1364a18a96c1342870a4b1cf653d",
      "pieces_root": "9844e248420ac79d711018683c667b8705d9b80e5480aaf5ff42b2d242eea4a3",
      "license_spdx": "Apache-2.0",
      "tensor_count": 508
    },
    {
      "role": "data_stream_cursor",
      "relative_path": "state/data-stream-cursor.json",
      "format": "json",
      "byte_length": 1024,
      "sha256": "25a65656924eb9d82c1a3f1da810505ddb3b795e030338aee415bf7d32793d4e",
      "blake3": "fd424fcd8354abf5c232b532446a57b253301ec7108994ac1ced92d1bfbc8ff7",
      "pieces_root": "905dbde8bbb004ab7a5b6be81d85c832dd331e69832ebe4f75ad8bdc9206837f",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "rng_state",
      "relative_path": "state/rng-state-4slots.json",
      "format": "json",
      "byte_length": 16384,
      "sha256": "73c658948aecd5eded6da578b43b157da63691050f691bf715ec643653e903af",
      "blake3": "0bf9482d6e0163f9372373b3ff11f120e62955f5127af323f7785147d23121bf",
      "pieces_root": "251638b2162edb1db011874bf6991b1e91171b1a47ff44a70baf4cc40484deae",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "source_file",
      "relative_path": "src/ck_diloco/trainer.py",
      "format": "utf8",
      "byte_length": 24576,
      "sha256": "d35b58f5c4962c225b32c411dde0e3056b3d8b80a2aae6ca7c10165e193d6afd",
      "blake3": "bfa3ef072c84ffa012007e37ac1988323e2ecaa8d0514675526f897d63a68dbd",
      "pieces_root": "643cd14400033666a291bf2f10ae71876c19b71b9e813061dd7ffd7f7c7c2b94",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "sbom_cyclonedx",
      "relative_path": "meta/sbom.cdx.json",
      "format": "json",
      "byte_length": 49152,
      "sha256": "0e0072b9bf60c8d6c15c9cf099b8394fa2b2a1ae88952013eff2e356823ba8f6",
      "blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb",
      "pieces_root": "cd34f1ce5a0258c8b1a8d3de1ae0afd04b49cb880858ac45661df7fb8dea81a4",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "license_text",
      "relative_path": "meta/LICENSE",
      "format": "utf8",
      "byte_length": 11357,
      "sha256": "a8dac7c0df65bb8fe0f0fe59fa43968afad0dcfd08e52c0af1f2ed234afbe9e7",
      "blake3": "9b1e5f3e67ec2056812f3769a54fa11127df3e9d2559233379e108b949f4b2c9",
      "pieces_root": "14fc81d4fa95bf05710ba24a4092154651309299e3b6f8de64583de4621852dc",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "attribution_notice",
      "relative_path": "meta/NOTICE",
      "format": "utf8",
      "byte_length": 4096,
      "sha256": "31a3a6bdedbec01ad923e69787bd9c331476fe9e7b8b75b5ad8694d67fddc434",
      "blake3": "b94cf9f71b26769556ab5ab324fc15a46c8024867c2613d3797f1b129238e0cf",
      "pieces_root": "099e546c5a2f781adcd5a73b6f4dec9e82b52c1f231c5c4e66748a98c98b0d4d",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "records_bundle",
      "relative_path": "meta/records_bundle.jsonl",
      "format": "jsonl",
      "byte_length": 14001,
      "sha256": "fa6a1b3446a08130fe067fbb7f0e3bd24ddec62db6086d5b8461bf880d156753",
      "blake3": "08ec840c1d0e79959c369cbba36626a9e4db066b27d47142a6ca1f2bc944fd94",
      "pieces_root": "fa6a1b3446a08130fe067fbb7f0e3bd24ddec62db6086d5b8461bf880d156753",
      "license_spdx": "Apache-2.0"
    }
  ],
  "signature": {
    "alg": "Ed25519",
    "signer": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000000/003663Y2HQE00.json",
    "payload_blake3": "97cb76aa2f70f17a99207ad7a4036ab469e2a64b2f4c57c7f8fbb53cff1ea81d",
    "sig": "QV3dh96V8cqN-9O3PcKv8iJk0hVGlE5dbWf528VqxK6ij8HfDk8CcJ3erUayrhotD88Hf6Qz45N6WlovyB5HBQ"
  }
}
```

### 6.6 `ContributionRecord` Variant A: `gradient_step`

Canonical URI: `pubky://n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y/pub/common-knowledge/v1/contributions/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036642HKBT00.json`

```json
{
  "schema_version": "common-knowledge.contribution.v1",
  "timestamp_id": "0036642HKBT00",
  "author_pubkey": "n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y",
  "project_slug": "olmicro-150m-diloco",
  "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "experiment_id": "003663WYSAB00",
  "experiment_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
  "created_at": 1797771600000000,
  "step_bucket": "s000000000500",
  "target_step": 500,
  "kind": "gradient_step",
  "parent_checkpoint_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000000/003663Y2HQE00.json",
  "parent_checkpoint_blake3": "1f3d2321540985553cf2a624125430264b4abd68f9eafbb93d33e34ae560c8e4",
  "parent_bundle_merkle_blake3": "0e57f02d1cea274df4dde1f7a22fc6d456bf0edb73c5330009356e1dc2ac9697",
  "base_step": 0,
  "worker_slot": 0,
  "inner_steps_completed": 500,
  "tokens_processed": 65536000,
  "local_train_loss": 3.4182,
  "compression": {
    "scheme": "sparseloco_topk",
    "topk_ratio": 0.03125,
    "nonzero_elements": 4658112
  },
  "artifact": {
    "relative_path": "delta-slot0-step-000000000500.safetensors",
    "format": "safetensors",
    "byte_length": 8155136,
    "sha256": "49e82aae89b280a96b9cc82b614e79cd4f9ee2a108fcf5149c9d2047491eead3",
    "blake3": "d332d1f922d5f176d9dcd22ce3dc737f1281756d5873694b830e839c5d7f3367",
    "pieces_root": "5c8334e1b97379c5c1e864d9da342f507fb0e51d670874656f327d8e7615d541",
    "locators": [
      {
        "scheme": "btih-v2",
        "infohash_v2": "28ac05d931b63cbaad821ac3d3ee963d63062f1cd7421d0df53de8c55cbedd50",
        "torrent_name": "delta-slot0-step-000000000500.safetensors",
        "piece_length": 1048576,
        "is_multi_file": false,
        "single_file_pieces_root": "5c8334e1b97379c5c1e864d9da342f507fb0e51d670874656f327d8e7615d541",
        "magnet_uri": "magnet:?xt=urn:btmh:122028ac05d931b63cbaad821ac3d3ee963d63062f1cd7421d0df53de8c55cbedd50&dn=delta-slot0-step-000000000500.safetensors",
        "web_seeds": [
          "https://contrib-mirror.example.org/ck/deltas/delta-slot0-step-000000000500.safetensors"
        ]
      },
      {
        "scheme": "https",
        "url": "https://contrib-mirror.example.org/ck/deltas/delta-slot0-step-000000000500.safetensors",
        "supports_range": true,
        "bep19_webseed": true,
        "mirror_operator": "n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y"
      }
    ]
  },
  "hardware_attestation": {
    "accelerator": "AMD Radeon RX 7900 XTX 24GB",
    "precision": "bf16",
    "wall_time_sec": 2841.6
  },
  "license_spdx": "Apache-2.0",
  "signature": {
    "alg": "Ed25519",
    "signer": "n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/contributions/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036642HKBT00.json",
    "payload_blake3": "bf7af17a1fc4618c087e74827c46c8bfa9465065a4f0521193e534c4704708d7",
    "sig": "VYJ1fZPiRiDNjxRAqvaDar0VNrM4Oksq203rhqhLKIMYY6URodU31046kgC5MHweC8OTDFNEvSSyoNW9PHkbAg"
  }
}
```

### 6.7 Step-500 `CheckpointManifest` (Authorized Delegate, `DataStreamCursor`, Cycle-Free `meta/records_bundle.jsonl`)

Canonical URI: `pubky://wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036643NBRX00.json`

```json
{
  "schema_version": "common-knowledge.checkpoint.v1",
  "checkpoint_id": "0036643NBRX00",
  "project_slug": "olmicro-150m-diloco",
  "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "project_record_blake3": "d06caa2390ad5781a502f9033a313ffd7cde3752a78e6909c0d8469c2d3bbdd5",
  "experiment_id": "003663WYSAB00",
  "experiment_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
  "experiment_record_blake3": "aee0fc6253f1b557abc745cf11a4d4ccf4216de3d10993208ef148038ee03961",
  "author_pubkey": "wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay",
  "publisher_delegation": {
    "schema_version": "common-knowledge.delegation.v1",
    "delegation_id": "003663X1RP380",
    "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
    "project_record_blake3": "d06caa2390ad5781a502f9033a313ffd7cde3752a78e6909c0d8469c2d3bbdd5",
    "experiment_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
    "experiment_record_blake3": "aee0fc6253f1b557abc745cf11a4d4ccf4216de3d10993208ef148038ee03961",
    "coordinator_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
    "delegate_pubkey": "wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay",
    "allowed_roles": [
      "checkpoint",
      "release"
    ],
    "not_before": 1797768600000000,
    "expires_at": 1798373400000000,
    "coordinator_signature": {
      "alg": "Ed25519",
      "signer": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
      "canonicalization": "JCS-RFC8785",
      "sig": "isluEA9_-z_i8Ax9ifAyIp3x06cCtNFPVBTVZs1off2LPdn_FYsaqwZqHj4ixtVg2c8cnVvaS01wunHDdu2lCg"
    }
  },
  "created_at": 1797772200000000,
  "checkpoint_seq": 1,
  "global_step": 500,
  "step_bucket": "s000000000500",
  "outer_round": 1,
  "tokens_consumed": 262144000,
  "parent_checkpoint_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000000/003663Y2HQE00.json",
  "parent_checkpoint_blake3": "1f3d2321540985553cf2a624125430264b4abd68f9eafbb93d33e34ae560c8e4",
  "parent_bundle_merkle_blake3": "0e57f02d1cea274df4dde1f7a22fc6d456bf0edb73c5330009356e1dc2ac9697",
  "included_contributions": [
    {
      "contribution_uri": "pubky://n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y/pub/common-knowledge/v1/contributions/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036642HKBT00.json",
      "contribution_record_blake3": "f97f314c9b790d17623cb04f2a435046d0c45c9938227f3e4a381c6a559a4e82",
      "contributor_pubkey": "n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y",
      "artifact_blake3": "d332d1f922d5f176d9dcd22ce3dc737f1281756d5873694b830e839c5d7f3367"
    }
  ],
  "license_spdx": "Apache-2.0",
  "transitive_license_closure": {
    "first_party_spdx": "Apache-2.0",
    "third_party_code_spdx_set": [
      "Apache-2.0",
      "MIT",
      "BSD-3-Clause",
      "BSL-1.0",
      "PostgreSQL",
      "PSF-2.0",
      "curl"
    ],
    "dataset_and_base_weights_spdx_set": [
      "Apache-2.0",
      "PDM-1.0",
      "CC-BY-4.0",
      "ODC-By-1.0"
    ],
    "sbom_blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb"
  },
  "dataset_manifest_blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
  "code_commit_sha": "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c",
  "metrics": {
    "train_loss": 3.4105,
    "val_loss": 3.4491,
    "grad_norm": 0.912,
    "outer_lr": 0.7,
    "inner_lr": 0.0003
  },
  "data_stream_cursor": {
    "schema_version": "1.0.0",
    "dataset_manifest_blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
    "permutation_seed": 20261220,
    "global_step": 500,
    "global_tokens_consumed": 262144000,
    "global_batch_tokens": 524288,
    "shard_index": 1,
    "byte_offset": 131072000,
    "parent_round_hash": "0e57f02d1cea274df4dde1f7a22fc6d456bf0edb73c5330009356e1dc2ac9697",
    "worker_slot_cursors": [
      {
        "slot_index": 0,
        "shard_index": 1,
        "token_offset": 65536000,
        "microbatches_assigned": 16,
        "rng_state_blake3": "56cb5e703ec9aaa4964a23cec209aeb47571107ff5f64127b402ae898ab745f0"
      },
      {
        "slot_index": 1,
        "shard_index": 1,
        "token_offset": 131072000,
        "microbatches_assigned": 16,
        "rng_state_blake3": "2401eb2eb852369d7f628e2bd59329b34b1b697cc6d1edcdfefe3c9cdb5f7e5b"
      },
      {
        "slot_index": 2,
        "shard_index": 1,
        "token_offset": 196608000,
        "microbatches_assigned": 16,
        "rng_state_blake3": "98f784794e2d026c4e8a1154249f59c95cb5b16ce144c13fb398667d4bbd8990"
      },
      {
        "slot_index": 3,
        "shard_index": 1,
        "token_offset": 262144000,
        "microbatches_assigned": 16,
        "rng_state_blake3": "9fae4e618f50d50d4c69f0524b47d30bd28bc485401d6202a10ab09825c3dc62"
      }
    ]
  },
  "rng_state_summary": {
    "format": "json",
    "file_path": "state/rng-state-4slots.json",
    "cross_device_deterministic": true,
    "seed_base": 20261220
  },
  "bundle_merkle_blake3": "3a539743dbf8dcd9c3907f21482f4bb9b847b9fc63fb8393a373acc1d476c5a6",
  "bundle_locators": [
    {
      "scheme": "btih-v2",
      "infohash_v2": "a60ebe7950e6b58d88070cc07892a219116fc2eb40cd463ef0bc26916d794bbf",
      "torrent_name": "olmicro-150m-step-000000000500",
      "piece_length": 16777216,
      "is_multi_file": true,
      "torrent_manifest_uri": "https://mirror-a.example.org/ck/checkpoints/olmicro-150m-step-000000000500.torrent",
      "torrent_metainfo_sha256": "85563233a47ec4073655076ad359d8f83544fdbd6fb1a53f941cabcc1a6275da",
      "magnet_uri": "magnet:?xt=urn:btmh:1220a60ebe7950e6b58d88070cc07892a219116fc2eb40cd463ef0bc26916d794bbf&dn=olmicro-150m-step-000000000500",
      "web_seeds": [
        "https://mirror-a.example.org/ck/checkpoints/",
        "https://mirror-b.example.net/ck/checkpoints/"
      ]
    },
    {
      "scheme": "https",
      "url": "https://mirror-a.example.org/ck/checkpoints/olmicro-150m-step-000000000500/",
      "supports_range": true,
      "bep19_webseed": true,
      "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
    },
    {
      "scheme": "https",
      "url": "https://mirror-b.example.net/ck/checkpoints/olmicro-150m-step-000000000500/",
      "supports_range": true,
      "bep19_webseed": true,
      "mirror_operator": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry"
    }
  ],
  "files": [
    {
      "role": "model_weights",
      "relative_path": "model/weights-00001-of-00001.safetensors",
      "format": "safetensors",
      "byte_length": 298119168,
      "sha256": "2137d50518e663807d10eef71454ffc144072923e04ee73f1c2d451824a0cf57",
      "blake3": "c7059f97eac469aa2ade4501eb7200b1bde2f1485756424c490b784fed39ed47",
      "pieces_root": "14a2ae1c462e3f18d15db2feae6d4a26caf3e35c29ff7e5457d8ac895b47de8a",
      "license_spdx": "Apache-2.0",
      "tensor_count": 200
    },
    {
      "role": "outer_optimizer_state",
      "relative_path": "optimizer/outer-nesterov.safetensors",
      "format": "safetensors",
      "byte_length": 596238336,
      "sha256": "c70a68d4aa8d8b978559fe2653dd4050b00da68fbe3ea67f1eedb243638eb8e8",
      "blake3": "09a3cf8c5713331ee270472c1664c3377ec7a01dc90c1947f2defaad63421106",
      "pieces_root": "6243212133f3463c277eb99dc3622afd993c36a6e6804a45cf74fb4a4684a1db",
      "license_spdx": "Apache-2.0",
      "tensor_count": 200
    },
    {
      "role": "inner_optimizer_state",
      "relative_path": "optimizer/inner-adamw-4slots.safetensors",
      "format": "safetensors",
      "byte_length": 4769906688,
      "sha256": "4e3f627db19048c4263297f0db9c0e3147e2631f299c97189f750ef83eefe1a5",
      "blake3": "878d6abb09b472ddd72cb320d0e5dc6431810c5ba85d160a05b822edbf02bdb1",
      "pieces_root": "8bae5b6ba9fb3577e1cb7fcc5093b6a622b7922a1d2489885243cc3a11200312",
      "license_spdx": "Apache-2.0",
      "tensor_count": 800
    },
    {
      "role": "error_feedback_residuals",
      "relative_path": "optimizer/sparseloco-residuals-4slots.safetensors",
      "format": "safetensors",
      "byte_length": 2384461824,
      "sha256": "577e0ab76b665311b4d018d1d17f94f0a27d695b3bc7e0ddc422e3e1bc7e6e9a",
      "blake3": "c59c6b42687bd5659d62dd761744ac5b8b6f087f4f5456df23eb36bf2bcf1fea",
      "pieces_root": "05fe82b7a53263e55ed9331d64f8e69ee9d9da80e74b058bc8899c7d94677a3a",
      "license_spdx": "Apache-2.0",
      "tensor_count": 508
    },
    {
      "role": "data_stream_cursor",
      "relative_path": "state/data-stream-cursor.json",
      "format": "json",
      "byte_length": 1024,
      "sha256": "cf3dbcb340c68645b65ea00df98ee9d8d010cca5d2b423ab563977a2ea9a8706",
      "blake3": "4c3579b082edd7eb4f36bc5de3afc59b3ba874351218e2866afc31053b395a3a",
      "pieces_root": "a0ba438be2176b96bd48141e2c60e435bdfb02265e82ded6cf73e1d21ab44a84",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "rng_state",
      "relative_path": "state/rng-state-4slots.json",
      "format": "json",
      "byte_length": 16384,
      "sha256": "f2bf83d0d2c5535266ef478c025a5d55f283c1de88a8b7e60b676ed6d50049dc",
      "blake3": "bbf61b390b25c0d14194e4e226fdd5486227902ccb6f963a59bc1d72f2398f83",
      "pieces_root": "e64ef582f032bbfcb1f754eedab7af43faa1abc1bbec982472d2b77e3fcbe6ba",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "source_file",
      "relative_path": "src/ck_diloco/trainer.py",
      "format": "utf8",
      "byte_length": 24576,
      "sha256": "41e7700af02d766f67c669e75c0ab222b138471994fe90a4d9a95f43924bc40e",
      "blake3": "a0a28f3210dcba43a41ab7d89ea8cc8a4d3eb9a698ab8d0b482da2141fa75c4b",
      "pieces_root": "be9b5bcabe0a2faec253d6b8500d887f16bd6ad4cc4f51e3866a35036345dd36",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "sbom_cyclonedx",
      "relative_path": "meta/sbom.cdx.json",
      "format": "json",
      "byte_length": 49152,
      "sha256": "0e0072b9bf60c8d6c15c9cf099b8394fa2b2a1ae88952013eff2e356823ba8f6",
      "blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb",
      "pieces_root": "45d31ede4a224d49a87ab7891914730adbb9ea39c33e775e99c453717072ca5e",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "license_text",
      "relative_path": "meta/LICENSE",
      "format": "utf8",
      "byte_length": 11357,
      "sha256": "5eadefd01567728bff02022740f36923e7b526c0f13947e96120fbf2317c5460",
      "blake3": "63ccfa011d5d735eaaa7029090602225ce2b7007f4d673ef3d357dc89a27ad61",
      "pieces_root": "5e9d3a37ae9653f71e625c5d251037add03a46742b3e4985872b9b5e531577de",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "attribution_notice",
      "relative_path": "meta/NOTICE",
      "format": "utf8",
      "byte_length": 4096,
      "sha256": "e375306adc594c89de976b02134cc3f4976074a7a2544f83f1ebd3e35b9fdad6",
      "blake3": "b7942ad178e2776412e2dcb6ec29d4c39de699022a0500e061d8b09e5cb2a4ab",
      "pieces_root": "37aeaf283795228dc9c8555b210b13bf2450534037fe97390906d4a3f53cd6f0",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "records_bundle",
      "relative_path": "meta/records_bundle.jsonl",
      "format": "jsonl",
      "byte_length": 25130,
      "sha256": "0e3a833ab8a8731ea4107ec63ee8600682aa31c312d80ac8d974967cbc89a268",
      "blake3": "4064cd5ed36938ef9e5d373fecffb7dd94e7109279a3508e7766f6669034ecd7",
      "pieces_root": "d65988a2170732860bb2f06b30212e0db53f3598bdf581733b913193c6a4113a",
      "license_spdx": "Apache-2.0"
    }
  ],
  "signature": {
    "alg": "Ed25519",
    "signer": "wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036643NBRX00.json",
    "payload_blake3": "588e2b6d1df6ec7c21792f4c9390d97d5dc41300c98f2cb02e364ad81c0e23c8",
    "sig": "eQNL9tQ736fETc5DwZL013XWsGxaqp3_b-M83EzzzE3ELKRrXryCidvXVL2i0G1bDjDJ6YT9OrZ8xulY8HfuCg"
  }
}
```

### 6.8 `ContributionRecord` Variant B: `eval_result`

Canonical URI: `pubky://47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry/pub/common-knowledge/v1/contributions/olmicro-150m-diloco/003663WYSAB00/s000000000500/003664477ZEG0.json`

```json
{
  "schema_version": "common-knowledge.contribution.v1",
  "timestamp_id": "003664477ZEG0",
  "author_pubkey": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry",
  "project_slug": "olmicro-150m-diloco",
  "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "experiment_id": "003663WYSAB00",
  "experiment_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
  "created_at": 1797772500000000,
  "step_bucket": "s000000000500",
  "target_step": 500,
  "kind": "eval_result",
  "target_uri": "pubky://wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036643NBRX00.json",
  "target_record_blake3": "41653705af07e5f1db220fce5d7e7f1ff6e509c7b86cfb15caba32105a92203a",
  "target_bundle_merkle_blake3": "3a539743dbf8dcd9c3907f21482f4bb9b847b9fc63fb8393a373acc1d476c5a6",
  "evaluations": [
    {
      "benchmark": "heldout-val-ppl",
      "harness_commit_sha": "9a8b7c6d5e4f3021123456789abcdef012345678",
      "metric": "perplexity",
      "score": 31.47,
      "higher_is_better": false
    }
  ],
  "artifact": {
    "relative_path": "eval-step-000000000500.json",
    "format": "json",
    "byte_length": 12288,
    "sha256": "5c28c5872f192453e4635b3a1cefb9647772237b97f73e0d74391b7ea0d24297",
    "blake3": "0691ab23fcfb2b0b907bb8e28f62d98e76f1e0f1d1f60bb615b3502ef4175f5a",
    "pieces_root": "e0f946fc36c34688b498afd7221b327a9f0993df38bcdd5dffe46d534645a1bb",
    "locators": [
      {
        "scheme": "btih-v2",
        "infohash_v2": "2b167fb58fcb22d99c1cbda999b79b1183da82f4bef3e2c0827f66a7e268e4f6",
        "torrent_name": "eval-step-000000000500.json",
        "piece_length": 16384,
        "is_multi_file": false,
        "single_file_pieces_root": "e0f946fc36c34688b498afd7221b327a9f0993df38bcdd5dffe46d534645a1bb",
        "magnet_uri": "magnet:?xt=urn:btmh:12202b167fb58fcb22d99c1cbda999b79b1183da82f4bef3e2c0827f66a7e268e4f6&dn=eval-step-000000000500.json",
        "web_seeds": [
          "https://mirror-b.example.net/ck/evals/eval-step-000000000500.json"
        ]
      },
      {
        "scheme": "https",
        "url": "https://mirror-b.example.net/ck/evals/eval-step-000000000500.json",
        "supports_range": true,
        "bep19_webseed": true,
        "mirror_operator": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry"
      }
    ]
  },
  "hardware_attestation": {
    "accelerator": "Apple M3 Max 64GB Metal",
    "precision": "bf16",
    "wall_time_sec": 412.5
  },
  "license_spdx": "Apache-2.0",
  "signature": {
    "alg": "Ed25519",
    "signer": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/contributions/olmicro-150m-diloco/003663WYSAB00/s000000000500/003664477ZEG0.json",
    "payload_blake3": "4fb4c7cbb973fe1ae8fcd8381db7219b0295c3f58f3f8ca21f86970edd3b5e62",
    "sig": "5AWrKocuRLDUdQhjM-WmPrIfJPyDbNuD1Nu4xN21CIWRl_SX-Ai_4MjfQsJ8USFnExiJY0XTcAfbBHRdNIOHCw"
  }
}
```

### 6.9 `ContributionRecord` Variant C: `mirror_receipt` (External Expiring `challenger_signature`)

Canonical URI: `pubky://47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry/pub/common-knowledge/v1/contributions/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036644S46000.json`

```json
{
  "schema_version": "common-knowledge.contribution.v1",
  "timestamp_id": "0036644S46000",
  "author_pubkey": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry",
  "project_slug": "olmicro-150m-diloco",
  "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "experiment_id": "003663WYSAB00",
  "experiment_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
  "created_at": 1797772800000000,
  "step_bucket": "s000000000500",
  "target_step": 500,
  "kind": "mirror_receipt",
  "target_uri": "pubky://wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036643NBRX00.json",
  "target_record_blake3": "41653705af07e5f1db220fce5d7e7f1ff6e509c7b86cfb15caba32105a92203a",
  "target_bundle_merkle_blake3": "3a539743dbf8dcd9c3907f21482f4bb9b847b9fc63fb8393a373acc1d476c5a6",
  "mirror_operator": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry",
  "served_locators": [
    {
      "scheme": "btih-v2",
      "infohash_v2": "a60ebe7950e6b58d88070cc07892a219116fc2eb40cd463ef0bc26916d794bbf",
      "torrent_name": "olmicro-150m-step-000000000500",
      "piece_length": 16777216,
      "is_multi_file": true,
      "magnet_uri": "magnet:?xt=urn:btmh:1220a60ebe7950e6b58d88070cc07892a219116fc2eb40cd463ef0bc26916d794bbf&dn=olmicro-150m-step-000000000500",
      "web_seeds": [
        "https://mirror-b.example.net/ck/checkpoints/"
      ]
    },
    {
      "scheme": "https",
      "url": "https://mirror-b.example.net/ck/checkpoints/olmicro-150m-step-000000000500/",
      "supports_range": true,
      "bep19_webseed": true,
      "mirror_operator": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry"
    }
  ],
  "total_bytes_hosted": 8048857735,
  "bep52_challenge_proof": {
    "challenger_pubkey": "n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y",
    "challenge_nonce": "5d14fcd835731ad6e84aaae99d38982fb14a243a02c1b8ed79bd8eda3234344b",
    "target_record_blake3": "41653705af07e5f1db220fce5d7e7f1ff6e509c7b86cfb15caba32105a92203a",
    "endpoint_uri": "https://mirror-b.example.net/ck/checkpoints/olmicro-150m-step-000000000500/",
    "issued_at": 1797772700000000,
    "expires_at": 1797774500000000,
    "challenger_signature": {
      "alg": "Ed25519",
      "signer": "n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y",
      "canonicalization": "JCS-RFC8785",
      "sig": "RGsPnTz9-CzeyqM1J8iZ0gyKZ5ixaP5l53HWJJhcrXgRRvCFbzugWRvCyYYtbZBkHzR4n-6kKhS46Tz12V15AQ"
    },
    "challenged_file_path": "model/weights-00001-of-00001.safetensors",
    "block_index": 42,
    "block_byte_length": 16384,
    "block_sha256": "2c3b5b24d9551c1c720f4d0395f692920da87b0674ccd78b9dc97446d0a59235",
    "block_blake3": "f4a36d8813a359d053c1980ab0ec717122cd73e75592b047588370c9943cf756",
    "merkle_audit_path": [
      "c2924561eeb82da007fd23f7260cd2ba1e86c215831d5d42ca2e5eac3e172bae",
      "94a582231ffbb2926251133d48e6c542bba7f75f6be36a6124216b110d010d60"
    ],
    "verified_at": 1797772800000000
  },
  "license_spdx": "Apache-2.0",
  "signature": {
    "alg": "Ed25519",
    "signer": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/contributions/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036644S46000.json",
    "payload_blake3": "3e4b3997d27cd671c615526c7ada41c73d6d12c01c90198f8231e13755f3a544",
    "sig": "12JAlRQty-05fKMTbYGyZPjoR5-hzzexK04SpzT_TQHk-jO1ofuoOUMHUQCRe769uCAngVwQA-MwOapDBohTCQ"
  }
}
```

### 6.10 `ReproductionAttestation` (20-Step `launch_gate`, Locked Parity Matrix)

Canonical URI: `pubky://47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry/pub/common-knowledge/v1/attestations/olmicro-150m-diloco/d20261220/0036645WWK300.json`

```json
{
  "schema_version": "common-knowledge.attestation.v1",
  "timestamp_id": "0036645WWK300",
  "day_bucket": "d20261220",
  "author_pubkey": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry",
  "created_at": 1797773400000000,
  "project_slug": "olmicro-150m-diloco",
  "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "target_uri": "pubky://wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036643NBRX00.json",
  "target_record_blake3": "41653705af07e5f1db220fce5d7e7f1ff6e509c7b86cfb15caba32105a92203a",
  "target_bundle_merkle_blake3": "3a539743dbf8dcd9c3907f21482f4bb9b847b9fc63fb8393a373acc1d476c5a6",
  "verdict": "pass",
  "failure_reasons": [],
  "checks": {
    "publisher_authorized": true,
    "spdx_transitive_clean": true,
    "sbom_verified": true,
    "zero_pickle_verified": true,
    "bundle_hashes_verified": true,
    "state_roles_complete": true,
    "locators_verified": [
      {
        "scheme": "btih-v2",
        "reachable": true,
        "observed_peer_count": 7,
        "bytes_verified": 8048857735
      },
      {
        "scheme": "https",
        "reachable": true,
        "observed_mirror_count": 2,
        "bytes_verified": 8048857735
      }
    ],
    "continuation_test": {
      "executed": true,
      "test_profile": "launch_gate",
      "hardware_parity_profile": "heterogeneous_accel",
      "resumed_steps": 20,
      "reported_loss": 3.4105,
      "reproduced_loss": 3.4108,
      "step1_rel_loss_delta": 0.0000879636,
      "step1_abs_loss_delta": 0.0003,
      "mean_rel_loss_delta": 0.000123,
      "mean_abs_loss_delta": 0.00042,
      "max_rel_loss_delta": 0.000267,
      "max_abs_loss_delta": 0.00091,
      "passed": true,
      "hardware_profile": "AMD MI300X ROCm 6.3"
    }
  },
  "signature": {
    "alg": "Ed25519",
    "signer": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/attestations/olmicro-150m-diloco/d20261220/0036645WWK300.json",
    "payload_blake3": "27247ea7f303d7c1c8866019451444f125b02de9926cd34768edc86288265af6",
    "sig": "SbOQuohSUAbbqyTG7NiA09GlONtqQKvsU16UZpe-PB7fdgkl3iiolNNQhgpS-R91TK4lV8ej2AmYRVlNaehOBQ"
  }
}
```

### 6.11 `ReleaseRecord` Variant A: `base_model` (Delegated Release with Full `PublisherDelegation`)

Canonical URI: `pubky://wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay/pub/common-knowledge/v1/releases/olmicro-150m-diloco/v0-1-0-olmicro-150m.json`

```json
{
  "schema_version": "common-knowledge.release.v1",
  "release_id": "v0-1-0-olmicro-150m",
  "semver": "0.1.0+build.1",
  "project_slug": "olmicro-150m-diloco",
  "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "project_record_blake3": "d06caa2390ad5781a502f9033a313ffd7cde3752a78e6909c0d8469c2d3bbdd5",
  "experiment_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
  "experiment_record_blake3": "aee0fc6253f1b557abc745cf11a4d4ccf4216de3d10993208ef148038ee03961",
  "source_checkpoint_uri": "pubky://wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036643NBRX00.json",
  "source_checkpoint_blake3": "41653705af07e5f1db220fce5d7e7f1ff6e509c7b86cfb15caba32105a92203a",
  "source_bundle_merkle_blake3": "3a539743dbf8dcd9c3907f21482f4bb9b847b9fc63fb8393a373acc1d476c5a6",
  "dataset_manifest_blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
  "author_pubkey": "wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay",
  "publisher_delegation": {
    "schema_version": "common-knowledge.delegation.v1",
    "delegation_id": "003663X1RP380",
    "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
    "project_record_blake3": "d06caa2390ad5781a502f9033a313ffd7cde3752a78e6909c0d8469c2d3bbdd5",
    "experiment_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
    "experiment_record_blake3": "aee0fc6253f1b557abc745cf11a4d4ccf4216de3d10993208ef148038ee03961",
    "coordinator_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
    "delegate_pubkey": "wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay",
    "allowed_roles": [
      "checkpoint",
      "release"
    ],
    "not_before": 1797768600000000,
    "expires_at": 1798373400000000,
    "coordinator_signature": {
      "alg": "Ed25519",
      "signer": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
      "canonicalization": "JCS-RFC8785",
      "sig": "isluEA9_-z_i8Ax9ifAyIp3x06cCtNFPVBTVZs1off2LPdn_FYsaqwZqHj4ixtVg2c8cnVvaS01wunHDdu2lCg"
    }
  },
  "created_at": 1797775200000000,
  "release_kind": "base_model",
  "license_spdx": "Apache-2.0",
  "code_commit_sha": "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c",
  "sbom_blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb",
  "supporting_attestations": [
    {
      "attestation_uri": "pubky://47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry/pub/common-knowledge/v1/attestations/olmicro-150m-diloco/d20261220/0036645WWK300.json",
      "attestation_record_blake3": "ea735339c864bbe0a85c24000943ed2c940cc83638450fb63bb94ee47c25f27a",
      "verifier_pubkey": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry"
    }
  ],
  "evaluations": [
    {
      "benchmark": "hellaswag-10shot",
      "harness_commit_sha": "9a8b7c6d5e4f3021123456789abcdef012345678",
      "metric": "acc_norm",
      "score": 0.412,
      "higher_is_better": true
    }
  ],
  "bundle_merkle_blake3": "8115c59a281f19e8259912fb7c261908fd516a242a4a39266e764c3d1ab5e575",
  "bundle_locators": [
    {
      "scheme": "btih-v2",
      "infohash_v2": "bc3bda681ef8c4f6b06696495f55f1a2c30545e0eb833b50b74f4bdeb7b309c7",
      "torrent_name": "olmicro-150m-v0.1.0",
      "piece_length": 16777216,
      "is_multi_file": true,
      "torrent_manifest_uri": "https://mirror-a.example.org/ck/releases/olmicro-150m-v0.1.0.torrent",
      "torrent_metainfo_sha256": "e1f32b761b543a6eaeda90d87befdd9d173b0eae4ee54d56810f2f33a19392b5",
      "magnet_uri": "magnet:?xt=urn:btmh:1220bc3bda681ef8c4f6b06696495f55f1a2c30545e0eb833b50b74f4bdeb7b309c7&dn=olmicro-150m-v0.1.0",
      "web_seeds": [
        "https://mirror-a.example.org/ck/releases/",
        "https://mirror-b.example.net/ck/releases/"
      ]
    },
    {
      "scheme": "https",
      "url": "https://mirror-a.example.org/ck/releases/olmicro-150m-v0.1.0/",
      "supports_range": true,
      "bep19_webseed": true,
      "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
    }
  ],
  "artifacts": [
    {
      "role": "model_weights",
      "relative_path": "model/olmicro-150m-bf16.safetensors",
      "format": "safetensors",
      "byte_length": 298119168,
      "sha256": "9d1d64bd9b1a0460cda94b79dba6f6573ed90f381e07532003e29d33453b5244",
      "blake3": "b58566468aad949764841e199622dd36baf9eb5f11d58c0addd78c8705c01ec0",
      "pieces_root": "25aebd00801889d3417680a44f8b6b9b27dafb2f321db546850c856da2e78ab2",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "quantized_weights",
      "relative_path": "gguf/olmicro-150m-q8_0.gguf",
      "format": "gguf",
      "byte_length": 158400512,
      "sha256": "461da142a5cc429f6c322b2f4af6517fb579429f86b26739d223fc97bf273928",
      "blake3": "3bc1fc0144c2af9ce5847191529545d722dd61db9cb40d5f119fa93e74f52f86",
      "pieces_root": "171aa2578af8f371e70e4598407134e4c596ffa838fde0fec4d3c6fabea0190f",
      "license_spdx": "Apache-2.0",
      "quantization": "Q8_0"
    },
    {
      "role": "sbom_cyclonedx",
      "relative_path": "meta/sbom.cdx.json",
      "format": "json",
      "byte_length": 49152,
      "sha256": "0e0072b9bf60c8d6c15c9cf099b8394fa2b2a1ae88952013eff2e356823ba8f6",
      "blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb",
      "pieces_root": "03f0f3ecf47faa0f4c5efa5c29419072b2a7605010d8a1b4556ef75e4723e8d0",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "license_text",
      "relative_path": "meta/LICENSE",
      "format": "utf8",
      "byte_length": 11357,
      "sha256": "3fcc465737dd50dc1707554e1894a2f9b40abc3ad5bab5aa54cee280d8c30b60",
      "blake3": "7f2dba909dd15b3eb8908d2205f6781e8a97b99ec3ac051264de52049b6cf77f",
      "pieces_root": "88f6366efa8eeab7a6ebf22a96764b674230ac6de4301a115b3fba77ae2e95d3",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "attribution_notice",
      "relative_path": "meta/ATTRIBUTIONS.jsonl",
      "format": "jsonl",
      "byte_length": 65536,
      "sha256": "833aa57d161b46987c2828e8fd91e1f320034ee65e0093b9f468537294f5683c",
      "blake3": "9b47a93a79c6988736fff46235e23bebf7738cf4ecf710ba7e71d42c3ed28e18",
      "pieces_root": "85e0927155928b97960485979140f6929a961e2e2604ca46e8ca2f0a7de0efd4",
      "license_spdx": "Apache-2.0"
    }
  ],
  "signature": {
    "alg": "Ed25519",
    "signer": "wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/releases/olmicro-150m-diloco/v0-1-0-olmicro-150m.json",
    "payload_blake3": "8cba4eec0f5b53f16a2bb27098c22099415c9bcddd1fe14f3c67f0ad865d6b75",
    "sig": "hZfT8YJzvRfNLeL8HCTDrRr38M1INl8EXIn764OJ660gIEzPz8wlnlZNy7zkvxAP5n8cPIhEs-_yDloyATjVCA"
  }
}
```

### 6.12 `ReleaseRecord` Variant B: `documentation_bundle` (Experiment 2 Honesty Rule)

Canonical URI: `pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/releases/olmicro-150m-diloco/v0-1-0-pubky-docs-bundle.json`

```json
{
  "schema_version": "common-knowledge.release.v1",
  "release_id": "v0-1-0-pubky-docs-bundle",
  "semver": "0.1.0",
  "project_slug": "olmicro-150m-diloco",
  "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "project_record_blake3": "d06caa2390ad5781a502f9033a313ffd7cde3752a78e6909c0d8469c2d3bbdd5",
  "experiment_uri": null,
  "experiment_record_blake3": null,
  "source_checkpoint_uri": null,
  "source_checkpoint_blake3": null,
  "source_bundle_merkle_blake3": null,
  "dataset_manifest_blake3": null,
  "author_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
  "created_at": 1797775500000000,
  "release_kind": "documentation_bundle",
  "license_spdx": "Apache-2.0",
  "code_commit_sha": "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c",
  "sbom_blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb",
  "supporting_attestations": [],
  "evaluations": [
    {
      "benchmark": "exp2-pubky-200-paired",
      "harness_commit_sha": "9a8b7c6d5e4f3021123456789abcdef012345678",
      "metric": "pass_at_1",
      "score": 0.745,
      "higher_is_better": true
    }
  ],
  "bundle_merkle_blake3": "fdb44335501c274e0f42c5eb75ab07b937a6df8844398e00489bd8625023bd64",
  "bundle_locators": [
    {
      "scheme": "btih-v2",
      "infohash_v2": "e2eb845f5cee195dbf81b1eed956d1c0fcd6556423acbd655c71e27b3b37535a",
      "torrent_name": "pubky-docs-bundle-v0.1.0",
      "piece_length": 262144,
      "is_multi_file": true,
      "magnet_uri": "magnet:?xt=urn:btmh:1220e2eb845f5cee195dbf81b1eed956d1c0fcd6556423acbd655c71e27b3b37535a&dn=pubky-docs-bundle-v0.1.0",
      "web_seeds": [
        "https://mirror-a.example.org/ck/releases/"
      ]
    },
    {
      "scheme": "https",
      "url": "https://mirror-a.example.org/ck/releases/pubky-docs-bundle-v0.1.0/",
      "supports_range": true,
      "bep19_webseed": true,
      "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
    }
  ],
  "artifacts": [
    {
      "role": "documentation_bundle",
      "relative_path": "docs/pubky-corpus.jsonl",
      "format": "jsonl",
      "byte_length": 2097152,
      "sha256": "5b692d6bef36a234075321c4d8650a239f441cda621474769c938ff3a0e8eb8e",
      "blake3": "4334d7d1f21860e313d0a366b70d2b181059522f7b38ab1159fb666efc285549",
      "pieces_root": "fec9e80dcdbd429a9365635353516064ee4098d8521759e7cf92c4a87b99f34a",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "retrieval_index",
      "relative_path": "retrieval/bm25-index.json",
      "format": "json",
      "byte_length": 1048576,
      "sha256": "64507d8f0deefda43e77301502c210cd99fbd33cc156609b33d68b218635c6f9",
      "blake3": "7bea22e8f62edf09d093c045477c7682f2d93064df9edd3c18c8d12fc44cd415",
      "pieces_root": "695c480391ee1191e81d5eab0a27d4e01622dfdb0e34d44700dcbae6741c45f1",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "eval_bundle",
      "relative_path": "eval/exp2-paired-ledger.json",
      "format": "json",
      "byte_length": 131072,
      "sha256": "1153faabe577c191aff927b6b8d0e4046dfeabd32e5cbea39acabe829cac1b99",
      "blake3": "e7b2aab11a26f33f1b34a7325cbe49950c20a8086adb2b0063b63e15eff84793",
      "pieces_root": "f9ced591537262369669b16571f4b8191a738441ac1a7d021bbbce839f1eed4b",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "sbom_cyclonedx",
      "relative_path": "meta/sbom.cdx.json",
      "format": "json",
      "byte_length": 49152,
      "sha256": "0e0072b9bf60c8d6c15c9cf099b8394fa2b2a1ae88952013eff2e356823ba8f6",
      "blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb",
      "pieces_root": "cbc8e5f21dfe93c7f860ce9f93cc35df4371e224a62a8f28f023cf146ab92f9c",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "license_text",
      "relative_path": "meta/LICENSE",
      "format": "utf8",
      "byte_length": 11357,
      "sha256": "7fee032bbc7df38683938ae817550242a43b725900c7c6bc1a2e2e0f853cdb7a",
      "blake3": "0c69be455594817342e7aac6c2ef5704ec287553784c17dec1f3ce89d9ea1625",
      "pieces_root": "b3858f4382c4bae4afd0023f767d2ffc50c739c20234bf62ecd3ebff10665d61",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "attribution_notice",
      "relative_path": "meta/NOTICE",
      "format": "utf8",
      "byte_length": 4096,
      "sha256": "5cef16ce8aa701c6371f7dabdd95d1fd9a537318bcc5f1f42be202fd21645653",
      "blake3": "a539554e651928a116403c332abd2a7ba68fadff7a7815a72ee934fcc1edea39",
      "pieces_root": "c69abd5a99503c399051df4632402a6b0e8da82e7d56d1bf7def9c93da047646",
      "license_spdx": "Apache-2.0"
    }
  ],
  "signature": {
    "alg": "Ed25519",
    "signer": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/releases/olmicro-150m-diloco/v0-1-0-pubky-docs-bundle.json",
    "payload_blake3": "fe0abd3f0ecd5a4785a676fe01327115c2861461e53a93856ba501cc8ace78c1",
    "sig": "FDZuR6aC9OF_ytmtoi0ZtQaLKY7X546z_TZge1O3PlQTDk8FnQlLy4viqwDmHObqbqVSzXiwpWmUwmk8pGTAAA"
  }
}
```

### 6.13 `ReleaseRecord` Variant C: `quantized_gguf` (`OL11` Parent Release Lineage)

Canonical URI: `pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/releases/olmicro-150m-diloco/v0-1-0-olmicro-150m-q4-0.json`

```json
{
  "schema_version": "common-knowledge.release.v1",
  "release_id": "v0-1-0-olmicro-150m-q4-0",
  "semver": "0.1.0+q4.0",
  "project_slug": "olmicro-150m-diloco",
  "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "project_record_blake3": "d06caa2390ad5781a502f9033a313ffd7cde3752a78e6909c0d8469c2d3bbdd5",
  "experiment_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
  "experiment_record_blake3": "aee0fc6253f1b557abc745cf11a4d4ccf4216de3d10993208ef148038ee03961",
  "source_checkpoint_uri": "pubky://wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036643NBRX00.json",
  "source_checkpoint_blake3": "41653705af07e5f1db220fce5d7e7f1ff6e509c7b86cfb15caba32105a92203a",
  "source_bundle_merkle_blake3": "3a539743dbf8dcd9c3907f21482f4bb9b847b9fc63fb8393a373acc1d476c5a6",
  "dataset_manifest_blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
  "parent_release_uri": "pubky://wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay/pub/common-knowledge/v1/releases/olmicro-150m-diloco/v0-1-0-olmicro-150m.json",
  "parent_release_blake3": "e46f07800fe2bcc6e51fb91bd160c6f02f1ab8aa7d3977edc42e88e2cdfa118a",
  "parent_artifact_sha256": "9d1d64bd9b1a0460cda94b79dba6f6573ed90f381e07532003e29d33453b5244",
  "author_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
  "created_at": 1797775800000000,
  "release_kind": "quantized_gguf",
  "license_spdx": "Apache-2.0",
  "code_commit_sha": "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c",
  "sbom_blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb",
  "supporting_attestations": [
    {
      "attestation_uri": "pubky://47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry/pub/common-knowledge/v1/attestations/olmicro-150m-diloco/d20261220/0036645WWK300.json",
      "attestation_record_blake3": "ea735339c864bbe0a85c24000943ed2c940cc83638450fb63bb94ee47c25f27a",
      "verifier_pubkey": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry"
    }
  ],
  "evaluations": [
    {
      "benchmark": "hellaswag-10shot",
      "harness_commit_sha": "9a8b7c6d5e4f3021123456789abcdef012345678",
      "metric": "acc_norm",
      "score": 0.409,
      "higher_is_better": true
    }
  ],
  "bundle_merkle_blake3": "a8d3a882d7f1ccd1975c48e266c937128c7a75bbb15a9b3bd35ba04711d9dbcf",
  "bundle_locators": [
    {
      "scheme": "btih-v2",
      "infohash_v2": "f229ef06d65958d68104cdb97e8ab978a3e5b9ac2906f5bb55da9566856d18eb",
      "torrent_name": "olmicro-150m-v0.1.0-q4_0",
      "piece_length": 4194304,
      "is_multi_file": true,
      "magnet_uri": "magnet:?xt=urn:btmh:1220f229ef06d65958d68104cdb97e8ab978a3e5b9ac2906f5bb55da9566856d18eb&dn=olmicro-150m-v0.1.0-q4_0",
      "web_seeds": [
        "https://mirror-a.example.org/ck/releases/"
      ]
    },
    {
      "scheme": "https",
      "url": "https://mirror-a.example.org/ck/releases/olmicro-150m-v0.1.0-q4_0/",
      "supports_range": true,
      "bep19_webseed": true,
      "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
    }
  ],
  "artifacts": [
    {
      "role": "quantized_weights",
      "relative_path": "gguf/olmicro-150m-q4_0.gguf",
      "format": "gguf",
      "byte_length": 88604672,
      "sha256": "488eaa862408e7d4aa30ff62de454528256156627deefb0f06d5ae06bce4acb8",
      "blake3": "16e119105ad9abafc32fab045f4f5b8b7b24f13f6d14d72acd6628bb1500f3ff",
      "pieces_root": "8bcceaaf4281e134bcb1891d72df4c73b1ff8675dc1baf054d55ce4302810900",
      "license_spdx": "Apache-2.0",
      "quantization": "Q4_0"
    },
    {
      "role": "sbom_cyclonedx",
      "relative_path": "meta/sbom.cdx.json",
      "format": "json",
      "byte_length": 49152,
      "sha256": "0e0072b9bf60c8d6c15c9cf099b8394fa2b2a1ae88952013eff2e356823ba8f6",
      "blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb",
      "pieces_root": "480a37b786df3b4b9caa491f9421b8f24231649f931c5e2edc245ddea6892917",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "license_text",
      "relative_path": "meta/LICENSE",
      "format": "utf8",
      "byte_length": 11357,
      "sha256": "a6d6160c69c4892cf8c0b36b542ed84eb6d8f17be18623db266ce9f988b4fc8e",
      "blake3": "b5e2bec2e33482afd352185abfa580fe9602f3e21d3a4ebd2f5808accfefbf41",
      "pieces_root": "40bc5f19523c2d119f61d3b1e943607e5362c4b483a1a5d83be0280d6c6aa6bf",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "attribution_notice",
      "relative_path": "meta/NOTICE",
      "format": "utf8",
      "byte_length": 4096,
      "sha256": "88c4a06b46496fbccf89b3852771de4f6220dd193f0a092dc8173aabb401154d",
      "blake3": "6960547b98c21591917b380e78c4859d47c76a09da6c37cccb2aa598e5601060",
      "pieces_root": "2d9c7b9868c104ad8fe4419beacfbb5fd76ad1b70b39974a2db521b59c0535dd",
      "license_spdx": "Apache-2.0"
    }
  ],
  "signature": {
    "alg": "Ed25519",
    "signer": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/releases/olmicro-150m-diloco/v0-1-0-olmicro-150m-q4-0.json",
    "payload_blake3": "c36b5e45d09a23342dad0ea6e7647e4348b18078bea1ea644826a52e2b1af90b",
    "sig": "3SqDhOzT3hclfjDWQKkK6NKoI-M9oDrE9JyWWA7sNxr23klZne1ru7YBtRmldi4esOiqzl9itgfRNDAh__HWAw"
  }
}
```

### 6.14 Standalone Fork Target `ProjectRecord` (`olmicro-150m-community-fork`)

Canonical URI: `pubky://a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby/pub/common-knowledge/v1/projects/olmicro-150m-community-fork.json`

```json
{
  "schema_version": "common-knowledge.project.v1",
  "project_slug": "olmicro-150m-community-fork",
  "name": "Olmicro 150M Community Fork",
  "description": "Independent credible-exit continuation forked from step 500 of olmicro-150m-diloco under 100 percent permissive open licenses.",
  "created_at": 1797778500000000,
  "updated_at": 1797778500000000,
  "author_pubkey": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby",
  "code_repository": {
    "url": "https://github.com/BitcoinErrorLog/common-knowledge",
    "commit_sha": "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c",
    "first_party_license_spdx": "Apache-2.0"
  },
  "license_policy": {
    "first_party_code_and_weights_spdx": "Apache-2.0",
    "third_party_code_spdx": [
      "Apache-2.0",
      "MIT",
      "BSD-2-Clause",
      "BSD-3-Clause",
      "ISC",
      "0BSD",
      "Zlib",
      "Unicode-3.0",
      "BSL-1.0",
      "PostgreSQL",
      "PSF-2.0",
      "curl"
    ],
    "dataset_and_base_weights_spdx": [
      "Apache-2.0",
      "MIT",
      "BSD-2-Clause",
      "BSD-3-Clause",
      "0BSD",
      "Unlicense",
      "CC0-1.0",
      "PDM-1.0",
      "CC-BY-3.0",
      "CC-BY-4.0",
      "ODC-By-1.0",
      "CDLA-Permissive-2.0"
    ],
    "allow_non_commercial": false,
    "allow_pickle": false,
    "ring3_accel_plugin_isolated": true
  },
  "credible_exit_defaults": {
    "checkpoint_cadence_sec": 3600,
    "max_manifest_staleness_sec": 3600,
    "grace_window_sec": 1800,
    "min_independent_mirrors_k": 3,
    "min_wot_attestations_m": 2,
    "hardware_parity_profile": "heterogeneous_accel",
    "max_step1_rel_loss_delta": 0.002,
    "max_step1_abs_loss_delta": 0.01,
    "max_20step_mean_rel_loss_delta": 0.005,
    "max_20step_mean_abs_loss_delta": 0.02,
    "max_20step_max_rel_loss_delta": 0.01,
    "max_20step_max_abs_loss_delta": 0.04
  },
  "sponsorship": {
    "paykit_version": "0.2",
    "payee_pubkey": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby",
    "network_profile": "phase_0_staging",
    "network_mode": "regtest",
    "required_app_id": "j1jhnkfes7ptm7a1q7om57qath",
    "accepted_endpoint_identifiers": [
      "btc-regtest-p2tr",
      "btc-lightning-bolt12"
    ],
    "allowance_policy_hint": {
      "suggested_period": "weekly",
      "suggested_per_payment_amount": {
        "asset": "btc",
        "value": "0.00025"
      },
      "suggested_period_cap_amount": {
        "asset": "btc",
        "value": "0.001"
      },
      "pause_on_non_healthy": true
    }
  },
  "signature": {
    "alg": "Ed25519",
    "signer": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/projects/olmicro-150m-community-fork.json",
    "payload_blake3": "c142024825e844ab5eb6d49180e37ca096ccb5d13f4492fa1294ed9f322311fb",
    "sig": "IN0I2b5ksEaAhhM7_Nsx2p7PVnAQNjS2wmpHmFVzr--6JXlI2VJMghxb1YdOrpaUNKc1tQUEYx7YRTG3D35WDQ"
  }
}
```

### 6.15 Standalone Fork Target `ExperimentRecord`

Canonical URI: `pubky://a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby/pub/common-knowledge/v1/experiments/olmicro-150m-community-fork/003664FJTSX00.json`

```json
{
  "schema_version": "common-knowledge.experiment.v1",
  "experiment_id": "003664FJTSX00",
  "project_slug": "olmicro-150m-community-fork",
  "project_uri": "pubky://a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby/pub/common-knowledge/v1/projects/olmicro-150m-community-fork.json",
  "project_record_blake3": "676a5d45d67c4262130d5d4a279c85c897b51771f2215bf24a9904217acef223",
  "name": "olmicro-150m-community-fork-cont",
  "created_at": 1797778600000000,
  "author_pubkey": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby",
  "coordinator_pubkey": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby",
  "training_mode": "sparseloco",
  "model_architecture": {
    "family": "olmicro-qk-norm",
    "parameter_count": 149059584,
    "vocab_size": 32768,
    "context_length": 2048,
    "max_position_embeddings": 2048,
    "dtype": "bf16",
    "base_model_license_spdx": "Apache-2.0"
  },
  "code_pin": {
    "repository_url": "https://github.com/BitcoinErrorLog/common-knowledge",
    "commit_sha": "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c",
    "first_party_license_spdx": "Apache-2.0",
    "lockfile_blake3": "ca549709a1a7aec697f295a58a96025d9703554f305a84702d5ce39c2f8be979",
    "sbom_format": "cyclonedx-1.6-json",
    "sbom_blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb",
    "source_bundle_locators": [
      {
        "scheme": "btih-v2",
        "infohash_v2": "9c28980d80239cdf6745ec54256f52334c2021f32efd09d145776e740745d633",
        "torrent_name": "ck-source-1f2e3d4c",
        "piece_length": 262144,
        "is_multi_file": true,
        "magnet_uri": "magnet:?xt=urn:btmh:12209c28980d80239cdf6745ec54256f52334c2021f32efd09d145776e740745d633&dn=ck-source-1f2e3d4c",
        "web_seeds": [
          "https://mirror-a.example.org/ck/source/"
        ]
      },
      {
        "scheme": "https",
        "url": "https://mirror-a.example.org/ck/source/ck-source-1f2e3d4c/",
        "supports_range": true,
        "bep19_webseed": true,
        "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
      }
    ]
  },
  "hyperparameters": {
    "inner_optimizer": "adamw",
    "inner_steps_h": 500,
    "outer_optimizer": "nesterov",
    "outer_lr": 0.7,
    "outer_momentum": 0.9,
    "inner_lr": 0.0003,
    "logical_worker_slots": 4,
    "global_batch_tokens": 524288,
    "total_steps": 6000,
    "compression": {
      "scheme": "sparseloco_topk",
      "topk_ratio": 0.03125,
      "error_feedback": true
    }
  },
  "dataset_manifest_ref": {
    "manifest_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/datasets/olmicro-150m-diloco/B0TPH2V3XMW4TXR3NW030MQHT8.json",
    "dataset_urn": "urn:common-knowledge:dataset:4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/olmicro-150m-diloco/B0TPH2V3XMW4TXR3NW030MQHT8",
    "record_blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
    "sha256": "110f92cc6a43da18ba157ee1e63ea82ffe0a930d85c51cf2a53dde981fa7eb24",
    "blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
    "byte_length": 7041,
    "locators": [
      {
        "scheme": "btih-v2",
        "infohash_v2": "17b4272f58313b9fccf9baf703834b9f93b741babde51469378cfb74d13ae8e8",
        "torrent_name": "B0TPH2V3XMW4TXR3NW030MQHT8.json",
        "piece_length": 16384,
        "is_multi_file": false,
        "single_file_pieces_root": "110f92cc6a43da18ba157ee1e63ea82ffe0a930d85c51cf2a53dde981fa7eb24",
        "magnet_uri": "magnet:?xt=urn:btmh:122017b4272f58313b9fccf9baf703834b9f93b741babde51469378cfb74d13ae8e8&dn=B0TPH2V3XMW4TXR3NW030MQHT8.json",
        "web_seeds": [
          "https://mirror-a.example.org/ck/datasets/B0TPH2V3XMW4TXR3NW030MQHT8.json"
        ]
      },
      {
        "scheme": "https",
        "url": "https://mirror-a.example.org/ck/datasets/B0TPH2V3XMW4TXR3NW030MQHT8.json",
        "supports_range": true,
        "bep19_webseed": true,
        "mirror_operator": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o"
      }
    ]
  },
  "credible_exit": {
    "checkpoint_cadence_sec": 3600,
    "max_manifest_staleness_sec": 3600,
    "checkpoint_cadence_steps": 500,
    "grace_window_sec": 1800,
    "min_independent_mirrors_k": 3,
    "min_wot_attestations_m": 2,
    "hardware_parity_profile": "heterogeneous_accel",
    "max_step1_rel_loss_delta": 0.002,
    "max_step1_abs_loss_delta": 0.01,
    "max_20step_mean_rel_loss_delta": 0.005,
    "max_20step_mean_abs_loss_delta": 0.02,
    "max_20step_max_rel_loss_delta": 0.01,
    "max_20step_max_abs_loss_delta": 0.04,
    "required_state_roles": [
      "model_weights",
      "outer_optimizer_state",
      "inner_optimizer_state",
      "error_feedback_residuals",
      "data_stream_cursor",
      "rng_state",
      "source_file",
      "sbom_cyclonedx",
      "license_text",
      "attribution_notice",
      "records_bundle"
    ]
  },
  "license_spdx": "Apache-2.0",
  "signature": {
    "alg": "Ed25519",
    "signer": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/experiments/olmicro-150m-community-fork/003664FJTSX00.json",
    "payload_blake3": "198cb0d1e44f0ed5bcacdd1ac0bf0b0d015c4085227de980b4eea6e47d9ac86e",
    "sig": "91LpcVMBPEx5O8AOwYgmxEWnmYgj0M9Dv6vGDocjZmKWTQ-u4vSAmqVnD6sBQUuwAz7K7EpxW99D2ynSz0qXBw"
  }
}
```

### 6.16 Standalone Fork Target `CheckpointManifest` (Initial Resumed Anchor at Step 500)

Canonical URI: `pubky://a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby/pub/common-knowledge/v1/checkpoints/olmicro-150m-community-fork/003664FJTSX00/s000000000500/003664FRSHDG0.json`

```json
{
  "schema_version": "common-knowledge.checkpoint.v1",
  "checkpoint_id": "003664FRSHDG0",
  "project_slug": "olmicro-150m-community-fork",
  "project_uri": "pubky://a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby/pub/common-knowledge/v1/projects/olmicro-150m-community-fork.json",
  "project_record_blake3": "676a5d45d67c4262130d5d4a279c85c897b51771f2215bf24a9904217acef223",
  "experiment_id": "003664FJTSX00",
  "experiment_uri": "pubky://a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby/pub/common-knowledge/v1/experiments/olmicro-150m-community-fork/003664FJTSX00.json",
  "experiment_record_blake3": "8ba35571dfe78e1acda2f7a17627a1d1a8d25ce0db215a889a23479c1f3bf068",
  "author_pubkey": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby",
  "created_at": 1797778700000000,
  "checkpoint_seq": 1,
  "global_step": 500,
  "step_bucket": "s000000000500",
  "outer_round": 1,
  "tokens_consumed": 262144000,
  "parent_checkpoint_uri": "pubky://wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036643NBRX00.json",
  "parent_checkpoint_blake3": "41653705af07e5f1db220fce5d7e7f1ff6e509c7b86cfb15caba32105a92203a",
  "parent_bundle_merkle_blake3": "3a539743dbf8dcd9c3907f21482f4bb9b847b9fc63fb8393a373acc1d476c5a6",
  "included_contributions": [],
  "license_spdx": "Apache-2.0",
  "transitive_license_closure": {
    "first_party_spdx": "Apache-2.0",
    "third_party_code_spdx_set": [
      "Apache-2.0",
      "MIT",
      "BSD-3-Clause",
      "BSL-1.0",
      "PostgreSQL",
      "PSF-2.0",
      "curl"
    ],
    "dataset_and_base_weights_spdx_set": [
      "Apache-2.0",
      "PDM-1.0",
      "CC-BY-4.0",
      "ODC-By-1.0"
    ],
    "sbom_blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb"
  },
  "dataset_manifest_blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
  "code_commit_sha": "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c",
  "metrics": {
    "train_loss": 3.4105,
    "val_loss": 3.4491,
    "grad_norm": 0.912,
    "outer_lr": 0.7,
    "inner_lr": 0.0003
  },
  "data_stream_cursor": {
    "schema_version": "1.0.0",
    "dataset_manifest_blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
    "permutation_seed": 20261220,
    "global_step": 500,
    "global_tokens_consumed": 262144000,
    "global_batch_tokens": 524288,
    "shard_index": 1,
    "byte_offset": 131072000,
    "parent_round_hash": "0e57f02d1cea274df4dde1f7a22fc6d456bf0edb73c5330009356e1dc2ac9697",
    "worker_slot_cursors": [
      {
        "slot_index": 0,
        "shard_index": 1,
        "token_offset": 65536000,
        "microbatches_assigned": 16,
        "rng_state_blake3": "56cb5e703ec9aaa4964a23cec209aeb47571107ff5f64127b402ae898ab745f0"
      },
      {
        "slot_index": 1,
        "shard_index": 1,
        "token_offset": 131072000,
        "microbatches_assigned": 16,
        "rng_state_blake3": "2401eb2eb852369d7f628e2bd59329b34b1b697cc6d1edcdfefe3c9cdb5f7e5b"
      },
      {
        "slot_index": 2,
        "shard_index": 1,
        "token_offset": 196608000,
        "microbatches_assigned": 16,
        "rng_state_blake3": "98f784794e2d026c4e8a1154249f59c95cb5b16ce144c13fb398667d4bbd8990"
      },
      {
        "slot_index": 3,
        "shard_index": 1,
        "token_offset": 262144000,
        "microbatches_assigned": 16,
        "rng_state_blake3": "9fae4e618f50d50d4c69f0524b47d30bd28bc485401d6202a10ab09825c3dc62"
      }
    ]
  },
  "rng_state_summary": {
    "format": "json",
    "file_path": "state/rng-state-4slots.json",
    "cross_device_deterministic": true,
    "seed_base": 20261220
  },
  "bundle_merkle_blake3": "d15779a63f97e692284668d62357adb5a5d793864da67c5820f5c57f5ab6502f",
  "bundle_locators": [
    {
      "scheme": "btih-v2",
      "infohash_v2": "613e04cad961ad1702dfae15ced80e7608eda9ec7cf4b6ff9c933afa675ddffb",
      "torrent_name": "olmicro-150m-fork-step-000000000500",
      "piece_length": 16777216,
      "is_multi_file": true,
      "magnet_uri": "magnet:?xt=urn:btmh:1220613e04cad961ad1702dfae15ced80e7608eda9ec7cf4b6ff9c933afa675ddffb&dn=olmicro-150m-fork-step-000000000500",
      "web_seeds": [
        "https://community-mirror.example.net/ck/checkpoints/"
      ]
    },
    {
      "scheme": "https",
      "url": "https://community-mirror.example.net/ck/checkpoints/olmicro-150m-fork-step-000000000500/",
      "supports_range": true,
      "bep19_webseed": true,
      "mirror_operator": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby"
    }
  ],
  "files": [
    {
      "role": "model_weights",
      "relative_path": "model/weights-00001-of-00001.safetensors",
      "format": "safetensors",
      "byte_length": 298119168,
      "sha256": "b9ad5ac6071d5ac3d2db794d6b11f0d876b9d20d06217bdaa6674b19072dac1e",
      "blake3": "76d54025b7043c48e429a5cb73efe030ce44ca4a67e338bcba9b010d2809561a",
      "pieces_root": "89cdfe729c03911b149bc7b17ac4add80914f6331c26cb707b8fed1c3931ce29",
      "license_spdx": "Apache-2.0",
      "tensor_count": 200
    },
    {
      "role": "outer_optimizer_state",
      "relative_path": "optimizer/outer-nesterov.safetensors",
      "format": "safetensors",
      "byte_length": 596238336,
      "sha256": "d50f4c4890b0ba03e2667ac802e6c29ce9ae8e5049eaf59ded6e8fd5752be11f",
      "blake3": "f97c3199e4a89e0d86353cc5aa0c760b807e425d393ca563850aa580e79771e1",
      "pieces_root": "400efe188f589cc5f50ff166c9f096cb34da3743a4fd3768450e3217cdb4e7df",
      "license_spdx": "Apache-2.0",
      "tensor_count": 200
    },
    {
      "role": "inner_optimizer_state",
      "relative_path": "optimizer/inner-adamw-4slots.safetensors",
      "format": "safetensors",
      "byte_length": 4769906688,
      "sha256": "8701a0c54d565f29c087d7d01c193fc2f12c6f8c78f70f22231a27110df37117",
      "blake3": "9eb889048ab6ebfdc8e633aa3294b6f5ce5455443b4af14035628b721905d4bf",
      "pieces_root": "77b94eaebf34f0f0eca68c0c2cfc59885c88064ae2091845eb29c62a5e9946f3",
      "license_spdx": "Apache-2.0",
      "tensor_count": 800
    },
    {
      "role": "error_feedback_residuals",
      "relative_path": "optimizer/sparseloco-residuals-4slots.safetensors",
      "format": "safetensors",
      "byte_length": 2384461824,
      "sha256": "c5a35deee8f8efb43afca82ba220424e90cedb7f3571dc437d63727a2356db8b",
      "blake3": "620cf5829b8a5b56323fbb504047b09294fc7abbdc88ac307cfa53141ab14e79",
      "pieces_root": "1e86536d4075a30b7287ac67b488367410e556a16fa446d2f83f161feac1d509",
      "license_spdx": "Apache-2.0",
      "tensor_count": 508
    },
    {
      "role": "data_stream_cursor",
      "relative_path": "state/data-stream-cursor.json",
      "format": "json",
      "byte_length": 1024,
      "sha256": "d8d99bc3b33d25b3869d790c30fdebd0eae80e5c41d08249cdc9394e4d9d0d2c",
      "blake3": "98ac7293b3f6d25814d5f8eee2daf926777d0d7e06987ea95307dc212b336868",
      "pieces_root": "3f84d289e107da69afc5372632e77877e2dbb7b7fd7b45d66914e77c193a7c8a",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "rng_state",
      "relative_path": "state/rng-state-4slots.json",
      "format": "json",
      "byte_length": 16384,
      "sha256": "f7559eaa7a503b83dc9020a1fa0898774e55bab54e14373495c33782cd999989",
      "blake3": "2b40efc6447d497cf072c71e6adfdc10dbac4e76904281505bdb827dc0508860",
      "pieces_root": "e046d3a36cf9710dc5f47a1cd5f22a4a47c07688bd1d8539a241c3f387d5f456",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "source_file",
      "relative_path": "src/ck_diloco/trainer.py",
      "format": "utf8",
      "byte_length": 24576,
      "sha256": "19eae2c10ab8d740a4707138353cda4dbfdfa205633c99fb866e765a50331355",
      "blake3": "3e95c9932939fa6cc041a8f0b114382e70b4ab8e5356282e002768fdcb48bf89",
      "pieces_root": "0d17c32e6219b1de87fb364e68abb348ce5df74dde74ba475b157b06840550a2",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "sbom_cyclonedx",
      "relative_path": "meta/sbom.cdx.json",
      "format": "json",
      "byte_length": 49152,
      "sha256": "0e0072b9bf60c8d6c15c9cf099b8394fa2b2a1ae88952013eff2e356823ba8f6",
      "blake3": "801cf567000798d6e6bb9619961fbb6bda399e1b55c45debf46ae6f274349dcb",
      "pieces_root": "1189db5b459352f9151dc3ac130c761f3ae57b8ffa6033bc96208174d71d80cf",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "license_text",
      "relative_path": "meta/LICENSE",
      "format": "utf8",
      "byte_length": 11357,
      "sha256": "04bbf707e193228c80a08b50089699c88361d1378e84814afc130dd936a539e1",
      "blake3": "accbf00327e9e88aa4da8ffdef6d62061cf5195f58eb2bfe12be7b1300745ff6",
      "pieces_root": "470c1978a74ef83135cc8b0422f7c047edb77b2d5bb6575e720d38450633a370",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "attribution_notice",
      "relative_path": "meta/NOTICE",
      "format": "utf8",
      "byte_length": 4096,
      "sha256": "098d946efe8b727c34d009ad31da5c4c8e083df77ea6d5582f4c6540b5274418",
      "blake3": "9138e544b0c795aaf8deae6bcebbf348788bc31cfe9b396e31dd711ea9fb39b9",
      "pieces_root": "3a016844f4bd8d506e064cfa783254ca093a9c564e1923bcfe237f76f0835800",
      "license_spdx": "Apache-2.0"
    },
    {
      "role": "records_bundle",
      "relative_path": "meta/records_bundle.jsonl",
      "format": "jsonl",
      "byte_length": 31415,
      "sha256": "3468d46a9242867594140dfbe4468e056fed0b2de5a500cd8da8018da4c9ca00",
      "blake3": "9dcd2227741788450f32ab8686bba2ce650ea2506bdff56ad65ad380eeed0189",
      "pieces_root": "228f78f42c31692f712c5ad19b662f6357b8093075132babd1ac522b3d521356",
      "license_spdx": "Apache-2.0"
    }
  ],
  "signature": {
    "alg": "Ed25519",
    "signer": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/checkpoints/olmicro-150m-community-fork/003664FJTSX00/s000000000500/003664FRSHDG0.json",
    "payload_blake3": "c17f08a75d13ededc7ee7a8fa6d5e6efbfbe019102b484e22c327dd730acce39",
    "sig": "bXqbzXbN7rCpeRQ-seECyl9SjC1ACzhzDcS3X5Cl0AKIPflTiB2qjDDGwlpYc9oa17mL_M05RtGTE1U_n9beAA"
  }
}
```

### 6.17 `ForkRecord` (100 Percent Recomputed Parent and New-Fork BLAKE3 Lineage)

Canonical URI: `pubky://a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby/pub/common-knowledge/v1/forks/olmicro-150m-diloco/003664FYR8Y00.json`

```json
{
  "schema_version": "common-knowledge.fork.v1",
  "timestamp_id": "003664FYR8Y00",
  "created_at": 1797778800000000,
  "author_pubkey": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby",
  "parent_project_slug": "olmicro-150m-diloco",
  "parent_project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "parent_project_blake3": "d06caa2390ad5781a502f9033a313ffd7cde3752a78e6909c0d8469c2d3bbdd5",
  "parent_experiment_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
  "parent_experiment_blake3": "aee0fc6253f1b557abc745cf11a4d4ccf4216de3d10993208ef148038ee03961",
  "parent_checkpoint_uri": "pubky://wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036643NBRX00.json",
  "parent_checkpoint_blake3": "41653705af07e5f1db220fce5d7e7f1ff6e509c7b86cfb15caba32105a92203a",
  "parent_bundle_merkle_blake3": "3a539743dbf8dcd9c3907f21482f4bb9b847b9fc63fb8393a373acc1d476c5a6",
  "parent_global_step": 500,
  "fork_lineage": [],
  "new_project_uri": "pubky://a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby/pub/common-knowledge/v1/projects/olmicro-150m-community-fork.json",
  "new_project_blake3": "676a5d45d67c4262130d5d4a279c85c897b51771f2215bf24a9904217acef223",
  "new_experiment_uri": "pubky://a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby/pub/common-knowledge/v1/experiments/olmicro-150m-community-fork/003664FJTSX00.json",
  "new_experiment_blake3": "8ba35571dfe78e1acda2f7a17627a1d1a8d25ce0db215a889a23479c1f3bf068",
  "new_checkpoint_uri": "pubky://a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby/pub/common-knowledge/v1/checkpoints/olmicro-150m-community-fork/003664FJTSX00/s000000000500/003664FRSHDG0.json",
  "new_checkpoint_blake3": "5b7724b35e2d2e16714df1eb64f26755d134f927e3030fb351a91ee1b03cf89d",
  "reason_code": "infrastructure_outage",
  "rationale": "Parent homeserver became unreachable past cadence plus grace window after step 500. Resumed independently from verified step 500 bundle on community BitTorrent v2 seeders and HTTPS mirrors.",
  "inherited_checkpoint_locators": [
    {
      "scheme": "btih-v2",
      "infohash_v2": "a60ebe7950e6b58d88070cc07892a219116fc2eb40cd463ef0bc26916d794bbf",
      "torrent_name": "olmicro-150m-step-000000000500",
      "piece_length": 16777216,
      "is_multi_file": true,
      "magnet_uri": "magnet:?xt=urn:btmh:1220a60ebe7950e6b58d88070cc07892a219116fc2eb40cd463ef0bc26916d794bbf&dn=olmicro-150m-step-000000000500",
      "web_seeds": [
        "https://community-mirror.example.net/ck/checkpoints/"
      ]
    },
    {
      "scheme": "https",
      "url": "https://community-mirror.example.net/ck/checkpoints/olmicro-150m-step-000000000500/",
      "supports_range": true,
      "bep19_webseed": true,
      "mirror_operator": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby"
    }
  ],
  "license_spdx": "Apache-2.0",
  "sponsorship": {
    "paykit_version": "0.2",
    "payee_pubkey": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby",
    "network_profile": "phase_0_staging",
    "network_mode": "regtest",
    "required_app_id": "j1jhnkfes7ptm7a1q7om57qath",
    "accepted_endpoint_identifiers": [
      "btc-regtest-p2tr",
      "btc-lightning-bolt12"
    ],
    "allowance_policy_hint": {
      "suggested_period": "weekly",
      "suggested_per_payment_amount": {
        "asset": "btc",
        "value": "0.00025"
      },
      "suggested_period_cap_amount": {
        "asset": "btc",
        "value": "0.001"
      },
      "pause_on_non_healthy": true
    }
  },
  "signature": {
    "alg": "Ed25519",
    "signer": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby",
    "canonicalization": "JCS-RFC8785",
    "canonical_storage_path": "/pub/common-knowledge/v1/forks/olmicro-150m-diloco/003664FYR8Y00.json",
    "payload_blake3": "524b1c17adba4128c71ed41d57b04ab26bc5817a10a8a19bc9645b2fa786c7cf",
    "sig": "Bs4MgLgfAq9eXiCAGBGSaOvSn10SiUVeT0rBFFWuFLqRBAUJU9XlxbGto7_xPkiX_qez1tzgPQb0N4zJaGByAQ"
  }
}
```

### 6.18 `MetadataTorrentDescriptor` (`common-knowledge.metadata-torrent.v1`)

```json
{
  "schema_version": "common-knowledge.metadata-torrent.v1",
  "project_slug": "olmicro-150m-diloco",
  "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "project_dht_topic_hex": "0e432aa65e38435708d5cf3b4a122a2e75e8580c",
  "publisher_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
  "created_at": 1797779000000000,
  "btih_v2": "722abd62354de1f3bc45a113af2d1a6d933969d2f8bfda5717d519e2fd16f1c8",
  "torrent_name": "ck-meta-olmicro-150m-diloco",
  "piece_length": 16384,
  "https_records_base_urls": [
    "https://mirror-a.example.org/ck/records/",
    "https://mirror-b.example.net/ck/records/"
  ],
  "records": [
    {
      "canonical_storage_path": "/pub/common-knowledge/v1/attestations/olmicro-150m-diloco/d20261220/0036645WWK300.json",
      "author_pubkey": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry",
      "byte_length": 2005,
      "sha256": "2e99b1827751354f2cf6aaaaa6eaa30e4b6b4043d1e57f5bdf949a33758e1c99",
      "blake3": "ea735339c864bbe0a85c24000943ed2c940cc83638450fb63bb94ee47c25f27a",
      "pieces_root": "2e99b1827751354f2cf6aaaaa6eaa30e4b6b4043d1e57f5bdf949a33758e1c99"
    },
    {
      "canonical_storage_path": "/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000000/003663Y2HQE00.json",
      "author_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
      "byte_length": 8205,
      "sha256": "6270b1d03aa1b463e42c3c1a640ba127a761080d92f240457ec31a2d4679c061",
      "blake3": "1f3d2321540985553cf2a624125430264b4abd68f9eafbb93d33e34ae560c8e4",
      "pieces_root": "6270b1d03aa1b463e42c3c1a640ba127a761080d92f240457ec31a2d4679c061"
    },
    {
      "canonical_storage_path": "/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036643NBRX00.json",
      "author_pubkey": "wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay",
      "byte_length": 10448,
      "sha256": "8670915650e5591536b259cb0c2b39a05e53d4514d12b1fa15741074ffb87118",
      "blake3": "41653705af07e5f1db220fce5d7e7f1ff6e509c7b86cfb15caba32105a92203a",
      "pieces_root": "8670915650e5591536b259cb0c2b39a05e53d4514d12b1fa15741074ffb87118"
    },
    {
      "canonical_storage_path": "/pub/common-knowledge/v1/datasets/olmicro-150m-diloco/B0TPH2V3XMW4TXR3NW030MQHT8.json",
      "author_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
      "byte_length": 7041,
      "sha256": "110f92cc6a43da18ba157ee1e63ea82ffe0a930d85c51cf2a53dde981fa7eb24",
      "blake3": "7a4f1152dff2f557b9cc8509c56aa1ecf7d237ef27a35ada8783448795dd3427",
      "pieces_root": "110f92cc6a43da18ba157ee1e63ea82ffe0a930d85c51cf2a53dde981fa7eb24"
    },
    {
      "canonical_storage_path": "/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
      "author_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
      "byte_length": 4534,
      "sha256": "5c5250a4a1af6d8e096b03df96e7195a5082ed2f05b65eba85ef9aa2a894905b",
      "blake3": "aee0fc6253f1b557abc745cf11a4d4ccf4216de3d10993208ef148038ee03961",
      "pieces_root": "5c5250a4a1af6d8e096b03df96e7195a5082ed2f05b65eba85ef9aa2a894905b"
    },
    {
      "canonical_storage_path": "/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
      "author_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
      "byte_length": 2423,
      "sha256": "b2005e9c64d7d15ba4cf829a87f79466f322c2769627d59262c6e2922badf0a9",
      "blake3": "d06caa2390ad5781a502f9033a313ffd7cde3752a78e6909c0d8469c2d3bbdd5",
      "pieces_root": "b2005e9c64d7d15ba4cf829a87f79466f322c2769627d59262c6e2922badf0a9"
    },
    {
      "canonical_storage_path": "/pub/common-knowledge/v1/releases/olmicro-150m-diloco/v0-1-0-olmicro-150m.json",
      "author_pubkey": "wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay",
      "byte_length": 6203,
      "sha256": "4eb457dcb74dd64008eba69a2087def1ba86ccaf947f24955fd87e8c97d4b448",
      "blake3": "e46f07800fe2bcc6e51fb91bd160c6f02f1ab8aa7d3977edc42e88e2cdfa118a",
      "pieces_root": "4eb457dcb74dd64008eba69a2087def1ba86ccaf947f24955fd87e8c97d4b448"
    }
  ],
  "publisher_signature": {
    "alg": "Ed25519",
    "signer": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
    "canonicalization": "JCS-RFC8785",
    "sig": "HIqhjB5S7QxRPumv4LsHiV6FiC5jfaG6lje7N3FsnPvYHRe-vfcJjYBS-WFFDq_cUzEfZOrCpQDxBg0_qU9-Aw"
  }
}
```

### 6.19 Private `/priv/common-knowledge/v1/` Decrypted Payload Examples (`PG-P2-06`)

#### `PrivateNodePolicy`

Encrypted storage path: `/priv/common-knowledge/v1/policies/a1b2c3d4e5f60718/node-policy.json.enc`

```json
{
  "schema_version": "common-knowledge.priv.node_policy.v1",
  "device_id": "a1b2c3d4e5f60718",
  "updated_at": 1797768000000000,
  "state_seq": 1,
  "min_mirrors_k_floor": 3,
  "min_wot_attestations_m_floor": 2,
  "max_verifier_hops": 2,
  "exclude_self_attestation": true,
  "auto_fork_mode": "manual_only",
  "auto_fork_quorum_score": 4,
  "max_upload_kbps": 20000,
  "allow_seeding": false,
  "allow_private_ip_mirrors": false,
  "trusted_seed_pubkeys": [
    "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry"
  ],
  "local_excluded_pubkeys": []
}
```

#### `PrivateSponsorAllowances`

Encrypted storage path: `/priv/common-knowledge/v1/policies/a1b2c3d4e5f60718/sponsor-allowances.json.enc`

```json
{
  "schema_version": "common-knowledge.priv.sponsor_allowances.v1",
  "device_id": "a1b2c3d4e5f60718",
  "updated_at": 1797768000000000,
  "state_seq": 1,
  "allowances": [
    {
      "allowance_id": "550e8400-e29b-41d4-a716-446655440000",
      "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
      "experiment_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
      "bound_payee_pubkey": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
      "bound_network_mode": "regtest",
      "bound_asset": "btc",
      "max_per_payment_sats": 50000,
      "max_total_sats_per_period": 200000,
      "max_executions_per_period": 4,
      "period": "weekly",
      "lifetime_sats_cap": 1000000,
      "allowance_expires_at": 1800360000000000,
      "pause_on_non_healthy": true,
      "allowance_end_after_pause_sec": 86400
    }
  ]
}
```

#### `PrivateFsmState`

Encrypted storage path: `/priv/common-knowledge/v1/state/olmicro-150m-diloco/a1b2c3d4e5f60718.json.enc`

```json
{
  "schema_version": "common-knowledge.priv.fsm_state.v1",
  "device_id": "a1b2c3d4e5f60718",
  "project_slug": "olmicro-150m-diloco",
  "project_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json",
  "experiment_uri": "pubky://4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/003663WYSAB00.json",
  "state_seq": 2,
  "prev_state_blake3": "67272f37a307dcebcc22e75d0f493dfbc11f2f445bbebb65ea9423c9b564d8e6",
  "updated_at": 1797773400000000,
  "fsm_state": "HEALTHY",
  "hard_violation_locked": false,
  "hard_violation_evidence_blake3": null,
  "local_connectivity": "ONLINE",
  "local_checkpoint_seq": 1,
  "local_step": 500,
  "last_verified_checkpoint_uri": "pubky://wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036643NBRX00.json",
  "last_verified_checkpoint_blake3": "41653705af07e5f1db220fce5d7e7f1ff6e509c7b86cfb15caba32105a92203a",
  "last_verified_bundle_merkle_blake3": "3a539743dbf8dcd9c3907f21482f4bb9b847b9fc63fb8393a373acc1d476c5a6",
  "warning_deadline_unix_ms": null,
  "pause_started_unix_ms": null,
  "allowance_end_deadline_unix_ms": null,
  "healthy_since_unix_ms": 1797773400000,
  "fork_target_uri": null,
  "nonce_write_counter": 2
}
```

### 6.20 BEP 52 Tail-Piece and Boundary Golden Vectors (`RP-P1-01`)

All non-empty payloads below consist of repeating ASCII byte `0x43` (`'C'`) at `piece_length = 262,144` (`16` blocks of `16,384` B per piece). Implementations MUST match every `pieces_root` and `piece_layers` hash verbatim (for reference, `262,145` bytes of `0x00` yields tail piece hash `ef17877cf56ea920475ea1f1c670af8f2db9cea862880857d45d49efb5847be1` under full-piece tail padding).

```json
[
  {
    "file_size_bytes": 0,
    "fill_byte_hex": null,
    "piece_length": 262144,
    "pieces_root": null,
    "piece_layers_count": 0,
    "piece_layers": [],
    "has_piece_layers": false
  },
  {
    "file_size_bytes": 1,
    "fill_byte_hex": "43",
    "piece_length": 262144,
    "pieces_root": "6b23c0d5f35d1b11f9b683f0b0a617355deb11277d91ae091d399c655b87940d",
    "piece_layers_count": 0,
    "piece_layers": [],
    "has_piece_layers": false
  },
  {
    "file_size_bytes": 16384,
    "fill_byte_hex": "43",
    "piece_length": 262144,
    "pieces_root": "b42f02fe1b690a8fa6e266af59e212456f1085c09902ccee29572bf938ff3464",
    "piece_layers_count": 0,
    "piece_layers": [],
    "has_piece_layers": false
  },
  {
    "file_size_bytes": 16385,
    "fill_byte_hex": "43",
    "piece_length": 262144,
    "pieces_root": "8b7759a4d4c047ffd5ef64667b81316bd3607512af0bcce86c5e87ff83aa0ac5",
    "piece_layers_count": 0,
    "piece_layers": [],
    "has_piece_layers": false
  },
  {
    "file_size_bytes": 262144,
    "fill_byte_hex": "43",
    "piece_length": 262144,
    "pieces_root": "0e206164c9248165818df42277dec4abedd5abf46d935cefd6a69b9c0c77a894",
    "piece_layers_count": 0,
    "piece_layers": [],
    "has_piece_layers": false
  },
  {
    "file_size_bytes": 262145,
    "fill_byte_hex": "43",
    "piece_length": 262144,
    "pieces_root": "4158282504775660393c9ec1e41c99d1cc97fdfb8940d4d1c013dbd4a868f17b",
    "piece_layers_count": 2,
    "piece_layers": [
      "0e206164c9248165818df42277dec4abedd5abf46d935cefd6a69b9c0c77a894",
      "91c9552edcf9ddb1aa66a6e54cf856a8dd5eca23279d18c52f85677d87dbe5ff"
    ],
    "has_piece_layers": true
  },
  {
    "file_size_bytes": 524289,
    "fill_byte_hex": "43",
    "piece_length": 262144,
    "pieces_root": "466d1fcda47f6f16c9fb40de42fdcb9e78239ee7cb08a4e674e929f240f13aed",
    "piece_layers_count": 3,
    "piece_layers": [
      "0e206164c9248165818df42277dec4abedd5abf46d935cefd6a69b9c0c77a894",
      "0e206164c9248165818df42277dec4abedd5abf46d935cefd6a69b9c0c77a894",
      "91c9552edcf9ddb1aa66a6e54cf856a8dd5eca23279d18c52f85677d87dbe5ff"
    ],
    "has_piece_layers": true
  }
]
```

### 6.21 Adversarial JCS, Duplicate-Key, Base64url, and Strict Ed25519 Vectors (`V1-P2-01`, `V1-P2-04`, `V1-P2-05`)

```json
{
  "non_bmp_utf16_jcs": {
    "input_keys_utf8_order": [
      "\\uE000",
      "\\U00010000"
    ],
    "expected_rfc8785_jcs_hex": "7b22f0908080223a226e6f6e5f626d705f737572726f67617465222c22ee8080223a22626d705f707269766174655f757365227d",
    "expected_blake3": "a0ca941664da211c032cd4465eadded44c3d216f00c60e93f740a472abe4e2e4",
    "rule": "RFC 8785 sorts object keys by UTF-16 code units, so U+10000 (0xD800 0xDC00) precedes U+E000 (0xE000)."
  },
  "duplicate_json_key_rejection": {
    "raw_json": "{\"a\":1,\"a\":2}",
    "expected_result": "REJECT_DUPLICATE_KEY"
  },
  "non_canonical_base64url_pad_bits": {
    "valid_sig": "LIKri-HXdgY0CWSbaA1BcnLdbufVwVfaxn7OLOgxpMSre1ClEn8IrFw_AdWOVwM-vdIHdNngYWtNaf6ZkfBWAQ",
    "mutated_non_canonical_sig": "LIKri-HXdgY0CWSbaA1BcnLdbufVwVfaxn7OLOgxpMSre1ClEn8IrFw_AdWOVwM-vdIHdNngYWtNaf6ZkfBWAR",
    "expected_result": "REJECT_NON_CANONICAL_BASE64URL"
  },
  "small_order_ed25519_identity_point": {
    "pubkey_hex": "0100000000000000000000000000000000000000000000000000000000000000",
    "pubkey_z32": "yryyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy",
    "expected_result": "REJECT_VERIFY_STRICT_RFC8032"
  }
}
```

---

## 7. Subjective Web-of-Trust, Nexus-less Discovery Crawl, and Paykit v0.2 Sponsorship Gating

### 7.1 Subjective Web-of-Trust Filtering and Independence Controls (`pubky-social-specs` v1.0.0, `V1-P1-04`)

Common Knowledge uses zero global ranking or centralized moderation. Every node computes trust locally from its own `PubkyId` (`hop 0`) over `pubky-social-specs` v1.0.0 records:

1. **Follows (`/pub/social/v1/follows/{followee}.json`):** Hop-bounded directed trust graph (`hop 0` self, `hop 1` direct follows, `hop 2` follows-of-follows; default `max_verifier_hops = 2`, `maxUsers = 2000`).
2. **Private Mutes (`/priv/social/v1/mutes/{mutee}.json`):** Hard local exclusion (`setExcluded`), synced via the authenticated private stream (Section 7.2) so muted identities are excluded from discovery, verifier quorums, mirror diversity counts, and fork scoring.
3. **Tags (`/pub/social/v1/tags/{tagId}.json`):** Always write tags under `/pub/social/v1/tags/` using `buildTag(owner, ckUri, label)` (`AllowedSchemes::Universal`, max 1,024 code points, `/priv/` forbidden):
   - Positive tags: `ck-verified`, `ck-reproduced`, `ck-audited`, `ck-mirror`, `ck-recommended`, `ck-fork-ok`.
   - Negative tags: `ck-stalled`, `ck-license-fail`, `ck-pickle-fail`, `ck-diverged`, `ck-spam`.
   - Verified tag example (`/pub/social/v1/tags/S5Z5XCR95V8A4KJ16Q5FWVV5ER.json`):

```json
{
  "uri": "pubky://wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay/pub/common-knowledge/v1/checkpoints/olmicro-150m-diloco/003663WYSAB00/s000000000500/0036643NBRX00.json",
  "label": "ck-verified",
  "created_at": 1797773400000000
}
```

4. **Collections (`/pub/social/v1/posts/{postId}/{editId}.json`, `kind: "collection"`):** Curated lists of up to 100 `{ uri, note? }` items pointing directly to `ProjectRecord`, `ReleaseRecord`, and `ForkRecord` URIs.
5. **Mirror Independence, Externally Issued Expiring Challenges, and Periodic Full Retrieval (`V1-P1-04`):**
   - Deduplicate independent mirrors strictly across ALL THREE axes simultaneously: (a) distinct `mirror_operator` `PubkyId` (1 operator operating across 2 prefixes, 2 domains, or both `btih-v2` and `https` counts at most **ONCE**), (b) distinct `/24` IPv4 or `/48` IPv6 network prefix (and ASN where resolvable), and (c) distinct HTTPS registrable domain / storage origin. Exclude self-mirroring completely: `mirror_operator` MUST NOT equal `project.author_pubkey`, `experiment.coordinator_pubkey`, or `checkpoint.author_pubkey`.
   - Require signed `ContributionRecord` (`kind: "mirror_receipt"`) records carrying an externally issued, unpredictable, expiring challenge (`bep52_challenge_proof`): `challenger_pubkey != author_pubkey`, `challenger_pubkey != mirror_operator`, random 32-byte `challenge_nonce`, exact `target_record_blake3`, `endpoint_uri`, `issued_at <= created_at <= expires_at`, max challenge window `expires_at - issued_at <= 3,600,000,000` microseconds (`3,600,000 ms`), and strict RFC 8032 Ed25519 `challenger_signature` over `b"common-knowledge-mirror-challenge-v1\x00" || utf8(JCS({ challenger_pubkey, challenge_nonce, target_record_blake3, endpoint_uri, issued_at, expires_at }))`.
   - **Mandatory Periodic Full-Retrieval Verification:** Independent WoT verifiers MUST perform full-bundle retrieval and SHA-256 + BLAKE3 + BEP 52 verification at least once every **`86,400 s` (24 h)**. Any `mirror_receipt` older than `86,400 s` without a fresh full-retrieval verification expires from `P_mirrors_ok`. Explicitly classify remote availability checks as probabilistic possession signals rather than absolute cryptographic proofs.
6. **Subjective Verifier Quorum (`m`, `V1-P1-03`, `V1-P1-04`):**
   - A `ReproductionAttestation` counts toward `m` ONLY IF: (a) `author_pubkey` is within `max_verifier_hops`, NOT muted, and NOT equal to the checkpoint's `author_pubkey` or `ExperimentRecord.coordinator_pubkey` (when `exclude_self_attestation == true`), (b) `verdict == "pass"` with `failure_reasons` empty and ALL boolean checks `true`, (c) `continuation_test.executed == true`, `continuation_test.passed == true`, and `resumed_steps >= 20` for `launch_gate` (or `>= 1` for `smoke`), (d) recomputed `abs_delta(t)` and `rel_delta(t)` (with `1e-8` denominator guard) satisfy the locked hardware-class parity matrix (Section 4.2), and (e) counts are deduplicated by `author_pubkey` AND enforce operator / homeserver diversity across **both hop-1 and hop-2** WoT verifiers (at most 1 counted verifier per homeserver domain / operator cluster across all hops). Local operator floors (`min_mirrors_k_floor`, `min_wot_attestations_m_floor`) ALWAYS override lower remote experiment defaults.
7. **Zero-RCE Tag, Case C Quarantine, and Untrusted Accelerator Boundary (`OL11`, `OL13`):**
   - `/pub/social/v1/tags/` records (`pubky-social-specs` `v1.0.0`, never legacy `pubky-app-specs`) and any opt-in **`pubky-nexus`**, **Nexus Scout**, or **`pubky/pinakes`** (`MIT`) query results are strictly **untrusted discovery hints only**.
   - Clients MUST verify strict RFC 8032 Ed25519 (`verify_strict`) signatures, publisher authorization (Section 2.3), and `OL9` Three-Ring SPDX licenses **locally** before accepting any candidate record returned by an accelerator, with automatic fallback to sovereign **`@synonymdev/pubky-indexer`** (`CommonKnowledgeDomain`) whenever an external accelerator is unavailable. Clients MUST exclude `pubky/pinakes` optional `ODbL` catalogues and repo-only Hugging Face identifiers from training/verification pipelines, and MUST compile only a typed declarative query AST against any Phase 1+ accelerator (never executing raw LLM-generated Cypher).
   - **Hard Zero-RCE and Non-Authority Rule:** Social tags **NEVER** authorize code execution (only pinned `code_pin` digests and locally approved container/sandbox configurations authorize execution), **NEVER** establish checkpoint or dataset trust, **NEVER** override a failing `ck-verifier` execution (Case C conflict quarantine: a failing independent rerun blocks inclusion regardless of positive tag count), and **NEVER** trigger `P_hard_violation` FSM transitions.

### 7.2 Nexus-less Discovery Crawl (`@synonymdev/pubky-indexer` `v0.3.0`, `V1-P1-07`)

Common Knowledge nodes crawl directly from followed homeservers without any Nexus dependency by registering `CommonKnowledgeDomain` alongside `createSocialDomain` on `@synonymdev/pubky-indexer`:

1. **`CommonKnowledgeDomain` `PathGroup` Layout:**
   - `ck_projects`: `paths: ["/pub/common-knowledge/v1/projects/"]`, `history: "full"`, `needsBody: "render"`.
   - `ck_experiments`: `paths: ["/pub/common-knowledge/v1/experiments/"]`, `history: "full"`, `needsBody: "render"`.
   - `ck_datasets`: `paths: ["/pub/common-knowledge/v1/datasets/"]`, `history: "full"`, `needsBody: "later"`.
   - `ck_checkpoints`: `paths: ["/pub/common-knowledge/v1/checkpoints/"]`, `history: "window"`, `needsBody: "render"`.
   - `ck_contributions`: `paths: ["/pub/common-knowledge/v1/contributions/"]`, `history: "window"`, `needsBody: "later"`.
   - `ck_attestations`: `paths: ["/pub/common-knowledge/v1/attestations/"]`, `history: "window"`, `needsBody: "later"`.
   - `ck_releases_forks`: `paths: ["/pub/common-knowledge/v1/releases/", "/pub/common-knowledge/v1/forks/"]`, `history: "full"`, `needsBody: "render"`.
2. **Public and Authenticated Private `/events-stream` Subscriptions (`V1-P1-07`):**
   - **Public WoT stream (4 paths `<= MAX_EVENT_STREAM_PATHS = 5`):** `path=/pub/common-knowledge/v1/`, `path=/pub/social/v1/follows/`, `path=/pub/social/v1/tags/`, `path=/pub/social/v1/posts/`. Batch up to 50 users per homeserver, `limit <= 1000`, `<= 1 req/s` poll cadence, numeric Postgres `BIGINT` cursors.
   - **Authenticated single-owner private stream (2 paths `<= 5`):** `user=<self_z32>&path=/priv/social/v1/mutes/&path=/priv/common-knowledge/v1/state/&live=true` with Bearer grant auth attached and `/priv/social/v1/mutes/:rwe` included in the 5-scope compact grant (Section 2.4) so the client can decrypt its own mutes. On clean stream closure (Bearer `<= 1 h` expiry or revocation), refresh grant session and reconnect from the last persisted numeric cursor.
   - `reduce` verifies BLAKE3 `content_hash`, strict I-JSON parsing, Draft 2020-12 schema conformance, RFC 8032 `verify_strict` Ed25519 signature, path/body equality, publisher authorization (`V1-P0-01`), and Three-Ring SPDX rules before indexing any record.
   - Saved index state lives under `/priv/common-knowledge/v1/index/8/g<tag>/...` using `createIndexSealer` natively (`savedBudgetBytes = 8 MB`, WebDAV `LOCK` on `indexer.lock`).
3. **Offline Metadata Micro-Torrent (`MetadataTorrentDescriptor`) and BEP 19 Records Fallback (`V1-P1-02`, `V1-P1-07`):**
   - Every Credible-Exit checkpoint torrent bundle includes `meta/records_bundle.jsonl` containing strictly **prior and referenced** signed JCS records (`ProjectRecord`, `ExperimentRecord`, `DatasetManifest`, parent `CheckpointManifest`, active `PublisherDelegation`, and referenced `ContributionRecord`s) sorted by `canonical_storage_path`, NEVER the current `CheckpointManifest` being signed.
   - To distribute the current `CheckpointManifest` and all live project records offline when origin homeservers and Nexus are unreachable, coordinators and mirrors publish a signed **`MetadataTorrentDescriptor`** (`common-knowledge.metadata-torrent.v1`, Section 5.10) with fixed **`piece_length = 16384`** and a canonical file tree of individual signed `.json` records indexed strictly by `canonical_storage_path` (without leading `/`, e.g., `pub/common-knowledge/v1/checkpoints/...`).
   - **Discovery and Retrieval Handshake:**
     1. Advertise `btih_v2` (and descriptor hash) via a signed BEP 44 mutable item or signed project topic announcement on the shared `mainline::AsyncDht` topic `SHA-256(b"common-knowledge-project-dht-v1\x00" || utf8(project_uri))[0..20]` (`0e432aa65e38435708d5cf3b4a122a2e75e8580c` for the golden project), announcing the node's explicit BitTorrent TCP/uTP listen port (never the DHT UDP port).
     2. **Mandatory Pre-Network Descriptor Verification:** Upon obtaining a candidate `MetadataTorrentDescriptor` (from DHT, peer exchange, or `<base_no_slash>/<torrent_name>.descriptor.json`), verifiers MUST first check strict duplicate-key-rejecting I-JSON schema validity (`Section 5.10`), confirm `publisher_signature.signer == publisher_pubkey`, verify `publisher_pubkey` is authorized for `project_uri` under Section 2.3 (`ProjectRecord.author_pubkey`, `ExperimentRecord.coordinator_pubkey`, or a valid non-expired `PublisherDelegation` delegate), and verify `publisher_signature.sig` (`86`-char canonical Base64url encoding `64` raw Ed25519 bytes) against `publisher_pubkey` with strict RFC 8032 `verify_strict` over exact preimage `b"common-knowledge-metadata-torrent-v1\x00" || utf8(JCS(descriptor_without_publisher_signature))` BEFORE dialing `btih_v2`, requesting `.torrent` metainfo, or fetching any URL in `https_records_base_urls`. Tampered or unauthorized descriptors are dropped immediately and never trigger `P_hard_violation`.
     3. Peers connect over BitTorrent v2, fetch the `info` dictionary via **BEP 9 / BEP 10 `ut_metadata`**, assert `SHA-256(bencode(info)) == btih_v2`, fetch and verify BEP 52 **`piece layers`** (and single-leaf `pieces_root` for records `<= 16 KiB`) before writing any file, then verify every `.json` record's embedded Ed25519 signature (`b"common-knowledge-record-v1\x00"`), path/body equality, and publisher authorization (`V1-P0-01`).
     4. **BEP 19 HTTPS Records Fallback:** Independent HTTPS mirrors listed in `https_records_base_urls` (for example `https://mirror-a.example.org/ck/records/`) serve each entry `r` in `records[]` at the exact deterministic URL `strip_trailing_slash(base_url) + r.canonical_storage_path` (for example `https://mirror-a.example.org/ck/records/pub/common-knowledge/v1/checkpoints/...json`), the descriptor at `strip_trailing_slash(base_url) + "/" + torrent_name + ".descriptor.json"`, and optional metainfo at `strip_trailing_slash(base_url) + "/" + torrent_name + ".torrent"`, verified with identical SHA-256, BLAKE3, and embedded Ed25519 checks. Corrupt peers or mirrors are quarantined without affecting the FSM.

### 7.3 Paykit v0.2 Sponsorship Discovery and Client-Side Allowance Gating (`V1-P1-06`, `PG-P1-04..07`, `V1-P2-11`)

Common Knowledge integrates with `pubky/paykit-rs` (`v0.2.0-rc1`) strictly through sovereign Homeserver discovery records and bounded local executor policy:

1. **Honest Discovery vs Active-Payment Boundary (`PG-P1-05`):**
   - PKARR resolves `_pubky.<payee_z32>` to the payee's Pubky Homeserver (Paykit defines zero custom PKARR DNS resource records).
   - **Offline-Dispatch / Static Flow:** Fetching `/pub/pubky-dispatch/v1/identity.json` and `/pub/pubky-dispatch/v1/apps/<required_app_id>.json` (`required_app_id` is a valid 26-char lowercase z-base-32 encoding of 16 bytes, `^[ybndrfg8ejkmcpqxot1uwisza345h769]{25}[acehorwy]$`) from the payee's Pubky Homeserver and sending unrequested payments to reusable `protocols.paykit.public_endpoints` (opaque UTF-8 strings) works without Pubky Dispatch uptime.
   - **Interactive / Allowance Flow:** `paykit.payment_request`, recurring billing, Allowances (`paykit.allowance_proposal`, `paykit.allowance_acceptance`, `paykit.allowance_end`), private payment lists, and Dispatch equivocation checks rely on Pubky Dispatch (`dispatch.staging.pubky.app` in Phase 0). Common Knowledge owns zero Dispatch protocol extensions and halts interactive executions if Dispatch is unreachable rather than bypassing duplicate-payment protections.
2. **Freshness, Equivocation, and Normative Table Version 1 (`V1-P2-11`, `PG-P1-04`):**
   - Verify `identity.json` (`pubky-dispatch/v1/identity`) and app certificate (`pubky-dispatch.app_cert` with plain `paykit_request` scope). Halt immediately on identity equivocation (two differing valid `identity.json` documents at the same `version`).
   - Freshness: when `expires_at` is non-null, require `now < min(updated_at + record_max_age, expires_at)`; when `expires_at` is `null`, require `now < updated_at + record_max_age` (default `record_max_age = 90 days` when omitted). Reject `updated_at` more than 5 minutes in the future. Enforce global caps of 256 endpoints and 4 MiB total payload.
   - Phase 0 conformance covers strictly the 19 normative asset/unit/network entries of Paykit Table Version 1 (`btc-lightning-bolt11/bolt12/lnurl` and `btc-{bitcoin,testnet,signet,regtest}-{p2tr,p2wpkh,p2sh,p2pkh}`) and `PaymentAmount` (`Decimal`, max 18 fraction digits). Proof profiles (`bitcoin-bolt11-preimage`, `bitcoin-bolt12-preimage`, `bitcoin-onchain-txout`) are rail extensions; **`routed-fill-v1` is strictly experimental/draft** (`experimental_paykit_features`, disabled by default in Phase 0 conformance tests).
3. **Phase 0 Network Profile and Mandatory BOLT11/BOLT12 Network Validation (`V1-P1-06`):**
   - Phase 0 clients enforce the strict Phase 0 network profile rejecting `network_mode` values outside `["regtest", "signet"]` (`mainnet` unlocks only after Track C passes per `OL8`).
   - **Lightning Network Binding:** Because `btc-lightning-bolt11` and `btc-lightning-bolt12` identifiers omit network in their identifier string, clients MUST parse every BOLT11 invoice HRP (`lnbc` mainnet, `lntb` testnet, `lntbs` signet, `lnbcrt` regtest) and BOLT12 offer `chains` TLV (genesis block hash) and reject any mismatch against `network_mode` BEFORE signing or paying.
4. **Hard Local Executor Spend Ceilings (`V1-P1-06`, `PG-P1-07`):**
   - `allowance_policy_hint` on public records is purely advisory. Before accepting any `paykit.allowance_proposal` AND before every automatic execution, every authorized sponsor executor MUST verify the accepted Paykit Allowance `terms` against the locally stored `PrivateSponsorAllowances` bounds: `max_per_payment_sats`, **`max_total_sats_per_period`**, `max_executions_per_period`, `lifetime_sats_cap`, `allowance_expires_at`, `bound_payee_pubkey`, `project_uri`, `bound_network_mode`, and `bound_asset == "btc"`. Fail closed on any mismatch.
   - Explicitly note that FSM pause gating is local executor policy (neither Dispatch nor Paykit reads Common Knowledge FSM state): every authorized executor key MUST run the Common Knowledge FSM gate, and hard revocation requires emitting `paykit.allowance_end`.

---

## 8. Deterministic 4-State Credible-Exit Auto-Pause State Machine (`V1-P0-01`, `V1-P1-01`, `V1-P1-09`, `PG-P1-15`)

Every volunteer compute node, verifier, and sponsor executor runs one deterministic 4-state FSM per tracked `(project_uri, experiment_uri)` paired with an orthogonal `local_connectivity` flag (`ONLINE` | `OFFLINE`).

### 8.1 Predicates, Stability Window, and Priority Rules

Let `latest_authorized` denote the highest-`checkpoint_seq` authorized `CheckpointManifest` (passing Section 2.3 publisher authorization) accepted into local state, and `local_step` denote `latest_authorized.global_step`.

- **Two-Stage Ingestion Filter (runs before FSM evaluation, `V1-P0-01`, `V1-P1-01`, `PG-P1-15`):**
  1. **Stage 1 (Authentication and Publisher Authority Gate):** Parse strict duplicate-key-rejecting I-JSON, verify embedded Ed25519 signature (`b"common-knowledge-record-v1\x00"`), verify path/body equality, and verify full Section 2.3 publisher authority (for both `CheckpointManifest` AND `ReleaseRecord`, including full `delegate_pubkey == author_pubkey`, `project_uri`/`project_record_blake3`, `experiment_uri`/`experiment_record_blake3`, `allowed_roles`, and `not_before <= created_at <= expires_at` checks on any `PublisherDelegation`). Any record failing Stage 1 is **dropped immediately** and NEVER enters FSM evaluation or triggers `P_hard_violation`. Transport byte errors quarantine only the offending peer or mirror.
  2. **Stage 2 (Authorized Content and Monotonicity Gate):** Only records passing Stage 1 (genuinely signed by the coordinator or a verified delegate) proceed to full Draft 2020-12 schema validation (including `RelativeSafePath` extension bans), Three-Ring SPDX, SBOM, and zero-`pickle` checks. If an authorized publisher signs a `CheckpointManifest` or `ReleaseRecord` containing a banned `.bin`/`.pkl` artifact, disallowed license, or schema violation, Stage 2 classifies it as an **authorized violation** (`P_hard_violation = true`). When a new authorized candidate checkpoint arrives, assert strictly `candidate.checkpoint_seq == local_checkpoint_seq + 1` and `candidate.global_step > local_step` (if `candidate.checkpoint_seq <= local_checkpoint_seq` or `candidate.global_step == local_step` with a differing `bundle_merkle_blake3` or `payload_blake3`, classify as **authorized equivocation**).
- **Boolean Predicates Evaluated on Every Tick (`now_sec`, monotonic `now_mono`):**
  - `P_manifest_fresh`: `latest_authorized != null` AND `now_sec <= latest_authorized.created_at_sec + max_manifest_staleness_sec` AND `latest_authorized.created_at_sec <= now_sec + 300` AND `latest_authorized.global_step >= local_step` (steady-state `==` remains `true`, closing `PG-P1-15`).
  - `P_license_clean`: Section 3.1 Three-Ring SPDX + CycloneDX 1.6 SBOM closure passed on `latest_authorized`.
  - `P_format_safe`: Section 3.2 zero-`pickle` structural validators, finite-value scans, `bundle_merkle_blake3`, and all `required_state_roles` passed on `latest_authorized`.
  - `P_mirrors_ok`: strictly deduplicated independent verified mirrors (`distinct mirror_operator`, `distinct /24 IPv4 or /48 IPv6 prefix`, `distinct HTTPS origin`, non-self) `>= max(experiment.min_independent_mirrors_k, local.min_mirrors_k_floor)` backed by externally challenged `mirror_receipt` records refreshed by full retrieval within `86,400 s`.
  - `P_attest_ok`: deduplicated WoT-trusted passing `ReproductionAttestation` count (with operator/homeserver diversity across both hop-1 and hop-2) `>= max(experiment.min_wot_attestations_m, local.min_wot_attestations_m_floor)` and zero unrefuted WoT-trusted authorized `hard_fail` attestations.
  - `P_hard_violation`: `true` ONLY IF a **Stage-1 authorized** record commits one of: (1) authorized coordinator/delegate equivocation (two distinct valid authorized `CheckpointManifest` records at the same `(experiment_uri, global_step)` or `(experiment_uri, checkpoint_seq)` with differing `bundle_merkle_blake3` or `payload_blake3`), (2) an authorized signed checkpoint or release violating schema, `RelativeSafePath`, Three-Ring SPDX, SBOM, or zero-`pickle` invariants, or (3) confirmed continuation-parity failure (`hard_fail`) on an authorized checkpoint. Social tags under `/pub/social/v1/tags/` and untrusted `pubky-nexus`, Nexus Scout, or `pubky/pinakes` responses NEVER authorize code execution, establish checkpoint trust, or trigger `P_hard_violation` (`OL11`, `OL13`).
  - `P_all_healthy`: `P_manifest_fresh && P_license_clean && P_format_safe && P_mirrors_ok && P_attest_ok && !P_hard_violation`.
  - **Bounded Stability Window (`V1-P1-09`):** `stability_window_sec = min(300, floor(0.25 * checkpoint_cadence_sec))` (minimum `60 s`). Track `healthy_since_mono`: set to `now_mono` when `P_all_healthy` transitions `false` to `true`, clear to `null` whenever `P_all_healthy` is `false`. Recovery predicate `P_stable_healthy` holds iff `healthy_since_mono != null && (now_mono - healthy_since_mono) >= stability_window_sec`.
  - **Exact `allowance_end_deadline_unix_ms` Formula:**
    - On `P_hard_violation` entry into `PAUSED`: set `pause_started_unix_ms = hard_violation_detected_at_unix_ms` and **`allowance_end_deadline_unix_ms = hard_violation_detected_at_unix_ms + 300000`** (5-minute emergency allowance revocation ceiling).
    - On grace-timeout entry from `WARNING` into `PAUSED` (`!P_hard_violation`): set `pause_started_unix_ms = now_unix_ms` and **`allowance_end_deadline_unix_ms = pause_started_unix_ms + (allowance_end_after_pause_sec * 1000)`**.
- **Total Deterministic Rule Evaluation Priority (highest first):**
  1. `P_hard_violation == true` (latches `hard_violation_locked = true`, sets `allowance_end_deadline_unix_ms = hard_violation_detected_at_unix_ms + 300000`, and enters `PAUSED` immediately).
  2. Explicit operator fork approval OR verified `AUTO_FOLLOW_QUORUM` fork acceptance (enters terminal `FORKED`).
  3. `local_connectivity == OFFLINE` (orthogonal flag: holds FSM state unchanged, freezes `warning_deadline`, suspends outbound compute submissions and Paykit executions, emits zero negative tags; resumes normal tick evaluation when `ONLINE`).
  4. In `WARNING`: timeout `now_mono >= warning_deadline` (strict `>=`) ALWAYS evaluates BEFORE recovery `P_stable_healthy` (eliminating boundary ambiguity).
  5. Remaining state-specific transitions below.

### 8.2 Complete Deterministic 4-State Transition Table

| Current State | Priority-Ordered Trigger (`local_connectivity == ONLINE`) | Next State | Compute Worker Action | Paykit v0.2 Allowance Action | BitTorrent v2 Seeding Action |
| --- | --- | --- | --- | --- | --- |
| `HEALTHY` | `P_hard_violation == true` | `PAUSED` | Halt compute immediately; latch `hard_violation_locked = true`; persist evidence hash | Suspend all executions immediately; set `allowance_end_deadline_unix_ms = hard_violation_detected_at_unix_ms + 300000` | Continue seeding last verified clean bundle prior to violation |
| `HEALTHY` | Operator approves valid `ForkRecord` | `FORKED` | Stop parent compute; spawn new FSM for fork URI | Emit `paykit.allowance_end` for parent; require explicit approval for any new fork allowance | Seed exit checkpoint and begin seeding fork bundle (if `allow_seeding`) |
| `HEALTHY` | `!P_hard_violation` AND `!P_all_healthy` | `WARNING` | Finish current inner step locally; halt contribution publishing; set `warning_deadline = now_mono + grace_sec`; clear `healthy_since_mono` | Defer all automatic executions | Continue seeding last verified clean bundle |
| `HEALTHY` | `P_all_healthy == true` | `HEALTHY` | Continue training and publishing `ContributionRecord` | Execute within local `PrivateSponsorAllowances` bounds | Continue seeding verified bundles (if `allow_seeding`) |
| `WARNING` | `P_hard_violation == true` | `PAUSED` | Halt compute immediately; latch `hard_violation_locked = true`; clear `warning_deadline` | Suspend all executions; set `allowance_end_deadline_unix_ms = hard_violation_detected_at_unix_ms + 300000` | Continue seeding last verified clean bundle |
| `WARNING` | Operator approves valid `ForkRecord` | `FORKED` | Stop parent compute; spawn new FSM for fork URI | Emit `paykit.allowance_end` for parent | Seed exit checkpoint and fork bundle |
| `WARNING` | `now_mono >= warning_deadline` | `PAUSED` | Halt compute immediately; preserve local exit snapshot; set `pause_started_unix_ms = now_unix_ms` | Suspend all executions; set `allowance_end_deadline_unix_ms = pause_started_unix_ms + allowance_end_after_pause_sec * 1000` | Continue seeding last verified clean bundle |
| `WARNING` | `now_mono < warning_deadline` AND `P_stable_healthy == true` | `HEALTHY` | Resume compute and contribution publishing; clear `warning_deadline` | Resume deferred executions within local period caps | Continue seeding verified bundles |
| `WARNING` | `now_mono < warning_deadline` AND `!P_stable_healthy` | `WARNING` | Remain in warning standby; update `healthy_since_mono` | Keep executions deferred | Continue seeding last verified clean bundle |
| `PAUSED` | Operator approves valid `ForkRecord` OR (`auto_fork_mode == "auto_follow_quorum"` AND `P_auto_fork_ready`) | `FORKED` | Terminate parent tracking; spawn fresh FSM on fork's `(new_project_uri, new_experiment_uri)` | Emit `paykit.allowance_end` for parent; NEVER silently transfer allowance to fork payee | Seed exit checkpoint and fork bundle |
| `PAUSED` | `hard_violation_locked == false` AND `P_stable_healthy == true` | `HEALTHY` | Resume compute and contribution publishing; clear `pause_started_unix_ms` and `allowance_end_deadline_unix_ms` | Resume allowance only if `paykit.allowance_end` was not yet sent | Continue seeding verified bundles |
| `PAUSED` | `hard_violation_locked == true` OR `!P_stable_healthy` | `PAUSED` | Remain halted; if `now_unix_ms >= allowance_end_deadline_unix_ms`, emit `paykit.allowance_end` | Remain suspended or ended | Continue seeding last verified clean bundle |
| `FORKED` | Any subsequent event on parent `(project_uri, experiment_uri)` | `FORKED` | Terminal for parent subscription | Terminal; parent allowance remains ended | Optional long-term archival seeding of exit checkpoint |

### 8.3 Verified `AUTO_FOLLOW_QUORUM` Fork Policy and Edge Cases (`V1-P1-09`)

1. **`AUTO_FOLLOW_QUORUM` (`P_auto_fork_ready`, disabled by default: `auto_fork_mode = "manual_only"`):**
   - Evaluates `true` for a candidate `ForkRecord` ONLY WHEN ALL of the following hold:
     - Parent FSM is in `PAUSED`.
     - `fork.parent_checkpoint_uri`, `fork.parent_checkpoint_blake3`, and `fork.parent_bundle_merkle_blake3` match this client's last verified clean checkpoint prior to pause (or a verified clean ancestor on the paused lineage).
     - `fork.fork_lineage` contains zero cycles and zero duplicates, and every referenced `new_project_uri`, `new_experiment_uri`, and `new_checkpoint_uri` matches its pinned `*_blake3` digest, passes publisher authorization, Three-Ring SPDX, SBOM, zero-`pickle`, and `btih-v2` + `https` reachability checks.
     - Passing, independently signed `ReproductionAttestation` records (`common-knowledge.attestation.v1`, `verdict == "pass"`) strictly bound to the fork's initial checkpoint (`target_uri == fork.new_checkpoint_uri`, `target_record_blake3 == fork.new_checkpoint_blake3`, and `target_bundle_merkle_blake3 == new_checkpoint.bundle_merkle_blake3`) with verified reachable `btih-v2` and `https` locators and verified parity series (`loss_ref` and `loss_repro` matching `resumed_steps` and profile bounds) achieve a subjective WoT score from distinct non-muted attestors (`hop 1` weight `2`, `hop 2` weight `1`, capped at 1 per identity and 1 hop-2 identity per homeserver domain) of `>= auto_fork_quorum_score` (default `4`) AND include at least one `hop 1` attestor.
     - **Zero Social-Tag-Only Fork Authorization (`OL11`):** `/pub/social/v1/tags/` (`ck-fork-ok`) are strictly discovery hints and optional advisory filters; social tags MUST NEVER by themselves satisfy `P_auto_fork_ready`, authorize code execution, or override deterministic `ReproductionAttestation` verification.
   - Deterministic tie-breaking across multiple eligible forks: highest WoT score, then earliest verified `created_at`, then lexicographically smallest `timestamp_id`. Sponsor Paykit allowances NEVER auto-transfer to a fork's `payee_pubkey`.
2. **Genesis Bootstrap:** Coordinator MUST publish an authorized step-0 genesis `CheckpointManifest` (`checkpoint_seq = 0`, `global_step = 0`, null parent fields) before volunteer compute begins.
3. **Crash-Safe Persisted Deadlines (`V1-P1-05`, `V1-P1-09`):** Persist `state_seq`, `prev_state_blake3`, `hard_violation_locked`, `warning_deadline_unix_ms`, `pause_started_unix_ms`, `allowance_end_deadline_unix_ms`, and `healthy_since_unix_ms` atomically to local OS WAL AND encrypted `/priv/common-knowledge/v1/state/{projectSlug}/{deviceId}.json.enc`. On restart, recompute remaining monotonic timers from persisted wall deadlines clamped to `[0, grace_sec]` (never extending deadlines on clock rollback).

---

## 9. Phase 0 Design-Review Remediation Crosswalk (Round 1 and Round 2)

Every `v1-protocol` and `pubky-governance` finding affecting this specification across Phase 0 Round 1 and Round 2 design reviews is closed below:

| Finding IDs | Closure Section(s) | Summary of Remediated Contract |
| --- | --- | --- |
| `V1-P0-01`, `V1-P1-01`, `PG-P1-15` (R2 #1) | 2.3, 5.1, 5.5, 5.8, 6.7, 6.11, 8.1, 8.2 | Full checkpoint-equivalent `PublisherDelegation` bindings on BOTH `CheckpointManifest` AND `ReleaseRecord` (`delegate_pubkey == author_pubkey`, `project_uri`/`project_record_blake3`, `experiment_uri`/`experiment_record_blake3`, `allowed_roles`, `not_before <= created_at <= expires_at`, `verify_strict`); Stage-1 drops unauthorized records before FSM ingestion; Stage-2 catches authorized `.bin`/`.pkl`/license violations; steady-state `>=` `P_manifest_fresh` |
| `V1-P1-02`, `HP-P1-02`, `HP-P1-07`, `V1-P2-10` (R2 #3) | 4.2, 5.1, 5.5, 6.5, 6.7, 7.2 | Cycle-free `meta/records_bundle.jsonl` (strictly prior/referenced signed records, NEVER current `CheckpointManifest`); locked cross-spec `DataStreamCursor` (`schema_version: "1.0.0"`, `worker_slot_cursors[]`, `parent_round_hash`); full record BLAKE3 pins + mandatory `source_file`/`sbom_cyclonedx`/`LICENSE`/`NOTICE`/`ATTRIBUTIONS.jsonl` |
| `V1-P1-03`, `PG-P1-17`, `PG-P3-04` (R2 #8, 6.1 #2) | 4.2, 5.2, 5.3, 5.7, 6.10, 7.1 | Locked verbatim resume-parity matrix (`1e-8` denominator guard; `same_arch_deterministic` and `heterogeneous_accel` Step-1 / 20-step mean / 20-step max ceilings enforced in JSON Schema) + `if`/`then` schema rule requiring `resumed_steps >= 20` on `launch_gate` attestations |
| `V1-P1-04` (R2 #4) | 5.6, 6.9, 7.1 | Strict 3-axis mirror deduplication (`mirror_operator`, `/24`/`/48` prefix, HTTPS origin, non-self); externally issued expiring `challenger_pubkey != author_pubkey` signed challenge (`<= 3,600,000 ms`); mandatory `86,400 s` full-retrieval refresh; operator diversity across both hop-1 and hop-2 WoT verifiers |
| `V1-P1-05`, `V1-P2-06`, `PG-P2-06` | 2.4, 5.11, 5.12, 5.13, 6.19 | Per-device `/priv/common-knowledge/v1/state/{projectSlug}/{deviceId}.json.enc`, concrete private payload schemas, monotonic `state_seq`/`prev_state_blake3`, local OS WAL rollback check, sticky-lock CRDT merge, versioned AAD, `2^32 - 1` nonce ceiling, native `createIndexSealer` separation |
| `V1-P1-06`, `PG-P1-04..07`, `V1-P2-11` (R2 6.1 #1, #5) | 0.1, 5.1, 5.12, 6.1, 7.3 | Valid 26-char z32 `PaykitAppId` with documented `app_signing_pubkey` derivations, `network_profile: "phase_0_staging"` schema conditional, string `public_endpoints` with `propertyNames`, 18-digit `PaykitDecimal`, BOLT11/12 network check, `max_total_sats_per_period` local ceilings, experimental-gated `routed-fill-v1` |
| `V1-P1-07` (R2 #5, R3 #2) | 2.4, 5.10, 6.18, 7.2 | Added `/priv/social/v1/mutes/:rwe` as 5th compact grant scope (`1,401 B <= 2,048 B`), authenticated private stream, `ck_contributions` + `ck_datasets` groups, complete `MetadataTorrentDescriptor` (`piece_length = 16384`, normative `b"common-knowledge-metadata-torrent-v1\x00"` preimage, pre-network `verify_strict` + publisher authorization, BEP 9/10 `ut_metadata` + BEP 52 verification, and exact `strip_trailing_slash(base_url) + canonical_storage_path` HTTPS URL rule) |
| `V1-P1-08` (R2 #6) | 1.2 | Byte-adaptive Homegate retention (`B_budget = 8,000,000 B`, `N_keep = max(2, floor((B_budget - B_pinned) / max_measured_checkpoint_bytes))`, mandatory Passport/self-hosted migration before `B_pinned > 6,000,000 B`) |
| `V1-P1-09` (R2 6.1 #3) | 8.1, 8.2, 8.3 | Total priority order, strict `>=` timeout boundary, bounded `stability_window_sec`, orthogonal `local_connectivity`, verified `AUTO_FOLLOW_QUORUM`, and exact `allowance_end_deadline_unix_ms = hard_violation_detected_at_unix_ms + 300000` formula |
| `V1-P1-10`, `PG-P1-08`, `RP-P1-17` (R2 #14) | 0.1, 3.1, 5.1, 5.2, 5.3, 5.5, 5.8 | Synced `OL9` Three-Ring SPDX Registry adding `PostgreSQL`, `PSF-2.0`, and `curl` to `third_party_code_spdx`, mandatory CycloneDX 1.6 SBOM closure, Ring 3 `common-knowledge-accel-*` runtime plugin boundary |
| `V1-P1-11`, `PG-P1-11`, `RP-P1-14` (R2 6.1 #1) | 3.2, 5.1, 5.4, 5.5, 5.8 | `RelativeSafePath` schema ban on `.pkl`/`.pickle`/`.pt`/`.pth`/`.bin`/`.tar`/`.gz`/`.zip`/`.whl` extensions, validated `.tok16` shards, unpacked UTF-8 roles, and hardened `safetensors`/`GGUF`/`.jsonl`/`.parquet` parsers + NaN/Inf scans |
| `V1-P1-12`, `PG-P1-10`, `RP-P1-01..04` | 4.1, 5.1, 6.20 | Single `bundle_merkle_blake3`, per-file BEP 52 `pieces_root` (no multi-file torrent-wide `pieces_root`), exact tail-piece padding + 7 golden vectors, BEP 19 `<mirror_base><info["name"]>/<relative_path>`, HTTPS SSRF/`206`/`Content-Range`/ETag guards |
| `V1-P1-13`, `PG-P1-01`, `V1-P2-01..05`, `V1-P3-05` (R2 6.1 #4) | 2.2, 5.1, 6.1..6.21 | Locked embedded-signature RFC 8785 JCS preimage `b"common-knowledge-record-v1\x00"`, `verify_strict`, canonical 86th-char Base64url, duplicate-key-rejecting I-JSON, standalone genesis + fork-target golden records achieving 100 percent recomputed BLAKE3 pin closure, TEST-ONLY seeds, and adversarial vectors |
| `PG-P1-09`, `PG-P1-12..14`, `V1-P2-07..09`, `V1-P2-12`, `V1-P3-01..04`, `PG-P2-01..07`, `PG-P3-01..05` | 0.2, 1.1, 1.2, 2.1, 5.4, 5.6, 5.8, 5.9 | Single 8-record sharded layout, 12-digit `stepBucket` + `dayBucket`, `964 B`/`1,024` char ceiling, SemVer 2.0.0, discriminated-union `ContributionRecord`, `documentation_bundle` `ReleaseRecord`, Track C `ForkRecord`, `3,600 s` PKARR TTL / `2 req/s` relay / `0.20.0` SDK baseline, GitHub export note |
| `OL11`, `OL13` (`CK-Nexus-Proposal`) | 0.1, 2.4, 3.2, 4.2, 5.4, 5.5, 5.8, 6.3, 6.13, 7.1, 8.1 | Added optional `ReleaseRecord` quantized-copy parent lineage (`parent_release_uri`, `parent_release_blake3`, `parent_artifact_sha256` with `dependentRequired`), optional `DatasetManifest.selection_provenance` + `"selection_report"` bulk JSONL role, unsalted private-answer hash ban, and normative zero-RCE tag plus untrusted `pubky-nexus`/Nexus Scout/`pubky/pinakes` accelerator boundary |
