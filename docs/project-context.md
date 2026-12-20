# Common Knowledge: Project Context

Durable reference for mission, three-ring open-source purity invariants (`OL9`), architecture constraints, protocol surface, safety posture, and Phase 0 / Phase 1 scope (`OL0` through `OL15`).
- **Canonical plan:** [`plans/common-knowledge-phase-0.plan.md`](../plans/common-knowledge-phase-0.plan.md)
- **Decisions register:** [`docs/decisions.md`](decisions.md) (`OL0` through `OL15`)
- **Phase 0 specifications and audit:**
  - [`docs/spec/common-knowledge-v1.md`](spec/common-knowledge-v1.md) (Common Knowledge v1 protocol, 8 public `common-knowledge.*.v1` schemas, embedded RFC 8785 JCS / strict RFC 8032 Ed25519 test vectors, `:rwe` AEAD, WoT, `CommonKnowledgeDomain` indexer, Paykit v0.2, Credible-Exit FSM)
  - [`docs/spec/pubky-pkarr-architecture-grounding.md`](spec/pubky-pkarr-architecture-grounding.md) (code-verified Pubky Homeserver `0.20.0`, PKARR v9, `mainline` v8, `pubky-social-specs` v1, `@synonymdev/pubky-indexer` v0.3, `paykit-rs` v0.2 wire rules)
  - [`docs/spec/common-knowledge-runtime-p2p.md`](spec/common-knowledge-runtime-p2p.md) (BitTorrent v2 `BEP 52` + shared `mainline::AsyncDht` + `BEP 19` HTTPS engine, dual-engine LoRA training, header-only fit, full-delta TIES/DARE merge, unified CLI `ck`)
  - [`docs/spec/phase-0-harnesses.md`](spec/phase-0-harnesses.md) (Experiment 1 `149,059,584`-param DiLoCo/SparseLoCo, Experiment 2 `OL10` 320-task `Qwen3 4B` `pubky-testnet` sandbox, Track C disconnect launch gate)
  - `docs/spec/kimi-phase-0-design-review.md` (Kimi `moonshot/kimi-k3.1-pro` Round 1 4-session Phase 0 design audit and remediation register)
  - `docs/spec/kimi-phase-0-round-2-review.md` (Kimi `moonshot/kimi-k3.1-pro` Round 2 verification review and final closure checklist)
- **Historical seed archive (non-normative, superseded):** `docs/open-lab/pubky-open-lab-handoff.md`

---

## Mission and Identity

- **Project Name:** **Common Knowledge** (Synonym's fourth pillar: **Independent Intelligence**, alongside Bitkit and Paykit, Pubky Core and App, and Pubky Market and Dispatch; per `OL2`, renamed from the initial seed Pubky Open Lab and temporary codename Mixup).
- **Repository, CLI, and Namespace (`OL2`):** Canonical public repository `BitcoinErrorLog/common-knowledge` (`Apache-2.0`; because the automated fine-grained PAT lacks GitHub `Administration` scope, Wave 1 branches push to `BitcoinErrorLog/mixup` with 100% Common Knowledge internal naming until @BitcoinErrorLog renames the repository slug to `common-knowledge` in GitHub Settings, preserving all commits, branches, and PRs), unified CLI `ck`, publishing 8 public `common-knowledge.*.v1` record types under `/pub/common-knowledge/v1/` and client-encrypted local policies/state under `/priv/common-knowledge/v1/`.
- **Promotional Product Website (`OL15`, Wave 1F `apps/site/`):** Ring 1 `Apache-2.0` Common Knowledge promotional website inside `BitcoinErrorLog/common-knowledge` using strictly `OL9` Ring 2 permissive dependencies, zero trackers, analytics, proprietary fonts, or external CDNs, clean product-first copy with zero raw capability/hash dumps or self-inserted prototype/pre-production disclaimer banners, showcasing the Independent Intelligence thesis, verifiable Pubky provenance, BitTorrent v2 + HTTPS artifact distribution, interactive `ck` quickstart, three-ring open-source pledge, and Credible-Exit guarantee, gated by `ci/check_purity.py`, CycloneDX SBOM checks, and real Chromium Playwright desktop and mobile visual/interaction proofs.
- **Fundamental Objective:** Humanity retains the ability to create, train, modify, distribute, and operate competitive AI independently of any particular corporation, government, or research institution.
- **Unilateral Open-Source Posture and `OL9` Three-Ring License Boundary (`OL0`, `OL1`, `OL4`, `OL9`):** Common Knowledge operates 100% open source from top to bottom without contacting or waiting on Tether/QVAC, enforcing a strict three-ring packaging boundary:
  1. **Ring 1 (First-Party Common Knowledge Core in `BitcoinErrorLog/common-knowledge`):** 100% `Apache-2.0` (`SPDX-License-Identifier: Apache-2.0`) across all Common Knowledge Rust, Python, and TypeScript code, JSON Schemas, specs, CLIs (`ck`), and Common Knowledge model weights and adapters, with zero vendored non-`Apache-2.0` source inside core packages.
  2. **Ring 2 (Lockfile-Linked Permissive Dependencies and Open Datasets):** Machine-enforced per-category SPDX allowlists (`third_party_code_spdx`: `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`; `dataset_and_base_weights_spdx`: `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`, plus explicit public-domain provenance codes `us_gov_work`, `copyright_expired`, `cc0_dedication`, `pdm_1_0`) tracked via lockfiles, CycloneDX 1.6 SBOMs, `THIRD_PARTY_NOTICES`, and `ATTRIBUTIONS.jsonl`. Strips all `MPL-2.0` packages (`tqdm`, `certifi`), Intel MKL ISSL, copyleft (`GPL-*`, `LGPL-*`, `AGPL-*`, `SSPL-*`, `EPL-*`, `CDDL-*`), `BUSL-*`, non-commercial/share-alike datasets (`CC-BY-NC-*` including Tether Genesis, `CC-BY-SA-*`, `CC-BY-ND-*`, `ODbL-*`), and `torch.load` pickle fallbacks.
  3. **Ring 3 (Out-of-Tree Optional Hardware Acceleration Plugins, `common-knowledge-accel-*`):** Default `BitcoinErrorLog/common-knowledge` lockfiles, containers, and Credible-Exit bundles remain 100% pure permissive open source (CPU, Metal, Vulkan, open `llama.cpp`) with zero `nvidia-*` CUDA/NVML wheels or proprietary blobs; any optional host vendor GPU driver or acceleration bridge lives behind a dynamic runtime plugin / separate `common-knowledge-accel-*` helper package outside `BitcoinErrorLog/common-knowledge`.

---

## Test of Independence (Launch Gate)

1. Disconnect Synonym infrastructure (homeserver, Nexus, `pkarr.pubky.app`, `pkarr.pubky.org`, `relay.pkarr.org`), external model catalogs, Hugging Face, and the original training coordinator.
2. Start on a clean outside machine holding only the project's Pubky key or saved signed manifest.
3. Resolve the latest `CheckpointManifest` or `ReleaseRecord` via cached peers or `@synonymdev/pubky-indexer` (`v0.3.0`, `CommonKnowledgeDomain`) direct homeserver crawl, verifying every embedded strict RFC 8032 Ed25519 signature over `b"common-knowledge-record-v1\x00" || utf8(canonical_storage_path) || b"\x00" || utf8(jcs_without_signature)`.
4. Fetch all pinned weights, optimizer/error buffers, `.tok16` (`uint16_le`) dataset shards, unpacked deterministic training source FileSets, and evaluation suite over BitTorrent v2 (shared `mainline::AsyncDht` + `libtorrent` with `enable_dht: false`) or HTTPS `BEP 19` WebSeed mirrors, verifying `bundle_merkle_blake3` and every SHA-256 and BLAKE3 hash.
5. Resume Experiment 1 (`149,059,584` params) for `20` continuation steps within the calibrated hardware-class parity matrix (no loss spike), publish a complete competing signed chain (`ProjectRecord`, `ExperimentRecord`, `CheckpointManifest`, `ReproductionAttestation`, `ForkRecord`, and `ReleaseRecord`) under a fresh Pubky identity, and run the Experiment 2 release completely offline on standalone open tooling with zero account sign-in.

---

## Six Non-Negotiable Principles

1. **Credible Exit Over Mere Compute Decentralization:** Continuously publish weights, outer/inner optimizer states, SparseLoCo error buffers, deterministic `.tok16` data order, unpacked source FileSets, configs, and evaluations across content-addressed P2P and independent mirrors.
2. **No Native Token and No Proof-of-Compute Mining:** Zero protocol coins, zero token gates, and zero per-gradient micropayment loops; direct Paykit milestone, mirror, and evaluation sponsorships signed with Ed25519 Pubky keys.
3. **No Global Consensus or Authoritative Ranking:** Subjective Web-of-Trust discovery through Pubky's semantic social graph (`follows`, `tags`, `collections`, independent `ReproductionAttestation` records) and permissionless `ForkRecord` branches.
4. **Total Open Source and Three-Ring Clean Provenance (`OL9`):** `Apache-2.0` first-party core, lockfile-linked permissive dependencies and open datasets with `MPL-2.0`/copyleft/`CC-BY-NC`/proprietary wrappers stripped, and out-of-tree `common-knowledge-accel-*` hardware plugins.
5. **Safe Volunteer Execution (Zero RCE, Zero `pickle`):** Reviewed signed releases only, bounded data jobs, isolated `--network none` / `--internal` container evals for generated code, strict ban on Python `pickle` / unsafe `torch.load` in favor of `safetensors`, `GGUF`, `.tok16`, unpacked source FileSets, and validated JSON manifests, authenticated loopback-bound SSH/TLS tunnels (`127.0.0.1`) only (bare LAN `ggml-rpc` prohibited), and zero sign-in for offline inference.
6. **Three Independent Networks:** Decouple identity/discovery (PKARR v9 + Pubky Homeservers `0.20.0` + optional Nexus with `@synonymdev/pubky-indexer` v0.3.0 fallback), live training traffic, and bulk content-addressed distribution (BitTorrent v2 over single shared `mainline::AsyncDht` + HTTPS `BEP 19` WebSeed mirrors; Holepunch/Hypercore excluded under `OL5`).

---

## Experiment 2 Statistical Gate (`OL10`)

Experiment 2 (`Qwen3 4B` `Apache-2.0` `Q4_0` on `pubky/agent-skills` and isolated `pubky-testnet` `v0.20.0`) enforces a 320-task deterministic suite split into:
- `60` dev calibration tasks;
- `N = 200` frozen held-out paired Pubky confirmation tasks (`100` live-executed `pubky-testnet` and `pubky/agent-skills` tasks plus `100` deterministic URI, PKARR, `:rwe`, and schema tasks);
- `60` frozen general Rust/TypeScript coding non-regression tasks.

An adapter promotes over `base + docs` ONLY IF it beats `base + docs` in the positive direction by at least **`+8.0 pp`** (`>= 16` net paired wins on `N = 200`) at exact two-sided McNemar binomial `p < 0.05` (at `q = 16%` paired discordance, pure exact two-sided McNemar power is `77.68%` at `+8.0 pp` and `>= 80%` at `+8.3 pp`, while the combined `p < 0.05` and observed `>= +8.0 pp` dual gate has `0.312%` null Type-I error, `53.27%` power at `+8.0 pp`, and an `80%`-power minimum detectable true effect of `+10.1 pp`) with at most `2` net losses on the `60`-task general floor. Whenever candidate LoRA adapters fail to clear the full `OL10` promotion gate over `base + docs` (including ties, insufficient margin `< +8.0 pp`, `p >= 0.05`, general-floor regressions, or `base + docs` outright wins), Common Knowledge ships a `documentation_bundle` `ReleaseRecord` in Phase 0 and triggers `OL12`'s retrieval-first pivot for Phase 1.

---

## Pubky Perspectives, Phase 0 vs Phase 1 Staging, and Untrusted Accelerators (`OL11`, `OL12`, `OL13`)

- **Phase 0 Additive Upgrades (`OL11`, active now; Experiment 1 unchanged):**
  - Quarantine contradicting task/correction pairs under Case C while keeping deterministic `ck-verifier` execution mandatory.
  - Codify the zero-RCE discovery-only rule on `/pub/social/v1/tags/`: social tags NEVER authorize code execution or trigger Credible-Exit hard violations.
  - Ban unsalted public hashes over private holdout answers and provide `ck scrub --preview`.
  - Support optional quantized-copy parent lineage fields (`parent_release_uri`, `parent_release_blake3`, `parent_artifact_sha256`) on `ReleaseRecord`, optional `selection_provenance` on `DatasetManifest` with bulk `selection_report.jsonl` (optional `"selection_report"` FileSet role) carried in `BEP 52` and `BEP 19` bundles, and repo/task-family cluster uncertainty plus `review_hours` logging in Experiment 2 reports.
- **Phase 1 Staging (`OL11`, `Experiment 2B`, gated strictly after Phase 0 Waves 1 through 3 pass):** Forkable Research Perspectives, `ck perspective diff`, pre-training dataset-diff short-circuiting, "Follow this problem" idle-GPU volunteer matching (`PrivateNodePolicy` v1.1), 3-arm Perspective ablation, and Perspective Track C coverage.
- **Automatic Retrieval-First Pivot (`OL12`):** Whenever candidate LoRA adapters fail to clear the full `OL10` promotion gate over `base + docs` in Phase 0 Experiment 2 (including ties, insufficient margin `< +8.0 pp`, `p >= 0.05`, general-floor regressions, or `base + docs` outright wins), ship a `documentation_bundle` `ReleaseRecord` in Phase 0 and pivot Phase 1 (`Experiment 2B`) Research Perspectives automatically to curating versioned BM25 documentation packs and held-out benchmark suites rather than LoRA training sets.
- **Social Spec Target and Strict Untrusted-Accelerator Boundary (`OL13`):** Target `pubky-social-specs` `v1.0.0` (never legacy `pubky-app-specs`), and treat `pubky-nexus`, Nexus Scout, and `pubky/pinakes` (`MIT`) strictly as opt-in untrusted accelerators: compile a typed declarative Perspective AST rather than executing raw LLM Cypher, verify strict RFC 8032 Ed25519 signatures and `OL9` licenses locally with `@synonymdev/pubky-indexer` fallback, and exclude Pinakes' optional `ODbL` catalogues and repo-only Hugging Face identifiers. Leave `pubky/pinakes` untouched in Phase 0 and revisit an optional digest-pinned display profile in Phase 1+ only if needed.

---

## Pubky, Social Graph, Indexer, and Paykit Grounding

- **Pubky Homeserver `0.20.0` (`/pub/common-knowledge/v1/` and `/priv/common-knowledge/v1/`):** Path-addressed storage (`https://_pubky.<z32>/storage/<z32><path>` via `GET /info`), quoted 44-char standard Base64 BLAKE3 ETags, 1,000-URL list cap, `/events-stream` numeric Postgres `BIGINT` cursors (`<= i64::MAX`, max 50 users, max 5 paths, `live` incompatible with `reverse`), 20 MB Homegate / 1 GiB Passport quotas (`FILE_METADATA_SIZE = 256` B, 4 concurrent uploads/replica, no `100 MiB` hard PUT cap; client record ceilings `64 KiB` compact / `512 KiB` for `DatasetManifest`, `CheckpointManifest`, and `ReleaseRecord`; byte-adaptive Homegate 10 MB public partition retention with `B_budget = 8,000,000 B`, pinned genesis + latest clean anchor + active release/fork anchors, dynamic `N_keep = max(2, floor((B_budget - B_pinned) / max_measured_checkpoint_bytes))`, and mandatory Passport/self-hosted migration before pinned anchors exceed `6,000,000 B`), PKARR clamped `_pubky` RR TTL (`3,600 s` default) with `2 req/s` relay client rate limit, and client-side `:rwe` `AES-256-GCM` encryption (`signedApprovalV1` with exact `len(hpke_wire_bytes) <= 2,048 B` preflight check, `1,401 B` for the standard 5-scope profile adding `/priv/social/v1/mutes/:rwe` under `common-knowledge.app`, `b"ck-priv-v1\x00"` prefix, versioned AAD, monotonic `state_seq`, browser `cache: 'no-store'`).
- **Social Graph & Indexer (`OL11`, `OL13`):** Target `pubky-social-specs` `v1.0.0` exclusively (`buildTag(owner, targetUri, label)` annotates canonical public Common Knowledge URIs under `/pub/social/v1/tags/` strictly for discovery, never code execution or hard-violation authorization). Treat `pubky-nexus`, Nexus Scout, and `pubky/pinakes` as untrusted opt-in accelerators only; `@synonymdev/pubky-indexer` (`v0.3.0`, `CommonKnowledgeDomain`) provides zero-dependency sovereign crawling directly from followed homeservers via `Domain<D>`, sealing its own `/priv/common-knowledge/v1/index/8/...` files via `createIndexSealer` (exempted from Common Knowledge's private envelope wrapper), with offline peer fallback via `MetadataTorrentDescriptor` (`common-knowledge.metadata-torrent.v1`, `piece_length = 16384`, BEP 9/10 `ut_metadata` + BEP 52 piece-layer verification + BEP 19 HTTPS `<mirror_base>/records/` fallback).
- **Paykit v0.2 (`0.2.0-rc1`):** PKARR resolves `_pubky.<z32>` to the payee's homeserver, where static payment endpoints live under `/pub/pubky-dispatch/v1/identity.json` and `/pub/pubky-dispatch/v1/apps/<26-char-z32-app_id>.json` (`protocols.paykit.public_endpoints`, opaque UTF-8 strings; legacy `/pub/paykit/v0/{method_id}` was also string-valued). Static endpoint discovery and unrequested payments to reusable public endpoints require zero Dispatch uptime, while interactive requests, recurring billing, allowances, and equivocation checks use Dispatch state (no Common Knowledge-owned Dispatch protocol development). Clients enforce BOLT11/12 network prefix validation (`regtest`/`signet` during Phase 0), mandatory local `max_total_sats_per_period` spend caps, and `paykit.allowance_end` for hard revocation (FSM suspension is local-policy only). `routed-fill-v1` is explicitly draft/experimental and disabled in Phase 0 conformance; mainnet sponsorships open only after Track C passes (`OL8`).

---

## Storage vs Manifest Boundary

| Artifact Class | Client Ceiling / Size | Canonical Plane | Verification |
| --- | --- | --- | --- |
| 8 public `common-knowledge.*.v1` records: `ProjectRecord`, `ExperimentRecord`, `ContributionRecord`, `ReproductionAttestation`, `ForkRecord` (`<= 64 KiB`); `DatasetManifest`, `CheckpointManifest`, `ReleaseRecord` (`<= 512 KiB`) | `64 KiB` compact / `512 KiB` manifest | Pubky Homeserver (`/pub/common-knowledge/v1/...`, sharded with `s{step // 500 * 500:012d}` step buckets and `dYYYYMMDD` UTC day buckets) | Embedded strict RFC 8032 Ed25519 over `b"common-knowledge-record-v1\x00" \|\| utf8(canonical_storage_path) \|\| b"\x00" \|\| utf8(jcs_without_signature)` + BLAKE3 ETag |
| Social reviews, trust tags, curated collections | `< 2 KiB` | Pubky Homeserver (`/pub/social/v1/...`) | `pubky-social-specs` v1.0.0 |
| Private node policies, sponsor allowance caps, FSM state | `< 50 KiB` | Pubky Homeserver (`/priv/common-knowledge/v1/policies/{deviceId}/...`, `/priv/common-knowledge/v1/state/{projectSlug}/{deviceId}.json.enc`) | `:rwe` `AES-256-GCM` (`b"ck-priv-v1\x00"` prefix, versioned AAD `"common-knowledge-priv-aes256gcm/v1\|{owner_z32}\|{full_storage_path}"`, monotonic `state_seq`, `prev_state_blake3`, WebDAV `LOCK`, browser `cache: 'no-store'`) |
| Weights, LoRA adapters, full checkpoints (`safetensors` / `GGUF`), optimizer & residual buffers, `.tok16` (`uint16_le`) token shards, unpacked source FileSets | 50 MB to 1+ TB | BitTorrent v2 (`BEP 52`, single shared `mainline::AsyncDht` + `libtorrent` `enable_dht: false`) + HTTPS `BEP 19` WebSeed mirrors | `bundle_merkle_blake3` + per-file `pieces_root`, SHA-256, BLAKE3, and byte length pinned in signed Common Knowledge manifests |

---

## Credible-Exit Auto-Pause State Machine

Volunteer clients evaluate each subscribed Common Knowledge project across four states:
1. **`HEALTHY`:** Latest promised `CheckpointManifest` arrived within cadence (steady-state age within deadline; monotonic `global_step` checked on new candidate ingestion), byte availability verified across `>= k` independent seeders/mirrors, and `>= m` WoT-trusted verifiers published passing `ReproductionAttestation` records (confirming calibrated hardware-class continuation loss parity: `20` steps for the Track C launch gate, shorter for quick smoke checks, plus `OL9` SPDX compliance).
2. **`WARNING`:** Checkpoint deadline passed or attestation count dipped inside the grace window; client alerts operator and caps new work units.
3. **`PAUSED`:** Grace window expired without valid manifest, mirror quorum, or resumability attestations (or authorized-record hard violation locked); client halts compute and suspends local Paykit automatic executions (or emits `paykit.allowance_end`) while preserving local snapshots.
4. **`FORKED`:** Client switches to a WoT-trusted `ForkRecord` referencing the last verified clean checkpoint `bundle_merkle_blake3` and new project/experiment/checkpoint chain.

---

## Strict Scope Isolation

Common Knowledge remains strictly isolated from **Pubky Market**, **Paykit-only protocol work**, **Brain**, and **CEO OS**, consuming Pubky Core (`0.20.0`), `pubky-social-specs` (`1.0.0`), `@synonymdev/pubky-indexer` (`0.3.0`), `pubky/agent-skills`, and Paykit v0.2 (`0.2.0-rc1`) as external open-source dependencies.
