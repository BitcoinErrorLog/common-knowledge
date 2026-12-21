<!-- SPDX-License-Identifier: Apache-2.0 -->

# Common Knowledge Inclusion Review: `CK-Nexus-Proposal` ("Pubky Perspectives for Common Knowledge")

- **Review Date:** Dec 20, 2026 (`ET`)
- **Reviewed Sources:** `uploads/CK-Nexus-Proposal.pdf` (`169,947` B, 4 pages) and `uploads/CK-Nexus-Proposal.docx` (`43,838` B, OOXML)
- **Baseline Checked:** `preferences.md`, [`docs/decisions.md`](../decisions.md) (`OL0` through `OL10`), [`docs/project-context.md`](../project-context.md), [`docs/spec/common-knowledge-v1.md`](common-knowledge-v1.md), [`docs/spec/pubky-pkarr-architecture-grounding.md`](pubky-pkarr-architecture-grounding.md), [`docs/spec/common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md), [`docs/spec/phase-0-harnesses.md`](phase-0-harnesses.md), [`plans/common-knowledge-phase-0.plan.md`](../../plans/common-knowledge-phase-0.plan.md)
- **Read-Only Status:** Zero existing store files were edited; all target updates in Section 4 wait for Phase 0 Round 2 audit sign-off and @BitcoinErrorLog's approval.

---

## 1. Executive Verdict and High-Signal Summary

**Verdict: Conditional Partial Adoption. Adopt 6 lightweight invariants/provenance upgrades in Phase 0 (post-Round-2), stage the Pubky Perspectives pilot and volunteer matcher for Phase 1 (`Experiment 2B`), adapt 5 mechanisms to live Pubky `0.20.0` / `OL9` guardrails, and reject 3 scope or statistical-gate conflicts.**

`CK-Nexus-Proposal` is disciplined and Pubky-native: it leaves Experiment 1 (distributed pretraining) untouched, verifies via live Dec 20, 2026 Nexus Scout data that the public tag graph is still sparse (`436` tagged resources total, only `37` with tags from more than one key), separates subjective discovery from signed frozen manifests, forbids code authorization via tags, warns against hashing private answers, and mandates a Nexus/Scout disconnect exit test aligned with Track C.

Because our remediated Phase 0 specs already cover the underlying signed manifest, `BEP 52`/`BEP 19` transfer, `/pub/social/v1/tags/` integration, rootless sandbox, and Track C machinery at wire-level precision, building interactive Perspective editors, Scout NL translators, Pinakes profiles, and cross-project volunteer schedulers during Waves 1 through 3 would bloat Phase 0 before [`OL10`](../decisions.md) proves whether any LoRA adapter beats `base + docs`.

### Bottom-Line Calls
- **Adopt in Phase 0 (Section 3 `#1` to `#7`, additive):** Keep Experiment 1 unchanged; adopt Case C conflict quarantine, zero-RCE tag boundary, unsalted private-answer hash ban + `ck scrub --preview`, `ReleaseRecord` quantized-copy parent lineage, optional `selection_provenance` + bulk `selection_report.jsonl`, and Experiment 2 repo-cluster uncertainty + review-hour logging (plus optional 3-seed finalist LoRA confirmation).
- **Stage for Phase 1+ (`Experiment 2B`, Section 3 `#8` to `#10`, `#15`):** Forkable Perspectives, "Compare selections" (`ck perspective diff`), "Follow this problem" nightly idle-GPU scheduler, pre-training dataset-diff short-circuit, 3-arm Perspective ablation (pivoting to docs/benchmark curation if `base + docs` wins Phase 0), volunteer-matching throughput test, and Track C disconnect extension.
- **Adapt Before Adopting (Section 3 `#11` to `#14`):** Retarget tags from legacy `pubky-app-specs` to `pubky-social-specs` `v1.0.0`; keep Nexus Scout and `pubky/pinakes` (`MIT`) strictly opt-in untrusted accelerators (typed Perspective AST, never raw LLM Cypher, local RFC 8032 Ed25519 verification, `@synonymdev/pubky-indexer` fallback, zero `ODbL`/web ingestion); enforce universal permissive SPDX ([`OL4`](../decisions.md), [`OL9`](../decisions.md)); keep `ck-verifier` mandatory over Case A author-only tests; harmonize digest URIs with `CommonKnowledgeUri` + `DatasetUrn` + `bundle_merkle_blake3`.
- **Reject / Out of Scope (Section 3 `#16` to `#18`):** Weakening [`OL10`](../decisions.md)'s `+8.0 pp` exact two-sided McNemar `p < 0.05` gate to `+5 pp`; geolocation/place/local-context schemas; any hard dependency on Nexus, Scout, Pinakes, or Hugging Face.

### Format Parity Check (`.pdf` vs `.docx`)
Python OOXML extraction (`zipfile` + `xml.etree.ElementTree`) of `uploads/CK-Nexus-Proposal.docx` vs `uploads/CK-Nexus-Proposal.pdf` confirms **100% word-for-word parity (`1,468` body words, 3 tables, running headers/footers, and the same 9 external hyperlinks)**, with zero footnotes, endnotes, comments, textboxes, or bibliography entries (`docProps/core.xml` carries a harmless legacy template date `2013-12-23T23:15:00Z`; visible document and Scout query dates are `20 December 2026`).

---

## 2. Proposal Breakdown (`CK-Nexus-Proposal`)

### 2.1 Scope, Live Graph Baseline, and Role Split
- **Pilot Boundary:** Apply Pubky Perspectives only to the Common Knowledge coding loop (Track B / Experiment 2); leave distributed pretraining (Track A / Experiment 1) unchanged.
- **Empirical Sparsity Finding:** A Dec 20, 2026 Nexus Scout query over `User` `TAGGED` `Resource` edges found `436` tagged resources across all topics and only `37` tagged by more than one key (without Sybil deduplication). The proposal therefore advises starting small with invited maintainers and known SDK failures.
- **Role Split:** Nexus and Nexus Scout handle read-only graph discovery; Pinakes (`pubky/pinakes`) handles resource descriptions and Hugging Face repo recognition; CK applies rules locally, freezes signed manifests before training, pins them in `ExperimentRecord`, keeps training state in `CheckpointManifest`, links files and evals in `ReleaseRecord`, and binds empirical adapter/test/environment claims in `ContributionRecord`.

### 2.2 Proposed Workflows, Data Model, and Controls
1. **Correction Reuse:** A developer isolates a minimal failing-before/passing-after Pubky SDK fix, scrubs private details, and publishes it; a maintainer tags it; another peer reruns it against a pinned SDK version. Communities reuse the same public evidence for backward compatibility, current-SDK training, or cross-model replication without global ranking.
2. **NL Question to Editable Rules:** Client converts an ordinary-language question into editable Perspective rules (reviewer keys, SDK version, qualifying tests, exclusions, cutoff), explains each match with evidence links, keeps private filters local while sending only public lookup terms to Scout, and exports shareable rules.
3. **Rule Forking and 3-Case Triage (Table 1):** **Case A** (maintainer approved, author-only test) is included under maintainer-review policy and requests a rerun under independent-rerun policy. **Case B** (independent rerun passed, no maintainer review) requests review under maintainer policy and is included under rerun policy. **Case C** (maintainer approved, independent rerun failed) is set aside as **Investigate** under **both** policies; extra endorsements never clear an unresolved conflict.
4. **Frozen Pre-Training Manifest:** Before training, the researcher signs an immutable manifest listing exact examples, versions, reuse terms, sources, splits, file digests, published rules, reviewer keys, cutoff, and exclusion reasons; `ExperimentRecord` pins the manifest digest so later reviews affect only future runs.
5. **Object Identity (Table 2):** Papers/URLs keep tagger + source URI and preserve permitted snapshots/digests before training; datasets/tests/models use stable digest-based URIs across mirrors, with quantized copies receiving their own identity and parent link; places/dates record precision, area, or time zone while keeping private locations off-graph.
6. **Volunteer Matching ("Follow this problem"):** Volunteers set bounded idle GPU caps (e.g., 2 hours/night) for unresolved SDK failures flagged by chosen maintainers. The client checks signed project task status, verifies inputs, runs only locally approved isolated jobs, never lets a tag authorize code, allows pause/stop, and publishes negative results.
7. **Privacy and Rights:** Prompts/preferences/files stay private by default; preview and redact before publishing; separate publication from permitted reuse; exclude unclear rights; hashing a private answer does not make it safe to publish.

### 2.3 Proposed Evaluation and Exit Gate (Page 4, Table 3)
- **Dataset-Diff Short-Circuit:** Compare Ordinary vs Perspective pools first and explain every difference; if nearly identical, skip training and test volunteer matching alone.
- **Holdout and 3-Arm Ablation:** Reserve whole repositories and task families before selection, deduplicate across splits, freeze the permitted pool, and match base checkpoint, settings, token budget, and **3 random seeds** across (1) *Documentation only* (unchanged model + same docs across all arms), (2) *Ordinary selection* (LoRA on topic/SDK/test-ranked examples), and (3) *Perspective selection* (extra weight on pre-chosen reviewer approvals). Report per-seed results, uncertainty across repositories, regressions, review hours, and dataset diffs; expand only if Perspective beats the stronger baseline by `>= +5 pp` on average across all 3 seeds within review budget.
- **Volunteer-Matching and Exit Test:** Compare direct subscriptions vs Perspective recommendations on matched hardware/tasks by **distinct, independently checked replications per donated GPU hour (including negative results)** without raising duplicate work. Require a disconnect exit test severing Nexus and Scout so an outside team fetches signed records directly, rebuilds from mirrors, runs offline, and publishes a branch.

### 2.4 Primary-Source Verification of Cited Upstream Repos (`pubky/pinakes`, `pubky/pubky-nexus`)
Direct inspection of GitHub source confirms four grounding facts critical to [`OL9`](../decisions.md) and Track C:
- **Permissive Licenses:** Both `pubky/pinakes` (Rust) and `pubky/pubky-nexus` (Rust) are `MIT`-licensed (Ring 2 `third_party_code_spdx` compliant).
- **Repo-Only Hugging Face Cards (`pubky/pinakes/docs/sources/huggingface.md`):** Pinakes normalizes HF solely to repo roots (`hf:model/{owner}/{name}`, `hf:dataset/...`, `hf:space/...`) and explicitly ignores files (`/blob/`, `/resolve/`, `/raw/`), revisions, commits, and splits.
- **Nexus + Legacy Homeserver Coupling (`pubky/pinakes/docs/design.md`, `docs/pubky-apps.md`):** Pinakes polls Nexus (`GET /v1/resources/changes`), uses PKARR HTTP relays only, fetches foreign `pubky://` objects via legacy `pubky-host` headers (failing on key-pinned-only PubkyTLS homeservers), and caps reads at `1 MiB`.
- **`ODbL` Catalogue Trap (`OL9`):** Pinakes imports optional OpenStreetMap (`ODbL`) catalogues and social excerpts. Under [`OL9`](../decisions.md), `ODbL-*` and unverified web text are banned from Common Knowledge training corpora.

---

## 3. Component-by-Component Disposition Matrix

| # | Proposal Component | Current Spec Coverage | Disposition | Key Guardrail / Engineering Rationale |
| --- | --- | --- | --- | --- |
| 1 | Keep Experiment 1 (pretraining) unchanged | Locked in [`phase-0-harnesses.md`](phase-0-harnesses.md) Sec. 2 | **Adopt in Phase 0** | Protects Wave 2A DiLoCo/SparseLoCo schedule ([`OL3`](../decisions.md), [`OL7`](../decisions.md)) |
| 2 | Case C conflict quarantine (failing rerun blocks inclusion despite positive tags) | Partial (`hard_fail` attestations, `exclude_self_attestation` in [`common-knowledge-v1.md`](common-knowledge-v1.md) Sec. 7.1) | **Adopt in Phase 0** | Defeats endorsement brigading; pair with mandatory `ck-verifier` execution (never allow Case A author-only bypass) |
| 3 | "A new tag cannot authorize code" + negative results as first-class evidence | Partial (`V1-P0-01`, `code_pin`, `hard_fail`) | **Adopt in Phase 0** | Hardens zero-RCE boundary between `/pub/social/v1/tags/` hints and `code_pin.container_digest_sha256` |
| 4 | Anti-hash-leakage rule ("hashing a private answer is unsafe") + `ck scrub --preview` | `ck scrub` (`SCRUB-01`..`SCRUB-07`) lacks unsalted private-answer hash ban | **Adopt in Phase 0** | Prevents brute-force reversal of low-entropy private prompts/answers hashed into public records |
| 5 | Quantized-copy distinct identity + explicit parent lineage (Table 2) | **Gap:** `ReleaseRecord` lacks `parent_release_uri` / `parent_artifact_sha256` for `quantized_gguf` | **Adopt in Phase 0** | Closes real lineage gap when quantizing upstream weights/releases without a new training checkpoint |
| 6 | Frozen selection rules + exclusion audit log pinned by `DatasetManifest` | Partial (`DatasetManifest` pins shards/SPDX, not selection rules or exclusions) | **Adopt in Phase 0** (additive) | Add optional `selection_provenance` + bulk `selection_report.jsonl` in `BEP 52`/`BEP 19` (respects 20 MB Homegate cap) |
| 7 | Repo/task-family cluster uncertainty, review-hour log, and 3-seed LoRA finalist | Partial (`phase-0-harnesses.md` Sec. 3.4 uses single LoRA seed, task-level McNemar, no review-hour log) | **Adopt in Phase 0** (reporting) | Adds cluster bootstrap + review-hour accounting without changing [`OL10`](../decisions.md); 3-seed LoRA offered in Sec. 5 |
| 8 | Forkable Perspectives + "Compare selections" CLI/UI (`ck perspective diff`) | Not in Phase 0 (`ck` has 12 core commands; no GUI) | **Stage for Phase 1+** | Avoids premature Phase 0 UI sprawl before [`OL10`](../decisions.md) proves LoRA lift over `base + docs` |
| 9 | "Follow this problem" cross-project idle-GPU volunteer scheduler | `PrivateNodePolicy` caps upload/seeding only, not nightly GPU hours | **Stage for Phase 1+** | Clean `PrivateNodePolicy` v1.1 extension; needs jittered anti-stampede claims and post-Phase-0 multi-project scale |
| 10 | 3-arm Perspective ablation, dataset-diff short-circuit, volunteer-matching A/B | Phase 0 tests `base` vs `base + docs` vs `docs + adapter` ([`OL10`](../decisions.md)) | **Stage for Phase 1+** (`Exp 2B`) | Runs right after Track C passes; pivots cleanly to docs/benchmark curation if `base + docs` wins Phase 0 |
| 11 | Nexus Scout NL-to-rule query path | `nexus-scout.pubky.app` is kernel-blocked in Track C (`C-01`); `@synonymdev/pubky-indexer` is sovereign plane | **Adapt Before Adopting** (Phase 1+) | Opt-in untrusted candidate finder only; closed-world declarative AST (no raw LLM Cypher, local open model if NL assisted, zero Anthropic/OpenAI), mandatory local Ed25519 + `OL9` verification, indexer fallback |
| 12 | `pubky/pinakes` resource cards & Hugging Face recognition | Not yet documented in [`pubky-pkarr-architecture-grounding.md`](pubky-pkarr-architecture-grounding.md) | **Adapt Before Adopting** (Phase 1+) | Optional upstream `resolver/pubky_apps/common_knowledge.rs` UI card profile only; zero Core/Track C dependency; HF repo cards never replace file digests; zero `ODbL`/web dataset ingestion |
| 13 | Universal Tags (`pubky-app-specs` link) & digest-based URIs (Table 2) | Live baseline uses `pubky-social-specs` `v1.0.0` (`/pub/social/v1/tags/`) + `DatasetUrn` | **Adapt Before Adopting** | Retarget to `pubky-social-specs` `v1.0.0`; keep resolvable `CommonKnowledgeUri` (`<= 1,024` chars) + `DatasetUrn` + `bundle_merkle_blake3` rather than unresolvable bare hashes |
| 14 | Separate choice of publication vs permitted reuse | [`OL4`](../decisions.md) and [`OL9`](../decisions.md) enforce universal permissive SPDX (`allow_non_commercial: false`) | **Adapt Before Adopting** | Allow keeping data local/private or posting general discussion on Pubky Social, but require affirmative permissive SPDX for every `/pub/common-knowledge/v1/` record (zero `CC-BY-NC` or public-no-train tier) |
| 15 | Nexus/Scout disconnect exit test for new features | Covered by Track C (`C-01`..`C-07`) | **Adopt (Phase 1+ Track C Gate)** | Extend Track C's `nftables` disconnect drill to verify Perspectives and volunteer matching degrade cleanly offline |
| 16 | `+5 pp` decision rule replacing [`OL10`](../decisions.md) | [`OL10`](../decisions.md) requires `>= +8.0 pp`, exact two-sided McNemar `p < 0.05`, `<= 2` general losses | **Reject** | Underpowered (`< 40%` on `N = 200`, `q = 16%`); retain [`OL10`](../decisions.md) unchanged in Phase 0 and scale `N` statistically for Phase 1 |
| 17 | Place, area, and local-context geo metadata (Table 2 row 3) | Out of scope for coding/pretraining | **Reject / Keep Out of Scope** | Belongs to Mapky/Eventky/Pinakes; keep strict UTC `UnixMicros` + `dYYYYMMDD` buckets and scrub private locations |
| 18 | Any hard dependency on Nexus, Scout, Pinakes, or Hugging Face | Blocked in Track C (`C-01`) | **Reject / Keep Out of Scope** | Violates Credible Exit and Six Non-Negotiable Principles (`OL5`, zero single-service gatekeepers) |

### Guardrail Compliance Audit Highlights
- **Tokens, Payments, and Isolation (`OL8`, `preferences.md`):** Zero native token, zero token gates, zero per-gradient micropayments, zero coupling to Pubky Market, Brain, or CEO OS, and zero Common Knowledge-owned Dispatch protocol work and zero Dispatch uptime required for static endpoint discovery on homeservers (while interactive Paykit payment requests, recurring billing, and bounded allowances consume Pubky Dispatch as an external dependency).
- **BitTorrent v2 (`BEP 52`) + `BEP 19` (`OL5`):** Aligned with content-addressed multi-mirror manifests; zero Holepunch/Hypercore or Tether/QVAC dependencies.
- **Sybil, Poisoning, and 20 MB Homegate Bounds:** With only `37` multi-key resources today and free Sybil keys, Phase 1 Perspectives require per-homeserver WoT diversity caps ([`common-knowledge-v1.md`](common-knowledge-v1.md) Sec. 7.1), mandatory `ck-verifier` execution, and Case C quarantine. Putting `selection_report.jsonl` in bulk `BEP 52`/`BEP 19` bundles preserves the `512 KiB` manifest cap and `10 MB` Homegate public budget (`V1-P1-08`).

---

## 4. Concrete Integration Map (If Approved, Post-Round 2)

| Target File | Exact Section(s) | Surgical Integration Scope |
| --- | --- | --- |
| [`docs/spec/common-knowledge-v1.md`](common-knowledge-v1.md) | Sec. 2.4 (`/priv/`), Sec. 5.4 (`DatasetManifest`), Sec. 5.8 (`ReleaseRecord`), Sec. 7.1 (WoT), Sec. 5.10 (`PrivateNodePolicy`) | **Phase 0:** Add unsalted private-answer hash ban (Sec. 2.4); add optional `selection_provenance` + bulk `selection_report_file` role on `DatasetManifest` (Sec. 5.4); add optional `parent_release_uri`, `parent_release_blake3`, and `parent_artifact_sha256` on `ReleaseRecord` for `quantized_gguf` (Sec. 5.8); codify zero-RCE tag rule + Case C conflict quarantine (Sec. 7.1). **Phase 1+:** Add nightly idle-GPU caps to `PrivateNodePolicy` (Sec. 5.10) and a signed declarative `PerspectiveRule` schema. |
| [`docs/spec/phase-0-harnesses.md`](phase-0-harnesses.md) | Sec. 3.3 (`OL10` Suite), Sec. 3.4 (Eval & Honesty Gate), Sec. 3.5 (Filter & `ck scrub`), Sec. 3.6 (Combination) | **Phase 0:** Tag Pool B tasks with `repo_family_id` and publish repo-cluster uncertainty alongside exact McNemar `p < 0.05` (Sec. 3.3, 3.4); log `review_hours` in the eval ledger (Sec. 3.4); enforce Case C conflict quarantine with mandatory `ck-verifier` execution (Sec. 3.5); add private-answer hash ban + `ck scrub --preview` (Sec. 3.5); optionally require 3 training seeds on the finalist LoRA (Sec. 3.6, per Decision 3). |
| [`docs/spec/common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md) | Sec. 4.5.2 (Mode B `quantized_gguf`), Sec. 5.2 (CLI Surface) | **Phase 0:** Populate `parent_artifact_sha256` / `parent_release_blake3` during `ck merge --output-kind merged-model` and `llama-quantize --pure`. **Phase 1+:** Reserve `ck perspective` and `ck volunteer` CLI subcommands. |
| [`docs/spec/pubky-pkarr-architecture-grounding.md`](pubky-pkarr-architecture-grounding.md) | Sec. 0 (Baseline), Sec. 3.2 (Social & Indexers) | **Phase 1+:** Document verified `pubky/pinakes` (`MIT`, Nexus-fed, repo-level HF only, legacy `pubky-host` fetcher, `ODbL` exclusion) and `pubky/pubky-nexus` (`MIT`, opt-in Nexus Scout boundary). |
| [`docs/project-context.md`](../project-context.md) | New concise `Phase 1+ Roadmap` subsection | **Stage Phase 1+:** Record gated `Experiment 2B` (forkable Perspectives, "Compare selections", "Follow this problem", dataset-diff short-circuit, replications-per-GPU-hour study, optional Scout/Pinakes adapters, Track C disconnect proof). |
| [`docs/decisions.md`](../decisions.md) | Coordinator-managed `OL11`..`OL13` | Record @BitcoinErrorLog's answers to Section 5 decisions below. |

---

## 5. Open Decisions for Maintainer Sign-Off

1. **Decision 1 (Proposed `OL11`): Pubky Perspectives Pilot Timing (`Experiment 2B`)**
   - **Option A (Recommended):** Adopt the 6 lightweight Phase 0 upgrades (Section 3 `#1` to `#7`) after Phase 0 Round 2 closes; stage the Perspectives pilot ("Compare selections", "Follow this problem", 3-arm ablation, volunteer-matching study, opt-in Scout/Pinakes adapters) as **Phase 1 (`Experiment 2B`)** after Waves 1 through 3 pass.
   - **Option B:** Expand Wave 2B now to recruit maintainers and run the 3-arm Perspective ablation alongside [`OL10`](../decisions.md) before Track C.
2. **Decision 2 (Proposed `OL12`): Contingency if `base + docs` Wins Phase 0 Experiment 2**
   - **Option A (Recommended):** Under [`OL10`](../decisions.md)'s honesty rule, pivot Phase 1 Perspectives to curate **versioned BM25 doc/retrieval packs and held-out coding benchmarks** instead of LoRA training sets.
   - **Option B:** Defer Pubky Perspectives until a larger model or harder domain proves LoRA lift over `base + docs`.
3. **Decision 3 (Proposed `OL13`): Multi-Seed LoRA Confirmation on Phase 0 Experiment 2 Finalist**
   - **Option A (Recommended):** Run **3 training seeds** (`202601`, `202602`, `202603`) on the Experiment 2 finalist LoRA (keeping [`OL10`](../decisions.md)'s `>= +8.0 pp`, exact McNemar `p < 0.05`, and `<= 2` general losses), matching Experiment 1's 3-seed discipline.
   - **Option B:** Keep one training seed (`202601`) for Phase 0 and reserve 3-seed LoRA replication for Phase 1.
4. **Decision 4 (Optional Ecosystem Scope): Upstream `pubky/pinakes` Card Profile in Phase 1+**
   - **Option A (Recommended):** Contribute an optional upstream `resolver/pubky_apps/common_knowledge.rs` profile to `pubky/pinakes` (`MIT`) in Phase 1+ solely for human-facing social cards (zero Core/Track C dependency; zero `ODbL`/web dataset ingestion).
   - **Option B:** Skip Pinakes entirely and rely exclusively on `@synonymdev/pubky-indexer` (`CommonKnowledgeDomain`) plus Pubky Social tags/collections.
