# Common Knowledge: Decisions Register

- **Project:** Common Knowledge (Synonym's Independent Intelligence pillar, formerly seeded as Pubky Open Lab and briefly Mixup)
- **Last updated:** Dec 20, 2026, 1:57 PM ET (18:57 UTC)
- **Rule:** Coordinator-only edits alongside @BitcoinErrorLog's inline `Answer` lines. Answered items live at the bottom with date and disposition.

## Open Summary

No blocking decisions are currently open.

---

## Open Decisions

None right now.

---

## Answered Decisions

### OL0: Zero restrictive dependencies; recreate clean open-source components where needed
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog)
- **Disposition:** All Common Knowledge software, specs, runtimes, adapters, weights, and datasets are 100% open source under permissive licenses (refined in OL9). Never use restrictive, proprietary, copyleft (`GPL`), or non-commercial (`CC-BY-NC`) dependencies, binaries, or datasets, and recreate clean-room `Apache-2.0` implementations whenever an upstream component is restrictive or incomplete.

### OL1: Tether / QVAC alignment memo timing
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog: "I will not contact qvac now.")
- **Disposition:** Do not contact Tether/QVAC now and drop the external alignment memo. Build Common Knowledge Phase 0 unilaterally and vendor-neutrally on permissive open-source code (`ggml-org/llama.cpp`, BitTorrent v2 over Mainline DHT, and permissive libraries), recreating clean open-source implementations directly where QVAC components are incomplete, proprietary-coupled, or restrictive.

### OL2: Project name, repository home, license, and Pubky namespace
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog: renamed from Pubky Open Lab to Mixup, then at 11:05 AM ET: "let's rename Mixup to Common Knowledge"; reconfirmed `Apache-2.0` "keep as is")
- **Disposition:** Name the project **Common Knowledge** (`BitcoinErrorLog/common-knowledge` under `Apache-2.0`, renaming `BitcoinErrorLog/mixup` before or alongside Wave 1; note at 1:52 PM ET: the automated `BitcoinErrorLog` fine-grained PAT lacks GitHub `Administration` scope and returned `HTTP 403` on `gh repo rename`, so Wave 1 branches push to `BitcoinErrorLog/mixup` with 100% `Common Knowledge` internal naming until @BitcoinErrorLog flips the slug to `common-knowledge` in GitHub Settings, which preserves all commits, branches, and PRs), using dotless Pubky homeserver paths `/pub/common-knowledge/v1/` and `/priv/common-knowledge/v1/`, cryptographic signature domain `common-knowledge-record-v1`, schema IDs `common-knowledge.*.v1`, dataset URNs `urn:common-knowledge:dataset:...`, indexer domain `CommonKnowledgeDomain`, accelerator plugin boundary `common-knowledge-accel-*`, and unified CLI `ck`.

### OL3: Experiment 1 training transport choice
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog: "ok")
- **Disposition:** Approved recommended default. Run a bounded bake-off between `hivemind` 1.1.12 (`MIT`) and a clean PyTorch DiLoCo + SparseLoCo runner (`meta-pytorch/torchft` `BSD-3-Clause` with clean `Apache-2.0` `SafetensorsHTTPTransport`, `allenai/olmicro` `Apache-2.0`, and `templar-labs/SparseLoCo` `MIT`; `jdinalt/forgather` 1.3.0 was audited and excluded under OL0 and OL4 due to hard-pinned `LGPL-2.1` `zeroconf` and `anthropic` dependencies); drop `hivemind` immediately if platform or PyTorch bitrot stalls setup, and pick the long-term transport from measured utilization and recovery data.

### OL4: Dataset and dependency license gate ("everything open totally")
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog: "everything open totally")
- **Disposition:** Enforce a universal 100%-open permissive SPDX gate across all Common Knowledge runs, code, models, and datasets (refined in OL9, such as filtered Common Pile v0.1). Reject `CC-BY-NC` datasets (including Tether Genesis I-III), proprietary wrappers (`QV.AC`), and copyleft dependencies (`GPL-3.0`, `LGPL-*`, `MPL-2.0`) completely rather than maintaining a non-commercial side tier.

### OL5: Bulk checkpoint distribution transports
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog: "Dont use holepunch/hypercore unless it is actually better than bittorrent, as we already useline mainline for pubky")
- **Disposition:** Standardize bulk P2P distribution on **BitTorrent v2 (`BEP 52`) over the Mainline DHT** (shared with `pubky/pkarr` and `pubky/mainline`) plus interchangeable HTTPS web seeds and range mirrors (`BEP 19`), verified against exact SHA-256 and BLAKE3 hashes pinned in signed `/pub/common-knowledge/v1/` manifests. Holepunch/Hypercore (`hyperswarm`, `hyperblobs`, `hyperdrive`, `corestore`) is excluded after benchmark comparison confirmed BitTorrent v2 beats it on 1.0x in-place mmap disk footprint (vs 2.0x Corestore duplication), native 16 KiB SHA-256 Merkle proofs, and single-DHT convergence with Pubky.

### OL6: Experiment 2 base model, open runtime, and adapter combination strategy
- **Answered:** Dec 20, 2026 (Taken on recommended open-source default per OL0 and OL4)
- **Disposition:** Use permissive `Qwen3 4B` (`Apache-2.0`) in `Q4_0` GGUF (`contextLength` 2048 to 8192) on `pubky/agent-skills` and `pubky-testnet` over pure open `llama.cpp` (`MIT`) / permissive open LoRA tooling (recreating any missing CLI/SDK glue under `Apache-2.0` in `ck`, zero proprietary `QV.AC` binary dependency); evaluate adapters separately against `base` and `base + docs`, and combine winners via verified dataset pooling + clean retrain or full-delta TIES/DARE merge.

### OL7: Experiment 1 consumer GPU pool sourcing
- **Answered:** Dec 20, 2026 (Taken on recommended default)
- **Disposition:** Run Experiment 1 across 2 stable operator GPUs plus 2 heterogeneous consumer rigs across distinct residential/ISP networks (or enforced residential uplink/NAT profiles on real consumer hardware) alongside a single-site AdamW control at identical token budget.

### OL8: Paykit v0.2 integration timing
- **Answered:** Dec 20, 2026 (Taken on recommended default)
- **Disposition:** Specify Paykit payment endpoint discovery and bounded allowance gating in `/pub/common-knowledge/v1/` schemas and prototype milestone/bounty sponsorships on staging/regtest (`dispatch.staging.pubky.app`) during Phase 0 without blocking Tracks A through C on Paykit v0.2 GA; enable mainnet sponsorships only after Track C passes.

### OL9: Three-ring open-source license boundary and optional accelerator plugin isolation (refines OL0 and OL4)
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog: "yes try to keep our own work clearly licensed... maybe we can have another helper lib or repo for each other type or somethin, i dunno, think of something appropriate")
- **Disposition:** Enforce a strict three-ring license and packaging boundary across Common Knowledge:
  1. **Ring 1 (First-Party Common Knowledge Core in `BitcoinErrorLog/common-knowledge`):** 100% `Apache-2.0` (`SPDX-License-Identifier: Apache-2.0`) across all Common Knowledge Rust, Python, and TypeScript code, JSON Schemas, specs, CLIs (`ck`), and Common Knowledge model weights and adapters, with zero vendored non-`Apache-2.0` source inside core packages.
  2. **Ring 2 (Consumed Permissive Open Dependencies and Open Datasets):** Machine-enforced per-category SPDX allowlists (`third_party_code_spdx`: `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`; `dataset_and_base_weights_spdx`: `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`, plus explicit public-domain provenance codes `us_gov_work`, `copyright_expired`, `cc0_dedication`, `pdm_1_0`) linked strictly via lockfiles, CycloneDX 1.6 SBOMs, `THIRD_PARTY_NOTICES`, and per-document `ATTRIBUTIONS.jsonl` sidecars. Strip all `MPL-2.0` packages (`tqdm`, `certifi`), Intel MKL ISSL, copyleft (`GPL-*`, `LGPL-*`, `AGPL-*`, `SSPL-*`, `EPL-*`, `CDDL-*`), Business Source (`BUSL-*`), non-commercial/share-alike datasets (`CC-BY-NC-*`, `CC-BY-SA-*`, `CC-BY-ND-*`, `ODbL-*`), and `torch.load` pickle fallbacks.
  3. **Ring 3 (Out-of-Tree Optional Hardware Acceleration Boundary, `common-knowledge-accel-*`):** Default `BitcoinErrorLog/common-knowledge` lockfiles, containers, and Credible-Exit bundles remain 100% pure permissive open source (CPU, Metal, Vulkan, open `llama.cpp`) with zero `nvidia-*` CUDA/NVML wheels or proprietary blobs; any optional host vendor GPU driver or bridge lives behind a dynamic runtime plugin / separate `common-knowledge-accel-*` helper package outside `BitcoinErrorLog/common-knowledge`.

### OL10: Experiment 2 statistical gate and confirmation benchmark sizing (refines OL6)
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog: "your call, i'm not experienced here")
- **Disposition:** Size Experiment 2 as a 320-task deterministic suite split into 60 dev calibration tasks, 200 frozen held-out paired Pubky confirmation tasks (100 live-executed `pubky-testnet` and `pubky/agent-skills` tasks plus 100 deterministic URI, PKARR, `:rwe`, and schema tasks), and 60 frozen general coding non-regression tasks. Require an adapter to beat `base + docs` in the positive direction by at least `+8.0 pp` (`>= 16` net paired wins on `N = 200`) at exact two-sided McNemar binomial `p < 0.05` (at `q = 16%` paired discordance, pure exact two-sided McNemar power is `77.68%` at `+8.0 pp` and `>= 80%` at `+8.3 pp`, while the combined `p < 0.05` and observed `>= +8.0 pp` dual gate has `0.312%` null Type-I error, `53.27%` power at `+8.0 pp`, and an `80%`-power minimum detectable true effect of `+10.1 pp`) with at most 2 net losses on the 60-task general floor before promoting adapter complexity.

### OL11: Pubky Perspectives (`CK-Nexus-Proposal`) Phase 0 additive upgrades vs Phase 1 staging
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog: "Okay proceed with the plan after updating it.")
- **Disposition:** Adopt the low-bloat additive upgrades from `CK-Nexus-Proposal` in Phase 0 now (keep Experiment 1 unchanged; quarantine contradicting task/correction pairs under Case C while keeping deterministic `ck-verifier` execution mandatory; codify that `/pub/social/v1/tags/` never authorize code execution or Credible-Exit hard violations; ban unsalted public hashes over private holdout answers and add `ck scrub --preview`; add optional quantized-copy parent lineage fields `parent_release_uri`, `parent_release_blake3`, and `parent_artifact_sha256` on `ReleaseRecord`; add optional `selection_provenance` on `DatasetManifest` with bulk `selection_report.jsonl` carried in `BEP 52` and `BEP 19` bundles; and log repo/task-family cluster uncertainty plus `review_hours` in Experiment 2 reports). Stage forkable Research Perspectives, `ck perspective diff`, pre-training dataset-diff short-circuiting, "Follow this problem" idle-GPU volunteer matching (`PrivateNodePolicy` v1.1), 3-arm Perspective ablation, and Perspective Track C coverage for Phase 1 (`Experiment 2B`) immediately after Phase 0 Waves 1 through 3 pass.

### OL12: Retrieval-first pivot for Phase 1 Research Perspectives
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog: "Okay proceed with the plan after updating it.")
- **Disposition:** Whenever candidate LoRA adapters fail to clear the full [`OL10`](decisions.md) promotion gate over `base + docs` in Phase 0 Experiment 2 (including ties, insufficient margin `< +8.0 pp`, `p >= 0.05`, general-floor regressions, or `base + docs` outright wins), ship a `documentation_bundle` `ReleaseRecord` in Phase 0 and pivot Phase 1 (`Experiment 2B`) Research Perspectives automatically to curating versioned BM25 documentation packs and held-out benchmark suites rather than LoRA training sets.

### OL13: Pubky Nexus, Nexus Scout, and Pinakes untrusted accelerator boundary
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog: "Okay proceed with the plan after updating it.")
- **Disposition:** Target `pubky-social-specs` `v1.0.0` rather than legacy `pubky-app-specs`, and treat `pubky-nexus`, Nexus Scout, and `pubky/pinakes` (`MIT`) strictly as opt-in untrusted accelerators (compile a typed declarative Perspective AST rather than executing raw LLM Cypher, verify strict RFC 8032 Ed25519 signatures and `OL9` licenses locally with `@synonymdev/pubky-indexer` fallback, and exclude Pinakes' optional `ODbL` catalogues and repo-only Hugging Face identifiers). Leave `pubky/pinakes` untouched in Phase 0 and revisit an optional digest-pinned display profile in Phase 1+ only if needed.

### OL14: Moonshot API balance top-up and Pre-Wave-1 Kimi Round 3 gate disposition
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog: "kimi is back"; Round 3B completed at 1:45 PM ET, disposition taken on recommended default under the 3-round review cap and pinned-delta rule)
- **Disposition:** Moonshot API balance restored at 1:10 PM ET and all 4 concurrent `moonshot/kimi-k3.1-pro` (`effort=max`, `--mode readonly`) Round 3B audits completed with `rc=0` at snapshot `ee9f85a89e1a5e8d4cbf4c5762c612fb31f62a0f` (`docs/spec/kimi-phase-0-round-3-review.md`): `v1-protocol` and `pubky-governance` returned validated `VERDICT: SHIP` (`0` open `P0`/`P1` across all 13 schemas, 16 signed records, delegations, Homegate, FSM, `OL0` through `OL14`, SPDX, and `OL10` McNemar math), while `runtime-p2p` and `harnesses-plan` closed 16 of 18 items and flagged only 2 mechanical lines (exact IEEE 754 `f64` midpoint scaling `u_i = (f64(w_i >> 12) + 0.5) * 2.0^-52` in Wave 1C `ck merge` HMT SVD, and `podman network create --ipv6 --subnet fd00:c006::/64 ck-probe-v6` plus full endpoint loop in Wave 3B Track C Step 0). Per the 3-round review cap and pinned-delta rule, the automated Kimi spec-review loop stops at Round 3, those 2 mechanical formulas plus 3 minor `P2`/`P3` doc nits are patched with deterministic Python verification, and implementation advances immediately to Wave 1A (where every code PR undergoes two-pass `kimi-code` review and security audit).

### OL15: Promotional product website in the Phase 0 plan
- **Answered:** Dec 20, 2026 (@BitcoinErrorLog: "within the plan should include a nice promo website for the product")
- **Disposition:** Add Wave 1F (`apps/site/`) to [`plans/common-knowledge-phase-0.plan.md`](../plans/common-knowledge-phase-0.plan.md) to build and ship a polished, modern Ring 1 `Apache-2.0` promotional product website for **Common Knowledge** inside `BitcoinErrorLog/common-knowledge` using strictly [`OL9`](decisions.md) Ring 2 permissive dependencies, zero proprietary fonts/analytics/trackers/CDNs, zero raw cryptographic or capability jargon dumps on primary consumer screens, and zero self-inserted prototype or pre-production disclaimer callouts. Showcase the Independent Intelligence thesis, verifiable Pubky provenance, BitTorrent v2 + HTTPS artifact distribution, interactive `ck` quickstart, three-ring open-source pledge, and Credible-Exit guarantee, gated by `ci/check_purity.py` + CycloneDX SBOM checks and real Chromium Playwright desktop and mobile visual/interaction proofs.
