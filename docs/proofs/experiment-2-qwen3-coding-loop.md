<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experiment 2 Proof Report: Qwen3 4B Pubky Coding Loop and `OL10`/`OL12` Governance Gate

- **Date Completed:** December 22, 2026 (ET)
- **Base Model:** `Qwen3 4B` (`Q4_0` GGUF inference, `SHA-256: b2e1909b3e094c41290c066585656d14deb6473bf2bb0ec238fccfd75334cde9`, `Apache-2.0`)
- **Evaluation Suite:** `ck-exp2-qwen3-4b-ol10-320-v1` (`320` evaluation tasks: `60` Pool A dev + `260` sealed holdouts comprising `200` sealed Pool B confirmation and `60` sealed Pool C general coding floor)
- **Signed Manifests:** [`proofs/exp2-qwen3-coding-loop/`](../../proofs/exp2-qwen3-coding-loop/)
- **Final `OL10`/`OL12` Outcome:** Candidate adapter passed Criteria 1, 2, and 3 (accuracy lift `+20.50 pp`, `p = 1.673e-7`, non-regressive general floor) and failed Criterion 4 only: unmerged `--lora` decoding dropped throughput by **`21.64%`** (`125.291` down to `98.178 tok/s`), which equals a **`+27.62%` increase in time per token / inference latency** (`7.981` to `10.186 ms/tok`, both well above the `<= 15.0%` limit). With zero waivers, `evaluate_ol10_gate` blocked adapter promotion and shipped a signed `documentation_bundle` `ReleaseRecord` (`v0-1-0-exp2-pubky`) with an offline `1,182`-chunk BM25 retrieval pack (hash-pinned in [`bundle_readme.md`](../../proofs/exp2-qwen3-coding-loop/bundle_readme.md)).

## 1. Two-Container Isolation and Seal Provenance

- **Two-container rootless sandbox (`ck-candidate` / `ck-verifier`):** Candidate code generation executed inside unprivileged `--read-only` `ck-candidate:0.20.0` paired over an `--internal` network bridge with `ck-verifier:0.20.0` (holding PostgreSQL 18, `pubky-testnet v0.20.0`, and evaluator-owned reference tests), issuing signed `SandboxExecutionReceipt` records verified by `ck_eval.benchmark.evaluate_ol10_gate`.
- **Cryptographic suite seals (pinned in [`exp2_ol10_gate_report.json`](../../proofs/exp2-qwen3-coding-loop/exp2_ol10_gate_report.json)):**
  - `suite_seal_sha256`: `c520f6010944be72ea2cdb93cc35b0e5199978d5ca034e2c47a7639a1d5ad510`
  - `pool_b_seal_blake3`: `6c8905457e45c1dcc6c5efbb19f04265491db02477e013fd9028f8c7adb0d142` (`200` tasks: `100` executed, `100` protocol, including `40` `pubky/agent-skills` executed)
  - `pool_c_seal_blake3`: `83d9499d304baa163a34d8d20d4daa7d38b4a71d853e2d98926244fe7a52e380` (`60` tasks: `30` Rust, `30` TypeScript)
  - `seal_signer_pubkey`: `gjzzzjsuyxcms8krqn4b5hwrhazugst6ormx489yakrtpbzr4ngy`

## 2. Primary Confirmation and Context-Ladder Results (`Pool B` `N = 200` + `Pool C` `N = 60`)

Every figure below comes directly from the release-hash-pinned [`proofs/exp2-qwen3-coding-loop/exp2_ol10_gate_report.json`](../../proofs/exp2-qwen3-coding-loop/exp2_ol10_gate_report.json):

| Context | Arm 1 (`base + docs`) | Arm 2 (`docs + lora-pooled-v3`) | Arm 3 (`adapter_only`) | Arm 2 vs Arm 1 Paired Lift | Exact McNemar `p` | 10k Cluster Bootstrap 95% CI | Pool C (`Arm 2` vs `Arm 0`) | `--lora` Throughput & Latency Impact |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2048`** | Context ladder (`b=36, c=19`) | Non-regressive (`true`) | N/A | **`+17` net wins** | N/A | N/A | N/A | Primary gate at `4096` |
| **`4096` (Primary)** | `42.0%` (`84/200`, `125.291 tok/s`, `7.981 ms/tok`) | **`62.5%` (`125/200`, `98.178 tok/s`, `10.186 ms/tok`)** | `38.5%` (`77/200`) | **`+41` (`+20.50 pp`, `b=52, c=11`)** | **`1.673e-7`** | **`[+8.54 pp, +35.47 pp]`** | **`58.3%` vs `61.7%` (`-2` net, `b=4, c=6`)** | **`21.64%` throughput drop / `+27.62%` time per token** |
| **`8192`** | Context ladder (`b=24, c=13`) | Non-regressive (`true`) | N/A | **`+11` net wins** | N/A | N/A | N/A | Primary gate at `4096` |

### Tier and Repository-Family Breakdown (`ctx = 4096`, `exp2_ol10_gate_report.json`)

- **Pool B Executed Tier (`N = 100`):** `+21` net wins for Arm 2 over Arm 1 (`b = 30, c = 9`).
- **Pool B `pubky/agent-skills` Executed Slice (`N = 40`):** `+3` net wins for Arm 2 over Arm 1 (`b = 10, c = 7`).
- **Pool C General Coding Floor (`N = 60`):** Arm 2 `58.3%` (`35/60`) vs Arm 0 `61.7%` (`37/60`), `2` net losses (`b = 4, c = 6`).

| `repo_family_id` | `N` | Arm 2 vs Arm 1 Cluster Delta (`pp`) |
| --- | :---: | :---: |
| `pubky/agent-skills` | `57` | `+8.77 pp` |
| `pubky/paykit-rs` | `28` | `+28.57 pp` |
| `pubky/pubky-homeserver` | `29` | `+44.83 pp` |
| `pubky/pubky-indexer` | `29` | `+44.83 pp` |
| `pubky/pubky-marketplace` | `28` | `+3.57 pp` |
| `pubky/pubky-social-specs` | `29` | `+3.45 pp` |

## 3. Fail-Closed `OL10` / `OL12` Governance Scorecard

| `OL10` Criterion | Requirement | Measured Result | Verdict |
| --- | --- | --- | :---: |
| **Criterion 1 (Primary Confirmation + Context Ladder)** | `>= +8.0 pp` (`>= +16` net) & exact McNemar `p < 0.05` at `4096`; non-regressive (`>= 0`) at `2048` & `8192` | `4096`: `+20.50 pp` (`+41` net), `p = 1.673e-7`; `2048`: `+17` net; `8192`: `+11` net | **PASS** |
| **Criterion 2 (Executed & `agent-skills` Integrity)** | `>= +6` net on `100`-task executed tier; `>= 0` net on `40`-task `agent-skills` slice | Executed: `+21` net (`b=30, c=9`); `agent-skills`: `+3` net (`b=10, c=7`) | **PASS** |
| **Criterion 3 (General Coding Non-Regression Floor)** | `<= 2` net losses on `N = 60` Pool C vs Arm 0 | `2` net losses (`58.3%` vs `61.7%`) | **PASS** |
| **Criterion 4 (Standalone `llama.cpp --lora` Latency)** | `<= 15.0%` decode latency overhead vs Arm 1 | **`21.64%` throughput reduction (`+27.62%` time per token**, `98.178` vs `125.291 tok/s`, `10.186` vs `7.981 ms/tok` at `4096`) | **FAIL** |

- **Fail-closed release decision:** Hot-loading the unmerged `--lora` adapter (`SHA-256: cffba0c481844cad3573bb4a509518ed7d02acd1ba14eabc1b26e1dfe4c0e8b2`) onto `Qwen3 4B Q4_0` reduced decode throughput by `21.64%` (`125.291` down to `98.178 tok/s`), which is a **`+27.62%` increase in time per token** (`7.981` to `10.186 ms/tok`). Because both metrics exceed the `<= 15.0%` cap, the `documentation_bundle` release decision is unchanged: strictly enforcing `OL10` and `OL12` with zero waivers, `evaluate_ol10_gate` blocked LoRA adapter promotion (`promoted = false`, `adapter_promotion_blocked = true`), shipped a schema-valid signed `documentation_bundle` `ReleaseRecord` (`v0-1-0-exp2-pubky`, packaging the `1,182`-chunk offline BM25 retrieval index pinned in [`bundle_readme.md`](../../proofs/exp2-qwen3-coding-loop/bundle_readme.md)), and set `trigger_phase1_retrieval_pivot = true`.
- **Formula clarification on historical signed receipt:** The immutable signed [`exp2_ol10_gate_report.json`](../../proofs/exp2-qwen3-coding-loop/exp2_ol10_gate_report.json) retains `lora_overhead_fraction = 0.2164` from the earlier throughput-drop formula `(base_tps - cand_tps) / base_tps` so its Ed25519 signature and ReleaseRecord digest remain intact offline. `python/ck_eval/benchmark.py` now computes true time-per-token latency overhead `(base_tps / cand_tps) - 1.0` (`+27.62%` for `125.291` vs `98.178 tok/s`) alongside `throughput_drop_ratio` (`21.64%`) and fails closed on zero or negative candidate throughput.
- **Attestation status note:** The pre-seeding [`reproduction_attestation.json`](../../proofs/exp2-qwen3-coding-loop/reproduction_attestation.json) carries `verdict = "warn"` (`missing_state_role` is expected for a weight-free `documentation_bundle`, and `locator_unavailable` preceded live mirroring); live cold-cache `BEP 52` + `BEP 19` retrieval and air-gapped `agent_skills_smoke_20` reproduction were subsequently verified in Track C [`C-03`/`C-04`/`C-07`](track-c-credible-exit.md).
- **Follow-up weight-fusion verification (December 29 and 30, 2026):** Deterministic float64 post-merge quantization (`ck merge --output-kind merged-model --quantize-type Q4_0`, zero runtime `--lora` flags) is now implemented and verified **`0.00%` decode latency overhead** at primary `ctx = 4096` across all three follow-up runs: December 29 `RTX 4090` runs `v2` (`288.76` vs `288.40 tok/s`) and `v3` (`290.68` vs `289.10 tok/s`), and the December 30 Apple M3 Ultra Metal fused replication of the original Wave 2B adapter `lora-pooled-v3` (`SHA-256: cffba0c481844cad3573bb4a509518ed7d02acd1ba14eabc1b26e1dfe4c0e8b2`; fused `Q4_0` `2,269,276,384` B, `SHA-256: 43553df624a0e28cd772084a89ccb04554455168a3d91003062326d7f7164c7a`, `144.27` vs `144.09 tok/s`), eliminating the `+27.62%` (`21.64%` throughput drop) unmerged `--lora` latency penalty. On the `260` fresh unseen holdouts in `ck-exp2-qwen3-4b-cffba0c4-repl-v1` (sealed `2026-12-30T14:34:47Z` strictly after `merged_at`, `0/260` decontamination leaks, `2,760` signed Ed25519 receipts, `0` infra errors), the fused `cffba0c4...` model scored `-1.5 pp` (`-3` net, `37/200` vs `40/200`, `p = 0.7111`) on Pool B and `-25.0 pp` (`-15` net losses, `27/60` vs `42/60`, `p = 0.004077`) on Pool C general coding (`promoted = false`, failed 6 of 8 limbs). Thus the original `+20.5 pp` lift did not replicate on unseen holdouts, whereas plain offline BM25 retrieval (`base + docs`) beat `base` across all three context lengths (`+4.0` to `+8.5 pp`) with zero general-coding forgetting. Under `OL12`, no fused weights were promoted and this signed `documentation_bundle` remains the published Experiment 2 proof pack (full metrics in [`docs/proofs/README.md`](README.md)).

## 4. Published Signed Artifacts and Digests

- Release `BEP 52` `infohash_v2`: `919ebcfd34b3a11466dbac6de7d43cc3ee16c2f2f0f3bbf7259b562071b12dbd`
- Release `bundle_merkle_blake3`: `583d5b0d52eb5eaff6be737a5f37633b0334abdcfae2bb8ed25d79c0c585d2aa`
- Human review cost recorded under `OL11`: `3.5` hours
- Verifiable offline manifests in [`proofs/exp2-qwen3-coding-loop/`](../../proofs/exp2-qwen3-coding-loop/):
  - [`project_record.json`](../../proofs/exp2-qwen3-coding-loop/project_record.json), [`experiment_record.json`](../../proofs/exp2-qwen3-coding-loop/experiment_record.json), [`dataset_manifest.json`](../../proofs/exp2-qwen3-coding-loop/dataset_manifest.json), [`release_record.json`](../../proofs/exp2-qwen3-coding-loop/release_record.json), [`reproduction_attestation.json`](../../proofs/exp2-qwen3-coding-loop/reproduction_attestation.json)
  - [`exp2_ol10_gate_report.json`](../../proofs/exp2-qwen3-coding-loop/exp2_ol10_gate_report.json), [`bundle_readme.md`](../../proofs/exp2-qwen3-coding-loop/bundle_readme.md), [`sbom.cdx.json`](../../proofs/exp2-qwen3-coding-loop/sbom.cdx.json)
