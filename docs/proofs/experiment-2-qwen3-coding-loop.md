<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experiment 2 Proof Report: Qwen3 4B Pubky Coding Loop and `OL10`/`OL12` Governance Gate

- **Date Completed:** December 22, 2026 (ET)
- **Base Model:** `Qwen3 4B` (`Q4_0` GGUF inference, `BF16` LoRA fine-tuning, `Apache-2.0`)
- **Evaluation Suite:** `ck-exp2-qwen3-4b-ol10-320-v1` (`320` total tasks: `60` Pool A dev, `200` sealed Pool B confirmation, `60` sealed Pool C general coding floor)
- **Signed Manifests:** [`proofs/exp2-qwen3-coding-loop/`](../../proofs/exp2-qwen3-coding-loop/)
- **Final `OL10`/`OL12` Outcome:** Candidate adapter passed Criteria 1, 2, and 3 (accuracy lift `+20.50 pp`, `p = 1.673e-7`, non-regressive general floor) and failed Criterion 4 only (`21.64%` unmerged `--lora` decode latency overhead vs `<= 15.0%` limit). With zero waivers, `evaluate_ol10_gate` blocked adapter promotion and shipped a signed `documentation_bundle` `ReleaseRecord` (`v0-1-0-exp2-pubky`) with an offline `1,182`-chunk BM25 retrieval pack.

## 1. Two-Container Isolation, Provenance Scrubbing, and Seal Integrity

- **Two-container rootless sandbox (`ck-candidate` / `ck-verifier`):** Every code generation task was evaluated inside unprivileged `--read-only` `ck-candidate:0.20.0` paired over an `--internal` network bridge with `ck-verifier:0.20.0` (holding PostgreSQL 18, `pubky-testnet v0.20.0`, and evaluator-owned reference tests), issuing signed `SandboxExecutionReceipt` records (`1,720` gate-bound receipts cryptographically verified by `ck_eval.benchmark.evaluate_ol10_gate`).
- **Pre-training data filtering and adversarial gate checks (`6/6` blocked):**
  - **Case C conflict quarantine (`3` quarantined):** Two mutually contradicting submissions plus one failing verifier rerun carrying positive tags and author approval were unconditionally quarantined.
  - **Zero Case A bypass (`1` rejected):** An endorsed submission without a verifier receipt was rejected (`case_a_bypass_blocked`).
  - **Four-view `ck scrub` (`SCRUB-01..08`, `1` rejected):** Hidden Unicode-split secrets and unsalted answer hashes were rejected (`scrub_reject`).
  - **Three-layer AST-winnowing decontamination:** Removed `45` structural overlaps against sealed Pool B + Pool C (`0` contamination leaks across all `260` sealed holdout tasks).
- **Seal and reference oracle sanity check:**
  - `suite_seal_sha256`: `c520f6010944be72ea2cdb93cc35b0e5199978d5ca034e2c47a7639a1d5ad510`
  - `pool_b_seal_blake3`: `6c8905457e45c1dcc6c5efbb19f04265491db02477e013fd9028f8c7adb0d142`
  - `pool_c_seal_blake3`: `83d9499d304baa163a34d8d20d4daa7d38b4a71d853e2d98926244fe7a52e380`
  - Pre-unseal reference-solution sanity check passed **`260 / 260`** (`200 / 200` Pool B: `100` executed + `100` protocol; `60 / 60` Pool C: `30` Rust `cargo test --offline --locked` + `30` TypeScript) in `111.5 s` with zero failures.

## 2. Single-Shot 4-Arm Confirmation Matrix (`Pool B` `N = 200` + `Pool C` `N = 60`)

All `12` Pool B runs (`2,400` executions) and `6` Pool C runs (`360` executions) executed single-shot with zero retries (`temperature = 0.0`, `seed = 202601`, `--reasoning off`, `max_tokens = 600`; machine-readable summary in [`proofs/exp2-qwen3-coding-loop/exp2_ol10_gate_report.json`](../../proofs/exp2-qwen3-coding-loop/exp2_ol10_gate_report.json)):

| Context | Arm 0 (`base`) | Arm 1 (`base + docs`) | Arm 2 (`docs + lora-pooled-v3`) | Arm 3 (`adapter_only`) | Arm 2 vs Arm 1 Lift | Exact McNemar `p` | 10k Cluster Bootstrap 95% CI | Pool C (`Arm 2` vs `Arm 0`) | `--lora` Latency Overhead |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2048`** | `73/200` (`36.5%`) | `94/200` (`47.0%`, `129.25 tok/s`) | **`111/200` (`55.5%`, `103.75 tok/s`)** | `77/200` (`38.5%`) | **`+17` (`+8.50 pp`)** | `0.03003` | `[+1.17 pp, +17.06 pp]` | `35/60` vs `37/60` (`-2` net) | `-19.73%` |
| **`4096` (Primary)** | `73/200` (`36.5%`) | `84/200` (`42.0%`, `125.29 tok/s`) | **`125/200` (`62.5%`, `98.18 tok/s`)** | `77/200` (`38.5%`) | **`+41` (`+20.50 pp`)** | **`1.673e-7`** | **`[+8.54 pp, +35.47 pp]`** | **`35/60` vs `37/60` (`-2` net)** | **`-21.64%`** |
| **`8192`** | `73/200` (`36.5%`) | `113/200` (`56.5%`, `133.36 tok/s`) | **`124/200` (`62.0%`, `104.78 tok/s`)** | `77/200` (`38.5%`) | `+11` (`+5.50 pp`) | `0.09887` | `[0.00 pp, +13.37 pp]` | `35/60` vs `37/60` (`-2` net) | `-21.43%` |

### Tier and Repository-Family Breakdown (`ctx = 4096`)

- **Pool B Executed Tier (`N = 100`):** Arm 0 `16/100`, Arm 1 `26/100`, Arm 2 **`47/100`**, Arm 3 `17/100` (`+21` net wins over Arm 1, `p = 0.001065`).
- **Pool B `pubky/agent-skills` Executed Slice (`N = 40`):** Arm 1 `20/40`, Arm 2 **`23/40`** (`+3` net wins).
- **Pool B Protocol Tier (`N = 100`):** Arm 0 `57/100`, Arm 1 `58/100`, Arm 2 **`78/100`**, Arm 3 `60/100` (`+20` net wins over Arm 1, `p = 3.588e-5`).
- **Pool C General Coding Floor (`N = 60`):** Combined `35/60` (`58.3%`) vs Arm 0 `37/60` (`61.7%`), `2` net losses (Rust `13/30` vs `16/30`; TypeScript `22/30` vs `21/30`).

| `repo_family_id` | `N` | Arm 0 | Arm 1 | Arm 2 | Arm 3 | Arm 2 vs Arm 1 Net Lift | Exact McNemar `p` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pubky/agent-skills` | `57` | `23` | `30` | `35` | `22` | `+5` (`+8.77 pp`) | `0.3833` |
| `pubky/paykit-rs` | `28` | `6` | `4` | `12` | `6` | `+8` (`+28.57 pp`) | `0.02148` |
| `pubky/pubky-homeserver` | `29` | `12` | `12` | `25` | `13` | `+13` (`+44.83 pp`) | `0.000244` |
| `pubky/pubky-indexer` | `29` | `13` | `13` | `26` | `16` | `+13` (`+44.83 pp`) | `0.000244` |
| `pubky/pubky-marketplace` | `28` | `12` | `12` | `13` | `13` | `+1` (`+3.57 pp`) | `1.0000` |
| `pubky/pubky-social-specs` | `29` | `7` | `13` | `14` | `7` | `+1` (`+3.45 pp`) | `1.0000` |

## 3. Fail-Closed `OL10` / `OL12` Governance Scorecard

| `OL10` Criterion | Requirement | Measured Result | Verdict |
| --- | --- | --- | :---: |
| **Criterion 1 (Primary Confirmation + Context Ladder)** | `>= +8.0 pp` (`>= +16` net) & exact McNemar `p < 0.05` at `4096`; non-regressive (`>= 0`) at `2048` & `8192` | `4096`: `+20.50 pp` (`+41` net), `p = 1.673e-7`; `2048`: `+17` net; `8192`: `+11` net | **PASS** |
| **Criterion 2 (Executed & `agent-skills` Integrity)** | `>= +6` net on `100`-task executed tier; `>= 0` net on `40`-task `agent-skills` slice | Executed: `+21` net (`p = 0.001065`); `agent-skills`: `+3` net | **PASS** |
| **Criterion 3 (General Coding Non-Regression Floor)** | `<= 2` net losses on `N = 60` Pool C vs Arm 0 | `2` net losses (`35/60` vs `37/60`) | **PASS** |
| **Criterion 4 (Standalone `llama.cpp --lora` Latency)** | `<= 15.0%` `tok/s` degradation vs Arm 1 | **`21.64%` overhead** (`98.18` vs `125.29 tok/s` at `4096`) | **FAIL** |

- **Fail-closed release decision:** Hot-loading an unmerged `r = 16` all-7-linear (`504` FP32 tensors) `--lora` adapter onto a fast 4B `Q4_0` model incurred `21.64%` decode overhead, failing Criterion 4 (`<= 15.0%`). Strictly enforcing `OL10` and `OL12` with zero waivers, `evaluate_ol10_gate` blocked LoRA adapter promotion (`promoted = false`), shipped a schema-valid signed `documentation_bundle` `ReleaseRecord` (`v0-1-0-exp2-pubky`, packaging the `1,182`-chunk offline BM25 retrieval index and standalone retrieval tool), and set `trigger_phase1_retrieval_pivot = true`.
- **Phase 1 engineering implication:** Baking the verified adapter into merged base weights (`ck merge --output-kind merged-model` / `llama-export-lora`) or testing lower-rank adapters can eliminate runtime `--lora` overhead while preserving the `+20.50 pp` accuracy synergy.

## 4. Published Signed Artifacts and Digests

- Release `BEP 52` `infohash_v2`: `919ebcfd34b3a11466dbac6de7d43cc3ee16c2f2f0f3bbf7259b562071b12dbd`
- Release `bundle_merkle_blake3`: `583d5b0d52eb5eaff6be737a5f37633b0334abdcfae2bb8ed25d79c0c585d2aa`
- Human review cost recorded under `OL11`: `3.5` hours
- Verifiable offline manifests in [`proofs/exp2-qwen3-coding-loop/`](../../proofs/exp2-qwen3-coding-loop/):
  - [`project_record.json`](../../proofs/exp2-qwen3-coding-loop/project_record.json)
  - [`experiment_record.json`](../../proofs/exp2-qwen3-coding-loop/experiment_record.json)
  - [`dataset_manifest.json`](../../proofs/exp2-qwen3-coding-loop/dataset_manifest.json)
  - [`release_record.json`](../../proofs/exp2-qwen3-coding-loop/release_record.json)
  - [`reproduction_attestation.json`](../../proofs/exp2-qwen3-coding-loop/reproduction_attestation.json)
  - [`exp2_ol10_gate_report.json`](../../proofs/exp2-qwen3-coding-loop/exp2_ol10_gate_report.json)
  - [`sbom.cdx.json`](../../proofs/exp2-qwen3-coding-loop/sbom.cdx.json)
