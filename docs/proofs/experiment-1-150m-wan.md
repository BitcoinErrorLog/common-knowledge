<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experiment 1 Proof Report: 150M 4-GPU Cross-Continent WAN Distributed Pretraining

- **Date Completed:** December 24, 2026 (ET) (post-fix rerun); December 23, 2026 (ET) (Stage 2 pre-fix baseline and live churn proof)
- **Model:** `149,059,584`-parameter `CKLlamaQKNormForCausalLM` (`olmicro-qk-norm`, `bf16`, `2048` context, `32,768` vocab, `Apache-2.0`)
- **Dataset:** Permissive Common Pile v0.1 `.tok16` (`uint16_le`) shards (`393,216,000` Pool 1 training tokens; `50,331,648` sealed Pool 3 evaluation tokens)
- **Signed Manifests:** [`proofs/exp1-150m-wan/`](../../proofs/exp1-150m-wan/)
- **Scope:** Protocol and fault-tolerance engineering validation at 150M-parameter / 750-step scale (not frontier-scale pretraining).
- **Run Pin:** `0c82e6750431c466bd21a94b2d0edcaf785b3961` (pre-rebase run commit signed inside the live rerun manifests, rebased cleanly onto `main` as `84ed4c00b14f3fbd8c7a37e6e7b7cf80b800b5bd` with byte-identical `ck_diloco` runtime hashes in `checkpoint_manifest.json`; includes PR #33 dense-warmup outer Nesterov momentum restoration plus the coordinate-wise non-zero 2D SparseLoCo peer aggregation fix in `python/ck_diloco/`)

## 1. Two Distinct Experiment 1 Configurations (Post-Fix Rerun vs. Stage 2 Baseline)

Experiment 1 consists of two distinct 750-step runs kept strictly separated so no hardware, churn, or perplexity metric is conflated across configurations:

| Dimension | Post-Fix Rerun (`E1-SL-125-97-750-rerun`, `0c82e675`) | Earlier Stage 2 Baseline (`E1-SL-125-97-750`, `b694ef19`) |
| --- | --- | --- |
| **GPU fleet & VRAM envelope** | Four `24 GB` traffic-shaped cloud GPUs (1 A10 + 3 RTX 3090), `grad_ckpt=false`, `12.42 GiB` CUDA peak | Mixed cloud GPUs including `12 GiB` consumer RTX 3060 validation at **`5.58 GiB` CUDA peak** (`6.55 GiB` `nvidia-smi`, `grad_ckpt=true`) |
| **Network shaping** | 2 unthrottled + 2 Linux `tc tbf`-shaped (`19.07` and `17.82 Mbps` measured `16 MiB` probes) | 2 unthrottled + 2 Linux `tc`-shaped (`7.56` and `8.50 Mbps` measured probes) |
| **Mid-run worker departure** | **None** (`4/4` quorum across all 6 rounds, no forced `SIGKILL`) | **Live mid-round `SIGKILL` at step `560`** (`15.35 s` detection, `{22, 21, 21}` split) and **cold-cache rejoin at step `625`** |
| **Sealed Pool 3 perplexity vs. `22.6` control** | **`32.0` (`31.9951`, `+41.55%`)** after Nesterov + non-zero 2D mean fixes | `55.3` (`55.3170`, `+144.73%`) pre-fix |
| **Checkpoint bundle size** | **`8.35 GB` (`8,348,884,166 B`)** including `596.3 MB` FP32 `outer_state.safetensors` | `7.75 GB` (`7,752,447,095 B`) |

### Post-Fix Rerun Four-GPU Cloud Topology (`E1-SL-125-97-750-rerun`)

The post-fix rerun (`E1-SL-125-97-750-rerun`) executed across four cross-continent **traffic-shaped `24 GB` cloud GPUs (2 unthrottled + 2 shaped)** running Ubuntu Linux with Ring 3 host CUDA isolation (`OL9`) and no forced mid-run worker departure:

| Role (Logical Slot) | GPU (`VRAM`) | Region | Peak VRAM (`CUDA` / `nvidia-smi`) | Network Profile |
| --- | --- | --- | :---: | --- |
| `op1` (Slot 0 + Coordinator + Eval + Parity) | NVIDIA A10 (`24 GB`) | Illinois, US | `12.42 / 13.76 GiB` (`grad_ckpt=false`, `mb=4`) | Unthrottled cloud WAN |
| `op2` (Slot 1) | RTX 3090 (`24 GB`) | China (`CN`) | `12.42 / 13.42 GiB` (`grad_ckpt=false`, `mb=4`) | Unthrottled cloud WAN |
| `cons1` (Slot 2) | RTX 3090 (`24 GB`) | Nevada, US | `12.42 / 13.42 GiB` (`grad_ckpt=false`, `mb=4`) | Linux `tc tbf` `20 Mbit` upload cap (simulating asymmetrical home uplink) |
| `cons2` (Slot 3) | RTX 3090 (`24 GB`) | Japan (`JP`) | `12.42 / 13.42 GiB` (`grad_ckpt=false`, `mb=4`) | Linux `tc tbf` `20 Mbit` upload cap (simulating asymmetrical home uplink) |

- **Open-source purity (`OL9`):** Host CUDA PyTorch remained strictly out-of-tree in Ring 3, with zero `nvidia-*` components in repository lockfiles or the published CycloneDX 1.6 SBOM ([`proofs/exp1-150m-wan/cyclonedx-sbom.json`](../../proofs/exp1-150m-wan/cyclonedx-sbom.json)).
- **Measured traffic-shaped upload goodput (`tc_probes` in `benchmark_result.json`):** Live `16 MiB` (`16,777,216 B`) TCP upload probes on the two `tc`-shaped cloud nodes measured **`19.07 Mbps`** (`7.038 s`, `cons1`) and **`17.82 Mbps`** (`7.533 s`, `cons2`).
- **Consumer `12 GB` VRAM envelope (separate Stage 2 baseline):** Because all four post-fix rerun nodes were `24 GB` cloud GPUs, the rerun ran with `grad_ckpt=false` (`12.42 GiB` CUDA peak, matching the single-GPU AdamW control). The earlier Stage 2 run (`b694ef19`, pinned in `pre_fix_stage2_baseline` inside `benchmark_result.json`) separately verified the consumer `12 GiB` RTX 3060 envelope at **`5.58 GiB` CUDA** (`6.55 GiB` `nvidia-smi`) with gradient checkpointing enabled, along with live mid-round worker departure and rejoin (Section 5).

## 2. Post-Fix Run A (`E1-SL-125-97-750-rerun`): Dense-Warmup Nesterov and Support-Normalized SparseLoCo

The post-fix rerun trained across the exact same `750` global steps (`524,288` global tokens/step, `H = 125` inner steps per outer round, `6` outer rounds, `393,216,000` Pool 1 tokens, `ef_warmup = 500`, `outer_lr = 0.7`, `outer_momentum = 0.9`, `beta_ef = 0.95`, `SparseLoCo k = 128`) over real WAN `SafetensorsHTTPTransport` with per-slot Ed25519 signatures and `BLAKE3`/`SHA-256` payload checks. Post-fix round figures below come directly from current [`proofs/exp1-150m-wan/benchmark_result.json`](../../proofs/exp1-150m-wan/benchmark_result.json), while the `Pre-Fix Stage 2 Combined` comparison column cites the superseded Stage 2 benchmark baseline (`b694ef19`):

| Round (Steps) | Wire Codec (`Bytes / Slot`) | Outer Rule (`outer_v` L2 Norm) | Accepted Slots (`Tokens / Slot`) | `sync_total_sec` | Rotating Pool 2 Probe Loss (Base to Combined) | Pre-Fix Stage 2 Combined |
| :---: | --- | --- | :---: | ---: | :---: | ---: |
| `R1` (`1..125`) | Dense BF16 (`298,143,744 B`) | Nesterov `mu=0.9` (`30.80`) | `[0, 1, 2, 3]` (`16,384,000`) | `1,000.34 s` | `10.5436` to `6.4210` (`-4.1227`) | `6.6949` |
| `R2` (`126..250`) | Dense BF16 (`298,143,744 B`) | Nesterov `mu=0.9` (`54.90`) | `[0, 1, 2, 3]` (`16,384,000`) | `1,022.51 s` | `6.1276` to `5.3711` (`-0.7565`) | `5.4556` |
| `R3` (`251..375`) | Dense BF16 (`298,143,744 B`) | Nesterov `mu=0.9` (`75.20`) | `[0, 1, 2, 3]` (`16,384,000`) | `1,025.76 s` | `5.3588` to `4.6132` (`-0.7456`) | `4.8699` |
| `R4` (`376..500`) | Dense BF16 (`298,143,744 B`) | Nesterov `mu=0.9` (`88.12`) | `[0, 1, 2, 3]` (`16,384,000`) | `1,023.75 s` | `4.2573` to `3.4968` (`-0.7605`) | `3.8547` |
| **`R5` (`501..625`)** | **SparseLoCo `k=128` (`10,855,680 B`)** | **Non-zero 2D mean, EF (`88.12`)** | **`[0, 1, 2, 3]` (`16,384,000`)** | **`996.44 s`** | **`3.4640` to `3.2196` (`-0.2445`)** | **`3.7728`** |
| **`R6` (`626..750`)** | **SparseLoCo `k=128` (`10,855,680 B`)** | **Non-zero 2D mean, EF (`88.12`)** | **`[0, 1, 2, 3]` (`16,384,000`)** | **`1,513.11 s`** | **`3.8699` to `3.6572` (`-0.2127`)** | **`4.1450`** |

- **Two landed `ck_diloco` convergence fixes exercised live:**
  1. **Dense-warmup outer Nesterov momentum (PR #33, `ec896f7`):** In Stage 2 (`b694ef19`), `outer_state.safetensors` held only `141 B` (`1` tensor) because outer Nesterov momentum was bypassed throughout Rounds `1..4`. In this rerun, `outer_v` accumulated cleanly across all four dense rounds (`30.80` to `88.12` L2 norm) and persisted as a full **`596,260,508 B` (`200`-tensor)** `outer_state.safetensors` inside the canonical 4-slot checkpoint `step_000000000750`.
  2. **Coordinate-wise non-zero 2D SparseLoCo peer aggregation (`python/ck_diloco/`):** Standard token-weighted dense averaging over sparse spatial `64x64` blocks (no DCT, `top-k=128` elements per block) silently scales down any coordinate selected by fewer than `N` peers (up to `0.25x` on 4 slots when peers select disjoint top-`k` block elements). Switching 2D SparseLoCo aggregation to `coordinate_nonzero_token_weighted_mean` (dividing each selected coordinate by the token weight of peers that actually transmitted it, while retaining full-quorum averaging for dense 1D tensors) boosted Rounds 5 and 6 Pool 2 delta from `-0.1397` / `-0.1189` (pre-fix) to **`-0.2445`** / **`-0.2127`**.
- **`SparseLoCo k=128` per-sparse-round compression vs. cumulative 6-round update payload:** Switching from dense BF16 (`298,143,744 B`, `298.1 MB/slot`) to `SparseLoCo k=128` (`10,855,680 B`, `10.86 MB/slot`) delivered **`27.46x` wire byte compression per sparse round (rounds 5 and 6 after 4 dense warmup rounds)** (`298,143,744 / 10,855,680 = 27.4643x`, verified directly in `benchmark_result.json`). Across all `6` rounds of this short `750`-step run (`4` dense rounds + `2` sparse rounds), cumulative update payload per slot was **`1.21 GB` (`1,214,286,336 B`) vs. `1.79 GB` (`1,788,862,464 B`)** for an all-dense 6-round run, a **`32.1%` (`32.12%`) reduction in total update payload**. *(Off-git operational worker logs additionally recorded `cons1` upload wall time dropping from `135.69..136.16 s` in dense Rounds 1..4 to `5.13..5.21 s` in sparse Rounds 5..6, a `26.1x` per-round speedup, and `cons2` trans-Pacific upload wall time dropping from `136.72..150.53 s` to `5.88..5.91 s`, a `23.2x..25.6x` per-round speedup.)*
- **Canonical 4-slot checkpoint `step_000000000750`:**
  - Total bundle bytes: **`8,348,884,166 B` (`8.35 GB`)** across all `11` required state roles, zero `pickle`, including full `596.3 MB` FP32 `outer_state.safetensors`
  - Canonical `bundle_merkle_blake3`: `87f7912e5bdad1921ef038c00ee71452fc781ffafb3a2005822ef2a30a97e9da`
  - Final step-750 training loss: `3.5273` (`4/4` quorum on every round, `0` rejected slots, `0` clipped slots)

## 3. Single-Site Control (`E1-CTRL-750`) and Apples-to-Apples Sealed Pool 3 Evaluation

Both the post-fix 4-GPU checkpoint and the saved single-GPU AdamW control (`model_ctrl_750.safetensors`, `SHA-256 = 212af9e53fb96e95bc00cd7df2535207321d014407f57d9c94cf81706e769a15`, trained from identical genesis `step_000000000000` over identical Pool 1 tokens and cosine LR schedule on an RTX 3090 in `16,053.74 s`, `24,493.73 tok/s`) were evaluated across all `24,576` sealed Pool 3 sequences (`50,331,648` tokens):

| Run | Mode | Sealed Pool 3 Mean Cross-Entropy | Sealed Pool 3 Perplexity | Relative Gap vs Control (2,000-Bootstrap 95% CI) |
| --- | --- | ---: | ---: | :---: |
| `E1-CTRL-750` (Run B) | Single-site synchronous AdamW (`524k` tok/step) | `3.118078` | **`22.6029`** | Baseline |
| `E1-SL-125-97-750` (Stage 2 pre-fix, `b694ef19`) | 4-GPU WAN DiLoCo + SparseLoCo (pre-fix, with live churn) | `4.013080` | `55.3170` | `+144.73%` (`[+144.07%, +145.40%]`) |
| **`E1-SL-125-97-750-rerun` (Post-fix, `0c82e675`)** | **4-GPU WAN DiLoCo + SparseLoCo (Nesterov + non-zero 2D mean)** | **`3.465582`** | **`31.9951` (`32.0`)** | **`+41.55%` (`[+41.41%, +41.69%]`)** |

- **Measured improvement:** The two `ck_diloco` fixes lowered sealed Pool 3 perplexity by **`-23.32` PPL points** (`-0.5475` cross-entropy nats), cutting the pre-fix `+144.73%` gap down to **`+41.55%`** (`-103.18` percentage points, eliminating `71.3%` of the pre-fix gap).
- **Why `32.0` still trails `22.6` at `750` steps (`H = 125`):**
  1. **Synchronous vs. infrequently synced replica updates:** Single-GPU AdamW performs `750` consecutive full-batch (`524,288` tokens/step) global updates. At `H = 125`, 4-GPU DiLoCo runs four isolated `131,072`-token/step replicas for `125` local steps before each outer sync (already opening a `+0.357` cross-entropy gap inside Round 1 before Sync 1), executing only **`6` outer rounds total** across the `750`-step (`12.5%` of `6,000`) window.
  2. **Cold error-feedback transition on Rounds 5 and 6:** Rounds 1..4 run dense outer Nesterov (`mu = 0.9`). Rounds 5 and 6 enter SparseLoCo with a fresh zeroed error-feedback residual (`beta_ef = 0.95`, relaxation time constant `tau = 20` rounds) and `outer_nesterov_applied = false` (per SparseLoCo design, where error feedback replaces outer Nesterov). Only `2` sparse rounds elapse by step `750`, far short of the `48`-round (`6,000`-step) steady-state horizon where SparseLoCo matches dense DiLoCo.
  3. **Strict apples-to-apples discipline:** We intentionally kept `750` steps and `H = 125` fixed rather than running hyperparameter sweeps or shortening `H`, so the comparison against Stage 2 (`55.3`) and the synchronous control (`22.6`) remains directly comparable. Per [`docs/spec/phase-0-harnesses.md`](../spec/phase-0-harnesses.md) Section 2.8, `A-PPL-H125` (`<= 1.5%`) is a research/codec-selection target reported candidly (`passes_a_ppl_h125_1_5pct: false` at step `750`) rather than waived.

## 4. 20-Step 4-Slot `ck parity` Replay, Full `8.35 GB` `BEP 52` + `BEP 19` Proof, and Negative Controls

Unmodified Ring 1 `ck_diloco.parity.verify_checkpoint_parity` executed a `20`-step 4-slot GPU continuation (`steps 751..770`, `10,485,760` tokens, `same_arch_deterministic`, reference trace in [`proofs/exp1-150m-wan/parity_reference_trace_751_770.json`](../../proofs/exp1-150m-wan/parity_reference_trace_751_770.json)) against both a live standard `BEP 52` BitTorrent v2 TCP seeder and a live `BEP 19` HTTP `Range`/`206`/`ETag` mirror, followed by three tampered negative controls:

| Parity Gate | Measured Value (`benchmark_result.json`) | Bound (`same_arch_deterministic`) | Live Receipt |
| --- | --- | --- | :---: |
| `A-V1_spdx_sbom` & `A-V3_bundle_hashes` | `0` `OL9` violations, valid CycloneDX 1.6 SBOM, exact `8.35 GB` (`8,348,884,166 B`) hashes and Merkle root | Exact | **PASS** |
| `publisher_authorized` & `state_roles_complete` | Strict RFC 8032 Ed25519 + all `11` required state roles present (including `596.3 MB` `outer_state.safetensors`) | `true` | **PASS** |
| `locators_verified` (`btih-v2` & `https`) | Both `btih-v2` and `https` verified all **`8,348,884,166 B`** (`8.35 GB`) end to end | Both `true` | **PASS** |
| `A-V4_step1` (`rel` / `abs`) | **`0.0`** / **`0.0`** (bit-exact Step-751 loss `3.458484`) | `<= 1e-5` / `<= 5e-5` | **PASS** |
| `A-V4-NEG_off_by_one` | `s-1 = 0.01232`, `s+1 = 0.01534` | Both `>= 0.01` | **PASS** |
| `A-V6-LR` | Exact cosine LR match across all `20` steps | `rel_diff <= 1e-6` | **PASS** |
| `A-V6-20_mean` (`rel` / `abs`) | **`5.40e-6`** / **`1.88e-5`** (`18.5x` tighter than bound) | `<= 1e-4` / `<= 5e-4` | **PASS** |
| `A-V6-20_max` (`rel` / `abs`) | **`9.35e-6`** / **`3.27e-5`** (`53x` tighter than bound) | `<= 5e-4` / `<= 2e-3` | **PASS** |
| `finite_and_no_spike` | `0` `NaN`/`Inf`; loss `3.4585` to `3.4379` overall (`<= +0.0309` above `pre_sync_ema = 3.5288`), but step `765` (`3.5597`) hit `+0.0727` above dipped running EMA after easy shard at step `754` (`3.3771`) | `<= 0.05` above running EMA | **FAIL** (`loss_divergence`) |

- **Tampered negative controls (`3/3` fail-closed `hard_fail`, pinned in `parity_negative_controls` in `benchmark_result.json`):**
  1. `cursor_step_offset_plus_1`: `hard_fail` (`step1_abs_loss_delta = 0.01534`)
  2. `wrong_permutation_seed` (`99999` vs `34521`): `hard_fail` (`step1_abs_loss_delta = 0.04496`)
  3. `tampered_bundle_file_1byte` (1-byte flip in `trainer_state.json`): `hard_fail` (`hash_mismatch`: cryptographic digest mismatch)
- **Candid attestation status (`10/11` gates passed, real-corpus EMA calibration finding):** Compared with Stage 2 (`b694ef19`, which failed `locators_verified`, `A-V4-NEG_off_by_one`, and `finite_and_no_spike`), PR #33's fixes passed both full **`8.35 GB` `BEP 52` + `BEP 19` locator verification** and **`A-V4-NEG_off_by_one`**, bringing live parity to `10/11` passing gates with `5.40e-6` mean relative delta. The verbatim signed [`reproduction_attestation.json`](../../proofs/exp1-150m-wan/reproduction_attestation.json) still emits `verdict: "hard_fail"` (`failure_reasons: ["loss_divergence"]`) solely because Common Pile v0.1's natural batch-to-batch variance (`std ~ 0.045`; trailing steps `731..750` span `3.457..3.594`) caused an easy shard at `step 754` (`3.3771`, `-0.1518` below `pre_sync_ema`) to drag the running 20-step EMA down to `3.4870` before a normal harder shard at `step 765` (`3.5597`, still below `step 737 = 3.5945` and only `+0.0309` above `pre_sync_ema`) exceeded the fixed `0.05` single-step EMA threshold by `+0.0227`. We publish the verbatim signed receipt without waiving or altering the threshold retroactively.

## 5. Stage 2 Live Mid-Round `SIGKILL` Survival and Cold-Cache Rejoin Provenance

Live mid-round node-kill survival and the `12 GB` consumer VRAM envelope were verified in the initial Stage 2 4-GPU run (`b694ef19`, whose summary and signed digests are cross-referenced in `pre_fix_stage2_baseline` inside `benchmark_result.json` and in Track C [`C-02`/`C-04`/`C-05`](track-c-credible-exit.md)):

- **Mid-round `SIGKILL` at step `560`:** `cons2` (`slot 3`) was terminated with `SIGKILL` during SparseLoCo Round 5. The coordinator detected the **`15.35 s`** heartbeat timeout and deterministically reassigned the remaining `65` post-kill steps (`561..625`) across surviving slots `{0: 22, 1: 21, 2: 21}` microbatches (`524,288` exact tokens/step, zero dropped or duplicated tokens after reassignment).
- **Cold-cache rejoin at step `625`:** `cons2` wiped its local cache, downloaded Round 5 weights plus its checkpointed `slot 3` state, rejoined Round 6 at balanced `{16, 16, 16, 16}` microbatches with positive Pool 2 `LossScore` (`+0.039542`), and committed `4/4` quorum on checkpoint `5fe076721a3b17474d15a2855a21d7970a808c89da49f71d1418a738d0a39342` (`7.75 GB`).

## 6. Published Signed Artifacts and Digests

- Post-fix Checkpoint `BEP 52` `infohash_v2`: `e413fba13785997cc183c8d8ddedfc260e4cf0e910126341b9ba48aede101ef5`
- Post-fix Release `BEP 52` `infohash_v2`: `eb45286b1423d3adea7b85306c29efc4b052c7e484edc9714c86d3970fb208f0`
- Pinned 98-shard `DatasetManifest` `BLAKE3` (`154,814 B`, travels in full bundle): `522ca76cecf2792d83562f1b9e8cf2d622a07ed8cb20841c62ceb76ed85f299e`
- Verifiable offline manifests in [`proofs/exp1-150m-wan/`](../../proofs/exp1-150m-wan/):
  - [`project_record.json`](../../proofs/exp1-150m-wan/project_record.json), [`experiment_record.json`](../../proofs/exp1-150m-wan/experiment_record.json), [`checkpoint_manifest.json`](../../proofs/exp1-150m-wan/checkpoint_manifest.json), [`release_record.json`](../../proofs/exp1-150m-wan/release_record.json), [`reproduction_attestation.json`](../../proofs/exp1-150m-wan/reproduction_attestation.json)
  - [`benchmark_result.json`](../../proofs/exp1-150m-wan/benchmark_result.json), [`parity_reference_trace_751_770.json`](../../proofs/exp1-150m-wan/parity_reference_trace_751_770.json), [`cyclonedx-sbom.json`](../../proofs/exp1-150m-wan/cyclonedx-sbom.json)
- **Historical `mirror.example.org` placeholder disclosure:** The committed `proofs/exp1-150m-wan/checkpoint_manifest.json` (along with `experiment_record.json` and `release_record.json`) retains its run-time `mirror.example.org` placeholder HTTPS/web-seed entry solely to preserve its original Ed25519 signature for offline verification (`python3 -m ck_core.cli verify proofs/exp1-150m-wan/checkpoint_manifest.json`). It is not a live HTTPS mirror. New manifests reject RFC 2606 placeholder domains (`example.org`, `example.com`, `example.net`) by default in `ck_diloco`, `ck-p2p`, and `ci/check_purity.py`. For live parity replay against your own mirror or peer, pass `--bt-peer`, `--https-mirror-url` (or `--https-url`), and `--checkpoint-dir` (or `--bundle-dir`) as documented in [`docs/VERIFY.md`](../VERIFY.md).
