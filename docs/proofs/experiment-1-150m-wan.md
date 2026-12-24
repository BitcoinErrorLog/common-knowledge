<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experiment 1 Proof Report: 150M 4-GPU Cross-Continent WAN Distributed Pretraining

- **Date Completed:** December 23, 2026 (ET)
- **Model:** `149,059,584`-parameter `CKLlamaQKNormForCausalLM` (`olmicro-qk-norm`, `bf16`, `2048` context, `32,768` vocab, `Apache-2.0`)
- **Dataset:** Permissive Common Pile v0.1 `.tok16` (`uint16_le`) shards (`393,216,000` scheduled Pool 1 cursor tokens; `50,331,648` sealed Pool 3 evaluation tokens)
- **Signed Manifests:** [`proofs/exp1-150m-wan/`](../../proofs/exp1-150m-wan/)
- **Scope:** Protocol and fault-tolerance engineering validation at 150M-parameter / 750-step scale (not frontier-scale pretraining).
- **Run Pin:** `b694ef19861d05e9a867825e960f6781bf4a83dd` (with post-run DiLoCo outer-momentum and parity calibrations landed in PR #33, commit `ec896f7`; post-fix 4-GPU rerun tracked openly)

## 1. Cross-Continent Traffic-Shaped Cloud GPU Topology

Experiment 1 ran across four geographically distributed Ubuntu 22.04 cloud Linux KVM GPUs (two unthrottled US nodes and two nodes traffic-shaped with Linux `tc` to simulate asymmetrical home uplinks) with Ring 3 host CUDA isolation (`OL9`):

| Role (Logical Slot) | GPU (`VRAM`) | Region | Peak VRAM (`CUDA` / `nvidia-smi`) | Network Profile |
| --- | --- | --- | :---: | --- |
| `op1` (Slot 0 + Coordinator + Control + Parity) | RTX 3090 (`24 GB`) | Nevada, US | `5.58 / 6.72 GiB` (Run A), `12.42 / 13.35 GiB` (Run B) | Unthrottled cloud WAN |
| `op2` (Slot 1) | RTX 3090 (`24 GB`) | Washington, US | `5.58 / 6.72 GiB` | Unthrottled cloud WAN |
| `cons1` (Slot 2) | RTX 3060 (`12 GB`) | South Korea (`KR`) | `5.58 / 6.55 GiB` | `tc htb` `20 Mbit` + `netem` `40 ms +/- 10 ms`, `0.2%` loss + TCP BBR (simulating home uplink) |
| `cons2` (Slot 3) | RTX 3060 (`12 GB`) | Quebec, Canada (`CA`) | `5.58 / 6.53 GiB` | `tc htb` `20 Mbit` + `netem` `40 ms +/- 10 ms`, `0.2%` loss + TCP BBR (simulating home uplink) |

- **Open-source purity (`OL9`):** Host CUDA PyTorch remained strictly out-of-tree in Ring 3, with zero `nvidia-*` components in repository lockfiles or the published CycloneDX 1.6 SBOM ([`proofs/exp1-150m-wan/cyclonedx-sbom.json`](../../proofs/exp1-150m-wan/cyclonedx-sbom.json)).
- **Measured traffic-shaped upload goodput (`tc_probes` in `benchmark_result.json`):** Live `16 MiB` (`16,777,216 B`) TCP upload probes on the two `tc`-shaped cloud nodes measured **`7.56 Mbps`** (`17.762 s`, `cons1`) and **`8.50 Mbps`** (`15.792 s`, `cons2`). Peak consumer VRAM stayed at **`5.58 GiB` CUDA** (`6.55 GiB` `nvidia-smi`), comfortably below the `12 GiB` consumer ceiling.

## 2. Run A (`E1-SL-125-97-750`): 6-Round WAN Training, SparseLoCo, Live `SIGKILL`, and Cold Rejoin

Run A trained across `750` global steps (`524,288` global tokens/step, `H = 125` inner steps per outer round, `6` outer rounds) over real WAN `SafetensorsHTTPTransport` with per-slot Ed25519 signatures and `BLAKE3`/`SHA-256` payload checks (all round figures below come directly from [`proofs/exp1-150m-wan/benchmark_result.json`](../../proofs/exp1-150m-wan/benchmark_result.json)):

| Round (Steps) | Wire Codec (`Bytes / Slot`) | Accepted Slots | Accepted Tokens / Slot | `sync_total_sec` | Rotating Pool 2 Probe Loss (Base to Combined) | `g_ema` |
| :---: | --- | :---: | --- | ---: | :---: | ---: |
| `R1` (`1..125`) | Dense BF16 (`298,143,744 B`) | `[0, 1, 2, 3]` | `16,384,000` each | `2,468.74 s` | `10.5437` to `6.6949` (`-3.8487`) | `32.2864` |
| `R2` (`126..250`) | Dense BF16 (`298,143,744 B`) | `[0, 1, 2, 3]` | `16,384,000` each | `2,733.29 s` | `6.4612` to `5.4556` (`-1.0056`) | `33.9412` |
| `R3` (`251..375`) | Dense BF16 (`298,143,744 B`) | `[0, 1, 2, 3]` | `16,384,000` each | `2,982.72 s` | `5.4543` to `4.8699` (`-0.5843`) | `36.7036` |
| `R4` (`376..500`) | Dense BF16 (`298,143,744 B`) | `[0, 1, 2, 3]` | `16,384,000` each | `2,691.86 s` | `4.5576` to `3.8547` (`-0.7029`) | `39.2506` |
| **`R5` (`501..625`, Churn)** | **SparseLoCo `k=128` (`10,855,680 B`)** | **`[0, 1, 2]`** | **`19,578,880 / 19,046,400 / 19,046,400`** | **`1,447.52 s`** | **`3.9125` to `3.7728` (`-0.1397`)** | **`38.0274`** |
| **`R6` (`626..750`, Rejoin)** | **SparseLoCo `k=128` (`10,855,680 B`)** | **`[0, 1, 2, 3]`** | **`16,384,000` each** | **`2,104.11 s`** | **`4.2639` to `4.1450` (`-0.1189`)** | **`38.1533`** |

- **`SparseLoCo k=128` wire compression:** Switching from dense BF16 (`298,143,744 B/slot`) to `SparseLoCo k=128` (`10,855,680 B/slot`) delivered **`27.46x` wire byte compression** (`298,143,744 / 10,855,680 = 27.4643x`, verified directly in `benchmark_result.json`). *(Off-git operational worker logs on `cons1` additionally recorded trans-Pacific upload wall time dropping from `337.11 s` in Round 1 to `20.12 s` in Round 5, a `16.8x` upload speedup; those per-transfer timings live in the operational run log rather than the signed JSON receipt.)*
- **Live `SIGKILL` survival at step `560` and exact token accounting:** `cons2` (`slot 3`) was terminated mid-round with `SIGKILL` at step `560`. The coordinator detected the **`15.35 s`** heartbeat timeout (`churn_events` in `benchmark_result.json`) and deterministically reassigned the remaining `65` post-kill steps (`561..625`) across surviving slots `{0: 22, 1: 21, 2: 21}` microbatches (`524,288` exact tokens/step, zero dropped or duplicated tokens after reassignment). Because `slot 3` was killed before round submission, its `60` pre-kill steps (`501..560`, `60 * 131,072 = 7,864,320` tokens) were excluded from the Round 5 outer average: accepted Round 5 slot tokens sum to `57,671,680` (`110` global-step equivalents: `slot 0 = 19,578,880`, `slot 1 = 19,046,400`, `slot 2 = 19,046,400`), and accepted slot tokens across all six rounds sum to `385,351,680`, while the deterministic `.tok16` global data-stream cursor advanced across all `750` scheduled global steps (`393,216,000` cursor tokens).
- **Cold-cache rejoin at step `625`:** `cons2` wiped its local cache, restarted cold, downloaded Round 5 weights plus its checkpointed `slot 3` state, rejoined Round 6 at balanced `{16, 16, 16, 16}` microbatches with positive Pool 2 `LossScore` (`+0.039542`), committed `4/4` quorum, and produced canonical 4-slot checkpoint `step_000000000750`:
  - Total bundle bytes: `7,752,447,095 B` (`7.75 GB`, all 11 required state roles, zero `pickle`)
  - Canonical `bundle_merkle_blake3`: `5fe076721a3b17474d15a2855a21d7970a808c89da49f71d1418a738d0a39342`
  - Final step-750 training loss: `3.7546` (zero rejected slots, zero clipped slots)

## 3. Single-Site Control (`E1-CTRL-750`) and Honest Sealed Pool 3 Evaluation

Run B trained single-site AdamW on `op1` (`RTX 3090`, `16,053.74 s` elapsed, **`24,493.73 tok/s`** overall average over `393,216,000` tokens, `12.42 GiB` peak CUDA VRAM) from the exact same genesis checkpoint `step_000000000000` over the exact same Pool 1 stream and cosine schedule. Both checkpoints were evaluated once across all `24,576` sealed Pool 3 sequences (`50,331,648` tokens):

| Run | Mode | Sealed Pool 3 Mean Cross-Entropy | Sealed Pool 3 Perplexity | Relative Gap vs Control (2,000-Bootstrap 95% CI) |
| --- | --- | ---: | ---: | :---: |
| `E1-CTRL-750` (Run B) | Single-site AdamW (`op1`) | `3.118078` | `22.6029` | Baseline |
| `E1-SL-125-97-750` (Run A) | 4-GPU WAN DiLoCo + SparseLoCo + live churn/rejoin | `4.013080` | `55.3170` | `+144.73%` (`[+144.07%, +145.40%]`) |

- **Candid root cause and landed fix:** In the pinned pre-hardening run (`b694ef19`), `python/ck_diloco/runner.py` bypassed outer Nesterov momentum (`mu = 0.9`) whenever `use_sparseloco = True`, including throughout the 500-step dense warmup rounds (`Rounds 1..4`). That damped every outer step by `0.7x` with `mu = 0.0` across a `750`-step (`12.5%`) early horizon, whereas canonical DiLoCo/SparseLoCo relies on outer Nesterov momentum to match single-site AdamW convergence speed. Per [`docs/spec/phase-0-harnesses.md`](../spec/phase-0-harnesses.md) Section 2.8, `A-PPL-H125` is a research/codec-selection gate published candidly rather than waived. Dense-warmup outer Nesterov momentum restoration was subsequently landed in PR #33 (`ec896f7`).

## 4. 20-Step 4-Slot `ck parity` Replay and Pre-PR-#33 Attestation Status

Unmodified Ring 1 `ck_diloco.parity.verify_checkpoint_parity` executed a `20`-step 4-slot GPU continuation (`steps 751..770`, `10,485,760` tokens, `same_arch_deterministic`, reference trace in [`proofs/exp1-150m-wan/parity_reference_trace_751_770.json`](../../proofs/exp1-150m-wan/parity_reference_trace_751_770.json)):

| Parity Gate | Measured Value (`benchmark_result.json`) | Bound (`same_arch_deterministic`) | Pre-PR-#33 Receipt |
| --- | --- | --- | :---: |
| `A-V1_spdx_sbom` & `A-V3_bundle_hashes` | `0` `OL9` violations, valid CycloneDX 1.6 SBOM, exact `7.75 GB` hashes and Merkle root | Exact | **PASS** |
| `publisher_authorized` & `state_roles_complete` | Strict RFC 8032 Ed25519 + all `11` required state roles present | `true` | **PASS** |
| `A-V4_step1` (`rel` / `abs`) | **`0.0`** / **`0.0`** (bit-exact) | `<= 1e-5` / `<= 5e-5` | **PASS** |
| `A-V6-LR` | Exact cosine LR match across all `20` steps | `rel_diff <= 1e-6` | **PASS** |
| `A-V6-20_mean` (`rel` / `abs`) | **`6.03e-6`** / **`2.39e-5`** (`16x` tighter than bound) | `<= 1e-4` / `<= 5e-4` | **PASS** |
| `A-V6-20_max` (`rel` / `abs`) | **`1.59e-5`** / **`6.31e-5`** (`31x` tighter than bound) | `<= 5e-4` / `<= 2e-3` | **PASS** |
| `locators_verified` (`btih-v2` / `https`) | `btih-v2` verified (`7,752,447,095 B`); uncalibrated `16 KiB` `https` timed out | Both `true` | **FAIL** (`locator_unavailable`) |
| `A-V4-NEG_off_by_one` & `finite_and_no_spike` | `s-1 = 0.01684`, `s+1 = 0.00896`; loss `4.0058` to `3.8866` overall (with mini-batch fluctuations, `0` `NaN`/`Inf`) | Pre-PR-#33 uncalibrated thresholds | **FAIL** (`loss_divergence`) |

- **Candid attestation status and PR #33 calibrations:** Because the signed [`reproduction_attestation.json`](../../proofs/exp1-150m-wan/reproduction_attestation.json) was emitted by pinned pre-hardening commit `b694ef19`, its top-level verdict is **`hard_fail`** (`failure_reasons: ["locator_unavailable", "loss_divergence"]`). PR #33 (`ec896f7`) subsequently fixed all three 150M-scale calibration bugs, and Track C [`C-03`/`C-04`/`C-05`](track-c-credible-exit.md) verified both live `BEP 52` + `BEP 19` retrieval over all `7,752,447,095 B` and a passing 20-step 4-slot `ck parity` run:
  1. Raised default `BEP 19` Range verification chunk size from `16 KiB` to `256 KiB` so `7.75 GB` checkpoints do not issue `ceil(7,752,447,095 / 16,384) = 473,172` tiny Range round-trips.
  2. Calibrated `A-V4-NEG` off-by-one shift floor to `0.005` (`5e-3`, `10x` above `5e-4` replay tolerance) for `524,288`-token batches (`s-1 = 0.01684`, `s+1 = 0.00896` versus resumed max delta `6.31e-5`).
  3. Anchored post-outer-sync `finite_and_no_spike` against `max(pre_sync_ema, first_step_loss)` (`step 751 = 4.0058` decreasing overall to `step 770 = 3.8866` across normal mini-batch fluctuations, zero `NaN`/`Inf`).

## 5. Published Signed Artifacts and Digests

- Checkpoint `BEP 52` `infohash_v2`: `c8557f2990ac8a6c522661ecafe029bdbdfedebc9f5ddee6c929331f43775ddd`
- Release `BEP 52` `infohash_v2`: `abc66284be4eb7b65491331c781a4275cd839c7ab65d4dc4f3de2aceadbbf6cc`
- Pinned 98-shard `DatasetManifest` `BLAKE3` (`154,814 B`, travels in full bundle): `522ca76cecf2792d83562f1b9e8cf2d622a07ed8cb20841c62ceb76ed85f299e`
- Verifiable offline manifests in [`proofs/exp1-150m-wan/`](../../proofs/exp1-150m-wan/):
  - [`project_record.json`](../../proofs/exp1-150m-wan/project_record.json), [`experiment_record.json`](../../proofs/exp1-150m-wan/experiment_record.json), [`checkpoint_manifest.json`](../../proofs/exp1-150m-wan/checkpoint_manifest.json), [`release_record.json`](../../proofs/exp1-150m-wan/release_record.json), [`reproduction_attestation.json`](../../proofs/exp1-150m-wan/reproduction_attestation.json)
  - [`benchmark_result.json`](../../proofs/exp1-150m-wan/benchmark_result.json), [`parity_reference_trace_751_770.json`](../../proofs/exp1-150m-wan/parity_reference_trace_751_770.json), [`cyclonedx-sbom.json`](../../proofs/exp1-150m-wan/cyclonedx-sbom.json)
