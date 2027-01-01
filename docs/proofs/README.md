<!-- SPDX-License-Identifier: Apache-2.0 -->

# Common Knowledge Phase 0 Signed Benchmarks and Proof Packs

This directory indexes the published Phase 0 empirical benchmark reports and self-authenticating protocol manifests for **Common Knowledge** (`Apache-2.0`).

**Author signatures vs. independent validation:** Ed25519 signatures and `BLAKE3` digests prove tamper-evident authorship and artifact integrity, not independent third-party validation. Independent verification comes from re-checking these manifests offline or reproducing a run on your own hardware (see [`docs/VERIFY.md`](../VERIFY.md)). Phase 0 runs validate protocol and fault-tolerance engineering at `150M`-parameter and `4B`-parameter scale rather than frontier-scale pretraining.

All headline metrics in these reports and on [`https://ck.tools`](https://ck.tools) trace to the committed signed manifests, hash-pinned bundle files, and evaluation receipts under [`proofs/`](../../proofs/); where operational run-log observations are cited, they are labeled explicitly.

## Published Proof Packs

| Benchmark | Report | Signed Manifests | Key Verified Findings |
| --- | --- | --- | --- |
| **Experiment 1: 150M 4-GPU Distributed Pretraining** | [`experiment-1-150m-wan.md`](experiment-1-150m-wan.md) | [`proofs/exp1-150m-wan/`](../../proofs/exp1-150m-wan/) | **Post-fix rerun (`0c82e675`):** four cross-continent **traffic-shaped `24 GB` cloud GPUs (2 unthrottled + 2 Linux `tc`-shaped at `19.07` and `17.82 Mbps`, no forced mid-run worker departure)**, `393,216,000` Pool 1 tokens, **`32.1%` lower cumulative update traffic across all 6 rounds (`1.21 GB` vs `1.79 GB` per slot)** and **`27.46x` `SparseLoCo k=128` wire compression per sparse round (rounds 5 and 6 after 4 dense warmup rounds)** (`298.1 MB` down to `10.86 MB` per slot), sealed Pool 3 perplexity **`32.0` (`31.9951`, `+41.55%`) vs `22.6` (`22.6029`) single-GPU AdamW control**, and **`10/11` `ck parity` gates passing** on the `8.35 GB` checkpoint (`0.0` Step-1 delta, `5.40e-6` 20-step mean delta, full `8.35 GB` `BEP 52` + `BEP 19` verification, `3/3` tampered controls failing closed; verbatim attestation records `hard_fail` solely on a real-corpus batch-variance EMA dip at step `765`, `+0.0727` vs `0.05`). **Separate Stage 2 baseline (`b694ef19`):** verified the **`5.58 GiB` peak VRAM envelope on a `12 GiB` consumer GPU** (`grad_ckpt=true`), `7.56`/`8.50 Mbps` shaped links, and **live mid-round `SIGKILL` survival at step `560`** (`{22, 21, 21}` split) with cold-cache rejoin at step `625` (`55.3` vs `22.6` PPL, `7.75 GB` checkpoint). |
| **Experiment 2: Qwen3 4B Coding Benchmark** | [`experiment-2-qwen3-coding-loop.md`](experiment-2-qwen3-coding-loop.md) | [`proofs/exp2-qwen3-coding-loop/`](../../proofs/exp2-qwen3-coding-loop/) | `320` paired evaluation tasks (`60` dev + `260` sealed holdouts: `200` confirmation and `60` general non-regression floor) in two-container rootless `ck-verifier` / `ck-candidate` isolation. Candidate adapter cleared accuracy (`+20.50 pp`, `p = 1.673e-7`) and non-regression gates but reduced unmerged `--lora` decode throughput by **`21.64%`** (`125.29` down to `98.18 tok/s`), which is a **`+27.62%` increase in time per token** (`7.981` to `10.186 ms/tok`; both exceed `15.0%`), so the fail-closed release gate refused adapter promotion and shipped a signed `documentation_bundle` `ReleaseRecord` with an offline `1,182`-chunk BM25 pack (pinned in [`bundle_readme.md`](../../proofs/exp2-qwen3-coding-loop/bundle_readme.md)). |
| **Track C: 4-VM Credible-Exit Disconnect Drill** | [`track-c-credible-exit.md`](track-c-credible-exit.md) | [`proofs/track-c-credible-exit/`](../../proofs/track-c-credible-exit/) | Formal 4-VM drill under active kernel `nftables` + `dnsmasq` severance (`0` upstream bytes): **`7/7` gates passed and all `7/7` verbatim signed gate receipts (`bound_c01_receipt.json` through `bound_c07_receipt.json`), the full signed bundle (`track_c_bound_receipts.json`), the drill config (`clean-exit_drill_config.json`), the operator fork approval (`c06_observer_approval.json`), and all `24/24` verifier `SandboxReceipt` records (`c07_task_receipts_canonical.json`) are committed in git and verify offline via `ck drill verify-receipts`**. Checkpoint scope: the full `7.75 GB` (`150M`) checkpoint was recovered over P2P (`10.05 GB` total across 5 bundles) and ran an offline CPU forward pass (`C-05`), the automated 20-step offline CPU parity check (`C-05`) and offline CPU training fork (`C-06`) used a separate `834 KB` drill checkpoint, and the full `150M` 20-step continuation ran in a separate GPU harness (Experiment 1). |

## Verify All Published Manifests Offline

The `44` committed Ed25519 signatures span six domain-separated RFC 8785 JCS signature schemes:
- `common-knowledge-record-v1` (`10` v1 public records under `proofs/exp1-150m-wan/` and `proofs/exp2-qwen3-coding-loop/`, 6-key `signature` envelope)
- `common-knowledge-drill-gate-receipt-v1` (`7` Track C gate receipts: `bound_c01_receipt.json` through `bound_c07_receipt.json` and the matching bundled receipts inside `track_c_bound_receipts.json`)
- `common-knowledge-host-isolation-v1` (`1` clean-exit host-isolation attestation inside `track_c_bound_receipts.json`)
- `common-knowledge-drill-bundle-v1` (`1` top-level Track C bundle signature inside `track_c_bound_receipts.json`)
- `common-knowledge-fork-approval-v1` (`1` Track C operator fork approval: `c06_observer_approval.json`)
- `common-knowledge-sandbox-receipt-v1` (`24` Track C closed-world `SandboxReceipt` records in `c07_task_receipts_canonical.json`)

All checks below run completely offline on a fresh clone with zero network calls. For a plain-language walkthrough and instructions to join a training slot or sign your own `ReproductionAttestation`, see [`docs/VERIFY.md`](../VERIFY.md).

### 1. Cryptographic Signatures, Draft 2020-12 Schemas, All Cross-Record Pins, 7/7 Track C Gates, and SBOMs

```bash
PYTHONPATH=python python3 -m pytest tests/test_published_proof_manifests.py -vv
```

This verifies:
- All `10` published v1 public records (`common-knowledge-record-v1`) against [`schemas/v1/`](../../schemas/v1/) using ECMA-262 regex validation and strict RFC 8032 Ed25519 verification (`verify_public_record_signature` and `verify_fetched_public_record`).
- Every published cross-record JCS `BLAKE3`, `SHA-256`, and byte-length pin across Experiment 1 and Experiment 2 (`project_record_blake3`, `experiment_record_blake3`, `dataset_manifest_ref`, `source_checkpoint_blake3`, `source_bundle_merkle_blake3`, `target_record_blake3`, `target_bundle_merkle_blake3`, `supporting_attestations`, `code_pin.sbom_blake3`, and `sbom_blake3`).
- Permissive license CycloneDX 1.6 SBOM validity for `proofs/exp1-150m-wan/cyclonedx-sbom.json` and `proofs/exp2-qwen3-coding-loop/sbom.cdx.json`, plus exact raw `BLAKE3`, `SHA-256`, and `byte_length` artifact checks linking `cyclonedx-sbom.json`, `sbom.cdx.json`, `benchmark_result.json`, `parity_reference_trace_751_770.json`, `exp2_ol10_gate_report.json`, and `bundle_readme.md` (`1,182` BM25 chunks) to their signed `ReleaseRecord` manifests.
- All `7/7` committed Track C gate receipts (`bound_c01_receipt.json` through `bound_c07_receipt.json`), full end-to-end `verify_drill_receipts` verification of `track_c_bound_receipts.json` against `clean-exit_drill_config.json`, the operator fork approval (`c06_observer_approval.json`), all `24/24` `SandboxReceipt` records (`c07_task_receipts_canonical.json`), and real Ed25519 tampered-signature negative checks across every signature domain.

### 2. Inspect and Verify Every 6-Key v1 Public Record via Python

```bash
PYTHONPATH=python python3 -c '
import pathlib
from ck_core.crypto import verify_public_record_signature
from ck_core.jcs import loads_strict_ijson

for path in sorted(pathlib.Path("proofs").glob("exp*/*.json")):
    rec = loads_strict_ijson(path.read_text(encoding="utf-8"))
    if not isinstance(rec, dict):
        continue
    sig = rec.get("signature")
    if not (isinstance(sig, dict) and "canonical_storage_path" in sig):
        continue
    digest = verify_public_record_signature(rec)
    sv = rec["schema_version"]
    print(f"OK  {path}  {sv}  blake3={digest}")
'
```

*(All `7/7` Track C receipts and the signed bundle are also verified directly via `python3 -m ck_core.cli drill verify-receipts` in [`docs/VERIFY.md`](../VERIFY.md) and by `test_track_c_all_seven_gates_and_canonical_sandbox_receipts_verify_offline` in [`tests/test_published_proof_manifests.py`](../../tests/test_published_proof_manifests.py).)*

### 3. CLI Purity, SBOM, Contract Parity, Rust, and Node 22 Checks

```bash
# Permissive repository static purity gate and published proof SBOM validation
PYTHONPATH=python python3 -m ck_core.cli purity --repo-root . --static-only
PYTHONPATH=python python3 -m ck_core.cli purity --repo-root . --static-only --validate-sbom proofs/exp1-150m-wan/cyclonedx-sbom.json
PYTHONPATH=python python3 -m ck_core.cli purity --repo-root . --static-only --validate-sbom proofs/exp2-qwen3-coding-loop/sbom.cdx.json

# Verify all 13 Draft 2020-12 schemas and 20 cross-language golden vectors
PYTHONPATH=python python3 -m ck_core.cli contract-gen --check

# Rust core, DHT, P2P, and Credible-Exit FSM test suites
cargo test --workspace --locked

# Zero-dependency Node 22 indexer and schema conformance tests
node --test packages/ck-indexer/test/*.test.mjs
```

## Canonical Signed Record Digests (JCS BLAKE3)

| Benchmark | Record | File | Canonical JCS `BLAKE3` |
| --- | --- | --- | --- |
| Experiment 1 | `ProjectRecord` | [`proofs/exp1-150m-wan/project_record.json`](../../proofs/exp1-150m-wan/project_record.json) | `dc1b368101047aba172971f336975b1d9a6c55e481d4bdb0f851084966d55480` |
| Experiment 1 | `ExperimentRecord` | [`proofs/exp1-150m-wan/experiment_record.json`](../../proofs/exp1-150m-wan/experiment_record.json) | `9a8116aa508ef1651cbd6f2d7697a4ac1184aaf4057a8eed4a92fbe47e61c979` |
| Experiment 1 | `CheckpointManifest` (`step 750`, post-fix) | [`proofs/exp1-150m-wan/checkpoint_manifest.json`](../../proofs/exp1-150m-wan/checkpoint_manifest.json) | `df3f92a18d9b5243c682bca1b0aa3a6fde9bce3e118c92e4d834b7a939472d34` |
| Experiment 1 | `ReleaseRecord` (`base_model`, post-fix) | [`proofs/exp1-150m-wan/release_record.json`](../../proofs/exp1-150m-wan/release_record.json) | `25c7caf4f0416d5c42024caac7f5b25d308824708b7fad81bf202d3a2307f908` |
| Experiment 1 | `ReproductionAttestation` (`10/11` gates; EMA step-765 trip) | [`proofs/exp1-150m-wan/reproduction_attestation.json`](../../proofs/exp1-150m-wan/reproduction_attestation.json) | `70141edd94122e9cdfd98adf5a89c992ce22fe5c029e2c7c6aecc7ca536a2ff1` |
| Experiment 2 | `ProjectRecord` | [`proofs/exp2-qwen3-coding-loop/project_record.json`](../../proofs/exp2-qwen3-coding-loop/project_record.json) | `c33f9ee9042db1e7a36d976c19978bd2a1bf86b7e3349b6ec31d97110988e3ff` |
| Experiment 2 | `DatasetManifest` | [`proofs/exp2-qwen3-coding-loop/dataset_manifest.json`](../../proofs/exp2-qwen3-coding-loop/dataset_manifest.json) | `71522a18e21209314dd7b6f6481875e71eece07e5a722008e5d484a2c59ba1e2` |
| Experiment 2 | `ExperimentRecord` | [`proofs/exp2-qwen3-coding-loop/experiment_record.json`](../../proofs/exp2-qwen3-coding-loop/experiment_record.json) | `bd64343a413e97abc5249151a1c54f3f4af3ed0f12d8877ad9db6cb75d8f207c` |
| Experiment 2 | `ReleaseRecord` (`documentation_bundle`) | [`proofs/exp2-qwen3-coding-loop/release_record.json`](../../proofs/exp2-qwen3-coding-loop/release_record.json) | `125a08fa39b253278fb00a0163556a4e7f83c4f61bbc0c06adf27d407f5b5454` |
| Experiment 2 | `ReproductionAttestation` (`warn`) | [`proofs/exp2-qwen3-coding-loop/reproduction_attestation.json`](../../proofs/exp2-qwen3-coding-loop/reproduction_attestation.json) | `4c70604b7cea97f96c0aee6980bbf5d1dc342a815d559bdf0230582e1961a152` |
| Track C | Signed 7-Gate Bundle | [`proofs/track-c-credible-exit/track_c_bound_receipts.json`](../../proofs/track-c-credible-exit/track_c_bound_receipts.json) | `2aef89c29677a3ac023f7cbe3fd1cd8f0fc7c21008a4a6d5a0335fcee85c910a` |
| Track C | Gate `C-01` Receipt (standalone / bundled) | [`proofs/track-c-credible-exit/bound_c01_receipt.json`](../../proofs/track-c-credible-exit/bound_c01_receipt.json) | `a7c5b3729b9f1dd1a7603beb4f9218abdc2300130a59dda1d3aa5197b2f495de` / `8b8019f759fc21f3ace8afcd178b0461939d5bbe1a30fb38e54c0a964c7c6393` |
| Track C | Gate `C-02` Receipt | [`proofs/track-c-credible-exit/bound_c02_receipt.json`](../../proofs/track-c-credible-exit/bound_c02_receipt.json) | `a3f856bd47c380f062b378bf556c42cb196fc9e3312e6fa55bc9c7b9964b77d0` |
| Track C | Gate `C-03` Receipt | [`proofs/track-c-credible-exit/bound_c03_receipt.json`](../../proofs/track-c-credible-exit/bound_c03_receipt.json) | `e47abc8be6a5d38667e439a55bbfb8530a03d2acf446ed1f67917d2468625523` |
| Track C | Gate `C-04` Receipt | [`proofs/track-c-credible-exit/bound_c04_receipt.json`](../../proofs/track-c-credible-exit/bound_c04_receipt.json) | `f86af8b25d32dbc7dcfa72e82b4110bc7dfcd697846d8f94a9fb88f1ea09e743` |
| Track C | Gate `C-05` Receipt | [`proofs/track-c-credible-exit/bound_c05_receipt.json`](../../proofs/track-c-credible-exit/bound_c05_receipt.json) | `9add1ffea14dedf6f630e8d78916e86802b97c254515b1a29752ea7f4edf6375` |
| Track C | Gate `C-06` Receipt + `OperatorForkApproval` | [`proofs/track-c-credible-exit/bound_c06_receipt.json`](../../proofs/track-c-credible-exit/bound_c06_receipt.json), [`c06_observer_approval.json`](../../proofs/track-c-credible-exit/c06_observer_approval.json) | `99e4ccfa29f660678ebb22fdacafe7254849f660c26b92b43b17bc004ad8380c` / `8a8a1e404929548684f5a6995ec241787de162de49f6a06d66946816d3fb4a14` |
| Track C | Gate `C-07` Receipt + `24` `SandboxReceipt`s | [`proofs/track-c-credible-exit/bound_c07_receipt.json`](../../proofs/track-c-credible-exit/bound_c07_receipt.json) | `3ae830166b76d972a1b49fe9b1b1b3b24adcf4f3800867d5864330a4c668429e` |

*Note on git repository size hygiene:* All files under `proofs/` are strictly text/JSON (zero `.safetensors`, `.tok16`, `.gguf`, or `.torrent` binaries). Individual proof manifests and per-gate receipts stay `<= 100 KiB`, while `proofs/track-c-credible-exit/track_c_bound_receipts.json` (`3.35 MiB`) is committed verbatim so every gate and `nftables` drop proof verifies offline with zero off-git gaps. Experiment 1's 98-shard Common Pile v0.1 `DatasetManifest` (`154,814 B`, canonical `BLAKE3 = 522ca76cecf2792d83562f1b9e8cf2d622a07ed8cb20841c62ceb76ed85f299e`) is cryptographically pinned inside [`experiment_record.json`](../../proofs/exp1-150m-wan/experiment_record.json), [`checkpoint_manifest.json`](../../proofs/exp1-150m-wan/checkpoint_manifest.json), and [`release_record.json`](../../proofs/exp1-150m-wan/release_record.json).

## Follow-Up Fused `Q4_0` Confirmation Runs (`OL12` Non-Promoted, December 29 and 30, 2026)

To test whether baking LoRA weights directly into `Qwen3 4B Q4_0` via deterministic float64 `ck_core.cli merge --output-kind merged-model --quantize-type Q4_0` (zero runtime `--lora` flags) eliminates Experiment 2's `+27.62%` (`21.64%` throughput drop) unmerged `--lora` latency penalty and whether the original `+20.5 pp` lift replicates on unseen holdouts, we executed three offline-verifiable fused `Q4_0` runs (`v2` and `v3` on an `RTX 4090` on December 29, plus the fused replication of the original Wave 2B adapter `lora-pooled-v3` on Apple M3 Ultra Metal on December 30; `llama.cpp`, `--parallel 1` paired latency, two-container rootless Podman verification):

| Run | Suite ID & Holdout Status | Paired Decode Latency (`Arm 2` vs `Arm 1`) | Pool B `ctx = 4096` (`Arm 2` vs `Arm 1`, `N = 200`) | Pool C General Floor (`Arm 2` vs `Arm 0`, `N = 60`) | `OL10` / `OL12` Verdict |
| --- | --- | --- | --- | --- | --- |
| **Exploratory `v2`** (`lora_r16_v2`, 90 mixed Q&A/code rows) | `ck-exp2-qwen3-4b-fused-320-v2` (retired after unsealing) | **`288.76` vs `288.40 tok/s`** (`3.463` vs `3.467 ms/tok`, **`0.00%`** overhead) | `75/200` (`37.5%`) vs `64/200` (`32.0%`), **`+5.50 pp`** (`+11` net, `b = 27, c = 16`, exact McNemar `p = 0.1263`) | `29/60` (`48.3%`) vs `27/60` (`45.0%`), `0` net losses (`+2` net, `b = 9, c = 7`) | **Not promoted** (passed latency and Pool C; missed `+8.0 pp` / `p < 0.05` accuracy gate; retired) |
| **Fresh Single-Shot `v3`** (`lora_r16_v3`, 161 100%-code BM25 rows, `GGUF SHA-256: 38399e6abf3fbf44a1d46c1eecfb137cba3fb052b2413b183e3a0be59a9fd706`) | `ck-exp2-qwen3-4b-fused-320-v3` (fresh 260 holdouts sealed `2026-12-29T16:58:05Z` after `merged_at`, `0` decontamination leaks, `320/320` Podman refs) | **`290.68` vs `289.10 tok/s`** (`3.440` vs `3.459 ms/tok`, **`0.00%`** overhead) | `43/200` (`21.5%`) vs `55/200` (`27.5%`), **`-6.00 pp`** (`-12` net, `b = 13, c = 25`, exact McNemar `p = 0.0730`, cluster bootstrap 95% CI `[-9.69 pp, -1.16 pp]`); executed `-7` net, `agent-skills` `-3` net, `ctx=2048` `-10` net, `ctx=8192` `-3` net | `26/60` (`43.3%`) vs `38/60` (`63.3%`), **`12` net losses** (`b = 7, c = 19`; Rust `-4`, TypeScript `-8`) | **Not promoted** (passed `0.00%` latency gate; failed accuracy and general-coding floor due to small-corpus overfitting without general replay) |
| **Original `v1` (`cffba0c4...`) fused replication** (December 30, 2026; `lora-pooled-v3/model.gguf` `SHA-256: cffba0c481844cad3573bb4a509518ed7d02acd1ba14eabc1b26e1dfe4c0e8b2`, `canonical_adapter_sha256: b3a162611f4490b93a1c40c8ece9d0853583e8ee4a59bfce1e40430d42ae2f55` matched `step_00000042/adapter_model.safetensors`; fused `Q4_0` `2,269,276,384` B, `SHA-256: 43553df624a0e28cd772084a89ccb04554455168a3d91003062326d7f7164c7a`, `BLAKE3: 5793976f87cf82643c21a40230a582772271005d12a360d2cdb770376c92c96a`, `merged_at = 2026-12-30T13:21:46Z`; Apple M3 Ultra Metal) | `ck-exp2-qwen3-4b-cffba0c4-repl-v1` (260 fresh unseen holdouts: 200 Pool B + 60 Pool C, sealed `2026-12-30T14:34:47Z` strictly after `merged_at`, `suite_seal_sha256: ca52863dba8a6e82134a029de7cea06837ac73e26f1fb9ae95b48b7617ed6bdb`, `0/260` bidirectional decontamination leaks vs all `187` SFT rows + `320` `v1` tasks, `260/260` Podman refs (`80/80` live), `2,760` signed Ed25519 receipts, `0` infra errors) | `ctx = 4096`: **`144.27` vs `144.09 tok/s`** (**`0.00%`** overhead); `ctx = 2048`: `149.60` vs `149.52 tok/s` (`0.00%`); `ctx = 8192`: `132.18` vs `133.58 tok/s` (`1.05%` mean; median `133.49` vs `133.37`) | `37/200` (`18.5%`) vs `40/200` (`20.0%`) (`base` `29/200` = `14.5%`, `fused only` `38/200` = `19.0%`), **`-1.5 pp`** (`-3` net, `n11=24, n10=13, n01=16, n00=147`, exact two-sided McNemar `p = 0.7111`, 10k cluster bootstrap 95% CI `[-4.71 pp, +1.31 pp]`); executed `7/100` vs `6/100` (`+1`), `agent-skills` `7/40` vs `5/40` (`+2`), protocol `30/100` vs `34/100` (`-4`); `ctx = 2048`: `44/200` (`22.0%`) vs `46/200` (`23.0%`), `-2` net (`-1.0 pp`, `p = 0.8746`); `ctx = 8192`: `38/200` (`19.0%`) vs `37/200` (`18.5%`), `+1` net (`+0.5 pp`, `p = 1.0`) | `27/60` (`45.0%`) vs `42/60` (`70.0%`), **`-15` net losses (`-25.0 pp`)** (exact McNemar `p = 0.004077`; Rust `9/30` vs `16/30`, TypeScript `18/30` vs `26/30`) | **Not promoted** (`promoted = false`, `adapter_promotion_blocked = true`, `recommended_release_kind = "documentation_bundle"`, `trigger_phase1_retrieval_pivot = true`; passed latency, failed 6 of 8 limbs) |

**Key takeaway:** All three runs verified that deterministic `Q4_0` weight fusion eliminates the unmerged `--lora` decode latency penalty (`0.00%` overhead at primary `ctx = 4096` across `v2`, `v3`, and `cffba0c4...`), and the December 30 replication settled the original Wave 2B adapter: the `+20.5 pp` lift did not replicate on unseen holdouts (`-1.5 pp` on Pool B, `p = 0.7111`, and `-25.0 pp` on Pool C general coding, `p = 0.004077`), just as `v3` scored `60/60` (`100%`) on Pool A dev tasks yet regressed on fresh Pool B (`-6.00 pp`) and Pool C (`-20.00 pp`). Meanwhile, plain offline BM25 retrieval (`base + docs`) beat `base` across all three context lengths (`+4.0` to `+8.5 pp`) with zero general-coding forgetting. Per `OL12`, no fused model-weights proof pack was materialized, and the signed `documentation_bundle` under [`proofs/exp2-qwen3-coding-loop/`](../../proofs/exp2-qwen3-coding-loop/) remains the published Experiment 2 proof pack.
