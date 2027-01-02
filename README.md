<!-- SPDX-License-Identifier: Apache-2.0 -->

# Common Knowledge (`ck`)

**Knowledge should be free. Open-source AI, built together.**

Common Knowledge is an open-source protocol and CLI toolkit for collaborative AI development across a distributed network, with no native token and no platform lock-in.

**What works today without a token:** verifiable, forkable open model, merged-adapter, dataset and sealed two-container evaluation releases. Authors sign canonical records on Pubky homeservers with [PKARR](https://github.com/pubky/pkarr) discovery, distribute weights and bundles over BitTorrent v2 and HTTPS web mirrors, verify every artifact offline (`ck verify`, zero `pickle`), merge and serve models locally (`ck merge`, `ck serve`), and fork cleanly under real coordinator-kill credible exit.

**Active experimental research track:** `ck diloco` distributed WAN pretraining is developed in the open alongside the release stack. Our 750-step 150M-parameter four-GPU WAN research runs proved transport mechanics, live mid-round `kill -9` churn recovery, and `32.1%` lower cumulative update traffic (`27.46x` per sparse round after the 500-step dense warmup) at `32.0` vs `22.6` single-GPU AdamW control perplexity. Controlled dense/sparse ablations and Byzantine-robust outer aggregation are next on the research roadmap before opening untrusted volunteer pretraining slots.

- Website: [ck.tools](https://ck.tools)
- Offline verification and GPU parity guide: [`docs/VERIFY.md`](docs/VERIFY.md)
- Signed benchmark reports: [`docs/proofs/README.md`](docs/proofs/README.md)

## What Common Knowledge Builds (and Leaves Out)

- **Self-authenticating public records:** Projects, experiments, datasets, checkpoints, contributions, reproduction attestations, releases and forks are plain canonical JSON (RFC 8785) signed with Ed25519 keys, content-addressed with BLAKE3 and stored at deterministic Pubky paths with Mainline DHT discovery ([PKARR](https://github.com/pubky/pkarr)).
- **No central chokepoint:** Large artifacts ship as BitTorrent v2 bundles paired with HTTPS web mirrors. If the original coordinator or homeserver goes permanently dark, any peer can verify existing artifacts offline and fork the project cleanly under a new key.
- **No pickle files, no hidden telemetry, no native token:** Every model and adapter ships as `safetensors` or `GGUF`. There is no blockchain, no per-gradient mining, no central registry and no runtime phone-home. Optional funding uses external open rails such as [Paykit](https://github.com/pubky/paykit-rs).
- **One shared Pubky substrate:** Common Knowledge runs on standard Pubky homeservers, relays and client SDKs rather than inventing an AI-only side network.

## Three-Tier Permissive Open-Source Boundary

Every artifact in the repository and every published dataset or model release must pass automated SPDX and CycloneDX 1.6 SBOM verification (`ci/check_purity.py`, enforced from `python/ck_core/constants.py`):

- **Tier 1 (First-party code, schemas and trained weights):** 100% `Apache-2.0` across all Rust, TypeScript and Python packages, with mandatory SPDX headers.
- **Tier 2 (Consumed third-party code dependencies and open datasets):**
  - *Third-party code dependencies:* Strictly limited to the 16-license allowlist (`Apache-2.0`, `MIT`, `MIT-0`, `BSD-1-Clause`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`, `CC0-1.0`, `Unlicense`). Weak and strong copyleft (`MPL-2.0` / `MPL-*`, `GPL-*`, `LGPL-*`, `AGPL-*`, `SSPL-*`, `EPL-*`, `CDDL-*`), Business Source (`BUSL-*`), and `CC-BY-NC-*` licenses are excluded from third-party code dependencies by CI.
  - *Open training/evaluation datasets and base weights:* Strictly limited to the 12-license allowlist (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`), with attribution sidecars and verified public-domain provenance where required. Non-commercial (`CC-BY-NC-*`), ShareAlike (`CC-BY-SA-*`), no-derivatives (`CC-BY-ND-*`), proprietary datasets and restrictive model licenses are blocked before tokenization or publishing.
- **Tier 3 (Out-of-tree optional hardware acceleration):** Optional vendor GPU drivers and plugins stay strictly out-of-tree behind `common-knowledge-accel-*` runtime boundaries and are never linked into core artifacts or recovery bundles.

## Signed Benchmarks and Engineering Validation

**Author signatures vs. independent verification:** The Ed25519 signatures and BLAKE3 hashes in [`proofs/`](proofs/) prove tamper-evident authorship and artifact integrity. They do not substitute for independent third-party reproduction. Committed `proofs/` manifests were signed with ephemeral run-time Ed25519 keys wiped on VM teardown, so their `pubky://` URIs verify offline via `ck verify` rather than resolving on live PKARR relays or Pubky homeservers (see [`docs/VERIFY.md`](docs/VERIFY.md)). Anyone can re-verify every committed manifest offline in seconds using [`docs/VERIFY.md`](docs/VERIFY.md), or reproduce runs on their own hardware and publish a signed `ReproductionAttestation`.

**Scope honesty:** These signed runs benchmark our verifiable release, sealed two-container evaluation and four-node coordinator-disconnect tools at 4B-parameter and 150M-parameter scale, alongside our active experimental `ck diloco` WAN pretraining research track. They are protocol and systems engineering benchmarks, not frontier-scale pretraining proofs.

| Benchmark | What was measured | Headline result | Honest caveat / current status |
| --- | --- | --- | --- |
| **1. Experimental 150M WAN pretraining research** ([report](docs/proofs/experiment-1-150m-wan.md)) | Follow-up rerun: 750-step (`H=125`, `393.2M` tokens) 4-GPU SparseLoCo run on four `24 GB` traffic-shaped cloud GPUs (2 unthrottled + 2 Linux `tc`-shaped at `19.07`/`17.82 Mbps`, no forced mid-run departure) + 20-step GPU replay; earlier four-GPU churn run tested `12 GiB` consumer VRAM (`5.58 GiB` CUDA peak) and live step-`560` `kill -9` + step-`625` rejoin | **`32.1%` lower cumulative update traffic** (`1.21 GB` vs `1.79 GB` per slot across all 6 rounds); **`27.46x` per-round reduction on sparse rounds 5 and 6 after the 500-step dense warmup** (`298.1 MB` down to `10.86 MB` per slot); sealed Pool 3 perplexity **`32.0` vs `22.6`** single-GPU AdamW control (down from `55.3` in the earlier churn run); `0.0` step-1 replay delta, `5.40e-6` 20-step mean delta, `8.35 GB` BitTorrent v2 & HTTPS mirror verified, `3/3` tampered controls failed closed | **Active experimental research track:** at `750` inner steps (`H=125`), four `131k`-token replicas complete only `6` outer rounds (`4` dense Nesterov + `2` cold-EF SparseLoCo) and trail `750` synchronous `524k`-token AdamW steps (`32.0` vs `22.6`). `10/11` parity gates passed (`hard_fail` recorded solely on a real-corpus batch-variance EMA dip at step `765`, `+0.0727` vs `0.05`). Consumer `5.58 GiB` VRAM and live `kill -9` churn recovery were measured in the earlier four-GPU churn run (`7.75 GB` checkpoint). Controlled dense/sparse ablations and Byzantine-robust outer aggregation are next on the research roadmap before opening untrusted volunteer pretraining slots. |
| **2. Sealed two-container Qwen3 4B coding benchmark** ([report](docs/proofs/experiment-2-qwen3-coding-loop.md)) | 320 paired coding tasks (60 dev, 260 sealed holdouts) in isolated rootless two-container sandboxes with eight-rule secret/benchmark scrubbing and conflicting-example quarantine, plus follow-up fused `Q4_0` confirmation runs (`v2`, `v3`, and the December 30 fused replication of the original `cffba0c4...` adapter on `260` fresh unseen holdouts) | Original unmerged `--lora` run (`v1`) scored `+20.5 pp` (`p = 1.673e-7`) on its holdout and cleared non-regression checks, but dropped decode throughput by **`21.64%`** (`125.29` down to `98.18 tok/s`, **`+27.62%` time per token**, above the `15%` cap) and was blocked. Follow-up deterministic `Q4_0` weight fusion (`ck merge --output-kind merged-model --quantize-type Q4_0`) eliminated decode latency overhead (**`0.00%`** at primary `4096` context across `v2`, `v3`, and the fused `cffba0c4...` replication), yet all three fused adapters failed the accuracy gate: `v2` scored `+5.5 pp` (`p = 0.13`, below `+8.0 pp` / `p < 0.05`), `v3` scored `-6.0 pp` on freshly sealed holdouts and `-20.0 pp` (`12` net losses) on the general coding floor despite `60/60` on dev tasks, and fusing the original `cffba0c4...` adapter scored **`-1.5 pp`** (`37/200` vs `40/200`, `p = 0.71`) on fresh unseen domain tasks and **`-25.0 pp`** (`-15` net losses, `27/60` vs `42/60`, `p = 0.0041`) on the general coding floor. Plain offline BM25 retrieval (`base + docs`) beat `base` across all three context lengths (`+4.0` to `+8.5 pp`) with zero forgetting, so the signed `1,182`-chunk offline BM25 docs bundle remains the published release | Demonstrates fail-closed release gating against both runtime latency penalties and small-corpus overfitting: `Q4_0` weight fusion solved the decode latency ceiling (`0.00%` overhead), and the December 30 fused replication of the original `cffba0c4...` adapter on `260` fresh unseen holdouts settled the `+20.5 pp` result: it did not replicate (`-1.5 pp` on domain tasks, `p = 0.71`; `-25.0 pp` on the general coding floor), while offline BM25 retrieval beat `base` across all three contexts without forgetting. The signed `1,182`-chunk BM25 bundle remains the published release. |
| **3. Four-node coordinator-disconnect drill** ([report](docs/proofs/track-c-credible-exit.md)) | Full kernel `nftables` severance and DNS sinkholing across four independent hosts, BitTorrent v2 + HTTPS web mirror recovery (`10.05 GB` total across 5 bundles), offline forward pass + 20-step checkpoint parity, explicit-approval fork crawl and air-gapped Qwen3 4B evaluation | `7/7` disconnect checks passed; **all `7/7` verbatim signed gate receipts**, the signed bundle, the operator fork approval and all `24/24` signed verifier task receipts (`10/20` vs `9/20` published, `19/20` exact task match) are committed in git | Full `7.75 GB` (`150M`) checkpoint was recovered over BitTorrent v2 and HTTPS mirrors and ran an offline CPU forward pass; automated 20-step offline CPU parity and offline CPU training fork used a separate `834 KB` drill checkpoint, while full `150M` 20-step continuation ran in a separate GPU harness (Experiment 1). Ephemeral drill VMs were destroyed after receipt capture; every signature verifies offline via `ck drill verify-receipts`. |

Verify all committed manifests, CycloneDX 1.6 SBOMs and all 7/7 disconnect-drill receipts offline in one command:

```bash
PYTHONPATH=python pytest -q tests/test_published_proof_manifests.py
```

See [`docs/VERIFY.md`](docs/VERIFY.md) for the standalone CLI verification command, license/SBOM audit commands, the full multi-flag `ck_core.cli parity verify` GPU reproduction command, and instructions for the experimental `ck diloco` worker track.

## Current Engineering Status

| Area | Status | Notes |
| --- | --- | --- |
| Canonical record schemas, Ed25519 signing, BLAKE3 Merkle manifests and cross-runtime test vectors | Implemented and tested | Rust, TypeScript and Python pass shared golden vectors and Draft 2020-12 JSON Schema validation. |
| Three-tier permissive license gate, zero-pickle check and CycloneDX 1.6 SBOM validator | Implemented and enforced in CI | Runs offline via `ci/check_purity.py --static-only` or `ck purity`. |
| Rootless two-container evaluation sandbox, eight-rule scrubber, conflict quarantine and paired release gate | Implemented and tested | Exercised end to end across 320 coding tasks in Experiment 2 and 24 air-gapped verifier runs in the four-node disconnect drill. |
| BitTorrent v2 + HTTPS web mirror transport (`ck-p2p`) and live Pubky homeserver/Mainline DHT client | Implemented and tested | Offline proof verification requires zero network access; live Pubky/DHT publishing requires user-provided homeserver credentials. |
| Consumer-hardware LoRA training, deterministic float64 CPU merging and offline local serving (`ck fit`, `ck lora`, `ck merge`, `ck serve`) | Implemented with hardware profiling and CPU/GPU backends | Supports GGUF and safetensors workflows with zero pickle serialization. |
| Experimental `ck diloco` 150M WAN pretraining runner, mid-round `kill -9` churn recovery and 20-step parity verifier | Active experimental research track | Proved `32.1%` lower cumulative update traffic (`27.46x` per sparse round after 500-step warmup), `kill -9` recovery, and `32.0` vs `22.6` control perplexity; controlled dense/sparse ablations and Byzantine-robust outer aggregation are next on the research roadmap before opening untrusted volunteer pretraining slots. |

## Repository Layout

| Path | Contents |
| --- | --- |
| `crates/` | Rust workspace (`ck-core`, `ck-dirfd`, `ck-dht`, `ck-p2p`, `ck-fsm`) for canonical JSON, Ed25519/BLAKE3, BitTorrent v2, Mainline DHT and Credible-Exit FSM |
| `packages/` | Zero-dependency Node 22 / TypeScript indexer package (`@common-knowledge/ck-indexer` in `packages/ck-indexer`) matching Rust and Python golden vectors |
| `python/` | Python packages (`ck_core`, `ck_diloco`, `ck_eval`, `ck_runtime`) and the unified `ck` CLI |
| `schemas/v1/` | 13 Draft 2020-12 JSON Schemas covering all signed v1 public records and verification envelopes |
| `proofs/` | Verbatim signed benchmark manifests, CycloneDX 1.6 SBOMs and all 7/7 coordinator-disconnect receipts |
| `docs/` | Plain-language verification guide ([`VERIFY.md`](docs/VERIFY.md)), signed benchmark reports ([`proofs/`](docs/proofs/)) and technical specifications ([`spec/`](docs/spec/)) |
| `apps/site/` | Static editorial website source for [ck.tools](https://ck.tools) (zero trackers, zero external CDNs) |
| `ci/` | Permissive license, zero-pickle, binary audit and CycloneDX 1.6 SBOM gate (`check_purity.py`) |

## Fresh-Clone Quickstart (Runs Immediately, Zero GPU Required)

Every command below runs out of the box on a fresh clone with zero pre-existing weights, datasets, or cloud accounts:

```bash
# 1. Clone and install lightweight Python verification dependencies
git clone https://github.com/BitcoinErrorLog/common-knowledge.git && cd common-knowledge
python3 -m venv .venv && . .venv/bin/activate
pip install pytest blake3 jsonschema "numpy>=1.26.0,<2.4"

# 2. Verify signed release and checkpoint manifests offline via the CLI
PYTHONPATH=python python3 -m ck_core.cli verify proofs/exp2-qwen3-coding-loop/release_record.json
PYTHONPATH=python python3 -m ck_core.cli verify proofs/exp1-150m-wan/checkpoint_manifest.json

# 3. Verify all signed proof packs, SBOMs, and 7/7 disconnect-drill receipts offline
PYTHONPATH=python pytest -q tests/test_published_proof_manifests.py

# 4. Run the permissive license, zero-pickle, placeholder-locator, and SBOM gate
PYTHONPATH=python python3 ci/check_purity.py --repo-root . --static-only

# 5. Check local hardware fit before downloading any weights
PYTHONPATH=python python3 -m ck_core.cli fit qwen3-4b-q4_0 --mode infer-gguf --ctx 4096
```

### Local Adapter Merging and Offline Serving (`ck merge`, `ck serve`)

Once you have verified `safetensors` adapters or a `GGUF` model on disk:

```bash
# Merge verified LoRA adapters deterministically on CPU in float64 (zero pickle)
PYTHONPATH=python python3 -m ck_core.cli merge \
  --adapters ./adapter-a.safetensors,./adapter-b.safetensors \
  --out ./merged.safetensors \
  --method dare_ties

# Serve a verified GGUF model locally over loopback for OpenCode or other local clients
PYTHONPATH=python python3 -m ck_core.cli serve \
  --model ./qwen3-4b-q4_0.gguf \
  --ctx 4096
```

### Full Multi-Runtime Test Suite (Python, Rust, Node 22, Site)

Build the pnpm workspace and Rust binaries first for complete cross-runtime coverage (running `PYTHONPATH=python pytest -q tests/` on a cold Python-only clone skips optional Rust/pnpm binary checks unless `CK_CI_STRICT=1` is set):

```bash
pnpm install --frozen-lockfile
cargo test --workspace --locked
PYTHONPATH=python pytest -q tests/
npm --prefix packages/ck-indexer test
npm --prefix apps/site run build
```

### GPU Parity Replay and Experimental WAN Pretraining Research

When you have a GPU, downloaded checkpoint bundles and `.tok16` dataset shards, or a Pubky homeserver account, see [`docs/VERIFY.md`](docs/VERIFY.md) for the complete multi-flag `ck_core.cli parity verify` reproduction command (including live `--bt-peer` / `--https-mirror-url` verification and size-aware residential transfer deadlines), experimental `ck diloco worker` setup, and publishing your signed `ReproductionAttestation`.

## Specification Cross-Reference

This README uses plain language throughout. Readers inspecting internal JSON schema fields, historical decision records or test identifiers in the codebase can look up the numbered design decisions and technical contracts in [`docs/decisions.md`](docs/decisions.md) and [`docs/spec/README.md`](docs/spec/README.md).

## License

All first-party code, schemas and documentation in this repository are licensed under the [Apache License, Version 2.0](LICENSE).
