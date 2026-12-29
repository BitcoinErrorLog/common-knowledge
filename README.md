<!-- SPDX-License-Identifier: Apache-2.0 -->

# Common Knowledge (`ck`)

**Knowledge should be free. Open-source AI, built together.**

Common Knowledge is an open-source protocol and CLI toolkit for collaborative AI development on consumer hardware. Anyone can publish permissively licensed datasets, train models together over asymmetrical links using compressed updates, verify benchmarks in isolated containers, and distribute weights and retrieval packs over BitTorrent v2 and HTTPS mirrors without a central registry or platform lock-in.

- Website: [ck.tools](https://ck.tools)
- Offline verification guide: [`docs/VERIFY.md`](docs/VERIFY.md)
- Signed benchmark reports: [`docs/proofs/README.md`](docs/proofs/README.md)

## What Common Knowledge Builds (and Leaves Out)

- **Self-authenticating public records:** Projects, experiments, datasets, checkpoints, contributions, reproduction attestations, releases and forks are plain canonical JSON (RFC 8785) signed with Ed25519 keys, content-addressed with BLAKE3 and stored at deterministic Pubky paths with Mainline DHT discovery ([PKARR](https://github.com/pubky/pkarr)).
- **No central chokepoint:** Large artifacts ship as BitTorrent v2 (BEP 52) bundles with HTTPS webseed mirrors (BEP 19) and optional mirrors. If the original coordinator or homeserver goes permanently dark, any peer can verify existing artifacts offline and fork the project cleanly under a new key.
- **No pickle files, no hidden telemetry, no native token:** Every model and adapter ships as `safetensors` or `GGUF`. There is no blockchain, no per-gradient mining, no central registry and no runtime phone-home. Optional funding uses external open rails such as [Paykit](https://github.com/pubky/paykit-rs).
- **One shared Pubky substrate:** Common Knowledge runs on standard Pubky homeservers, relays and client SDKs rather than inventing an AI-only side network.

## Three-Ring Permissive License Boundary

Every artifact in the repository and every published dataset or model release must pass automated SPDX and CycloneDX 1.6 SBOM verification (`ci/check_purity.py`, enforced from `python/ck_core/constants.py`):

- **Ring 1 (First-party code, schemas and trained weights):** 100% `Apache-2.0` across all Rust, TypeScript and Python packages, with mandatory SPDX headers.
- **Ring 2 (Consumed third-party code dependencies and open datasets):**
  - *Third-party code dependencies:* Strictly limited to the 16-license allowlist (`Apache-2.0`, `MIT`, `MIT-0`, `BSD-1-Clause`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`, `CC0-1.0`, `Unlicense`). Weak and strong copyleft (`MPL-2.0` / `MPL-*`, `GPL-*`, `LGPL-*`, `AGPL-*`, `SSPL-*`, `EPL-*`, `CDDL-*`), Business Source (`BUSL-*`), and `CC-BY-NC-*` licenses are excluded from third-party code dependencies by CI.
  - *Open training/evaluation datasets and base weights:* Strictly limited to the 12-license allowlist (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`), with attribution sidecars and verified public-domain provenance where required. Non-commercial (`CC-BY-NC-*`), ShareAlike (`CC-BY-SA-*`), no-derivatives (`CC-BY-ND-*`), proprietary datasets and restrictive model licenses are blocked before tokenization or publishing.
- **Ring 3 (Out-of-tree optional hardware acceleration):** Optional vendor GPU drivers and plugins stay strictly out-of-tree behind `common-knowledge-accel-*` runtime boundaries and are never linked into core artifacts or recovery bundles.

## Signed Benchmarks and Phase 0 Engineering Validation

**Author signatures vs. independent verification:** The Ed25519 signatures and BLAKE3 hashes in [`proofs/`](proofs/) prove tamper-evident authorship and artifact integrity. They do not substitute for independent third-party reproduction. Anyone can re-verify every committed manifest offline in seconds using [`docs/VERIFY.md`](docs/VERIFY.md), or reproduce runs on their own hardware and publish a signed `ReproductionAttestation`.

**Scope honesty:** Phase 0 runs validate distributed training, fault tolerance, fail-closed evaluation and offline fork mechanics at 150M-parameter and 4B-parameter scale. They are protocol and systems engineering benchmarks, not frontier-scale pretraining proofs.

| Benchmark | What was measured | Headline result | Honest caveat / current status |
| --- | --- | --- | --- |
| **1. Distributed 150M pretraining** ([report](docs/proofs/experiment-1-150m-wan.md)) | Post-fix rerun: 750-step (`H=125`, `393.2M` tokens) 4-GPU SparseLoCo run on four `24 GB` traffic-shaped cloud GPUs (2 unthrottled + 2 Linux `tc`-shaped at `19.07`/`17.82 Mbps`, no forced mid-run departure) + 20-step GPU replay; separate Stage 2 run tested `12 GiB` consumer VRAM (`5.58 GiB` CUDA peak) and live step-`560` `SIGKILL` + step-`625` rejoin | `27.46x` wire compression **per sparse round (rounds 5 and 6 after 4 dense warmup rounds)** (`298.1 MB` down to `10.86 MB` per slot; **`1.21 GB` vs `1.79 GB` across all 6 rounds, `32.1%` less total update payload**); post-fix sealed Pool 3 perplexity **`32.0` vs `22.6`** single-GPU AdamW control (down from Stage 2's `55.3`); `0.0` step-1 replay delta, `5.40e-6` 20-step mean delta, `8.35 GB` BEP 52 & BEP 19 verified, `3/3` tampered controls failed closed | At `750` inner steps (`H=125`), four `131k`-token replicas complete only `6` outer rounds (`4` dense Nesterov + `2` cold-EF SparseLoCo) and still trail `750` synchronous `524k`-token AdamW steps (`32.0` vs `22.6`). `10/11` parity gates passed; the verbatim signed attestation records `hard_fail` solely on a real-corpus batch-variance EMA dip at step `765` (`+0.0727` vs `0.05`). Consumer `5.58 GiB` VRAM and live mid-round departure/rejoin were measured in Stage 2 (`7.75 GB` checkpoint), not re-run inside the `24 GB` cloud rerun. |
| **2. Fail-closed Qwen3 4B coding benchmark** ([report](docs/proofs/experiment-2-qwen3-coding-loop.md)) | 320 paired coding tasks (60 dev, 260 sealed holdouts) in isolated rootless two-container sandboxes with eight-rule secret/benchmark scrubbing and conflicting-example quarantine | Adapter gained `+20.5 pp` accuracy (`p = 1.673e-7`) and passed non-regression checks, but dropped unmerged `--lora` decode throughput by **`21.64%`** (`125.29` down to `98.18 tok/s`, a **`+27.62%` increase in time per token**, above the `15%` cap), so the gate refused promotion and shipped a signed `1,182`-chunk offline BM25 docs bundle | Demonstrates fail-closed release gating and safe fallback delivery (unchanged because both `21.64%` throughput drop and `+27.62%` latency increase exceed `15%`); adapter promotion requires clearing the latency ceiling in a follow-up run. |
| **3. Seven-step offline disconnect drill** ([report](docs/proofs/track-c-credible-exit.md)) | Full kernel `nftables` severance and DNS sinkholing across four independent hosts, BEP 52 + HTTPS mirror recovery (`10.05 GB` total across 5 bundles), offline forward pass + 20-step checkpoint parity, explicit-approval fork crawl and air-gapped Qwen3 4B evaluation | `7/7` disconnect checks passed; **all `7/7` verbatim signed gate receipts**, the signed bundle, the operator fork approval and all `24/24` signed verifier task receipts (`10/20` vs `9/20` published, `19/20` exact task match) are committed in git | Full `7.75 GB` (`150M`) checkpoint was recovered over P2P and ran an offline CPU forward pass (`C-05`); automated 20-step offline CPU parity (`C-05`) and offline CPU training fork (`C-06`) used a separate `834 KB` drill checkpoint, while full `150M` 20-step continuation ran in a separate GPU harness (Experiment 1). Ephemeral drill VMs were destroyed after receipt capture; every signature verifies offline via `ck drill verify-receipts`. |

Verify all committed manifests, CycloneDX 1.6 SBOMs and all 7/7 disconnect-drill receipts offline in one command:

```bash
PYTHONPATH=python pytest -q tests/test_published_proof_manifests.py
```

See [`docs/VERIFY.md`](docs/VERIFY.md) for the standalone CLI verification command, license/SBOM audit commands and instructions to join a `ck diloco` worker slot or sign your own `ReproductionAttestation`.

## Current Engineering Status

| Area | Status | Notes |
| --- | --- | --- |
| Canonical record schemas, Ed25519 signing, BLAKE3 Merkle manifests and cross-runtime test vectors | Implemented and tested | Rust, TypeScript and Python pass shared golden vectors and Draft 2020-12 JSON Schema validation. |
| Three-ring permissive license gate, zero-pickle check and CycloneDX 1.6 SBOM validator | Implemented and enforced in CI | Runs offline via `ci/check_purity.py --static-only` or `ck purity`. |
| Distributed 150M SparseLoCo runner, mid-round churn recovery and 20-step continuation verifier | Implemented and verified in post-fix 4-GPU rerun | Dense-warmup Nesterov momentum (PR #33) and coordinate-wise non-zero 2D SparseLoCo peer averaging cut sealed Pool 3 perplexity from `55.3` to `32.0` vs `22.6` control (`+144.7%` down to `+41.6%`) with `8.35 GB` BEP 52 + BEP 19 parity verified (`10/11` gates; real-corpus EMA threshold finding at step `765` documented openly). |
| Rootless two-container evaluation sandbox, eight-rule scrubber, conflict quarantine and paired release gate | Implemented and tested | Exercised end to end across 320 coding tasks in Experiment 2 and 24 air-gapped verifier runs in the disconnect drill. |
| BitTorrent v2 + HTTPS mirror transport (`ck-p2p`) and live Pubky homeserver/Mainline DHT client | Implemented; live interop fixes landed in PR #38 | Offline proof verification requires zero network access; live Pubky/DHT publishing requires user-provided homeserver credentials. |
| Consumer-hardware LoRA training, adapter merging and local serving (`ck fit`, `ck lora`, `ck merge`, `ck serve`) | Implemented with hardware profiling and CPU/GPU backends | Supports GGUF and safetensors workflows without pickle serialization. |

## Repository Layout

| Path | Contents |
| --- | --- |
| `crates/` | Rust workspace (`ck-core`, `ck-dirfd`, `ck-dht`, `ck-p2p`, `ck-fsm`) for canonical JSON, Ed25519/BLAKE3, BitTorrent v2, Mainline DHT and Credible-Exit FSM |
| `packages/` | Zero-dependency Node 22 / TypeScript indexer package (`@common-knowledge/ck-indexer` in `packages/ck-indexer`) matching Rust and Python golden vectors |
| `python/` | Python packages (`ck_core`, `ck_diloco`, `ck_eval`, `ck_runtime`) and the unified `ck` CLI |
| `schemas/v1/` | 13 Draft 2020-12 JSON Schemas covering all signed v1 public records and verification envelopes |
| `proofs/` | Verbatim signed Phase 0 manifests, CycloneDX 1.6 SBOMs and all 7/7 disconnect-drill receipts |
| `docs/` | Plain-language verification guide ([`VERIFY.md`](docs/VERIFY.md)), signed benchmark reports ([`proofs/`](docs/proofs/)) and technical specifications ([`spec/`](docs/spec/)) |
| `apps/site/` | Static editorial website source for [ck.tools](https://ck.tools) (zero trackers, zero external CDNs) |
| `ci/` | Permissive license, zero-pickle, binary audit and CycloneDX 1.6 SBOM gate (`check_purity.py`) |

## Fresh-Clone Quickstart (Runs Immediately, Zero GPU Required)

Every command below runs out of the box on a fresh clone with zero pre-existing weights, datasets, or cloud accounts:

```bash
# 1. Clone and install lightweight Python verification dependencies
git clone https://github.com/BitcoinErrorLog/common-knowledge.git && cd common-knowledge
python3 -m venv .venv && . .venv/bin/activate
pip install pytest blake3 cryptography jsonschema "numpy>=1.26.0,<2.4" ijson

# 2. Verify signed Experiment 1 & Experiment 2 manifests via the CLI
PYTHONPATH=python python3 -m ck_core.cli verify proofs/exp1-150m-wan/checkpoint_manifest.json
PYTHONPATH=python python3 -m ck_core.cli verify proofs/exp2-qwen3-coding-loop/release_record.json

# 3. Verify all signed proof packs, SBOMs, and 7/7 disconnect-drill receipts offline
PYTHONPATH=python pytest -q tests/test_published_proof_manifests.py

# 4. Run the permissive license, zero-pickle, placeholder-locator, and SBOM gate
PYTHONPATH=python python3 ci/check_purity.py --repo-root . --static-only

# 5. Inspect the 150M SparseLoCo wire architecture and local hardware fit
PYTHONPATH=python python3 -m ck_core.cli diloco arch-info
PYTHONPATH=python python3 -m ck_core.cli fit qwen3-4b-q4_0 --mode infer-gguf --ctx 4096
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

### Multi-GPU Training, P2P Parity Replay, and Pubky Publishing

When you have a GPU, downloaded checkpoint bundles and `.tok16` dataset shards, or a Pubky homeserver account, see [`docs/VERIFY.md`](docs/VERIFY.md) (Tier 2) for complete non-omitted commands including live `--bt-peer` / `--https-mirror-url` (`--https-url`) parity verification, size-aware transfer deadlines (`--min-transfer-mbps` / `--transfer-timeout-sec`), joining a `ck diloco worker` slot, and publishing your signed `ReproductionAttestation`.

## Specification Cross-Reference

This README uses plain language throughout. Readers inspecting internal JSON schema fields, historical decision records or test identifiers in the codebase can look up the numbered design decisions and technical contracts in [`docs/decisions.md`](docs/decisions.md) and [`docs/spec/README.md`](docs/spec/README.md).

## License

All first-party code, schemas and documentation in this repository are licensed under the [Apache License, Version 2.0](LICENSE).
