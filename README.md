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
  - *Third-party code dependencies:* Strictly limited to the 12-license allowlist (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`). Weak and strong copyleft (`MPL-2.0` / `MPL-*`, `GPL-*`, `LGPL-*`, `AGPL-*`, `SSPL-*`, `EPL-*`, `CDDL-*`), Business Source (`BUSL-*`), `CC-BY-NC-*`, and public-domain-only dedications (`CC0-1.0`, `Unlicense`) are excluded from third-party code dependencies by CI.
  - *Open training/evaluation datasets and base weights:* Strictly limited to the 12-license allowlist (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`), with attribution sidecars and verified public-domain provenance where required. Non-commercial (`CC-BY-NC-*`), ShareAlike (`CC-BY-SA-*`), no-derivatives (`CC-BY-ND-*`), proprietary datasets and restrictive model licenses are blocked before tokenization or publishing.
- **Ring 3 (Out-of-tree optional hardware acceleration):** Optional vendor GPU drivers and plugins stay strictly out-of-tree behind `common-knowledge-accel-*` runtime boundaries and are never linked into core artifacts or recovery bundles.

## Signed Benchmarks and Phase 0 Engineering Validation

**Author signatures vs. independent verification:** The Ed25519 signatures and BLAKE3 hashes in [`proofs/`](proofs/) prove tamper-evident authorship and artifact integrity. They do not substitute for independent third-party reproduction. Anyone can re-verify every committed manifest offline in seconds using [`docs/VERIFY.md`](docs/VERIFY.md), or reproduce runs on their own hardware and publish a signed `ReproductionAttestation`.

**Scope honesty:** Phase 0 runs validate distributed training, fault tolerance, fail-closed evaluation and offline fork mechanics at 150M-parameter and 4B-parameter scale. They are protocol and systems engineering benchmarks, not frontier-scale pretraining proofs.

| Benchmark | What was measured | Headline result | Honest caveat / current status |
| --- | --- | --- | --- |
| **1. Distributed 150M pretraining** ([report](docs/proofs/experiment-1-150m-wan.md)) | 750-step (`H=125`, `393.2M` tokens) 4-GPU SparseLoCo run on **traffic-shaped cloud GPUs (2 unthrottled + 2 shaped)** simulating asymmetrical home uplinks, mid-round node kill/rejoin (Stage 2) and 20-step continuation replay | `27.46x` wire compression (298.1 MB down to 10.9 MB per slot); sealed Pool 3 perplexity improved from pre-fix `55.3` to **`32.0` vs `22.6`** single-GPU AdamW control (`+144.7%` down to `+41.6%`); `0.0` step-1 replay delta, `5.40e-6` 20-step mean delta, `8.35 GB` BEP 52 & BEP 19 verified, `3/3` tampered controls failed closed | At `750` inner steps (`H=125`), four `131k`-token replicas complete only `6` outer rounds (`4` dense Nesterov + `2` cold-EF SparseLoCo) and still trail `750` synchronous `524k`-token AdamW steps (`32.0` vs `22.6`). `10/11` parity gates passed; the verbatim signed attestation records `hard_fail` solely on a real-corpus batch-variance EMA dip at step `765` (`+0.0727` vs `0.05`). |
| **2. Fail-closed Qwen3 4B coding benchmark** ([report](docs/proofs/experiment-2-qwen3-coding-loop.md)) | 320 paired coding tasks (60 dev, 260 sealed holdouts) in isolated rootless two-container sandboxes with eight-rule secret/benchmark scrubbing and conflicting-example quarantine | Adapter gained `+20.5 pp` accuracy and passed non-regression checks, but added `+21.64%` decode latency (above the `15%` cap), so the gate refused promotion and shipped a signed 1,182-chunk offline BM25 docs bundle | Demonstrates fail-closed release gating and safe fallback delivery; adapter promotion requires clearing the latency ceiling in a follow-up run. |
| **3. Seven-step offline disconnect drill** ([report](docs/proofs/track-c-credible-exit.md)) | Full kernel `nftables` severance and DNS sinkholing across four independent hosts, BEP 52 + HTTPS mirror recovery (10.05 GB), 20-step checkpoint parity, explicit-approval fork crawl and air-gapped Qwen3 4B evaluation | `7/7` disconnect checks passed; **all `7/7` verbatim signed gate receipts**, the signed bundle, the operator fork approval and all `24/24` signed verifier task receipts (`10/20` vs `9/20` published, `19/20` exact task match) are committed in git | Ephemeral cloud drill VMs were permanently destroyed after receipt capture; every signature and hash verifies completely offline via `ck drill verify-receipts`. |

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

## Quick Verification (Build and Test Locally)

```bash
# 0. Set up a lightweight Python environment for offline verification (no GPU or PyTorch required)
python3 -m venv .venv && . .venv/bin/activate
pip install pytest blake3 cryptography jsonschema numpy ijson

# 1. Verify all signed proof packs and 7/7 disconnect-drill receipts offline
PYTHONPATH=python pytest -q tests/test_published_proof_manifests.py

# 2. Run the permissive license, zero-pickle and CycloneDX 1.6 SBOM gate
PYTHONPATH=python python3 ci/check_purity.py --repo-root . --static-only

# 3. Run the Python unit and schema contract test suite
PYTHONPATH=python pytest -q tests/

# 4. Run Rust workspace tests
cargo test --workspace --locked

# 5. Run Node 22 / TypeScript indexer tests and build the website
npm --prefix packages/ck-indexer test
pnpm install --frozen-lockfile && npm --prefix apps/site run build
```

## Specification Cross-Reference

This README uses plain language throughout. Readers inspecting internal JSON schema fields, historical decision records or test identifiers in the codebase can look up the numbered design decisions and technical contracts in [`docs/decisions.md`](docs/decisions.md) and [`docs/spec/README.md`](docs/spec/README.md).

## License

All first-party code, schemas and documentation in this repository are licensed under the [Apache License, Version 2.0](LICENSE).
