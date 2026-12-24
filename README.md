<!-- SPDX-License-Identifier: Apache-2.0 -->

# Common Knowledge

**Common Knowledge** (`BitcoinErrorLog/common-knowledge`, site [`https://ck.tools`](https://ck.tools)) is an open-source, vendor-neutral protocol and toolchain for Independent Intelligence: decentralized model training, reproducible verification, and credible-exit artifact distribution built natively on Pubky, [PKARR](https://github.com/pubky/pkarr), BitTorrent v2 (`BEP 52`) over Mainline DHT, and `BEP 19` HTTPS mirrors.

- **License:** 100% `Apache-2.0` for all Ring 1 first-party code, schemas, specs, CLIs (`ck`), and produced weights/adapters (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
- **Unified CLI:** `ck` (backed by Rust crates `ck-core`, `ck-dht`, `ck-p2p`, `ck-fsm`, Node 22 package `ck-indexer`, and Python packages `ck_core`, `ck_diloco`, `ck_eval`, `ck_runtime`).
- **Pubky Namespaces:** `/pub/common-knowledge/v1/` (public self-authenticating RFC 8785 JCS + strict RFC 8032 Ed25519 records) and `/priv/common-knowledge/v1/` (client-side `:rwe` `AES-256-GCM` encrypted policy and state).
- **Zero `pickle`:** All model, optimizer, residual, dataset, and source artifacts use structurally validated `safetensors`, `GGUF`, `.tok16` (`uint16_le`), strict I-JSON/JSONL, and unpacked UTF-8 FileSets.
- **Explicit Core Boundaries (`OL0`, `OL5`, `OL8`, `OL9`, `OL11`, `OL13`):** No native token, no blockchain consensus layer, no per-gradient mining loop, no custom P2P or DHT wire protocol, no mandatory central aggregator, no global reputation score or on-protocol voting, no bespoke cryptography, and no AI-only protocol layer (humans and AI agents speak the exact same keys, signed records, and verification proofs).

## Three-Ring Open-Source Purity (`OL9`)

Common Knowledge enforces a machine-checked three-ring boundary via [`ci/check_purity.py`](ci/check_purity.py):

1. **Ring 1 (First-Party Core):** Every first-party source file carries `SPDX-License-Identifier: Apache-2.0` with zero vendored non-`Apache-2.0` source.
2. **Ring 2 (Consumed Permissive Dependencies & Open Datasets):** Strictly bounded to the 12-item `third_party_code_spdx` allowlist (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`) and 12-item `dataset_and_base_weights_spdx` allowlist, verified through lockfiles and CycloneDX 1.6 SBOMs. Weak/strong copyleft (`MPL-2.0`, `GPL-*`, `LGPL-*`, `AGPL-*`), Business Source (`BUSL-*`), `CC-BY-NC-*`, Intel MKL ISSL, and proprietary binaries are hard-rejected.
3. **Ring 3 (Out-of-Tree Optional Accelerator Plugins):** Default lockfiles, containers, and Credible-Exit bundles contain zero `nvidia-*` CUDA/NVML wheels; optional host vendor GPU bridges live strictly out-of-tree under `common-knowledge-accel-*`.

## Repository Layout

```text
common-knowledge/
├── LICENSE                             # Apache-2.0 (Ring 1 core)
├── NOTICE                              # Apache-2.0 attribution notice
├── THIRD_PARTY_NOTICES.md              # Ring 2 third-party license register
├── Cargo.toml                          # Rust workspace (ck-core, ck-dht, ck-p2p, ck-fsm)
├── Cargo.lock                          # Locked Rust dependency graph
├── pyproject.toml                      # Python workspace (ck_core, ck_diloco, ck_eval, ck_runtime; CLI `ck`)
├── package.json                        # Node/pnpm workspace root (packages/*, apps/site)
├── pnpm-workspace.yaml                 # pnpm workspace configuration
├── pnpm-lock.yaml                      # Locked Node/frontend dependency graph
├── crates/
│   ├── ck-core/                        # Ring 1 core library (OL9 registry, JCS/Ed25519 crypto, zero-pickle validators)
│   ├── ck-dht/                         # Sole Mainline DHT KRPC actor and BEP 44 PKARR DNS resolver
│   ├── ck-p2p/                         # BEP 52 v2 Merkle verifier, descriptor verifier, HTTPS Range client, seeding registry
│   └── ck-fsm/                         # Deterministic 4-state Credible-Exit FSM and :rwe AES-256-GCM private envelope
├── packages/
│   └── ck-indexer/                     # Zero-dependency Node 22 CommonKnowledgeDomain indexer & untrusted accelerator AST
├── python/
│   ├── ck_core/                        # Schema/vector generator (`ck-contract-gen`), crypto/path/SPDX library, `ck` CLI
│   ├── ck_diloco/                      # SPDX corpus gate, SparseLoCo wire codec, DiLoCo runner/transport, checkpoints, parity
│   ├── ck_eval/                        # Two-container eval sandbox, AST decontamination, OL10 McNemar stats, Track C drill
│   └── ck_runtime/                     # `ck fit`, dual-engine `ck lora`, CPU f64 `ck merge`, `ck scrub`, offline `ck serve` + BM25
├── containers/
│   ├── ck-verifier/                    # Rootless --read-only PostgreSQL 18 + pubky-testnet v0.20.0 verifier container
│   └── ck-candidate/                   # Unprivileged --read-only --internal bridge candidate runner (v0.20.0 + legacy 0.18)
├── apps/
│   └── site/                           # Promotional product website (`https://ck.tools` and prerendered `/faq`)
├── schemas/v1/                         # 13 generated Draft 2020-12 JSON Schemas
├── vectors/v1/                         # 20 cross-language golden vectors (49 BLAKE3 cross-record pin checks)
├── ci/
│   ├── check_purity.py                 # Blocking OL9 SPDX, CycloneDX 1.6 SBOM, zero-pickle, and ELF/Mach-O/PE gate
│   ├── binary_scan.py                  # Native shared-library and dlopen closure scanner
│   ├── requirements-ci.lock            # Pinned Ring 2 Python CI dependency lockfile
│   └── spdx_overrides.json             # Hash-pinned Ring 2 wheel metadata override registry
├── scripts/
│   └── export_specs.py                 # Deterministic spec sanitizer, SPDX header, and relative-link verifier
├── docs/
│   ├── decisions.md                    # Governing decisions register (OL0 through OL21)
│   ├── project-context.md              # Architecture context and Credible-Exit invariants
│   ├── proofs/                         # Phase 0 empirical proof reports and offline verification guide
│   └── spec/                           # Core wire profile, v1 protocol, Pubky grounding, runtime/P2P, and harness specs
├── proofs/                             # Verbatim signed v1 JSON manifests, SBOMs, and eval receipts (<= 100 KiB/file)
├── plans/
│   └── common-knowledge-phase-0.plan.md
└── tests/                              # Python unit, conformance, purity, runtime, sandbox, and drill test suites
```

## Verified Empirical Proofs (Phase 0)

Common Knowledge ships self-authenticating RFC 8785 JCS + strict RFC 8032 Ed25519 manifests and candid benchmark receipts under [`proofs/`](proofs/) alongside engineering reports in [`docs/proofs/`](docs/proofs/README.md):

- **[Experiment 1: 150M 4-GPU Cross-Continent WAN Pretraining](docs/proofs/experiment-1-150m-wan.md):** Trained across 4 KVM GPUs (`US`/`KR`/`CA`) across `750` global steps (`393,216,000` scheduled `.tok16` cursor tokens; `385,351,680` accepted slot tokens across Rounds 1..6) with `tc` residential uplink probes (`7.56` and `8.50 Mbps`), **`27.46x` `SparseLoCo k=128` wire byte compression** (`298,143,744 B` to `10,855,680 B` per slot), live `SIGKILL` survival at step `560` with `{22, 21, 21}` post-kill reassignment (`524,288` tokens/step) and cold rejoin at step `625`, bit-exact Step-1 `ck parity` (`0.0` delta), `6.03e-6` 20-step mean relative delta, and candid Pool 3 control plus pre-PR-#33 `hard_fail` attestation analysis (calibrations landed in PR #33).
- **[Experiment 2: Qwen3 4B Pubky Coding Loop (`OL10`/`OL12`)](docs/proofs/experiment-2-qwen3-coding-loop.md):** `320` evaluation tasks (`60` Pool A dev + `260` sealed holdouts: `200` Pool B confirmation, `60` Pool C general floor) in rootless two-container `ck-verifier` / `ck-candidate` isolation. Candidate LoRA cleared accuracy (`+20.50 pp`, `p = 1.673e-7`) and non-regression criteria but failed Criterion 4 (`+21.64%` unmerged `--lora` decode latency overhead vs `<= 15.0%`), so fail-closed `OL10`/`OL12` governance shipped a signed `documentation_bundle` `ReleaseRecord` (`1,182`-chunk offline BM25 pack pinned in [`bundle_readme.md`](proofs/exp2-qwen3-coding-loop/bundle_readme.md)).
- **[Track C: 4-VM Credible-Exit Disconnect Drill (`C-01..C-07`)](docs/proofs/track-c-credible-exit.md):** Formal 4-VM drill under active `nftables` + `dnsmasq` severance (`0` upstream coordinator or homeserver bytes): `7/7` gates passed live under strict `ck drill verify-receipts`, `10.05 GB` (`163` files) recovered cold-cache and byte-identically over `BEP 52` and `BEP 19`, 20-step 4-slot `C-05` parity (`step1_rel = 8.94e-10`, `lr_rel_diff = 0.0`), sovereign open-reg fork + `CredibleExitFsm` (`PAUSED` to `FORKED`), and air-gapped `C-07` Podman eval (`10/20` vs `9/20` published, `19/20` exact task match). In git, `3` zero-IP gate receipts (`C-03`, `C-04`, `C-07`), the `C-06` `OperatorForkApproval`, and `24/24` `C-07` `SandboxReceipt` records verify offline; the `4` IP-bearing gate receipts are digest-pinned in [`track-c-manifest.json`](proofs/track-c-credible-exit/track-c-manifest.json).

Verify all `38` committed Ed25519 signatures across all four protocol domains, Draft 2020-12 schemas, every cross-record `BLAKE3` pin, CycloneDX 1.6 SBOMs, and tampered-signature negative checks completely offline in under one second:

```bash
PYTHONPATH=python python3 -m pytest tests/test_published_proof_manifests.py -vv
```

## Phase 0 Readiness Matrix

The table below maps each Phase 0 subsystem candidly to its committed empirical and cryptographic proof artifacts under [`docs/proofs/`](docs/proofs/README.md), alongside follow-up live-interop polish (`fix/track-c-live-interop`) and Phase 1 (`v1.1`) roadmap items:

| Area | Phase 0 Status | Verified Evidence (Phase 0 Baseline) | Follow-Up Hardening / Phase 1 Roadmap |
|---|---|---|---|
| **Record Core & Contracts** | **PASS** | All 8 `/pub/common-knowledge/v1/` records, 13 Draft 2020-12 schemas, 20 golden vectors, 49 BLAKE3 pin checks, strict RFC 8032 Ed25519 + RFC 8785 JCS verified across Rust, Node 22, and Python (`cargo test`, `node --test`, `pytest`), plus offline manifest verification ([`docs/proofs/`](docs/proofs/README.md)). | Enable `serde_json` `float_roundtrip` in `ck-core`, extend `revokedDelegationIds` checks across Python/Rust, and stage additive `v1.1` key-rotation and revocation records. |
| **License & Format Purity (`OL9`)** | **PASS** | Machine-enforced Three-Ring SPDX allowlists, CycloneDX 1.6 SBOM gate, zero-pickle AST and binary scanning (`ci/check_purity.py`), `safetensors`/`GGUF`/`.tok16` validators, and signed `C-04` receipt (`0` banned extensions, `0` SPDX violations, `3/3` SBOM passes). | Unify pack/fetch `.jinja` validator allowlists in `ck-core::validators` (`fix/track-c-live-interop`). |
| **Bulk P2P & Mainline DHT (`BEP 52` / `BEP 19`)** | **PASS** | Track C `C-02`/`C-03`/`C-04` live 4-VM verification (`C-03` and `C-04` signed in git; `C-02` digest-pinned): `2` community seeders resolved in hermetic and public `BEP 42` Mainline DHT (`0` Synonym relays), `10.05 GB` (`163` files) fetched cold-cache and verified `100%` byte-identical across pure `BEP 52` and pure `BEP 19`, corrupted piece rejected (`rc = 2`), plus in-process rustls/BT v2 transport (PR #34). | Exempt configured public bootstrap routers from initial `BEP 42` referral check, polish `--zero-upload` worker framing, and isolate CAS `verified.json` outside materialized checkpoint trees (`fix/track-c-live-interop`). |
| **Distributed Training (`ck diloco`)** | **CALIBRATED** *(Exp 1 pre-PR #33 attestation `hard_fail`; Track C `C-05` PASS)* | Clean-room `Apache-2.0` `SparseLoCo` (`27.46x` wire byte compression), `22/21/21` post-kill reassignment and cold rejoin, and 20-step `ck parity` (`0.0` Step-1 delta, `6.03e-6` GPU mean delta on 4 KVM GPUs, [`experiment-1-150m-wan.md`](docs/proofs/experiment-1-150m-wan.md)). Pre-PR-#33 `reproduction_attestation.json` records `hard_fail` (`locator_unavailable`, `loss_divergence`); PR #33 calibrated those thresholds and Track C `C-05` (digest-pinned) passed 20-step 4-slot parity (`step1_rel = 8.94e-10`, `lr_rel_diff = 0.0`) plus a live 150M CPU forward microbatch (loss `3.489664`). | Emit a fresh post-PR-#33 signed Experiment 1 attestation, accept `libtorrent 2.0.10` `peer_hs[27]=0x05` in `parity.py` (`fix/track-c-live-interop`), and run tuned `6,000`-step multi-seed pretraining sweeps in Phase 1. |
| **Verification, Runtime & Credible Exit** | **PASS** *(live `7/7`; `3` gate receipts + `C-06` approval + `24` task receipts offline in git)* | Experiment 2 `OL10` `320`-task (`260` sealed) evaluation and fail-closed `OL12` `documentation_bundle` release ([`experiment-2-qwen3-coding-loop.md`](docs/proofs/experiment-2-qwen3-coding-loop.md); pre-seeding `warn` attestation followed by live `C-03`/`C-04`/`C-07` retrieval and air-gapped eval), plus formal 4-VM Track C `C-01..C-07` drill (`0` upstream bytes, sovereign fork + `CredibleExitFsm`, air-gapped `C-07` `10/20` vs `9/20` published, `24/24` signed `SandboxReceipt` records, [`track-c-credible-exit.md`](docs/proofs/track-c-credible-exit.md)). | Poll `:15411` PKARR readiness in `ck-verifier/smoke-check.sh`, pin `bm25_top_k` in `prompt_templates.json`, and harden `verify_drill_receipts` (`fix/track-c-live-interop`). |
| **Website & Documentation (`OL15`)** | **PASS** | Prerendered static `https://ck.tools` and `/faq` (`apps/site/`) showcasing verified Experiment 1, Experiment 2, and Track C proofs, `FAQPage` JSON-LD, `/llms.txt`, `/llms-full.txt`, zero trackers/external fonts, and Playwright desktop/tablet/mobile E2E checks. | Ship unified `ck --json` CLI output contract and `ck proof pack` offline bundles in Phase 1 (`v1.1`). |

## Multi-Runtime Quickstart

### 1. Rust Workspace (`crates/ck-core`, `ck-dht`, `ck-p2p`, `ck-fsm`)

```bash
# Run all Rust workspace unit and integration tests with locked Cargo.lock
cargo test --workspace --locked

# Format and clippy checks
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

### 2. Node 22 & pnpm Workspace (`packages/ck-indexer`, `apps/site`)

```bash
# Install locked workspace dependencies once (Node >= 22, pnpm)
pnpm install --frozen-lockfile

# Run zero-dependency CommonKnowledgeDomain indexer tests (Node >= 22)
node --test packages/ck-indexer/test/*.test.mjs

# Install Playwright Chromium browser once before running site E2E tests
pnpm --filter @common-knowledge/site exec playwright install chromium

# Verify OL9 Ring 1/2 SPDX compliance, typecheck, prerendered build, and Playwright checks for apps/site
pnpm --filter @common-knowledge/site run check:spdx
pnpm --filter @common-knowledge/site run typecheck
pnpm --filter @common-knowledge/site run build
pnpm --filter @common-knowledge/site run test
```

### 3. Python Toolchain, Contract Parity, Purity & Spec Checks (`python/ck_*`)

Requires Python `>= 3.11` (`pyproject.toml`):

```bash
# Create a Python 3.11+ virtual environment and install hash-pinned Ring 2 dependencies
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r ci/requirements-ci.lock
python -m pip install --no-build-isolation --no-deps -e .

# Verify 13 generated schemas and 20 golden vectors match docs/spec/common-knowledge-v1.md verbatim
PYTHONPATH=python python -B -m ck_core.contract_gen --check

# Run Python unit, contract, validator, purity, runtime, and drill test suites
# (note: test_check_purity.py also inspects installed node_modules from `pnpm install --frozen-lockfile`)
pytest -q

# Blocking OL9 license, CycloneDX 1.6 SBOM, zero-pickle, and native binary purity gate
python ci/check_purity.py --repo-root . --emit-sbom ./ck-sbom.cdx.json

# Verify exported specifications have valid SPDX headers, zero broken relative links, and clean formatting
python scripts/export_specs.py --check-repo
```

## Specifications and Governance

- [`docs/decisions.md`](docs/decisions.md): Governing decisions register (`OL0` through `OL21`)
- [`docs/spec/core-wire-profile-v1.md`](docs/spec/core-wire-profile-v1.md): Concise, self-contained wire-and-record profile for independent client and AI-agent implementers
- [`docs/spec/common-knowledge-v1.md`](docs/spec/common-knowledge-v1.md): Complete normative v1 protocol specification, 13 Draft 2020-12 JSON Schemas, golden vectors, and 4-state Credible-Exit FSM
- [`docs/spec/pubky-pkarr-architecture-grounding.md`](docs/spec/pubky-pkarr-architecture-grounding.md): Code-verified Pubky, [PKARR](https://github.com/pubky/pkarr), Mainline DHT, Indexer, and Paykit v0.2 reference
- [`docs/spec/common-knowledge-runtime-p2p.md`](docs/spec/common-knowledge-runtime-p2p.md): Clean-room BitTorrent v2 (`BEP 52`), `BEP 19`, privacy/metadata boundaries, key lifecycle, LoRA, fit, merge, and offline serve specification
- [`docs/spec/phase-0-harnesses.md`](docs/spec/phase-0-harnesses.md): Experiment 1, Experiment 2 (`OL10` / `OL12`), and Track C Credible-Exit launch gate specification
- [`docs/spec/ck-nexus-proposal-review.md`](docs/spec/ck-nexus-proposal-review.md): Pubky Perspectives inclusion review (`OL11`, `OL12`, `OL13`)
- [`docs/project-context.md`](docs/project-context.md): Mission, three-ring boundary, and Credible-Exit principles
- [`plans/common-knowledge-phase-0.plan.md`](plans/common-knowledge-phase-0.plan.md): Readiness-gated Phase 0 execution plan
