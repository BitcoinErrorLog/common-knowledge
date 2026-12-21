<!-- SPDX-License-Identifier: Apache-2.0 -->

# Common Knowledge

**Common Knowledge** (`BitcoinErrorLog/common-knowledge`) is an open-source, vendor-neutral protocol and toolchain for Independent Intelligence: decentralized model training, reproducible verification, and credible-exit artifact distribution built natively on Pubky, PKARR, BitTorrent v2 (`BEP 52`) over Mainline DHT, and `BEP 19` HTTPS mirrors.

- **License:** 100% `Apache-2.0` for all Ring 1 first-party code, schemas, specs, CLIs (`ck`), and produced weights/adapters (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
- **Unified CLI:** `ck`
- **Pubky Namespaces:** `/pub/common-knowledge/v1/` (public self-authenticating RFC 8785 JCS + strict RFC 8032 Ed25519 records) and `/priv/common-knowledge/v1/` (client-side `:rwe` `AES-256-GCM` encrypted policy and state)
- **Zero `pickle`:** All model, optimizer, residual, dataset, and source artifacts use structurally validated `safetensors`, `GGUF`, `.tok16` (`uint16_le`), JSON/JSONL, and unpacked UTF-8 FileSets.

## Three-Ring Open-Source Purity (`OL9`)

Common Knowledge enforces a machine-checked three-ring boundary via [`ci/check_purity.py`](ci/check_purity.py):

1. **Ring 1 (First-Party Core):** Every first-party source file carries `SPDX-License-Identifier: Apache-2.0` with zero vendored non-`Apache-2.0` source.
2. **Ring 2 (Consumed Permissive Dependencies & Open Datasets):** Strictly bounded to the 12-item `third_party_code_spdx` allowlist (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`) and 12-item `dataset_and_base_weights_spdx` allowlist, verified through lockfiles and CycloneDX 1.6 SBOMs. Weak/strong copyleft (`MPL-2.0`, `GPL-*`, `LGPL-*`, `AGPL-*`), Business Source (`BUSL-*`), `CC-BY-NC-*`, Intel MKL ISSL, and proprietary binaries are hard-rejected.
3. **Ring 3 (Out-of-Tree Optional Accelerator Plugins):** Default lockfiles, containers, and Credible-Exit bundles contain zero `nvidia-*` CUDA/NVML wheels; optional host vendor GPU bridges live strictly out-of-tree under `common-knowledge-accel-*`.

## Repository Layout

```text
common-knowledge/
├── LICENSE                         # Apache-2.0 (Ring 1 core)
├── NOTICE                          # Apache-2.0 attribution notice
├── THIRD_PARTY_NOTICES.md          # Ring 2 third-party license register
├── Cargo.toml                      # Rust workspace (crates/ck-core)
├── pyproject.toml                  # Python workspace (python/ck_core, CLI `ck`)
├── package.json                    # Node/TypeScript workspace (packages/*, apps/site)
├── pnpm-workspace.yaml             # pnpm workspace configuration
├── crates/
│   └── ck-core/                    # Rust Ring 1 core library (OL9 registry, contracts, crypto, validators)
├── python/
│   └── ck_core/                    # Python Ring 1 core package and `ck` CLI entrypoint
├── ci/
│   ├── check_purity.py             # Blocking OL9 SPDX, CycloneDX 1.6 SBOM, zero-pickle, and ELF gate
│   └── spdx_overrides.json         # Hash-pinned Ring 2 wheel metadata override registry
├── scripts/
│   └── export_specs.py             # Deterministic store-to-repo Phase 0 spec exporter and link verifier
├── docs/
│   ├── decisions.md                # Governing decisions register (OL0 through OL15)
│   ├── project-context.md          # Architecture context and Credible-Exit invariants
│   └── spec/                       # Phase 0 protocol, Pubky grounding, runtime/P2P, and harness specs
├── plans/
│   └── common-knowledge-phase-0.plan.md
└── tests/                          # Python unit, purity, and spec-parity test suites
```

## Quick Verification

```bash
# Rust workspace tests
cargo test --workspace

# Python unit and conformance tests
pytest

# Blocking OL9 license, CycloneDX 1.6 SBOM, zero-pickle, and ELF purity gate
python3 ci/check_purity.py --emit-sbom /tmp/ck-sbom.cdx.json

# Verify exported specs have zero broken relative links, zero store paths, and clean formatting
python3 scripts/export_specs.py --check-repo
```

## Phase 0 Specifications

- [`docs/decisions.md`](docs/decisions.md): Governing decisions `OL0` through `OL15`
- [`docs/project-context.md`](docs/project-context.md): Mission, three-ring boundary, and Credible-Exit principles
- [`docs/spec/common-knowledge-v1.md`](docs/spec/common-knowledge-v1.md): Common Knowledge v1 protocol, 13 Draft 2020-12 JSON Schemas, and golden vectors
- [`docs/spec/pubky-pkarr-architecture-grounding.md`](docs/spec/pubky-pkarr-architecture-grounding.md): Code-verified Pubky, PKARR, Mainline DHT, Indexer, and Paykit v0.2 reference
- [`docs/spec/common-knowledge-runtime-p2p.md`](docs/spec/common-knowledge-runtime-p2p.md): Clean-room BitTorrent v2 (`BEP 52`), `BEP 19`, LoRA, fit, merge, and offline serve spec
- [`docs/spec/phase-0-harnesses.md`](docs/spec/phase-0-harnesses.md): Experiment 1, Experiment 2 (`OL10`), and Track C Credible-Exit launch gate spec
- [`docs/spec/ck-nexus-proposal-review.md`](docs/spec/ck-nexus-proposal-review.md): Pubky Perspectives inclusion review (`OL11`, `OL12`, `OL13`)
- [`plans/common-knowledge-phase-0.plan.md`](plans/common-knowledge-phase-0.plan.md): Readiness-gated Phase 0 execution plan
