<!-- SPDX-License-Identifier: Apache-2.0 -->

# Contributing to Common Knowledge

Thank you for your interest in contributing to Common Knowledge (`BitcoinErrorLog/common-knowledge`).

## Licensing and Three-Tier Permissive Boundary

Common Knowledge enforces a strict permissive open-source boundary across all code, specifications, dependencies, datasets, and published artifacts (enforced automatically in CI by `ci/check_purity.py`):

1. **First-party code, schemas, documentation, and trained weights (Tier 1):** 100% `Apache-2.0`. Every first-party source file and markdown document must carry an `SPDX-License-Identifier: Apache-2.0` header. Do not vendor non-`Apache-2.0` third-party source code inside first-party packages.
2. **Third-party dependencies and open datasets (Tier 2):**
   - *Third-party code dependencies* must belong to the 16-license permissive allowlist (`Apache-2.0`, `MIT`, `MIT-0`, `BSD-1-Clause`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`, `CC0-1.0`, `Unlicense`). Copyleft (`MPL-*`, `GPL-*`, `LGPL-*`, `AGPL-*`, `SSPL-*`, `EPL-*`, `CDDL-*`), Business Source (`BUSL-*`), and non-commercial licenses are blocked by CI.
   - *Training/evaluation datasets and base weights* must belong to the 12-license permissive allowlist (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`) with required attribution sidecars and public-domain provenance metadata.
3. **Optional hardware acceleration (Tier 3):** Proprietary or vendor-specific GPU bridges must remain strictly out of tree under `common-knowledge-accel-*` runtime boundaries and never enter core lockfiles or recovery bundles.

### Inbound Equals Outbound Licensing

Per Section 5 of the [Apache License, Version 2.0](LICENSE), any contribution intentionally submitted for inclusion in this repository is licensed under `Apache-2.0` without additional terms or conditions.

## Hard Engineering Rules

- **Zero Python `pickle` or unsafe `torch.load`:** Model weights, adapters, token shards, and manifests use declarative formats only (`safetensors`, `GGUF`, `.tok16`, and strict canonical JSON). Never introduce `pickle`, `torch.load` fallback paths, or executable checkpoint formats.
- **Cross-language protocol parity:** Any change to canonical JSON (`RFC 8785`), strict `Ed25519` verification (`RFC 8032`), safe-integer handling (`RFC 7493`), or v1/v1.1 schemas must maintain parity across Rust (`crates/ck-core`), Python (`python/ck_core`), Node (`packages/ck-indexer`), and `schemas/`.
- **Do not modify historical `proofs/` records:** Files under `proofs/` are signed historical artifacts verified by `tests/test_published_proof_manifests.py`. New runs should be published as new proof packs rather than mutating committed signed manifests.

## Local Verification Before Opening a Pull Request

Run the applicable checks locally before submitting a pull request:

```bash
# Permissive license, zero-pickle, and static purity gate
PYTHONPATH=python python3 ci/check_purity.py --repo-root . --static-only

# Exported specification link and formatting check
python3 scripts/export_specs.py --check-repo

# Python tests (including offline signed proof verification)
PYTHONPATH=python pytest -q tests/

# Rust workspace format, lint, and tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked

# Zero-dependency Node 22 indexer and cross-language conformance tests
node --test packages/ck-indexer/test/indexer.test.mjs packages/ck-indexer/test/cross_lang_conformance.test.mjs

# Website typecheck, build, and Playwright checks (when touching apps/site/)
pnpm --filter @common-knowledge/site run check:spdx
pnpm --filter @common-knowledge/site run typecheck
pnpm --filter @common-knowledge/site run build
pnpm --filter @common-knowledge/site run test
```

## Pull Request Guidelines

- Keep pull requests focused and reviewable, with regression tests covering both valid behavior and fail-closed rejection paths.
- For security-sensitive bugs, follow [SECURITY.md](SECURITY.md) instead of opening a public issue or pull request.
