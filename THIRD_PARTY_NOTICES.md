# Third-Party Notices

Common Knowledge (`BitcoinErrorLog/common-knowledge`) enforces the three-ring permissive open-source boundary defined in [`docs/decisions.md`](docs/decisions.md) (`OL9`):

- **Ring 1 (First-Party Core):** 100% `Apache-2.0` (`SPDX-License-Identifier: Apache-2.0`), with zero vendored non-`Apache-2.0` source files.
- **Ring 2 (Consumed Permissive Dependencies and Open Datasets):** Strictly limited to the machine-enforced 12-item `third_party_code_spdx` allowlist (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`) and 12-item `dataset_and_base_weights_spdx` allowlist (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`), verified by `ci/check_purity.py` and CycloneDX 1.6 SBOMs.
- **Ring 3 (Out-of-Tree Hardware Acceleration Boundary):** Optional proprietary host GPU drivers or bridges live strictly out-of-tree under `common-knowledge-accel-*` and never enter this repository's lockfiles, containers, or Credible-Exit bundles.

## Active Ring 2 Code Dependencies

### Python (`pyproject.toml`)

| Package | SPDX License | Chosen Permissive Branch | Role |
| --- | --- | --- | --- |
| `blake3` | `CC0-1.0 OR Apache-2.0` | `Apache-2.0` | BLAKE3 content hashing and bundle Merkle digests |
| `jsonschema` | `MIT` | `MIT` | Draft 2020-12 JSON Schema conformance validation |
| `attrs` | `MIT` | `MIT` | Transitive dependency of `jsonschema` |
| `jsonschema-specifications` | `MIT` | `MIT` | Transitive dependency of `jsonschema` |
| `referencing` | `MIT` | `MIT` | Transitive dependency of `jsonschema` |
| `rpds-py` | `MIT` | `MIT` | Transitive dependency of `jsonschema` |
| `typing-extensions` | `PSF-2.0` | `PSF-2.0` | Transitive dependency of `referencing` |
| `pytest` (dev) | `MIT` | `MIT` | Python unit and conformance test runner |
| `iniconfig` (dev) | `MIT` | `MIT` | Transitive dependency of `pytest` |
| `packaging` (dev) | `Apache-2.0 OR BSD-2-Clause` | `Apache-2.0` | Transitive dependency of `pytest` |
| `pluggy` (dev) | `MIT` | `MIT` | Transitive dependency of `pytest` |
| `Pygments` (dev) | `BSD-2-Clause` | `BSD-2-Clause` | Transitive dependency of `pytest` |

### Rust (`Cargo.toml` / `Cargo.lock`)

All Rust dependencies resolved in `Cargo.lock` are audited automatically by `ci/check_purity.py` against `third_party_code_spdx` and emitted into the build's CycloneDX 1.6 SBOM.
