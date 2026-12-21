<!-- SPDX-License-Identifier: Apache-2.0 -->

# Third-Party Notices

Common Knowledge (`BitcoinErrorLog/common-knowledge`) enforces the three-ring permissive open-source boundary defined in [`docs/decisions.md`](docs/decisions.md) (`OL9`):

- **Ring 1 (First-Party Core):** 100% `Apache-2.0` (`SPDX-License-Identifier: Apache-2.0`), with zero vendored non-`Apache-2.0` source files.
- **Ring 2 (Consumed Permissive Dependencies and Open Datasets):** Strictly limited to the machine-enforced 12-item `third_party_code_spdx` allowlist (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`) and 12-item `dataset_and_base_weights_spdx` allowlist (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`), verified by `ci/check_purity.py` and deterministic CycloneDX 1.6 SBOMs.
- **Ring 3 (Out-of-Tree Hardware Acceleration Boundary):** Optional proprietary host GPU drivers or bridges live strictly out-of-tree under `common-knowledge-accel-*` and never enter this repository's lockfiles, containers, or Credible-Exit bundles.

## Active Ring 2 Code Dependencies (Pinned in `ci/requirements-ci.lock`)

| Package | Version | SPDX License | Chosen Branch | Upstream Repository | Role |
| --- | --- | --- | --- | --- | --- |
| `attrs` | `26.1.0` | `MIT` | `MIT` | https://github.com/python-attrs/attrs | Transitive dependency of jsonschema |
| `blake3` | `1.0.12` | `CC0-1.0 OR Apache-2.0` | `Apache-2.0` | https://github.com/oconnor663/blake3-py | BLAKE3 content hashing and bundle Merkle digests |
| `iniconfig` | `2.3.1` | `MIT` | `MIT` | https://github.com/pytest-dev/iniconfig | Transitive dependency of pytest |
| `jsonschema` | `4.26.0` | `MIT` | `MIT` | https://github.com/python-jsonschema/jsonschema | Draft 2020-12 JSON Schema conformance validation |
| `jsonschema-specifications` | `2025.9.1` | `MIT` | `MIT` | https://github.com/python-jsonschema/jsonschema-specifications | Transitive dependency of jsonschema |
| `packaging` | `24.2` | `Apache-2.0 OR BSD-2-Clause` | `Apache-2.0` | https://github.com/pypa/packaging | PEP 508 requirement and marker evaluation |
| `pluggy` | `1.7.0` | `MIT` | `MIT` | https://github.com/pytest-dev/pluggy | Transitive dependency of pytest |
| `Pygments` | `2.21.0` | `BSD-2-Clause` | `BSD-2-Clause` | https://pygments.org | Transitive dependency of pytest |
| `pytest` | `9.2.0` | `MIT` | `MIT` | https://docs.pytest.org/en/latest/ | Python unit and conformance test runner |
| `referencing` | `0.37.0` | `MIT` | `MIT` | https://github.com/python-jsonschema/referencing | Transitive dependency of jsonschema |
| `rpds-py` | `2026.9.1` | `MIT` | `MIT` | https://github.com/crate-py/rpds | Transitive dependency of jsonschema |
| `setuptools` | `75.8.2` | `MIT` | `MIT` | https://github.com/pypa/setuptools | PEP 517 build backend for editable installs |
| `typing-extensions` | `4.16.0` | `PSF-2.0` | `PSF-2.0` | https://github.com/python/typing_extensions | Transitive dependency of referencing |

## Upstream Attribution & Copyright Notices

- **`attrs` `26.1.0`** (`MIT`; https://github.com/python-attrs/attrs): Copyright (c) 2015 Hynek Schlawack and the attrs contributors
- **`blake3` `1.0.12`** (`CC0-1.0 OR Apache-2.0`; https://github.com/oconnor663/blake3-py): copyright notice that is included in or attached to the work; copyright license to reproduce, prepare Derivative Works of,; Copyright 2020 Jack O'Connor
- **`iniconfig` `2.3.1`** (`MIT`; https://github.com/pytest-dev/iniconfig): Copyright (c) 2010 - 2023 Holger Krekel and others
- **`jsonschema` `4.26.0`** (`MIT`; https://github.com/python-jsonschema/jsonschema): Copyright (c) 2013 Julian Berman
- **`jsonschema-specifications` `2025.9.1`** (`MIT`; https://github.com/python-jsonschema/jsonschema-specifications): Copyright (c) 2022 Julian Berman
- **`packaging` `24.2`** (`Apache-2.0 OR BSD-2-Clause`; https://github.com/pypa/packaging): copyright notice that is included in or attached to the work; copyright license to reproduce, prepare Derivative Works of,; Copyright (c) Donald Stufft and individual contributors.
- **`pluggy` `1.7.0`** (`MIT`; https://github.com/pytest-dev/pluggy): Copyright (c) 2015 holger krekel (rather uses bitbucket/hpk42)
- **`Pygments` `2.21.0`** (`BSD-2-Clause`; https://pygments.org): Copyright (c) 2006-2022 by the respective authors (see AUTHORS file).
- **`pytest` `9.2.0`** (`MIT`; https://docs.pytest.org/en/latest/): Copyright (c) 2004 Holger Krekel and others
- **`referencing` `0.37.0`** (`MIT`; https://github.com/python-jsonschema/referencing): Copyright (c) 2022 Julian Berman
- **`rpds-py` `2026.9.1`** (`MIT`; https://github.com/crate-py/rpds): Copyright (c) 2023 Julian Berman
- **`setuptools` `75.8.2`** (`MIT`; https://github.com/pypa/setuptools): Copyright (c) Python Packaging Authority
- **`typing-extensions` `4.16.0`** (`PSF-2.0`; https://github.com/python/typing_extensions): Copyright (c) 1991 - 1995, Stichting Mathematisch Centrum Amsterdam,

### Rust (`Cargo.toml` / `Cargo.lock`)

All Rust dependencies resolved in `Cargo.lock` are audited automatically by `ci/check_purity.py` against `third_party_code_spdx` and emitted into the build's deterministic CycloneDX 1.6 SBOM.

### Canonical License Texts

Common Knowledge's first-party `Apache-2.0` license text is shipped in [`LICENSE`](LICENSE). Canonical SPDX license texts for Ring 2 identifiers (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`) are maintained at `https://spdx.org/licenses/` and shipped inside each installed Ring 2 package distribution.
