<!-- SPDX-License-Identifier: Apache-2.0 -->

# Third-Party Notices

Common Knowledge (`BitcoinErrorLog/common-knowledge`) enforces a three-layer permissive open-source boundary documented in [`docs/decisions.md`](docs/decisions.md):

- **First-Party Core:** 100% `Apache-2.0` (`SPDX-License-Identifier: Apache-2.0`), with zero vendored non-`Apache-2.0` source files.
- **Consumed Permissive Dependencies and Open Datasets:** Strictly limited to the machine-enforced 16-item `third_party_code_spdx` allowlist (`Apache-2.0`, `MIT`, `MIT-0`, `BSD-1-Clause`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`, `CC0-1.0`, `Unlicense`) and 12-item `dataset_and_base_weights_spdx` allowlist (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`), verified by `ci/check_purity.py` and deterministic CycloneDX 1.6 SBOMs.
- **Out-of-Tree Hardware Acceleration Boundary:** Optional proprietary host GPU drivers or bridges live strictly out-of-tree under `common-knowledge-accel-*` and never enter this repository's lockfiles, containers, or Credible-Exit bundles.

## Active Permissive Third-Party Code Dependencies (Pinned in `ci/requirements-ci.lock`)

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
| `unicode-ucd-derived-core-properties` | `16.0.0` | `Unicode-3.0` | `Unicode-3.0` | https://www.unicode.org/Public/16.0.0/ucd/DerivedCoreProperties.txt | Pinned Unicode 16.0.0 Default_Ignorable_Code_Point table |
| `bip39-english-wordlist` | `BIP-0039` | `MIT` | `MIT` | https://github.com/bitcoin/bips/blob/master/bip-0039/english.txt | Pinned 2,048-word BIP-39 English mnemonic checksum wordlist |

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

- **`aead` `0.5.2`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/traits): Copyright (c) RustCrypto Developers
- **`aes` `0.8.4`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/block-ciphers): Copyright (c) RustCrypto Developers
- **`aes-gcm` `0.10.3`** (`Apache-2.0 OR MIT`; https://github.com/RustCrypto/AEADs): Copyright (c) RustCrypto Developers
- **`arrayref` `0.3.9`** (`BSD-2-Clause`; https://github.com/droundy/arrayref): Copyright (c) David Roundy
- **`arrayvec` `0.7.9`** (`MIT OR Apache-2.0`; https://github.com/bluss/arrayvec): Copyright (c) bluss
- **`base64` `0.22.1`** (`MIT OR Apache-2.0`; https://github.com/marshallpierce/rust-base64): Copyright (c) Marshall Pierce
- **`base64ct` `1.6.0`** (`Apache-2.0 OR MIT`; https://github.com/RustCrypto/formats/tree/master/base64ct): Copyright (c) RustCrypto Developers
- **`blake3` `1.5.5`** (`CC0-1.0 OR Apache-2.0 OR Apache-2.0 WITH LLVM-exception`; https://github.com/BLAKE3-team/BLAKE3): Copyright (c) Jack O'Connor, Samuel Neves
- **`block-buffer` `0.10.4`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/utils): Copyright (c) RustCrypto Developers
- **`cc` `1.15.0`** (`MIT OR Apache-2.0`; https://github.com/rust-lang/cc-rs): Copyright (c) cc contributors
- **`cfg-if` `1.0.5`** (`MIT OR Apache-2.0`; https://github.com/rust-lang/cfg-if): Copyright (c) Alex Crichton
- **`cipher` `0.4.4`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/traits): Copyright (c) RustCrypto Developers
- **`const-oid` `0.9.6`** (`Apache-2.0 OR MIT`; https://github.com/RustCrypto/formats/tree/master/const-oid): Copyright (c) RustCrypto Developers
- **`constant_time_eq` `0.3.1`** (`CC0-1.0 OR MIT-0 OR Apache-2.0`; https://github.com/cesarb/constant_time_eq): Copyright (c) Cesar Eduardo Barros
- **`cpufeatures` `0.2.17`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/utils): Copyright (c) RustCrypto Developers
- **`crypto-common` `0.1.7`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/traits): Copyright (c) RustCrypto Developers
- **`ctr` `0.9.2`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/block-modes): Copyright (c) RustCrypto Developers
- **`curve25519-dalek` `4.1.3`** (`BSD-3-Clause`; https://github.com/dalek-cryptography/curve25519-dalek/tree/main/curve25519-dalek): Copyright (c) Isis Lovecruft, Henry de Valence
- **`curve25519-dalek-derive` `0.1.1`** (`MIT OR Apache-2.0`; https://github.com/dalek-cryptography/curve25519-dalek): Copyright (c) curve25519-dalek-derive contributors
- **`der` `0.7.10`** (`Apache-2.0 OR MIT`; https://github.com/RustCrypto/formats/tree/master/der): Copyright (c) RustCrypto Developers
- **`digest` `0.10.7`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/traits): Copyright (c) RustCrypto Developers
- **`ed25519` `2.2.3`** (`Apache-2.0 OR MIT`; https://github.com/RustCrypto/signatures/tree/master/ed25519): Copyright (c) RustCrypto Developers
- **`ed25519-dalek` `2.1.1`** (`BSD-3-Clause`; https://github.com/dalek-cryptography/curve25519-dalek/tree/main/ed25519-dalek): Copyright (c) isis lovecruft, Tony Arcieri
- **`fiat-crypto` `0.2.9`** (`MIT OR Apache-2.0 OR BSD-1-Clause`; https://github.com/mit-plv/fiat-crypto): Copyright (c) Fiat Crypto library authors
- **`find-msvc-tools` `0.1.18`** (`MIT OR Apache-2.0`; https://github.com/rust-lang/cc-rs): Copyright (c) find-msvc-tools contributors
- **`generic-array` `0.14.7`** (`MIT`; https://github.com/fizyk20/generic-array.git): Copyright (c) Bartłomiej Kamiński, Aaron Trent
- **`getrandom` `0.2.17`** (`MIT OR Apache-2.0`; https://github.com/rust-random/getrandom): Copyright (c) The Rand Project Developers
- **`ghash` `0.5.1`** (`Apache-2.0 OR MIT`; https://github.com/RustCrypto/universal-hashes): Copyright (c) RustCrypto Developers
- **`hex` `0.4.3`** (`MIT OR Apache-2.0`; https://github.com/KokaKiwi/rust-hex): Copyright (c) KokaKiwi
- **`hkdf` `0.12.4`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/KDFs/): Copyright (c) RustCrypto Developers
- **`hmac` `0.12.1`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/MACs): Copyright (c) RustCrypto Developers
- **`inout` `0.1.4`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/utils): Copyright (c) RustCrypto Developers
- **`itoa` `1.0.19`** (`MIT OR Apache-2.0`; https://github.com/dtolnay/itoa): Copyright (c) David Tolnay
- **`libc` `0.2.192`** (`MIT OR Apache-2.0`; https://github.com/rust-lang/libc): Copyright (c) libc contributors
- **`memchr` `2.8.4`** (`Unlicense OR MIT`; https://github.com/BurntSushi/memchr): Copyright (c) Andrew Gallant, bluss
- **`opaque-debug` `0.3.1`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/utils): Copyright (c) RustCrypto Developers
- **`pkcs8` `0.10.2`** (`Apache-2.0 OR MIT`; https://github.com/RustCrypto/formats/tree/master/pkcs8): Copyright (c) RustCrypto Developers
- **`polyval` `0.6.2`** (`Apache-2.0 OR MIT`; https://github.com/RustCrypto/universal-hashes): Copyright (c) RustCrypto Developers
- **`proc-macro2` `1.0.107`** (`MIT OR Apache-2.0`; https://github.com/dtolnay/proc-macro2): Copyright (c) David Tolnay, Alex Crichton
- **`quote` `1.0.47`** (`MIT OR Apache-2.0`; https://github.com/dtolnay/quote): Copyright (c) David Tolnay
- **`rand_core` `0.6.4`** (`MIT OR Apache-2.0`; https://github.com/rust-random/rand): Copyright (c) The Rand Project Developers, The Rust Project Developers
- **`rustc_version` `0.4.1`** (`MIT OR Apache-2.0`; https://github.com/djc/rustc-version-rs): Copyright (c) rustc_version contributors
- **`ryu` `1.0.18`** (`Apache-2.0 OR BSL-1.0`; https://github.com/dtolnay/ryu): Copyright (c) David Tolnay
- **`semver` `1.0.28`** (`MIT OR Apache-2.0`; https://github.com/dtolnay/semver): Copyright (c) David Tolnay
- **`serde` `1.0.215`** (`MIT OR Apache-2.0`; https://github.com/serde-rs/serde): Copyright (c) Erick Tryzelaar, David Tolnay
- **`serde_derive` `1.0.215`** (`MIT OR Apache-2.0`; https://github.com/serde-rs/serde): Copyright (c) Erick Tryzelaar, David Tolnay
- **`serde_json` `1.0.133`** (`MIT OR Apache-2.0`; https://github.com/serde-rs/json): Copyright (c) Erick Tryzelaar, David Tolnay
- **`sha1` `0.10.7`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/hashes): Copyright (c) RustCrypto Developers
- **`sha2` `0.10.8`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/hashes): Copyright (c) RustCrypto Developers
- **`shlex` `2.0.1`** (`MIT OR Apache-2.0`; https://github.com/comex/rust-shlex): Copyright (c) comex, Fenhl
- **`signature` `2.2.0`** (`Apache-2.0 OR MIT`; https://github.com/RustCrypto/traits/tree/master/signature): Copyright (c) RustCrypto Developers
- **`spki` `0.7.3`** (`Apache-2.0 OR MIT`; https://github.com/RustCrypto/formats/tree/master/spki): Copyright (c) RustCrypto Developers
- **`subtle` `2.6.1`** (`BSD-3-Clause`; https://github.com/dalek-cryptography/subtle): Copyright (c) Isis Lovecruft, Henry de Valence
- **`syn` `2.0.119`** (`MIT OR Apache-2.0`; https://github.com/dtolnay/syn): Copyright (c) David Tolnay
- **`tinyvec` `1.13.3`** (`Zlib OR Apache-2.0 OR MIT`; https://github.com/Lokathor/tinyvec): Copyright (c) Lokathor
- **`typenum` `1.20.1`** (`MIT OR Apache-2.0`; https://github.com/paholg/typenum): Copyright (c) typenum contributors
- **`unicode-ident` `1.0.27`** (`(MIT OR Apache-2.0) AND Unicode-3.0`; https://github.com/dtolnay/unicode-ident): Copyright (c) David Tolnay
- **`unicode-normalization` `0.1.25`** (`MIT OR Apache-2.0`; https://github.com/unicode-rs/unicode-normalization): Copyright (c) kwantam, Manish Goregaokar
- **`universal-hash` `0.5.1`** (`MIT OR Apache-2.0`; https://github.com/RustCrypto/traits): Copyright (c) RustCrypto Developers
- **`version_check` `0.9.5`** (`MIT OR Apache-2.0`; https://github.com/SergioBenitez/version_check): Copyright (c) Sergio Benitez
- **`wasi` `0.11.1+wasi-snapshot-preview1`** (`Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT`; https://github.com/bytecodealliance/wasi): Copyright (c) The Cranelift Project Developers
- **`zeroize` `1.8.1`** (`Apache-2.0 OR MIT`; https://github.com/RustCrypto/utils/tree/master/zeroize): Copyright (c) The RustCrypto Project Developers

### Node / TypeScript (`pnpm-lock.yaml` for `apps/site`)

| Package | Version | SPDX License | Chosen Branch | Upstream Repository | Role |
| --- | --- | --- | --- | --- | --- |
| `@esbuild/linux-x64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | The Linux 64-bit binary for esbuild, a JavaScript bundler. |
| `@playwright/test` | `1.66.1` | `Apache-2.0` | `Apache-2.0` | https://github.com/microsoft/playwright | A high-level API to automate web browsers |
| `@rollup/rollup-linux-x64-gnu` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Native bindings for Rollup |
| `@types/estree` | `1.0.11` | `MIT` | `MIT` | https://github.com/DefinitelyTyped/DefinitelyTyped | TypeScript definitions for estree |
| `@types/node` | `26.6.12` | `MIT` | `MIT` | https://github.com/DefinitelyTyped/DefinitelyTyped | TypeScript definitions for node |
| `@types/react` | `19.3.4` | `MIT` | `MIT` | https://github.com/DefinitelyTyped/DefinitelyTyped | TypeScript definitions for react |
| `@types/react-dom` | `19.3.0` | `MIT` | `MIT` | https://github.com/DefinitelyTyped/DefinitelyTyped | TypeScript definitions for react-dom |
| `csstype` | `3.2.4` | `MIT` | `MIT` | https://github.com/frenic/csstype | Strict TypeScript and Flow types for style based on MDN data |
| `esbuild` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | An extremely fast JavaScript and CSS bundler and minifier. |
| `fdir` | `6.5.0` | `MIT` | `MIT` | https://github.com/thecodrr/fdir | The fastest directory crawler & globbing alternative to glob, fast-gl... |
| `nanoid` | `3.3.20` | `MIT` | `MIT` | https://www.npmjs.com/package/nanoid | A tiny (116 bytes), secure URL-friendly unique string ID generator |
| `picocolors` | `1.1.1` | `ISC` | `ISC` | https://www.npmjs.com/package/picocolors | The tiniest and the fastest library for terminal output formatting wi... |
| `picomatch` | `4.0.7` | `MIT` | `MIT` | https://github.com/micromatch/picomatch | Blazing fast and accurate glob matcher written in JavaScript, with no... |
| `playwright` | `1.66.1` | `Apache-2.0` | `Apache-2.0` | https://github.com/microsoft/playwright | A high-level API to automate web browsers |
| `playwright-core` | `1.66.1` | `Apache-2.0` | `Apache-2.0` | https://github.com/microsoft/playwright | A high-level API to automate web browsers |
| `postcss` | `8.5.35` | `MIT` | `MIT` | https://postcss.org/ | Tool for transforming styles with JS plugins |
| `react` | `19.3.1` | `MIT` | `MIT` | https://github.com/react/react | React is a JavaScript library for building user interfaces. |
| `react-dom` | `19.3.1` | `MIT` | `MIT` | https://github.com/react/react | React package for working with the DOM. |
| `rollup` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Next-generation ES module bundler |
| `scheduler` | `0.28.0` | `MIT` | `MIT` | https://github.com/react/react | Cooperative scheduler for the browser environment. |
| `source-map-js` | `1.3.0` | `BSD-3-Clause` | `BSD-3-Clause` | https://github.com/7rulnik/source-map-js | Generates and consumes source maps |
| `tinyglobby` | `0.2.17` | `MIT` | `MIT` | https://github.com/SuperchupuDev/tinyglobby | A fast and minimal alternative to globby and fast-glob |
| `typescript` | `5.9.3` | `Apache-2.0` | `Apache-2.0` | https://github.com/microsoft/TypeScript | TypeScript is a language for application scale JavaScript development |
| `undici-types` | `8.9.0` | `MIT` | `MIT` | https://github.com/nodejs/undici | A stand-alone types package for Undici |
| `vite` | `6.4.6` | `MIT` | `MIT` | https://github.com/vitejs/vite | Native-ESM powered web dev build tool |
| `@esbuild/aix-ppc64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/android-arm` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/android-arm64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/android-x64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/darwin-arm64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/darwin-x64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/freebsd-arm64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/freebsd-x64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/linux-arm` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/linux-arm64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/linux-ia32` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/linux-loong64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/linux-mips64el` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/linux-ppc64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/linux-riscv64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/linux-s390x` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/netbsd-arm64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/netbsd-x64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/openbsd-arm64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/openbsd-x64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/openharmony-arm64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/sunos-x64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/win32-arm64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/win32-ia32` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@esbuild/win32-x64` | `0.25.12` | `MIT` | `MIT` | https://github.com/evanw/esbuild | Cross-OS optional binary (esbuild) |
| `@rollup/rollup-android-arm-eabi` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-android-arm64` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-android-x64` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-darwin-arm64` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-darwin-x64` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-freebsd-arm64` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-freebsd-x64` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-linux-arm-gnueabihf` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-linux-arm-musleabihf` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-linux-arm64-gnu` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-linux-arm64-musl` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-linux-loong64-gnu` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-linux-loong64-musl` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-linux-ppc64-gnu` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-linux-ppc64-musl` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-linux-riscv64-gnu` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-linux-riscv64-musl` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-linux-s390x-gnu` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-linux-x64-musl` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-openbsd-x64` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-openharmony-arm64` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-win32-arm64-msvc` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-win32-ia32-msvc` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-win32-x64-gnu` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `@rollup/rollup-win32-x64-msvc` | `4.71.1` | `MIT` | `MIT` | https://github.com/rollup/rollup | Cross-OS optional binary (rollup) |
| `fsevents` | `2.3.3` | `MIT` | `MIT` | https://github.com/fsevents/fsevents | Cross-OS optional binary (fsevents) |

#### Node / TypeScript Attribution & Copyright Notices

- **`@esbuild/aix-ppc64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/android-arm` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/android-arm64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/android-x64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/darwin-arm64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/darwin-x64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/freebsd-arm64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/freebsd-x64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/linux-arm` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/linux-arm64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/linux-ia32` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/linux-loong64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/linux-mips64el` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/linux-ppc64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/linux-riscv64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/linux-s390x` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/linux-x64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) @esbuild/linux-x64 contributors
- **`@esbuild/netbsd-arm64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/netbsd-x64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/openbsd-arm64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/openbsd-x64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/openharmony-arm64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/sunos-x64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/win32-arm64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/win32-ia32` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@esbuild/win32-x64` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) esbuild contributors (cross-OS optional native binary)
- **`@playwright/test` `1.66.1`** (`Apache-2.0`; https://github.com/microsoft/playwright): copyright notice that is included in or attached to the work; copyright license to reproduce, prepare Derivative Works of
- **`@rollup/rollup-android-arm-eabi` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-android-arm64` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-android-x64` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-darwin-arm64` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-darwin-x64` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-freebsd-arm64` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-freebsd-x64` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-linux-arm-gnueabihf` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-linux-arm-musleabihf` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-linux-arm64-gnu` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-linux-arm64-musl` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-linux-loong64-gnu` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-linux-loong64-musl` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-linux-ppc64-gnu` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-linux-ppc64-musl` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-linux-riscv64-gnu` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-linux-riscv64-musl` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-linux-s390x-gnu` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-linux-x64-gnu` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) 2017 [these people](https://github.com/rollup/rollup/graphs/contributors)
- **`@rollup/rollup-linux-x64-musl` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-openbsd-x64` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-openharmony-arm64` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-win32-arm64-msvc` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-win32-ia32-msvc` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-win32-x64-gnu` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@rollup/rollup-win32-x64-msvc` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) rollup contributors (cross-OS optional native binary)
- **`@types/estree` `1.0.11`** (`MIT`; https://github.com/DefinitelyTyped/DefinitelyTyped): Copyright (c) Microsoft Corporation.
- **`@types/node` `26.6.12`** (`MIT`; https://github.com/DefinitelyTyped/DefinitelyTyped): Copyright (c) Microsoft Corporation.
- **`@types/react` `19.3.4`** (`MIT`; https://github.com/DefinitelyTyped/DefinitelyTyped): Copyright (c) Microsoft Corporation.
- **`@types/react-dom` `19.3.0`** (`MIT`; https://github.com/DefinitelyTyped/DefinitelyTyped): Copyright (c) Microsoft Corporation.
- **`csstype` `3.2.4`** (`MIT`; https://github.com/frenic/csstype): Copyright (c) 2017-2018 Fredrik Nicol
- **`esbuild` `0.25.12`** (`MIT`; https://github.com/evanw/esbuild): Copyright (c) 2020 Evan Wallace
- **`fdir` `6.5.0`** (`MIT`; https://github.com/thecodrr/fdir): Copyright 2023 Abdullah Atta
- **`fsevents` `2.3.3`** (`MIT`; https://github.com/fsevents/fsevents): Copyright (c) fsevents contributors (cross-OS optional native binary)
- **`nanoid` `3.3.20`** (`MIT`; https://www.npmjs.com/package/nanoid): Copyright 2017 Andrey Sitnik; COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
- **`picocolors` `1.1.1`** (`ISC`; https://www.npmjs.com/package/picocolors): Copyright (c) 2021-2024 Oleksii Raspopov, Kostiantyn Denysov, Anton Verinov; copyright notice and this permission notice appear in all copies.
- **`picomatch` `4.0.7`** (`MIT`; https://github.com/micromatch/picomatch): Copyright (c) 2017-present, Jon Schlinkert.
- **`playwright` `1.66.1`** (`Apache-2.0`; https://github.com/microsoft/playwright): copyright notice that is included in or attached to the work; copyright license to reproduce, prepare Derivative Works of
- **`playwright-core` `1.66.1`** (`Apache-2.0`; https://github.com/microsoft/playwright): copyright notice that is included in or attached to the work; copyright license to reproduce, prepare Derivative Works of
- **`postcss` `8.5.35`** (`MIT`; https://postcss.org/): Copyright 2013 Andrey Sitnik; COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
- **`react` `19.3.1`** (`MIT`; https://github.com/react/react): Copyright (c) Meta Platforms, Inc. and affiliates.
- **`react-dom` `19.3.1`** (`MIT`; https://github.com/react/react): Copyright (c) Meta Platforms, Inc. and affiliates.
- **`rollup` `4.71.1`** (`MIT`; https://github.com/rollup/rollup): Copyright (c) 2017 [these people](https://github.com/rollup/rollup/graphs/contributors)
- **`scheduler` `0.28.0`** (`MIT`; https://github.com/react/react): Copyright (c) Meta Platforms, Inc. and affiliates.
- **`source-map-js` `1.3.0`** (`BSD-3-Clause`; https://github.com/7rulnik/source-map-js): Copyright (c) 2009-2011, Mozilla Foundation and contributors
- **`tinyglobby` `0.2.17`** (`MIT`; https://github.com/SuperchupuDev/tinyglobby): Copyright (c) 2024 Madeline Gurriarán
- **`typescript` `5.9.3`** (`Apache-2.0`; https://github.com/microsoft/TypeScript): Copyright (c) Microsoft Corp.
- **`undici-types` `8.9.0`** (`MIT`; https://github.com/nodejs/undici): Copyright (c) Matteo Collina and Undici contributors
- **`vite` `6.4.6`** (`MIT`; https://github.com/vitejs/vite): Copyright (c) 2019-present, VoidZero Inc. and Vite contributors

### Canonical License Texts

Common Knowledge's first-party `Apache-2.0` license text is shipped in [`LICENSE`](LICENSE). Canonical SPDX license texts for approved third-party code identifiers (`Apache-2.0`, `MIT`, `MIT-0`, `BSD-1-Clause`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`, `CC0-1.0`, `Unlicense`) are maintained at `https://spdx.org/licenses/` and shipped inside each installed third-party package distribution.
