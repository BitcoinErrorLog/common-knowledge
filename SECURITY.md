<!-- SPDX-License-Identifier: Apache-2.0 -->

# Security Policy

## Supported Versions

Common Knowledge currently provides security fixes for the active `0.1.x` release line on `main`.

| Version | Supported |
| --- | --- |
| `0.1.x` (`main`) | Yes |

## Reporting a Vulnerability

Please report security vulnerabilities privately through GitHub Security Advisories:

- [Open a private security advisory](https://github.com/BitcoinErrorLog/common-knowledge/security/advisories/new)

If GitHub Private Vulnerability Reporting is unavailable or disabled on this repository, report the issue privately by email instead:

- **Fallback private email:** [security@synonym.to](mailto:security@synonym.to)

Do not open public GitHub issues or pull requests for undisclosed security vulnerabilities.

When submitting a report, please include:

- The affected component, commit SHA, or version
- Clear reproduction steps or a minimal proof of concept
- The observed impact and any suggested remediation

We aim to acknowledge new reports promptly and coordinate disclosure once a fix is verified and merged.

## Security Scope

Reports are especially welcome in the following areas:

- **Cryptographic record verification and canonicalization:** Strict RFC 8032 Ed25519 signature verification, RFC 8785 JCS canonicalization, RFC 7493 safe-integer parsing parity across Rust (`crates/ck-core`), Python (`python/ck_core`), and Node (`packages/ck-indexer`), BLAKE3 digest binding, and publisher delegation checks.
- **Artifact and zero-pickle validators:** Bypass of pickle or unsafe serialization rejection, malformed `safetensors`, `GGUF`, or `.tok16` structural parsing bugs, or license/SBOM gate (`ci/check_purity.py`) bypasses.
- **Two-container evaluation sandbox and scrubber:** Container escape, oracle leakage, verifier/candidate boundary violations (`python/ck_eval/`), or bypasses of `ck scrub` secret and holdout decontamination rules.
- **P2P, DHT, and homeserver trust boundaries:** `ck-p2p` trust-anchor bypasses (`--release`, `--authorized-publisher`, `--expect-bundle`), HTTPS Range mirror SSRF or redirect handling, path traversal or symlink attacks on bundle staging (`crates/ck-dirfd`, `crates/ck-p2p`), and `ck-dht` / PKARR packet validation or amplification issues.

## Explicit Network and Operational Boundaries

The following behaviors are known design boundaries rather than vulnerabilities:

- **Network metadata visibility:** BitTorrent v2 and Mainline DHT peers observe participant IP addresses; HTTPS mirrors observe requester IP addresses; encrypted `/priv/` records do not hide payload sizes or request timing.
- **Test-only helpers:** `ck-p2p seed serve` is a loopback-only test fixture and is not intended for production mirroring.
- **Author signatures vs. independent truth:** Ed25519 signatures and BLAKE3 digests prove tamper-evident authorship and artifact integrity, not independent third-party validation of benchmark claims.
