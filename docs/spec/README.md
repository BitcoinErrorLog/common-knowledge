<!-- SPDX-License-Identifier: Apache-2.0 -->

# Common Knowledge Protocol and Engineering Specifications

This directory holds the normative protocol, wire-profile, runtime, P2P, and experiment harness specifications for Common Knowledge (`BitcoinErrorLog/common-knowledge`, `Apache-2.0`).

| Specification | Scope |
| --- | --- |
| [`common-knowledge-v1.md`](common-knowledge-v1.md) | Normative v1 protocol specification: three-ring permissive SPDX licensing (`OL9`), all 8 public records, 5 private/metadata schemas, Ed25519/JCS signatures, golden vectors, and credible-exit invariants |
| [`common-knowledge-v1.1.md`](common-knowledge-v1.1.md) | Additive v1.1 key-lifecycle specification: key rotation, scoped publisher delegation certificates, and bounded authority-graph validation |
| [`common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md) | Consumer-hardware training/serving runtime, BitTorrent v2 (`BEP 52`) and `BEP 19` HTTPS transport, Mainline DHT discovery, and Credible-Exit FSM |
| [`core-wire-profile-v1.md`](core-wire-profile-v1.md) | Compact cross-language wire profile covering canonical storage paths, JCS + Ed25519 signing preimages, bucket encoding, and `OL9` SPDX allowlists |
| [`phase-0-harnesses.md`](phase-0-harnesses.md) | Experiment 1 (150M distributed SparseLoCo), Experiment 2 (`Qwen3 4B` coding benchmark and paired release gate), and Track C disconnect-drill verification runbook |
| [`pubky-pkarr-architecture-grounding.md`](pubky-pkarr-architecture-grounding.md) | Source-verified engineering grounding against Pubky homeservers, [PKARR](https://github.com/pubky/pkarr), Mainline DHT, Pubky Indexer, and Paykit v0.2 |

## Related References

- Numbered design decisions register: [`docs/decisions.md`](../decisions.md)
- Offline verification guide: [`docs/VERIFY.md`](../VERIFY.md)
- Signed benchmark reports and manifests: [`docs/proofs/README.md`](../proofs/README.md)
- Canonical Draft 2020-12 JSON Schemas: [`schemas/v1/`](../../schemas/v1/)
