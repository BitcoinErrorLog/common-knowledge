<!-- SPDX-License-Identifier: Apache-2.0 -->

# Common Knowledge Phase 0 Empirical and Cryptographic Proofs

This directory indexes the published Phase 0 empirical proof reports and self-authenticating protocol manifests for **Common Knowledge** (`Apache-2.0`). All headline metrics in these reports and on [`https://ck.tools`](https://ck.tools) trace to the committed signed manifests, hash-pinned bundle files, and evaluation receipts under [`proofs/`](../../proofs/); where operational run-log observations or off-git IP-bearing drill receipts are cited, they are labeled explicitly.

## Published Proof Packs

| Proof | Report | Signed Manifests | Key Verified Findings |
| --- | --- | --- | --- |
| **Experiment 1: 150M 4-GPU WAN Distributed Pretraining** | [`experiment-1-150m-wan.md`](experiment-1-150m-wan.md) | [`proofs/exp1-150m-wan/`](../../proofs/exp1-150m-wan/) | 4 cross-continent KVM GPUs (`US`/`KR`/`CA`), `393,216,000` scheduled `.tok16` cursor tokens (`385,351,680` accepted slot tokens across Rounds 1..6), **`27.46x` `SparseLoCo k=128` wire compression** (`298,143,744 B` to `10,855,680 B` per slot), `7.56`/`8.50 Mbps` shaped residential links, live `SIGKILL` survival at step `560` with `{22, 21, 21}` post-kill reassignment (`524,288` tokens/step) and step-`625` cold rejoin, bit-exact Step-1 `ck parity` (`0.0` delta), `6.03e-6` 20-step mean relative delta, candid Pool 3 control gap, and explicit accounting of the pre-PR-#33 `hard_fail` attestation vs PR #33 calibrations. |
| **Experiment 2: Qwen3 4B Pubky Coding Loop (`OL10`/`OL12`)** | [`experiment-2-qwen3-coding-loop.md`](experiment-2-qwen3-coding-loop.md) | [`proofs/exp2-qwen3-coding-loop/`](../../proofs/exp2-qwen3-coding-loop/) | `320` evaluation tasks (`60` Pool A dev + `260` sealed holdouts: `200` Pool B confirmation and `60` Pool C general floor) in two-container rootless `ck-verifier` / `ck-candidate` isolation. Candidate adapter cleared accuracy (`+20.50 pp`, `p = 1.673e-7`) and non-regression gates but incurred `+21.64%` unmerged `--lora` decode latency overhead (above `15.0%`), so fail-closed `OL10`/`OL12` governance shipped a signed `documentation_bundle` `ReleaseRecord` with an offline `1,182`-chunk BM25 pack (pinned in [`bundle_readme.md`](../../proofs/exp2-qwen3-coding-loop/bundle_readme.md)). |
| **Track C: 4-VM Credible-Exit Disconnect Drill (`C-01..C-07`)** | [`track-c-credible-exit.md`](track-c-credible-exit.md) | [`proofs/track-c-credible-exit/`](../../proofs/track-c-credible-exit/) | Formal 4-VM drill under active `nftables` + `dnsmasq` severance (`0` upstream bytes): `7/7` gates passed live under strict `ck drill verify-receipts`; **3 zero-IP gate receipts (`C-03`, `C-04`, `C-07`), the `C-06` `OperatorForkApproval`, and `24/24` `C-07` `SandboxReceipt` records verify offline in git**, while the 4 IP-bearing receipts (`C-01`, `C-02`, `C-05`, `C-06` full) are digest-pinned by canonical JCS `BLAKE3` in [`track-c-manifest.json`](../../proofs/track-c-credible-exit/track-c-manifest.json). |

## Verify All Published Manifests Offline

The `38` committed Ed25519 signatures span four distinct domain-separated RFC 8785 JCS signature schemes:
- `common-knowledge-record-v1` (`10` v1 public records under `proofs/exp1-150m-wan/` and `proofs/exp2-qwen3-coding-loop/`, 6-key `signature` envelope)
- `common-knowledge-drill-gate-receipt-v1` (`3` zero-IP Track C gate receipts: `bound_c03_receipt.json`, `bound_c04_receipt.json`, `bound_c07_receipt.json`)
- `common-knowledge-fork-approval-v1` (`1` Track C `C-06` `OperatorForkApproval`: `c06_observer_approval.json`)
- `common-knowledge-sandbox-receipt-v1` (`24` Track C `C-07` closed-world `SandboxReceipt` records in `c07_task_receipts_canonical.json`)

All checks below run completely offline on a fresh clone with zero network calls.

### 1. Cryptographic Signatures, Draft 2020-12 Schemas, All Cross-Record Pins, and SBOMs

```bash
PYTHONPATH=python python3 -m pytest tests/test_published_proof_manifests.py -vv
```

This verifies:
- All `10` published v1 public records (`common-knowledge-record-v1`) against [`schemas/v1/`](../../schemas/v1/) using ECMA-262 regex validation and strict RFC 8032 Ed25519 verification (`verify_public_record_signature` and `verify_fetched_public_record`).
- Every published cross-record JCS `BLAKE3`, `SHA-256`, and byte-length pin across Experiment 1 and Experiment 2 (`project_record_blake3`, `experiment_record_blake3`, `dataset_manifest_ref`, `source_checkpoint_blake3`, `source_bundle_merkle_blake3`, `target_record_blake3`, `target_bundle_merkle_blake3`, `supporting_attestations`, `code_pin.sbom_blake3`, and `sbom_blake3`).
- `OL9` CycloneDX 1.6 SBOM validity for `proofs/exp1-150m-wan/cyclonedx-sbom.json` and `proofs/exp2-qwen3-coding-loop/sbom.cdx.json`, plus exact raw `BLAKE3`, `SHA-256`, and `byte_length` artifact checks linking `cyclonedx-sbom.json`, `sbom.cdx.json`, `benchmark_result.json`, `parity_reference_trace_751_770.json`, `exp2_ol10_gate_report.json`, and `bundle_readme.md` (`1,182` BM25 chunks) to their signed `ReleaseRecord` manifests.
- All `3` committed Track C zero-IP gate receipts (`C-03`, `C-04`, `C-07`), the `C-06` `OperatorForkApproval`, all `24/24` `C-07` `SandboxReceipt` records, and Track C manifest/multi-context cross-checks, plus real Ed25519 tampered-signature negative assertions across all four signature domains.

### 2. Inspect and Verify Every 6-Key v1 Public Record via Python

```bash
PYTHONPATH=python python3 -c '
import pathlib
from ck_core.crypto import verify_public_record_signature
from ck_core.jcs import loads_strict_ijson

for path in sorted(pathlib.Path("proofs").glob("exp*/*.json")):
    rec = loads_strict_ijson(path.read_text(encoding="utf-8"))
    if not isinstance(rec, dict):
        continue
    sig = rec.get("signature")
    if not (isinstance(sig, dict) and "canonical_storage_path" in sig):
        continue
    digest = verify_public_record_signature(rec)
    sv = rec["schema_version"]
    print(f"OK  {path}  {sv}  blake3={digest}")
'
```

*(Track C receipts use the three drill-specific domains above and are verified by `test_track_c_signed_receipts_and_canonical_sandbox_receipts_verify_offline` in [`tests/test_published_proof_manifests.py`](../../tests/test_published_proof_manifests.py).)*

### 3. CLI Purity, SBOM, Contract Parity, Rust, and Node 22 Checks

```bash
# OL9 repository static purity gate and published proof SBOM validation
PYTHONPATH=python python3 -m ck_core.cli purity --repo-root . --static-only
PYTHONPATH=python python3 -m ck_core.cli purity --repo-root . --static-only --validate-sbom proofs/exp1-150m-wan/cyclonedx-sbom.json
PYTHONPATH=python python3 -m ck_core.cli purity --repo-root . --static-only --validate-sbom proofs/exp2-qwen3-coding-loop/sbom.cdx.json

# Verify all 13 Draft 2020-12 schemas and 20 cross-language golden vectors
PYTHONPATH=python python3 -m ck_core.cli contract-gen --check

# Rust core, DHT, P2P, and Credible-Exit FSM test suites
cargo test --workspace --locked

# Zero-dependency Node 22 indexer and schema conformance tests
node --test packages/ck-indexer/test/*.test.mjs
```

## Canonical Signed Record Digests (JCS BLAKE3)

| Experiment | Record | File | Canonical JCS `BLAKE3` |
| --- | --- | --- | --- |
| Experiment 1 | `ProjectRecord` | [`proofs/exp1-150m-wan/project_record.json`](../../proofs/exp1-150m-wan/project_record.json) | `b4e7a6ced3689ae6a1fb5138c4db7e37f3ca938eb57f3df87d11bacd26b8ef95` |
| Experiment 1 | `ExperimentRecord` | [`proofs/exp1-150m-wan/experiment_record.json`](../../proofs/exp1-150m-wan/experiment_record.json) | `7853cdcec95c3df40eeadaf68b3e45490906b028377571108b35536154b3fff9` |
| Experiment 1 | `CheckpointManifest` (`step 750`) | [`proofs/exp1-150m-wan/checkpoint_manifest.json`](../../proofs/exp1-150m-wan/checkpoint_manifest.json) | `de381d1de838b9e82aa8d5cce9b0ae130f6fbdbd13ef99ad608e35a19bca5439` |
| Experiment 1 | `ReleaseRecord` (`base_model`) | [`proofs/exp1-150m-wan/release_record.json`](../../proofs/exp1-150m-wan/release_record.json) | `22c9c0046d983c7563bab67f99cdee267cdc6ab78e0add1850f1967526cb4faf` |
| Experiment 1 | `ReproductionAttestation` (`hard_fail`, pre-PR-#33) | [`proofs/exp1-150m-wan/reproduction_attestation.json`](../../proofs/exp1-150m-wan/reproduction_attestation.json) | `c3ab160677f30090690a838ef7b8dc7a8e580299b6794ad2d1f1752a258a7980` |
| Experiment 2 | `ProjectRecord` | [`proofs/exp2-qwen3-coding-loop/project_record.json`](../../proofs/exp2-qwen3-coding-loop/project_record.json) | `c33f9ee9042db1e7a36d976c19978bd2a1bf86b7e3349b6ec31d97110988e3ff` |
| Experiment 2 | `DatasetManifest` | [`proofs/exp2-qwen3-coding-loop/dataset_manifest.json`](../../proofs/exp2-qwen3-coding-loop/dataset_manifest.json) | `71522a18e21209314dd7b6f6481875e71eece07e5a722008e5d484a2c59ba1e2` |
| Experiment 2 | `ExperimentRecord` | [`proofs/exp2-qwen3-coding-loop/experiment_record.json`](../../proofs/exp2-qwen3-coding-loop/experiment_record.json) | `bd64343a413e97abc5249151a1c54f3f4af3ed0f12d8877ad9db6cb75d8f207c` |
| Experiment 2 | `ReleaseRecord` (`documentation_bundle`) | [`proofs/exp2-qwen3-coding-loop/release_record.json`](../../proofs/exp2-qwen3-coding-loop/release_record.json) | `125a08fa39b253278fb00a0163556a4e7f83c4f61bbc0c06adf27d407f5b5454` |
| Experiment 2 | `ReproductionAttestation` (`warn`) | [`proofs/exp2-qwen3-coding-loop/reproduction_attestation.json`](../../proofs/exp2-qwen3-coding-loop/reproduction_attestation.json) | `4c70604b7cea97f96c0aee6980bbf5d1dc342a815d559bdf0230582e1961a152` |
| Track C | Gate `C-03` Receipt | [`proofs/track-c-credible-exit/bound_c03_receipt.json`](../../proofs/track-c-credible-exit/bound_c03_receipt.json) | `e47abc8be6a5d38667e439a55bbfb8530a03d2acf446ed1f67917d2468625523` |
| Track C | Gate `C-04` Receipt | [`proofs/track-c-credible-exit/bound_c04_receipt.json`](../../proofs/track-c-credible-exit/bound_c04_receipt.json) | `f86af8b25d32dbc7dcfa72e82b4110bc7dfcd697846d8f94a9fb88f1ea09e743` |
| Track C | Gate `C-06` `OperatorForkApproval` | [`proofs/track-c-credible-exit/c06_observer_approval.json`](../../proofs/track-c-credible-exit/c06_observer_approval.json) | `8a8a1e404929548684f5a6995ec241787de162de49f6a06d66946816d3fb4a14` |
| Track C | Gate `C-07` Receipt + `24` `SandboxReceipt`s | [`proofs/track-c-credible-exit/bound_c07_receipt.json`](../../proofs/track-c-credible-exit/bound_c07_receipt.json) | `3ae830166b76d972a1b49fe9b1b1b3b24adcf4f3800867d5864330a4c668429e` |

*Note on git repository size hygiene:* Every file under `proofs/` is `<= 100 KiB` and strictly text/JSON (zero `.safetensors`, `.tok16`, `.gguf`, or `.torrent` binaries). Experiment 1's 98-shard Common Pile v0.1 `DatasetManifest` (`154,814 B`, canonical `BLAKE3 = 522ca76cecf2792d83562f1b9e8cf2d622a07ed8cb20841c62ceb76ed85f299e`) exceeds the per-file git cap and is cryptographically pinned inside [`experiment_record.json`](../../proofs/exp1-150m-wan/experiment_record.json), [`checkpoint_manifest.json`](../../proofs/exp1-150m-wan/checkpoint_manifest.json), and [`release_record.json`](../../proofs/exp1-150m-wan/release_record.json).
