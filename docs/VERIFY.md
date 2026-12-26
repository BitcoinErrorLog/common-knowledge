<!-- SPDX-License-Identifier: Apache-2.0 -->

# Verify Common Knowledge Offline

Every release, checkpoint, dataset manifest, reproduction attestation and disconnect-drill receipt in `proofs/` carries an Ed25519 signature over canonical JSON (RFC 8785) and a BLAKE3 content digest.

**What signatures prove and what they do not prove:** Ed25519 signatures and BLAKE3 hashes prove tamper-evident authorship and artifact integrity. They confirm that a signed file has not been altered since the signing key produced it. Independent validation comes from you re-checking the artifacts offline or reproducing a run on your own hardware.

Phase 0 benchmarks validate distributed training, fault recovery, fail-closed evaluation and offline fork mechanics at 150M-parameter and 4B-parameter scale. They are protocol engineering benchmarks, not frontier-scale pretraining proofs.

## Prerequisites

Clone the repository and install the pure-Python verification dependencies (no GPU, PyTorch or network access is needed for offline verification):

```bash
git clone https://github.com/BitcoinErrorLog/common-knowledge.git
cd common-knowledge
python3 -m venv .venv
. .venv/bin/activate
pip install pytest blake3 cryptography jsonschema rfc8787
```

If `rfc8787` is not packaged on your platform, `pip install pytest blake3 cryptography jsonschema` is sufficient (`ck_core` ships its own RFC 8785 canonicalizer and Ed25519 verification uses `cryptography`).

## 1. Verify All Signed Proof Packs and All 7/7 Disconnect-Drill Receipts Offline

Run the full offline verification test suite in one command:

```bash
PYTHONPATH=python pytest -q tests/test_published_proof_manifests.py
```

This single command checks, with zero network access:

1. All 10 signed v1 public records across Experiment 1 (`proofs/exp1-150m-wan/`) and Experiment 2 (`proofs/exp2-qwen3-coding-loop/`) against the 13 Draft 2020-12 JSON Schemas in `schemas/v1/`, strict Ed25519 verification and cross-record BLAKE3 pin chains.
2. Both CycloneDX 1.6 bills of materials, the Experiment 1 benchmark report (including the pre-fix to post-fix validation perplexity comparison, 20-step continuation trace and tampered negative controls) and the Experiment 2 fail-closed release gate report.
3. All 7/7 signed disconnect-drill gate receipts (`proofs/track-c-credible-exit/bound_c01_receipt.json` through `bound_c07_receipt.json`), the full signed drill bundle (`track_c_bound_receipts.json`), the operator fork approval (`c06_observer_approval.json`) and all 24/24 signed verifier task receipts (`c07_task_receipts_canonical.json`).
4. Negative tamper checks proving that flipping a single bit in a payload or signature causes verification to fail closed.

You can also invoke the standalone disconnect-drill verifier CLI directly on the committed bundle:

```bash
PYTHONPATH=python python3 -m ck_core.cli drill verify-receipts \
  --config proofs/track-c-credible-exit/clean-exit_drill_config.json \
  --receipts proofs/track-c-credible-exit/track_c_bound_receipts.json \
  --trusted-drill-runner-pubkey njjdq9gffwowsgbcp6bxr3gdhbfstfsqi594xf6rgznaugys81yo \
  --authorized-observer-pubkey ynnawciaef9txenu47ns1xjgqdnu5rpw7nsoo5ceakdhafd69cxy \
  --expected-nonce ba1ea201c1fc442691bd94be42c0e91cdd6024a2383271e3a2dbffb32cb52643 \
  --allow-historical-replay \
  --c07-task-receipts proofs/track-c-credible-exit/c07_task_receipts_canonical.json \
  --trusted-verifier-pubkey bwkgjka65d8mttkbq15zxj6dxr56wchw6pphu9ouxzim8o41d9jo \
  --expected-c07-task-receipts-blake3 03ef09e6db02cd9b762368b622027763c2ccba686bec0a2a68c9205585add2a2
```

Expected output: `"passed": true` with all seven disconnect checks marked `true` and `"errors": {}`.

## 2. Run the Permissive License, Zero-Pickle and SBOM Audit

Common Knowledge enforces a three-ring open-source license boundary across every code file, dataset and published model artifact (permissive licenses only, zero copyleft contamination and zero pickle or executable model files). Run the static repository audit offline:

```bash
PYTHONPATH=python python3 ci/check_purity.py --repo-root . --static-only
```

Verify the committed CycloneDX 1.6 bills of materials directly against the same policy gate:

```bash
PYTHONPATH=python python3 ci/check_purity.py --repo-root . --static-only \
  --validate-sbom proofs/exp1-150m-wan/cyclonedx-sbom.json
PYTHONPATH=python python3 ci/check_purity.py --repo-root . --static-only \
  --validate-sbom proofs/exp2-qwen3-coding-loop/sbom.cdx.json
```

Check any individual SPDX license expression against the repository policy:

```bash
PYTHONPATH=python python3 -m ck_core.cli spdx-check "Apache-2.0 OR MIT" --category third_party_code
```

## 3. Join a Distributed Training Slot or Publish an Independent Reproduction Attestation

### Inspect your local hardware and model architecture

```bash
PYTHONPATH=python python3 -m ck_core.cli diloco arch-info
```

### Join an open `ck diloco` worker slot

Generate a fresh 32-byte Ed25519 signing seed (`0600` permissions) for your worker identity, share only the derived z32 public key with the run coordinator, and start the worker against the coordinator HTTPS endpoint and pinned TLS certificate hash:

```bash
python3 -c 'import os; p="worker.seed"; fd=os.open(p, os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o600); os.write(fd, os.urandom(32).hex().encode()+b"\n"); os.close(fd)'
PYTHONPATH=python python3 -m ck_core.cli diloco worker \
  --slot-index 0 \
  --worker-seed-file ./worker.seed \
  --coordinator-url https://coordinator.example:8443 \
  --coordinator-pubkey <COORDINATOR_Z32_PUBKEY> \
  --pinned-cert-sha256 <COORDINATOR_TLS_CERT_SHA256> \
  --shard ./pool1-train.tok16 \
  --dataset-manifest-blake3 <DATASET_MANIFEST_BLAKE3> \
  --use-torch \
  --rounds 6
```

Workers verify every coordinator outer model and canary commit-reveal before applying updates, and abort cleanly if a coordinator signature or reveal fails.

### Verify a checkpoint on your own GPU and sign a `ReproductionAttestation`

Download a published checkpoint bundle and its dataset shards (via BitTorrent v2 or an HTTPS mirror), then run the 20-step deterministic continuation verifier with your own Ed25519 signing seed to emit a signed `ReproductionAttestation` JSON record:

```bash
PYTHONPATH=python python3 -m ck_core.cli parity verify \
  --checkpoint-dir ./step-750-checkpoint \
  --manifest proofs/exp1-150m-wan/checkpoint_manifest.json \
  --project-record proofs/exp1-150m-wan/project_record.json \
  --experiment-record proofs/exp1-150m-wan/experiment_record.json \
  --reference-trace proofs/exp1-150m-wan/parity_reference_trace_751_770.json \
  --shard ./pool1-train.tok16 \
  --probe-shard ./pool2-probe.tok16 \
  --steps 20 \
  --profile same_arch_deterministic \
  --signer-seed-file ./verifier.seed \
  --attestation-out ./my_reproduction_attestation.json
```

Publish `./my_reproduction_attestation.json` to your own Pubky homeserver (or attach it to a public mirror or pull request) so downstream users can check your independent key alongside the original publisher's key.

## Further Reading

- Signed benchmark reports and manifest indexes: [`docs/proofs/README.md`](proofs/README.md)
- Canonical Draft 2020-12 record schemas: [`schemas/v1/`](../schemas/v1/)
- Project architecture and specification index: [`docs/spec/README.md`](spec/README.md)
