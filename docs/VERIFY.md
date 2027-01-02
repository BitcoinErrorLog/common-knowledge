<!-- SPDX-License-Identifier: Apache-2.0 -->

# Verify Common Knowledge Offline

Every release, checkpoint, dataset manifest, reproduction attestation and disconnect-drill receipt in `proofs/` carries an Ed25519 signature over canonical JSON (RFC 8785) and a BLAKE3 content digest.

**What signatures prove and what they do not prove:** Ed25519 signatures and BLAKE3 hashes prove tamper-evident authorship and artifact integrity. They confirm that a signed file has not been altered since the signing key produced it. Independent validation comes from you re-checking the artifacts offline or reproducing a run on your own hardware.

These signed benchmarks validate verifiable release packaging, sealed two-container evaluation, four-node coordinator-disconnect recovery, and our active experimental `ck diloco` WAN pretraining research track at 4B-parameter and 150M-parameter scale. They are protocol and systems engineering benchmarks, not frontier-scale pretraining proofs.

Verification is split into two tiers:

- **Tier 1 (Instant Cold-Clone Verification):** Runs in under 30 seconds on any laptop with Python 3.12+, zero GPU, zero PyTorch, and zero external artifact downloads.
- **Tier 2 (Full Checkpoint & 20-Step GPU Parity Replay / Experimental `ck diloco` Research Slot):** Requires downloaded checkpoint bundles, `.tok16` dataset shards, live BitTorrent v2 (`BEP 52`) + HTTPS web mirror (`BEP 19`) locators, and a GPU for 150M 20-step continuation.

---

## Tier 1: Instant Cold-Clone Verification (< 30s, Zero External Downloads, Pure Python)

### 1. Clone and install lightweight Python verification dependencies

No GPU, PyTorch, or external weight download is required:

```bash
git clone https://github.com/BitcoinErrorLog/common-knowledge.git
cd common-knowledge
python3 -m venv .venv
. .venv/bin/activate
pip install pytest blake3 jsonschema "numpy>=1.26.0,<2.4"
```

### 2. Verify signed proof manifests via the `ck` CLI

Check any committed signed v1 manifest offline against its RFC 8032 Ed25519 signature, canonical storage path, and JCS BLAKE3 digest:

```bash
PYTHONPATH=python python3 -m ck_core.cli verify proofs/exp1-150m-wan/checkpoint_manifest.json
PYTHONPATH=python python3 -m ck_core.cli verify proofs/exp2-qwen3-coding-loop/release_record.json
```

### 3. Verify all signed proof packs and all 7/7 disconnect-drill receipts in one command

```bash
PYTHONPATH=python pytest -q tests/test_published_proof_manifests.py
```

This single command checks, with zero network access:

1. All 10 signed v1 public records across Experiment 1 (`proofs/exp1-150m-wan/`) and Experiment 2 (`proofs/exp2-qwen3-coding-loop/`) against the 13 Draft 2020-12 JSON Schemas in `schemas/v1/`, strict Ed25519 verification, and cross-record BLAKE3 pin chains.
2. Both CycloneDX 1.6 bills of materials, the Experiment 1 benchmark report (including the earlier four-GPU churn run vs. follow-up 24 GB cloud rerun separation, 20-step continuation trace, and tampered negative controls), and the Experiment 2 fail-closed release gate report.
3. All 7/7 signed disconnect-drill gate receipts (`proofs/track-c-credible-exit/bound_c01_receipt.json` through `bound_c07_receipt.json`), the full signed drill bundle (`track_c_bound_receipts.json`), the operator fork approval (`c06_observer_approval.json`), and all 24/24 signed verifier task receipts (`c07_task_receipts_canonical.json`).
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

### 4. Run the permissive license, zero-pickle, placeholder-locator, and SBOM audit

Common Knowledge enforces a three-tier permissive open-source license boundary across every code file, dataset, and published model artifact (permissive licenses only, zero copyleft contamination, zero pickle files, and no RFC 2606 placeholder domains on newly created manifests):

```bash
PYTHONPATH=python python3 ci/check_purity.py --repo-root . --static-only
PYTHONPATH=python python3 ci/check_purity.py --repo-root . --static-only \
  --validate-sbom proofs/exp1-150m-wan/cyclonedx-sbom.json
PYTHONPATH=python python3 ci/check_purity.py --repo-root . --static-only \
  --validate-sbom proofs/exp2-qwen3-coding-loop/sbom.cdx.json
PYTHONPATH=python python3 -m ck_core.cli spdx-check "Apache-2.0 OR MIT" --category third_party_code
```

### 5. Inspect model architecture and local hardware fit (offline, zero model download)

```bash
PYTHONPATH=python python3 -m ck_core.cli diloco arch-info
PYTHONPATH=python python3 -m ck_core.cli fit qwen3-4b-q4_0 --mode infer-gguf --ctx 4096
```

---

## Tier 2: Full Checkpoint & 20-Step GPU Parity Replay (and Experimental `ck diloco` Research Track)

`ck diloco` distributed WAN pretraining is an active experimental research track. Use the full `ck_core.cli parity verify` command below to independently replay a 150M checkpoint bundle on your own GPU and sign a `ReproductionAttestation`, or start an experimental worker against a known research coordinator. Controlled dense/sparse ablations and Byzantine-robust outer aggregation are next on the research roadmap before opening untrusted volunteer pretraining slots.

### Historical non-live mirror locators and proof publisher keys

`proofs/exp1-150m-wan/checkpoint_manifest.json` (and its sibling signed Experiment 1 records) retains its run-time `mirror.example.org` placeholder locator entry **solely to preserve its original Ed25519 signature** so Tier 1 offline verification (`ck_core.cli verify`) remains valid without mutating historical proofs. `mirror.example.org` is **not** a live HTTPS mirror. Likewise, `https://mirror-a.common-knowledge.pubky.org/...` inside `proofs/exp2-qwen3-coding-loop/*.json` is a non-live signature-preserving historical mirror URI (matching the Experiment 1 placeholder and the destroyed ephemeral Track C drill VM mirror noted in `README.md`).

The `pubky://` publisher keys embedded in committed `proofs/` records (such as Experiment 1 publisher `siqi6jbk...`, Experiment 2 publisher `gjzzzjsu...`, and the disconnect-drill signers) were likewise generated from ephemeral run-time Ed25519 seeds wiped on VM teardown. Their Ed25519 signatures and BLAKE3 digests verify completely offline via `ck verify` and `tests/test_published_proof_manifests.py`, and those historical proof keys are **not** hosted on live PKARR relays or live Pubky homeservers.

Newly created manifests reject RFC 2606 placeholder domains (`example.org`, `example.com`, `example.net`) by default in `ck_diloco`, `ck-p2p`, and `ci/check_purity.py`. When running live parity verification, supply real peer and mirror locations via `--bt-peer`, `--https-mirror-url` (alias `--https-url`), and `--checkpoint-dir` (alias `--bundle-dir`).

### Size-aware per-source transfer deadlines

`ck_core.cli parity verify` computes a size-aware per-source transfer deadline from the manifest's declared total bytes and a residential bandwidth floor (`--min-transfer-mbps`, default `10.0` Mbps = `1,250,000 B/s`, plus `15 s` startup grace, minimum `30 s`). For the `8.35 GB` (`8,348,884,166 B`) Experiment 1 checkpoint, the default deadline is `~6,694 s` (`~112 min`) instead of a short fixed timeout. Pass `--min-transfer-mbps <MBPS>` to tune the bandwidth floor or `--transfer-timeout-sec <SECONDS>` to set an exact per-source cap.

### Verify a checkpoint on your own GPU and sign a `ReproductionAttestation`

Both `--bt-peer` (live standard BEP 52 BitTorrent v2 TCP seeder) and `--https-mirror-url` (live BEP 19 HTTPS `Range`/`206`/`ETag` mirror, alias `--https-url`) are required for `locators_verified` to pass. Local directories alone never forge `reachable = true`:

```bash
python3 -c 'import os; p="verifier.seed"; fd=os.open(p, os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o600); os.write(fd, os.urandom(32).hex().encode()+b"\n"); os.close(fd)'
PYTHONPATH=python python3 -m ck_core.cli parity verify \
  --checkpoint-dir ./step-750-checkpoint \
  --manifest proofs/exp1-150m-wan/checkpoint_manifest.json \
  --project-record proofs/exp1-150m-wan/project_record.json \
  --experiment-record proofs/exp1-150m-wan/experiment_record.json \
  --reference-trace proofs/exp1-150m-wan/parity_reference_trace_751_770.json \
  --shard ./pool1-train.tok16 \
  --probe-shard ./pool2-probe.tok16 \
  --bt-peer <BT_SEEDER_HOST:51413> \
  --https-mirror-url <HTTPS_MIRROR_BASE_URL> \
  --min-transfer-mbps 10.0 \
  --steps 20 \
  --profile same_arch_deterministic \
  --signer-seed-file ./verifier.seed \
  --attestation-out ./my_reproduction_attestation.json
```

Useful flag aliases and overrides on `ck_core.cli parity verify`:

- `--bundle-dir <DIR>` is an alias for `--checkpoint-dir <DIR>`.
- `--https-url <URL>` is an alias for `--https-mirror-url <URL>`.
- `--transfer-timeout-sec <SECONDS>` overrides the size-aware deadline with an explicit per-source cap in seconds.

Publish `./my_reproduction_attestation.json` to your own Pubky homeserver (or attach it to a public mirror or pull request) so downstream users can check your independent key alongside the original publisher's key.

### Join an open `ck diloco` worker slot

Generate a fresh 32-byte Ed25519 signing seed (`0600` permissions) for your worker identity, share only the derived z32 public key with the run coordinator, and start the worker against the coordinator HTTPS endpoint and pinned TLS certificate hash:

```bash
python3 -c 'import os; p="worker.seed"; fd=os.open(p, os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o600); os.write(fd, os.urandom(32).hex().encode()+b"\n"); os.close(fd)'
PYTHONPATH=python python3 -m ck_core.cli diloco worker \
  --slot-index 0 \
  --worker-seed-file ./worker.seed \
  --coordinator-url <COORDINATOR_HTTPS_URL> \
  --coordinator-pubkey <COORDINATOR_Z32_PUBKEY> \
  --pinned-cert-sha256 <COORDINATOR_TLS_CERT_SHA256> \
  --shard ./pool1-train.tok16 \
  --dataset-manifest-blake3 <DATASET_MANIFEST_BLAKE3> \
  --use-torch \
  --rounds 6
```

Workers verify every coordinator outer model and canary commit-reveal before applying updates, and abort cleanly if a coordinator signature or reveal fails.

## Further Reading

- Signed benchmark reports and manifest indexes: [`docs/proofs/README.md`](proofs/README.md)
- Canonical Draft 2020-12 record schemas: [`schemas/v1/`](../schemas/v1/)
- Project architecture and specification index: [`docs/spec/README.md`](spec/README.md)
