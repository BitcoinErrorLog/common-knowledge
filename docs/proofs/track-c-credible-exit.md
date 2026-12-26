<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track C: 4-VM Credible-Exit Disconnect Drill (`C-01` through `C-07`)

**Pinned revision:** `4ed411de15a2d40f24ee3f0e294ec16e6978b2e8` (`Apache-2.0`)
**Drill run nonce:** `ba1ea201c1fc442691bd94be42c0e91cdd6024a2383271e3a2dbffb32cb52643`
**Live Drill Verdict:** **PASS (`7/7` gates `C-01` through `C-07`)** under strict `ck drill verify-receipts` (exit `0` with `--expected-nonce` and `--max-age-seconds 14400`, without `--allow-historical-replay`), `0`-error host-isolation verification on both severed hosts, and `24/24` verbatim closed-world `verify_sandbox_receipt` verification.
**Offline Git Verification Scope:** **All `7/7` Track C gate receipts (`bound_c01_receipt.json` through `bound_c07_receipt.json`), the full signed bundle (`track_c_bound_receipts.json`), the drill configuration (`clean-exit_drill_config.json`), the `C-06` `OperatorForkApproval` (`c06_observer_approval.json`), and all `24/24` `C-07` `SandboxReceipt` records (`c07_task_receipts_canonical.json`) are committed verbatim in git and verify offline via `ck drill verify-receipts`.** Note that standalone `bound_c01_receipt.json` is a compact summary view omitting the embedded `host_isolation_attestation` object (referenced by `host_isolation_attestation_blake3`) and is verified against the full signed `C-01` entry inside `track_c_bound_receipts.json`; observer host isolation in `C-06` is recorded as a declared nonzero attestation digest (`96cd87700a14bcef...`) in the offline bundle, while every bundled Ed25519 receipt, BLAKE3 digest, and all `24/24` `SandboxReceipt`s verify cryptographically offline.
**Infrastructure Teardown:** All four ephemeral drill VMs and the temporary drill SSH key were permanently destroyed on December 24, 2026 (`10:38:12 AM EST`), with `0` GPU instances running.

## 1. Four-VM Topology and Verified Signers

The formal Wave 3B Track C drill ran across four ephemeral cloud VMs (`community-a`, `community-b`, `observer`, `clean-exit`) over `3h 06m 49s` (`11,208.94 s`, December 24, 2026) under active kernel `nftables` egress severance and `dnsmasq` domain sinkholing, with zero upstream coordinator or Synonym homeserver bytes:

- **Community mirrors (`community-a`, `community-b`):** `BEP 42` `ck-dht-bootstrap`, open-registration `pubky-homeserver v0.20.0`, Nginx TLS + `BEP 19` mirror, `libtorrent 2.0.10` `BEP 52` seeders, and a standard `BEP 52` wire seeder.
- **Severed auditor (`observer`) and compute host (`clean-exit`, 8 vCPU / 30 GiB RAM):** Identical `118`-line pre- and post-drill `table inet ck_drill` egress rulesets blocking `46` IPv4 targets and `43` IPv6 probes (`100%` blocked on `output` and `forward`, `0` rule weakening), sinkholing `19` domains, keeping `allowed_https_v6` empty, and blocking ports `[53, 853, 80, 443, 3128, 8080, 1080]`.
- **Verified `z32` Ed25519 signers:**
  - Drill runner (`clean-exit`, ephemeral seed wiped after signing): `njjdq9gffwowsgbcp6bxr3gdhbfstfsqi594xf6rgznaugys81yo`
  - Authorized observer approval (`observer`): `ynnawciaef9txenu47ns1xjgqdnu5rpw7nsoo5ceakdhafd69cxy`
  - Observer isolation runner (`observer`, ephemeral seed wiped): `9qo4stfucegz6913h7txruki6p4ghcd14myfnqf9pmgpzzq98q9y`
  - `C-07` task sandbox verifier: `bwkgjka65d8mttkbq15zxj6dxr56wchw6pphu9ouxzim8o41d9jo`

## 2. Gate-by-Gate Verified Results (`C-01` through `C-07`)

| Gate | Bundled JCS `BLAKE3` (prefix) | In Git | Verified Outcome |
| --- | --- | :---: | --- |
| `C-01` | `8b8019f759fc21f3` | **Signed in git** | Pre/post identical `118`-line `nftables` severance on `clean-exit` and `observer`; `46` IPv4 and `43` IPv6 probes dropped; `19` domains sinkholed; `0` upstream bytes. |
| `C-02` | `a3f856bd47c380f0` | **Signed in git** | `packages/ck-indexer` crawled `4` upstream records; cold-start manifests verified; all `5` bundles resolved `2` community seeders in both hermetic and public `BEP 42` Mainline DHT (`synonym_relays_contacted = 0`). |
| `C-03` | `e47abc8be6a5d386` | **Signed in git** | Cold-cache retrieval of all `5` bundles (`10,049,167,413` bytes, `163` files) over both pure `BEP 52` (`269.04 s`) and pure `BEP 19` (`72.45 s`), `100%` byte-identical; corrupted piece rejected (`rc = 2`). |
| `C-04` | `f86af8b25d32dbc7` | **Signed in git** | `5/5` `BLAKE3` bundle Merkle roots verified (including the full `7.75 GB` / `7,752,447,095 B` `150M` checkpoint `ck-exp1-v1-step750` and the separate `834 KB` / `834,412 B` drill checkpoint `ck-exp1-c05-ckpt`); `0` banned extensions; `0` permissive-license SPDX violations; `3/3` CycloneDX 1.6 SBOM passes; staged `bundle-ck-exp1-v1` re-sign preserved Merkle root `5fe076721a3b1747...` with `spdx_ok = true`, `sbom_ok = true`. |
| `C-05` | `9add1ffea14dedf6` | **Signed in git** | **Two-part verification (explicitly separated):** (1) Full `7.75 GB` `150M` checkpoint (`ck-exp1-v1-step750`, recovered over P2P in `C-03`) passed 11-file integrity checks and executed an offline 8-thread CPU forward microbatch (`[4, 2049]`, `8,192` tokens, `forward_loss = 3.489664` in `12.93 s`); (2) automated 20-step offline CPU 4-slot `ck parity` (`same_arch_deterministic`) ran on the separate `834 KB` drill checkpoint (`ck-exp1-c05-ckpt`): `step1_rel = 8.94e-10`, `mean_rel = 1.35e-9`, `max_rel = 3.29e-9`, `max_abs = 1.06e-8`, `lr_rel_diff = 0.0`, off-by-one step shifts `0.224877` / `0.036253` (`>= 1e-2`), tampered-slot `hard_fail`. Full `150M` 20-step continuation ran in a separate GPU harness ([Experiment 1](experiment-1-150m-wan.md)). |
| `C-06` | `99e4ccfa29f66067` | **Signed in git (+approval)** | Zero-invite signup on community `pubky-homeserver v0.20.0`, direct `ck-dht` [PKARR](https://github.com/pubky/pkarr) publication and resolution (`synonym_relays_used = false`), automated offline CPU 20-step training fork (`s+20`, `step=8` to `step=28`) executed on the separate `834 KB` drill checkpoint (`ck-exp1-c05-ckpt`, parent Merkle `acec304cd21f23fb...`) and packed with `0.0` delta, `10`-record `observer` crawl (`0` rejected), Rust `CredibleExitFsm` (`WARNING`, `PAUSED`, `silent_fork_blocked`, `FORKED`, `sticky_forked_preserved`) + `ck-fsm` rollback rejected (`rc = 2`), and signed `OperatorForkApproval` committed in git. |
| `C-07` | `3ae830166b76d972` | **Signed in git (`+24` tasks)** | Air-gapped `unshare --net` (`ifaces = ["lo"]`) local `Qwen3-4B-Q4_0.gguf` + bundled BM25 inference and two-container Podman `--internal` / `--network=none` evaluation on all `20` `agent_skills_smoke_20` tasks (`ctx=4096`) plus `4` multi-context probes (`2048`, `8192`): **`10/20` passed (`ts = 8/10`, `rs = 2/10`) vs `9/20` published (`|delta| = 1 <= 1`, `19/20` exact task-level match)**, negative controls (`CK_VERDICT_KEY_FILE` env var and the verifier verdict mount guard) rejected `rc = 64`, and `24/24` verbatim signed `SandboxReceipt` records verified. |

### Checkpoint Scope Disclosure (`C-03` through `C-06`)

Because the severed `clean-exit` drill host was an 8-vCPU CPU-only VM (`30 GiB` RAM, no GPU), the drill deliberately separated large-artifact recovery and forward verification from automated offline CPU training continuation:

1. **Full `7.75 GB` (`150M`) P2P recovery and offline forward pass (`C-03`, `C-04`, `C-05`):** All `5` bundles (`10.05 GB` total), including the full `7.75 GB` (`7,752,447,095 B`) `150M` Stage 2 checkpoint (`ck-exp1-v1-step750`), were retrieved over pure `BEP 52` and pure `BEP 19`, Merkle-verified, and executed an offline CPU forward pass (`forward_loss = 3.489664` in `12.93 s`).
2. **Automated offline CPU 20-step parity and training fork (`C-05`, `C-06`):** Both the 20-step offline CPU parity check (`C-05`) and the automated 20-step offline CPU fork continuation (`C-06`, steps `8` to `28`) used the separate `834 KB` (`834,412 B`) drill checkpoint (`ck-exp1-c05-ckpt`).
3. **Full `150M` 20-step GPU continuation (separate GPU harness):** The full `150M` model's 20-step continuation replay (`steps 751..770`, `5.40e-6` mean relative loss delta in the post-fix rerun; `6.03e-6` max in Stage 2) ran in a separate GPU harness documented in [`docs/proofs/experiment-1-150m-wan.md`](experiment-1-150m-wan.md).

## 3. Live `4ed411de` Interoperability Findings (Fixed in PR #38)

Executing live against pinned `4ed411de` surfaced concrete runtime edge cases, all subsequently fixed on `main` in PR #38:

1. `crates/ck-dht`: strict `BEP 42` validation rejected static-ID public Mainline bootstrap routers on initial `find_node` referrals.
2. `crates/ck-p2p/scripts/ck_bt_worker.py`: `libtorrent 2.0.10` `--zero-upload` mode needed an ephemeral bind interface, non-starving protocol `Request` framing, and explicit `handle.resume()`.
3. `containers/ck-candidate/Containerfile`: JS shim checker needed relative entry normalization for `nanoid/non-secure/package.json`.
4. `crates/ck-core/src/validators.rs`: unified pack and fetch allowlists for `.jinja` chat templates (`config/qwen3-ck-v1-nothink.jinja`).
5. `crates/ck-p2p` and `python/ck_diloco/checkpoint.py`: stored CAS `verified.json` outside materialized checkpoint trees and handled read-only CAS hardlinks cleanly.
6. `python/ck_diloco/parity.py`: accepted pure `BEP 52` v2 `libtorrent 2.0.10` handshakes (`peer_hs[27] = 0x05`) alongside wire seeders.
7. `crates/ck-core/Cargo.toml`: enabled `serde_json` `float_roundtrip` to prevent 1-ULP RFC 8785 JCS drift on sub-`1e-8` parity floats.
8. `containers/ck-verifier/smoke-check.sh`: polled loopback `:15411` for HTTP `200` on the local testnet PKARR key before reporting healthy.
9. `config/prompt_templates.json` and `bin/ck_bm25_retrieve.py`: pinned `bm25_top_k = 8`, join separator, and exact BPE token budget enforcement; plus `python/ck_eval/drill.py` `verify_drill_receipts` hardening (`rehearsal_mode == false`, cross-gate attestation equality, and mandatory task-receipt verification).

## 4. Committed Verbatim Signed Artifacts (`7/7` Gates) and Offline Verification

All four ephemeral drill VMs were permanently destroyed after receipt capture (`10:38:12 AM EST`, Dec 24, 2026), and every file committed below contains zero private keys, zero secrets, and zero private RFC 1918 addresses (only public internet DNS snapshots, RFC 5737 documentation nets, and the destroyed ephemeral VM endpoints required by the Ed25519 signatures). All `7/7` gates are committed byte-verbatim under [`proofs/track-c-credible-exit/`](../../proofs/track-c-credible-exit/):

- [`track_c_bound_receipts.json`](../../proofs/track-c-credible-exit/track_c_bound_receipts.json) and [`clean-exit_drill_config.json`](../../proofs/track-c-credible-exit/clean-exit_drill_config.json) (complete signed 7-gate bundle embedding `C-01`'s `host_isolation_attestation` with `nftables` drop proofs and `step0_dns_snapshot`, plus top-level `bundle_signature`; observer host isolation in `C-06` is recorded as a declared nonzero attestation digest in the offline bundle while all bundled Ed25519 receipts, BLAKE3 hashes, and `24/24` `SandboxReceipt`s verify cryptographically offline)
- [`bound_c01_receipt.json`](../../proofs/track-c-credible-exit/bound_c01_receipt.json) through [`bound_c07_receipt.json`](../../proofs/track-c-credible-exit/bound_c07_receipt.json) (`bound_c01_receipt.json` is the compact summary view verified against the full signed `C-01` entry inside `track_c_bound_receipts.json`; `bound_c02_receipt.json` through `bound_c07_receipt.json` are full standalone runner-signed gate receipts matching the bundle byte-canonically)
- [`c06_observer_approval.json`](../../proofs/track-c-credible-exit/c06_observer_approval.json) (signed by observer `ynnawc...`)
- [`c07_task_receipts_canonical.json`](../../proofs/track-c-credible-exit/c07_task_receipts_canonical.json) (`24/24` closed-world `SandboxReceipt` objects signed by verifier `bwkgjk...`)

Verify all `7/7` committed Track C gates, the signed bundle, operator approval, `24/24` sandbox receipts, and tampered-signature negative checks offline:

```bash
PYTHONPATH=python python3 -m pytest tests/test_published_proof_manifests.py -vv
```

Or run the standalone drill verifier CLI directly (see [`docs/VERIFY.md`](../VERIFY.md)):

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
