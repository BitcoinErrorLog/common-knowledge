<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track C: 4-VM Credible-Exit Disconnect Drill (`C-01` through `C-07`)

**Pinned revision:** `4ed411de15a2d40f24ee3f0e294ec16e6978b2e8` (`Apache-2.0`)
**Drill run nonce:** `ba1ea201c1fc442691bd94be42c0e91cdd6024a2383271e3a2dbffb32cb52643`
**Live Drill Verdict:** **PASS (`7/7` gates `C-01` through `C-07`)** under strict `ck drill verify-receipts` (exit `0` with `--expected-nonce` and `--max-age-seconds 14400`, without `--allow-historical-replay`), `0`-error host-isolation verification on both severed hosts, and `24/24` verbatim closed-world `verify_sandbox_receipt` verification.
**Offline Git Verification Scope:** `3` zero-IP gate receipts (`C-03`, `C-04`, `C-07`), the `C-06` `OperatorForkApproval`, and `24/24` `C-07` `SandboxReceipt` records verify offline from git; the `4` IP-bearing gate receipts (`C-01`, `C-02`, `C-05`, `C-06` full) and host-isolation attestations are digest-pinned off-git by canonical JCS `BLAKE3` in [`track-c-manifest.json`](../../proofs/track-c-credible-exit/track-c-manifest.json).
**Infrastructure Teardown:** All four ephemeral drill VMs and the temporary drill SSH key were destroyed on December 24, 2026 (`10:38:12 AM EST`), with `0` GPU instances running.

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
| `C-01` | `8b8019f759fc21f3` | Digest-pinned | Pre/post identical `118`-line `nftables` severance on `clean-exit` and `observer`; `46` IPv4 and `43` IPv6 probes dropped; `19` domains sinkholed; `0` upstream bytes. |
| `C-02` | `a3f856bd47c380f0` | Digest-pinned | `packages/ck-indexer` crawled `4` upstream records; cold-start manifests verified; all `5` bundles resolved `2` community seeders in both hermetic and public `BEP 42` Mainline DHT (`synonym_relays_contacted = 0`). |
| `C-03` | `e47abc8be6a5d386` | **Signed in git** | Cold-cache retrieval of all `5` bundles (`10,049,167,413` bytes, `163` files) over both pure `BEP 52` (`269.04 s`) and pure `BEP 19` (`72.45 s`), `100%` byte-identical; corrupted piece rejected (`rc = 2`). |
| `C-04` | `f86af8b25d32dbc7` | **Signed in git** | `5/5` `BLAKE3` bundle Merkle roots verified; `0` banned extensions; `0` `OL9` SPDX violations; `3/3` CycloneDX 1.6 SBOM passes; Fortification 1 staged `bundle-ck-exp1-v1` re-sign preserved Merkle root `5fe076721a3b1747...` with `spdx_ok = true`, `sbom_ok = true`. |
| `C-05` | `9add1ffea14dedf6` | Digest-pinned | Live 20-step 4-slot `ck parity` (`same_arch_deterministic`): `step1_rel = 8.94e-10`, `mean_rel = 1.35e-9`, `max_rel = 3.29e-9`, `max_abs = 1.06e-8`, `lr_rel_diff = 0.0`, `A-V4-NEG` shifts `0.224877` / `0.036253` (`>= 1e-2`), tampered-slot `hard_fail`; live 150M `step_000000000750` CPU forward microbatch (`[4, 2049]`, `8,192` tokens) loss `3.489664` (`12.93 s`). |
| `C-06` | `99e4ccfa29f66067` | **Approval signed in git** | Zero-invite signup on community `pubky-homeserver v0.20.0`, direct `ck-dht` [PKARR](https://github.com/pubky/pkarr) publication and resolution (`synonym_relays_used = false`), `s+20` (`step=28`) 4-slot fork checkpoint packed (`0.0` delta), `10`-record `observer` crawl (`0` rejected), Rust `CredibleExitFsm` (`WARNING`, `PAUSED`, `silent_fork_blocked`, `FORKED`, `sticky_forked_preserved`) + `ck-fsm` rollback rejected (`rc = 2`), and signed `OperatorForkApproval` committed in git. |
| `C-07` | `3ae830166b76d972` | **Signed in git (`+24` tasks)** | Air-gapped `unshare --net` (`ifaces = ["lo"]`) local `Qwen3-4B-Q4_0.gguf` + bundled BM25 inference and two-container Podman `--internal` / `--network=none` evaluation on all `20` `agent_skills_smoke_20` tasks (`ctx=4096`) plus `4` multi-context probes (`2048`, `8192`): **`10/20` passed (`ts = 8/10`, `rs = 2/10`) vs `9/20` published (`|delta| = 1 <= 1`, `19/20` exact task-level match)**, negative controls (`CK_VERDICT_KEY_FILE` env var and the verifier verdict mount guard) rejected `rc = 64`, and `24/24` verbatim signed `SandboxReceipt` records verified. |

## 3. Live `4ed411de` Interoperability Findings (Queued for `fix/track-c-live-interop`)

Executing live against pinned `4ed411de` surfaced concrete runtime edge cases tracked candidly for follow-up hardening:

1. `crates/ck-dht`: strict `BEP 42` validation rejects static-ID public Mainline bootstrap routers on initial `find_node` referrals.
2. `crates/ck-p2p/scripts/ck_bt_worker.py`: `libtorrent 2.0.10` `--zero-upload` mode needs an ephemeral bind interface, non-starving protocol `Request` framing, and explicit `handle.resume()`.
3. `containers/ck-candidate/Containerfile`: JS shim checker needs relative entry normalization for `nanoid/non-secure/package.json`.
4. `crates/ck-core/src/validators.rs`: unify pack and fetch allowlists for `.jinja` chat templates (`config/qwen3-ck-v1-nothink.jinja`).
5. `crates/ck-p2p` and `python/ck_diloco/checkpoint.py`: store CAS `verified.json` outside materialized checkpoint trees and handle read-only CAS hardlinks cleanly.
6. `python/ck_diloco/parity.py`: accept pure `BEP 52` v2 `libtorrent 2.0.10` handshakes (`peer_hs[27] = 0x05`) alongside wire seeders.
7. `crates/ck-core/Cargo.toml`: enable `serde_json` `float_roundtrip` to prevent 1-ULP RFC 8785 JCS drift on sub-`1e-8` parity floats.
8. `containers/ck-verifier/smoke-check.sh`: poll loopback `:15411` for HTTP `200` on the local testnet PKARR key before reporting healthy.
9. `config/prompt_templates.json` and `bin/ck_bm25_retrieve.py`: pin `bm25_top_k = 8`, join separator, and exact BPE token budget enforcement; plus `python/ck_eval/drill.py` `verify_drill_receipts` hardening (`rehearsal_mode == false`, cross-gate attestation equality, and mandatory task-receipt verification).

## 4. Committed Zero-IP Signed Artifacts and Offline Verification

Host-isolation attestations and full `C-01`, `C-02`, `C-05`, and `C-06` receipts embed ephemeral VM IPv4 addresses, so they remain off-git with their canonical JCS `BLAKE3` digests pinned in [`proofs/track-c-credible-exit/track-c-manifest.json`](../../proofs/track-c-credible-exit/track-c-manifest.json). All zero-IP signed artifacts are committed byte-verbatim under [`proofs/track-c-credible-exit/`](../../proofs/track-c-credible-exit/):

- [`bound_c03_receipt.json`](../../proofs/track-c-credible-exit/bound_c03_receipt.json), [`bound_c04_receipt.json`](../../proofs/track-c-credible-exit/bound_c04_receipt.json), [`bound_c07_receipt.json`](../../proofs/track-c-credible-exit/bound_c07_receipt.json) (signed by wiped ephemeral runner `njjdq9...`; `bound_c07_receipt.json` is preserved byte-verbatim to keep its Ed25519 signature valid, including the container-internal mount-guard stderr string and finding note)
- [`c06_observer_approval.json`](../../proofs/track-c-credible-exit/c06_observer_approval.json) (signed by observer `ynnawc...`)
- [`c07_task_receipts_canonical.json`](../../proofs/track-c-credible-exit/c07_task_receipts_canonical.json) (`24/24` closed-world `SandboxReceipt` objects signed by verifier `bwkgjk...`)

Verify all committed Track C signatures (`3` gate receipts, `1` operator approval, `24` sandbox receipts), pinned manifest digests, and tampered-signature negative checks offline:

```bash
PYTHONPATH=python python3 -m pytest tests/test_published_proof_manifests.py -vv
```
