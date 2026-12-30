<!-- SPDX-License-Identifier: Apache-2.0 -->

# Common Knowledge Phase 0: Experiment Harnesses and Credible-Exit Launch Gate Specification

- **Project:** Common Knowledge (`BitcoinErrorLog/common-knowledge`, `Apache-2.0`; renamed from Mixup per [`OL2`](../decisions.md))
- **Pubky Namespace:** `/pub/common-knowledge/v1/` (public manifests) and `/priv/common-knowledge/v1/` (client-side encrypted node policies)
- **Unified CLI:** `ck` (`ck fit`, `ck p2p`, `ck seed`, `ck lora`, `ck diloco`, `ck parity`, `ck eval-sandbox`, `ck scrub`, `ck merge`, `ck serve`, `ck drill`, `ck fsm`)
- **Governing Context:** [`docs/decisions.md`](../decisions.md) (`OL0` through `OL15`), [`docs/project-context.md`](../project-context.md), [`docs/spec/common-knowledge-v1.md`](common-knowledge-v1.md), [`docs/spec/pubky-pkarr-architecture-grounding.md`](pubky-pkarr-architecture-grounding.md), [`docs/spec/common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md), [`plans/common-knowledge-phase-0.plan.md`](../../plans/common-knowledge-phase-0.plan.md)
- **Portability Note:** Exported from the Common Knowledge Phase 0 design archive with all internal cross-links rewritten to verified repository-relative paths.
- **Scope:** Authoritative engineering specification for Track A (Experiment 1: 150M consumer-GPU distributed pretraining), Track B (Experiment 2: `Qwen3 4B` `Q4_0` collective coding loop on `pubky/agent-skills`), and Track C (Credible-Exit disconnect drill launch gate).

---

## 1. Universal Open-Source Purity, Three-Ring License Boundary, and Cross-Spec Contract

Per [`OL0`](../decisions.md), [`OL1`](../decisions.md), [`OL4`](../decisions.md), and [`OL9`](../decisions.md), every component across Tracks A, B, and C enforces a strict **three-ring open-source license and packaging boundary** plus zero-`pickle` safety:

1. **Ring 1 (First-Party Common Knowledge Core in `BitcoinErrorLog/common-knowledge`):** 100% `Apache-2.0` (`SPDX-License-Identifier: Apache-2.0`) across all Common Knowledge Rust, Python, and TypeScript code, JSON Schemas, specs, CLIs (`ck`), and Common Knowledge-produced model weights and LoRA adapters, with zero vendored non-`Apache-2.0` source inside core packages.
2. **Ring 2 (Consumed Permissive Open Dependencies and Open Datasets):** Machine-enforced per-category SPDX allowlists derived from one canonical versioned registry and verified via lockfiles, CycloneDX 1.6 SBOMs, `THIRD_PARTY_NOTICES`, and per-document `ATTRIBUTIONS.jsonl` sidecars:
   - **`third_party_code_spdx`:** `Apache-2.0`, `MIT`, `MIT-0`, `BSD-1-Clause`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`, `CC0-1.0`, `Unlicense`. (Never apply a wildcard `BSL-*` ban that accidentally blocks Boost `BSL-1.0`; deny Business Source licenses explicitly via `BUSL-*`.)
   - **`dataset_and_base_weights_spdx`:** `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`.
   - **`public_domain_provenance` enum (separate from SPDX license strings; never emit non-SPDX `"Public-Domain"`):** `us_gov_work`, `copyright_expired`, `cc0_dedication`, `pdm_1_0`.
   - **Hard-Rejected Across All Rings:** All `MPL-2.0` packages (including `tqdm` and `certifi`; replace with `Apache-2.0`/`MIT` progress bars and system/OpenSSL CA trust stores), Intel MKL ISSL proprietary math libraries, copyleft (`GPL-*`, `LGPL-*`, `AGPL-*`, `SSPL-*`, `EPL-*`, `CDDL-*`), Business Source (`BUSL-*`), non-commercial/share-alike/no-derivatives datasets (`CC-BY-NC-*` including Tether Genesis, `CC-BY-SA-*`, `CC-BY-ND-*`, `ODbL-*`, `GFDL-*`), proprietary binaries (including `QV.AC`), and `torch.load` / `pickle` fallbacks.
3. **Ring 3 (Out-of-Tree Optional Hardware Acceleration Boundary, `common-knowledge-accel-*`):** Default `BitcoinErrorLog/common-knowledge` lockfiles, containers, and Credible-Exit bundles remain 100% pure permissive open source (CPU, Metal, Vulkan, open `llama.cpp`, open PyTorch CPU/ROCm/Vulkan paths) with zero `nvidia-*` CUDA/NVML wheels or proprietary blobs. Any optional host vendor GPU driver or accelerator bridge lives behind a dynamic runtime plugin / separate `common-knowledge-accel-*` helper package outside `BitcoinErrorLog/common-knowledge`.
4. **Zero Python `pickle`, Zero Unsafe Deserialization, Zero Tether/QVAC Outreach (`OL1`, `OL5`):** All weights, optimizer states, SparseLoCo error-feedback residuals, and LoRA adapters use structurally validated `safetensors`, `GGUF`, `.tok16`, and JSON/JSONL manifests with pinned `SHA-256` and `BLAKE3` digests. Bulk distribution standardizes exclusively on **BitTorrent v2 (`BEP 52`) over the Mainline DHT (`BEP 5`, shared with Pubky/`pkarr`)** plus mandatory interchangeable **HTTPS `Range` / `BEP 19` WebSeed mirrors**, excluding Holepunch/Hypercore (`hyperswarm`, `hyperblobs`, `hyperdrive`, `corestore`) per [`OL5`](../decisions.md) and [`docs/spec/common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md).

### 1.1 Cross-Spec Protocol Alignment Contract (Normative for Tracks A, B, and C)

Every artifact, manifest, path, signature, and verification gate in this specification conforms verbatim to the single harmonized Common Knowledge v1 contract shared with [`docs/spec/common-knowledge-v1.md`](common-knowledge-v1.md) and [`docs/spec/common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md):

- **Canonical Signature Envelope (Single Scheme):** Embedded-signature RFC 8785 JCS JSON record (`signature` object inside each `/pub/common-knowledge/v1/` JSON document) using **strict RFC 8032 Ed25519** (`verify_strict`, rejecting non-canonical `S` and small-order points) over the exact preimage `b"common-knowledge-record-v1\x00" || utf8(canonical_storage_path) || b"\x00" || utf8(jcs_without_signature)`. Any non-JCS or length-prefixed carrying envelope is forbidden across all harnesses and Track C drills.
- **All 8 Canonical Public Records (`common-knowledge.*.v1`):** `ProjectRecord` (`common-knowledge.project.v1`), `ExperimentRecord` (`common-knowledge.experiment.v1`), `DatasetManifest` (`common-knowledge.dataset.v1`, stored at `/pub/common-knowledge/v1/datasets/{projectSlug}/{datasetId}.json` with curator-bound bulk URN `urn:common-knowledge:dataset:{author_pubkey}/{project_slug}/{dataset_id}`, optional `selection_provenance`, and optional bulk `"selection_report"` role carrying `selection_report.jsonl` per [`OL11`](../decisions.md)), `ContributionRecord` (`common-knowledge.contribution.v1`), `CheckpointManifest` (`common-knowledge.checkpoint.v1`), `ReproductionAttestation` (`common-knowledge.attestation.v1`, sharded by UTC `dayBucket = dYYYYMMDD` at `/pub/common-knowledge/v1/attestations/{projectSlug}/{dayBucket}/{timestampId}.json`), `ReleaseRecord` (`common-knowledge.release.v1`, supporting optional quantized-copy parent lineage fields `parent_release_uri`, `parent_release_blake3`, and `parent_artifact_sha256` per [`OL11`](../decisions.md)), and `ForkRecord` (`common-knowledge.fork.v1`, retiring informal aliases `ProjectManifest`, `RunSpec`, and `ForkDeclaration`). `ContributionRecord` and `CheckpointManifest` collections shard into 12-digit zero-padded step buckets `s{step // 500 * 500:012d}` (for example, `s000000000500`, preventing 9-digit rollover past step `999,999,500`).
- **Zero-RCE Discovery-Only Tag and Untrusted Accelerator Boundary (`OL11`, `OL13`):** Social tags under `/pub/social/v1/tags/` (`pubky-social-specs` `v1.0.0`, never legacy `pubky-app-specs`) and any optional `pubky-nexus` or Nexus Scout lookup act strictly as untrusted read-only discovery hints; they NEVER authorize code execution, NEVER bypass `code_pin.container_digest_sha256` or `ck-verifier`, and NEVER trigger a Credible-Exit hard violation. Every fetched record is locally verified via strict RFC 8032 Ed25519 signatures and `OL9` SPDX gates with `@synonymdev/pubky-indexer` (`CommonKnowledgeDomain`) fallback.
- **Unified Bundle and Dataset Digests:** Every multi-file bundle uses **`bundle_merkle_blake3`** (computed over sorted UTF-8 `{relative_path}\t{byte_length}\t{sha256}\t{blake3}\n` lines) and every training/checkpoint record references **`dataset_manifest_blake3`** exclusively. Per-file `BEP 52` `pieces_root` entries live on each non-empty file in `files[]`/`artifacts[]` alongside an optional authenticated `.torrent` metainfo URI (`torrent_manifest_uri` + `torrent_metainfo_sha256`).
- **Safe Artifact Formats Only:** Experiment 1 pre-tokenized shards use the structurally validated **`.tok16`** (`uint16_le`) format (all `.bin` files remain banned). Training and evaluation source code distributes as an **unpacked canonical UTF-8 source-tree FileSet** with checkpoint role `source_file` (all `.tar`/`.gz`/`.zip` code archives remain banned). Every release and checkpoint bundle includes `LICENSE` (`license_text`), `NOTICE` and `ATTRIBUTIONS.jsonl` (`attribution_notice`), and a CycloneDX 1.6 SBOM (`sbom_cyclonedx`).
- **Homeserver Quotas, Mirror Requirement, and SDK Baseline:** Operational limits enforce Common Knowledge manifest ceilings (`64 KiB` for `ProjectRecord`, `ExperimentRecord`, `ContributionRecord`, `ReproductionAttestation`, and `ForkRecord`; `512 KiB` for `DatasetManifest`, `CheckpointManifest`, and `ReleaseRecord`) and 20 MB Homegate / 1 GiB Passport storage budgets (removing stale `~100 MiB` PUT cap claims, since `pubky-homeserver` `v0.20.0` streams `Body` past Axum `DefaultBodyLimit`). Both a BitTorrent v2 (`btih-v2`) locator AND at least one **mandatory independent HTTPS `BEP 19` mirror** are required in every checkpoint/release manifest and in Track C. The canonical Pubky baseline is **`0.20.0`** (`pubky-homeserver` `v0.20.0`, `@synonymdev/pubky` `0.20.x`, `@synonymdev/pubky-indexer` `0.3.0` implementing `CommonKnowledgeDomain`, `pubky-social-specs` `1.0.0`, `paykit-rs` `0.2.0-rc1` with draft `routed-fill-v1` excluded from normative conformance), with `0.18` retained only as an optional legacy compatibility lane.

### 1.2 Verified Upstream Dependency Audit Table

Every candidate framework and library inspected for Phase 0 was checked directly against its repository `LICENSE`, `pyproject.toml`, `Cargo.toml`, or `package.json`:

| Candidate Component | Verified SPDX License | Phase 0 Disposition (`OL9` Ring) | Audit Findings and Required Action |
| --- | --- | --- | --- |
| `jdinalt/forgather` 1.3.0 | `MIT` (top-level); **transitive `LGPL-2.1-or-later`** | **EXCLUDED** | Top-level repo is `MIT`, but `pyproject.toml` has no optional extras and hard-pins `zeroconf ~= 0.154.0` (`LGPL-2.1-or-later`, copyleft), `cut-cross-entropy` (custom Apple source license), `anthropic ~= 2.16.0` (banned vendor SDK), and exact `transformers == 5.24.1`. Do not install `forgather`. Reimplement clean-room `Apache-2.0` DiLoCo staging (`safetensors` wire codec, `min_workers` quorum, row-range dispatch) in Ring 1 `BitcoinErrorLog/common-knowledge`. |
| `arcee-ai/mergekit` | `LGPL-3.0-only` | **EXCLUDED** | Copyleft `LGPL-3.0-only` violates `OL0`/`OL4`/`OL9`. Implement clean-room Ring 1 `Apache-2.0` full-delta `B @ A` TIES-DARE merging over PyTorch + `safetensors` (`ck merge`). |
| `torf` / `mktorrent` (BitTorrent tools) | `GPL-3.0-or-later` / `GPL-2.0-or-later` | **EXCLUDED** | Strong copyleft violates `OL0`/`OL4`/`OL9`. Use `arvidn/libtorrent` (`BSD-3-Clause`), `pubky/mainline` (`MIT`), and Ring 1 `Apache-2.0` `ck-p2p/bep52` deterministic `.torrent` tooling. |
| `Vxtzq/CrowdGPT` | `GPL-3.0` | **EXCLUDED** | Strong copyleft and centralized coordinator; do not import or copy code. |
| `tqdm` / `certifi` / Intel MKL ISSL / `nvidia-*` CUDA & NVML wheels | `MPL-2.0` / proprietary ISSL / proprietary NVIDIA EULA | **EXCLUDED from Ring 1 & Ring 2 (`OL9`)** | Strip `MPL-2.0` packages (`tqdm`, `certifi`) and Intel MKL ISSL from all lockfiles; isolate any optional host vendor GPU driver/bridge strictly in Ring 3 (`common-knowledge-accel-*`) outside `BitcoinErrorLog/common-knowledge`, containers, and Credible-Exit bundles. |
| Holepunch / Hypercore (`hyperswarm`, `hyperblobs`, `hyperdrive`, `corestore`) | `MIT` / `Apache-2.0` | **EXCLUDED from default stack (`OL5`)** | Permissively licensed, but Track 1's objective comparison (`docs/spec/common-knowledge-runtime-p2p.md`, Section 3.1) shows it loses to BitTorrent v2 over Mainline DHT on 2x Corestore disk amplification (vs 1.0x steady-state in-place POSIX mmap seeding), redundant second DHT vs Pubky's Mainline DHT, and 12+ native JS/C++ bindings lacking mature Rust/Python clients. Do not include unless a future benchmark proves a concrete advantage over BitTorrent v2. |
| `ikatson/rqbit` (`librqbit`) | `Apache-2.0` | **DEFERRED behind driver interface** | Clean `Apache-2.0` Rust client, but Track 1 verified it currently lacks the full `BEP 52` wire protocol (`HashRequest`/`Hashes`/`HashReject`). Use `arvidn/libtorrent` (`BSD-3-Clause`) for Phase 0 and keep `rqbit` behind `BitTorrentV2Driver` for future pure-Rust evaluation. |
| `learning-at-home/hivemind` 1.1.12 | `MIT` | **BOUNDED CONTROL ONLY (`OL3`, Ring 2)** | Uses `MSGPackSerializer` (fixed legacy `pickle` RCE in issue `#155`), but volunteer maintainer team dissolved (`#678`, Dec 3, 2026), `setup.py` ships `p2pd` only for Linux/macOS (zero Windows support), and PyTorch 2.7+ requires compatibility verification. Run strictly under bounded bake-off kill gates. |
| `meta-pytorch/torchft` 0.3.1 | `BSD-3-Clause` | **ALLOWED (Ring 2, Linux LAN helper only with transport swap)** | Clean `BSD-3-Clause` (Python + Rust `torchft_lighthouse`). Source caveats: macOS tests skipped as unreliable (`diloco_regression_test.py`), no NAT traversal for residential WAN peers, no SparseLoCo 2-bit codec, and default `HTTPTransport` calls `_streaming_load` (`torch.load` pickle wire format). If used on Linux operator nodes, disable `HTTPTransport` and plug Common Knowledge's Ring 1 `Apache-2.0` `SafetensorsHTTPTransport(CheckpointTransport)`. Primary cross-WAN runner is Common Knowledge's Ring 1 `Apache-2.0` PyTorch DiLoCo + SparseLoCo engine (`ck diloco`). |
| `allenai/olmicro` | `Apache-2.0` | **APPROVED REFERENCE (Ring 2)** | Gold-standard reproducibility pattern (`V1` through `V7` parity checks, ordered dataset fingerprinting, GPU-count-invariant strided batching, `~1e-4` step-parity resume tests). Common Knowledge adopts the verification methodology in a lean zero-`pickle` Ring 1 runner (`ck parity`) on Common Pile v0.1. |
| `templar-labs/SparseLoCo` and `templar-labs/templar` | `MIT` | **APPROVED REFERENCE (Ring 2)** | Clean `MIT` reference for chunked `64 x 64` Top-k sparsification, 2-bit statistical centroid quantization, OuterEF (`beta = 0.95`), median-norm clipping, and `LossScore` math. Common Knowledge implements a Ring 1 `Apache-2.0` codec with explicit 1D-tensor bypass, zero token/Bittensor dependencies, and `safetensors` staging. |
| `pytorch` / `numpy` / `arvidn/libtorrent` | `BSD-3-Clause` (Boost deps `BSL-1.0`) | **APPROVED (Ring 2)** | Core tensor runtime (CPU/open backends in Ring 2; optional vendor GPU bridges isolated in Ring 3 `common-knowledge-accel-*`) and primary BitTorrent v2 (`BEP 52`) + `BEP 19` WebSeed engine. Configure `libtorrent` with `enable_dht = false` so `crates/ck-dht` is the single Mainline DHT owner and injects discovered peers (`connect_peer`) while announcing `libtorrent`'s explicit external listen port. |
| `safetensors` / `tokenizers` / `pyarrow` / `peft` / `transformers` / `datasets` | `Apache-2.0` | **APPROVED (Ring 2)** | Safe tensor serialization, BPE tokenizer training, parquet reading, and optional PyTorch QLoRA backend (with `MPL-2.0` optional/transitive packages like `tqdm` and `certifi` stripped or substituted). |
| `bitsandbytes` / `einops` / `pydantic` / `pubky/mainline` / `pubky/pkarr` | `MIT` | **APPROVED (Ring 2)** | Optional QLoRA 4-bit operator path, tensor reshaping, schema validation, and single-DHT Mainline (`BEP 5`/`BEP 42`/`BEP 44`) + PKARR (`SignedPacket::from_relay_payload`) resolution. Separate `serve_dht`, `announce_peer`, and `publish_pkarr` flags explicitly. |
| `blake3` (Python / Rust) | `CC0-1.0 OR Apache-2.0` | **APPROVED (Ring 2)** | Fast cryptographic content hashing matching Pubky homeserver ETags, `bundle_merkle_blake3`, and `dataset_manifest_blake3`. |
| `ggml-org/llama.cpp` | `MIT` | **APPROVED (Ring 2, Primary Track B/C runtime)** | Offline `Q4_0` GGUF inference (`llama-cli`, `llama-server`), base weight conversion (`convert_hf_to_gguf.py` on verified `safetensors`), quantization (`llama-quantize --pure`), and adapter merging (`llama-export-lora`). Upstream `convert_lora_to_gguf.py` is **banned** (uses `torch.load` fallback); all LoRA-to-GGUF exports run exclusively through Ring 1 `Apache-2.0` `ck lora export-gguf` (`packages/ck-lora/src/ck_lora/convert.py`). |
| `tetherto/qvac-fabric` | `MIT` | **APPROVED (Ring 2, Optional GGUF LoRA trainer)** | Permissive `MIT` fork of `llama.cpp` providing `llama-finetune-lora` with native `qwen3` `Q4_0` (`general.file_type = 2`) SFT (`--assistant-loss-only`, `--lora-seed`, `--train-flash-attn`, PR `#337` `-sm tensor`, GGUF checkpoints). Compiled locally from open C++ source with zero `QV.AC` binaries or Tether cloud services. |
| `pubky/agent-skills`, `pubky/pubky-homeserver`, `pubky/pubky-social-specs`, `pubky/pubky-indexer`, `pubky/paykit-rs`, `pubky/pubky-marketplace` | `MIT` | **APPROVED (Ring 2)** | Verified `MIT` across all six repositories; consumed strictly read-only at the pinned `0.20.0` baseline for Experiment 2 tasks and Track C discovery. |

---

## 2. Track A: Experiment 1 Harness Specification (150M Consumer-GPU Distributed Pretraining)

Experiment 1 validates that Common Knowledge can pretrain a competitive 150M-parameter dense language model across heterogeneous consumer GPUs over residential broadband uplinks using 100% permissive open data, zero `pickle` files, resilient mid-run peer churn recovery, and outside-machine checkpoint resumption with near-exact loss continuity.

### 2.1 Exact 150M Dense Transformer Architecture

Every 2D weight matrix dimension is an exact multiple of `64` so SparseLoCo's `64 x 64` (`4,096`-element) block partition tiles all `127` 2D parameter tensors into exactly `36,384` blocks with zero padding or remainder chunks. The `73` 1D norm tensors (`30,720` parameters) follow the explicit uncompressed 1D-bypass rule in Section 2.4.

| Hyperparameter | Value | Notes |
| --- | --- | --- |
| Model family | Dense decoder-only Transformer with shared per-head QK-Norm (`CKLlamaQKNormForCausalLM`) | Standalone Ring 1 `Apache-2.0` PyTorch module. Because standard Hugging Face `LlamaForCausalLM` does not natively store QK-Norm weights (`q_norm`, `k_norm`), Common Knowledge publishes an explicit `CKLlamaQKNorm` `safetensors` schema mapping plus a verified round-trip converter to `llama.cpp` GGUF (`qwen3`-compatible QK-Norm tensor names). |
| Vocabulary size (`V`) | `32,768` (`512 * 64`) | Tied input embedding (`model.embed_tokens.weight`) and `lm_head` weights |
| Hidden dimension (`d_model`) | `768` (`12 * 64`) | Tied embedding table: `25,165,824` params (`16.88%` of total) |
| Transformer layers (`L`) | `18` | `6,882,944` params per layer (`123,892,992` across 18 layers) plus `768` final RMSNorm (`model.norm.weight`) |
| Attention layout | Grouped-Query Attention (GQA), `12` Q heads, `4` KV heads (`head_dim = 64`) | `q_proj`: `[768, 768]`, `k_proj`/`v_proj`: `[256, 768]`, `o_proj`: `[768, 768]` |
| Feed-forward network | SwiGLU (`gate_proj`, `up_proj`, `down_proj`), `ffn_dim = 2,304` (`36 * 64`, `3.0 * d_model`) | No bias terms on any linear projection |
| Normalization | Pre-layer RMSNorm (`eps = 1e-6`, no bias, shape `[768]`) + shared per-head QK-Norm (`q_norm`, `k_norm`, shape `[64]` shared across heads per layer, applied before RoPE) + final RMSNorm (`model.norm.weight`, shape `[768]`) | Stabilizes distributed outer updates and high learning rates across `H = 500` |
| Positional encoding | Rotary Positional Embeddings (RoPE), `base = 500,000.0` | Applied immediately after QK-Norm |
| Sequence length (`S`) | `2,048` tokens | Packed document sequences separated by `<|endoftext|>` with document-level block-diagonal causal attention mask |
| Dropout | `0.0` (attention, residual, embedding) | Eliminates per-rank stochastic RNG divergence during resume parity checks (`A-V6`) |
| Exact parameter count | **`149,059,584` total** (`123,893,760` non-embedding; `25,165,824` embedding) | Pinned verbatim in `ExperimentRecord`; dense BF16 payload `298,119,168 B` (`298.12 MB`); FP32 master weights `596,238,336 B` (`596.24 MB`) |
| Precision | Compute and gradients in `bfloat16` (mixed precision with `float32` master weights, `float32` RMSNorm, `float32` chunked cross-entropy logits, `float32` AdamW moments, and `float32` outer/EF buffers) | Unified `bfloat16` gradient dtype matches `ck fit` ([`docs/spec/common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md), Section 4.4). Optional `float16` fallback with dynamic loss scaling only for pre-Ampere GPUs lacking native BF16 (flagged in hardware telemetry and excluded from same-architecture `1e-4` parity gates). |
| Z-loss regularization | `1e-5` (exact reduction specified in Section 2.4) | Prevents logit drift under infrequent outer synchronization |
| Initialization | Truncated normal `std = 0.02`, residual output projections (`o_proj`, `down_proj`) scaled by `1 / sqrt(2 * L) = 0.00333333...`; deterministic CPU generator seeded with `model_init_seed = 0`, broadcast via genesis `step_000000000000` `safetensors` checkpoint | Initializing on CPU before distributing step 0 eliminates GPU SM-count CUDA RNG drift (`allenai/olmicro` `V2`) |

#### Exact Tensor-by-Tensor Parameter Inventory (`200` Tensors, `149,059,584` Parameters)

| Tensor Group | Count | Exact Shape | Parameters per Tensor | Group Subtotal | SparseLoCo Codec Class |
| --- | :---: | --- | ---: | ---: | --- |
| `model.embed_tokens.weight` (tied) | `1` | `[32768, 768]` | `25,165,824` | `25,165,824` | 2D (`6,144` blocks of `64 x 64`) |
| `layers.{0..17}.self_attn.{q,o}_proj.weight` | `36` | `[768, 768]` | `589,824` | `21,233,664` | 2D (`5,184` blocks of `64 x 64`) |
| `layers.{0..17}.self_attn.{k,v}_proj.weight` | `36` | `[256, 768]` | `196,608` | `7,077,888` | 2D (`1,728` blocks of `64 x 64`) |
| `layers.{0..17}.mlp.{gate,up}_proj.weight` | `36` | `[2304, 768]` | `1,769,472` | `63,700,992` | 2D (`15,552` blocks of `64 x 64`) |
| `layers.{0..17}.mlp.down_proj.weight` | `18` | `[768, 2304]` | `1,769,472` | `31,850,496` | 2D (`7,776` blocks of `64 x 64`) |
| `layers.{0..17}.{input,post_attention}_layernorm.weight` | `36` | `[768]` | `768` | `27,648` | 1D uncompressed BF16 (EF bypassed) |
| `layers.{0..17}.self_attn.{q,k}_norm.weight` | `36` | `[64]` | `64` | `2,304` | 1D uncompressed BF16 (EF bypassed) |
| `model.norm.weight` (final RMSNorm) | `1` | `[768]` | `768` | `768` | 1D uncompressed BF16 (EF bypassed) |
| **Total** | **`200`** (`127` 2D + `73` 1D) | Exact sum | Verified in Python | **`149,059,584`** | **`36,384` 2D blocks (`149,028,864`) + `30,720` 1D params (`61,440 B` BF16)** |

#### Consumer GPU Memory Budget (Per Worker)

Static GPU memory during inner steps is **`2.22 GiB` (`2,384.95 MB`)**: BF16 active weights (`298.12 MB`), FP32 master weights (`596.24 MB`), FP32 inner AdamW `m, v` (`1,192.48 MB`), and unified BF16 gradients (`298.12 MB`, matching `ck fit` in [`docs/spec/common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md)). Outer DiLoCo snapshots (`596.24 MB`), outer Nesterov momentum (`596.24 MB`), and per-slot 2D SparseLoCo error-feedback residuals (`596.12 MB` / `596,115,456 B` active slot on worker host) reside in pinned host RAM (`0 MB` GPU VRAM during inner compute) and transfer to GPU only at outer sync boundaries every `H` steps.

**Mandatory 8 GB to 12 GB Consumer GPU Safeguard:** Unchunked FP32 logits for microbatch `4 x 2,048 x 32,768` require `1.00 GiB` for logits plus `1.50 GiB` for BF16/FP32 backward buffers (`~4.72 GiB` before transformer activations, attention masks, and allocator fragmentation, risking OOM on 8 GB GPUs). Common Knowledge therefore **mandates chunked cross-entropy (`512`-token chunks, bounding peak logit buffer to `~128 MiB`) AND full per-layer activation checkpointing** whenever available VRAM is `<= 12 GiB` (default microbatch `2` or `4` sequences, adjusting `grad_accum` to preserve exact `64` sequences = `131,072` tokens per worker step). Every participating GPU backend runs a measured peak-VRAM calibration check during `ck fit` preflight before entering Experiment 1.

### 2.2 Tokenizer Selection (`Apache-2.0` / `MIT`)

1. **Primary Phase 0 Choice (`ck-bpe-32k-cp01`, `Apache-2.0`):** Train a clean deterministic Byte-Level BPE tokenizer (`vocab_size = 32,768`, Llama-3 splitting regex, `ByteLevel` pre-tokenizer, no Unicode normalization, special tokens `<|endoftext|>`, `<|pad|>`, `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`) using Hugging Face `tokenizers` (`Apache-2.0`) exclusively on a deterministic `2.0 GB` stratified sample of Common Knowledge's own permissive-filtered Common Pile v0.1 Pool 1 training subset (`seed = 42`). Publish `tokenizer.json`, training script, sample manifest, `LICENSE`/`NOTICE`/`ATTRIBUTIONS.jsonl`, and `SHA-256`/`BLAKE3` hashes under `Apache-2.0`.
   - **Rationale:** Guarantees 100.0% end-to-end permissive provenance with zero `CC-BY-SA` text even inside tokenizer merge tables, keeps tied embedding overhead at `16.88%` of the 150M parameter budget, and aligns vocabulary size (`32,768 = 512 * 64`) cleanly with SparseLoCo `64 x 64` chunking.
2. **Evaluated Alternatives (Not Default for 150M):**
   - `common-pile/comma-v0.1` tokenizer (`Apache-2.0`, `64,000` vocab padded to `64,256`): trained on the full Comma v0.1 mixture (which includes `CC-BY-SA` `wikimedia` and `stackexchange`), and consumes `49.2M` parameters (`33%` of a 150M budget) in embeddings alone.
   - `allenai/dolma2-tokenizer` (`Apache-2.0`, `100,278` vocab): embedding matrix (`77M` tied) would consume over half of a 150M model.
   - `gpt2` (`MIT`, `50,257` padded to `50,304`): legacy regex and older web training distribution.

### 2.3 Deterministic Common Pile v0.1 Permissive Shard Filter and Attribution Sidecars

Inspection of the Common Pile v0.1 paper (`arXiv:2506.05209`, Appendices B, E, F, H) and Hugging Face dataset schemas shows that raw and consolidated Common Pile v0.1 (`common-pile/comma_v0.1_training_dataset`, 31 sources, upstream `463.6B` tokens measured on Comma's 64k tokenizer) mixes permissive/public-domain data with `CC-BY-SA`, `GFDL`, and copyleft software repositories (`GPL`/`LGPL`/`AGPL`/`MPL`). Furthermore, the consolidated `comma_v0.1_training_dataset` strips granular per-document license metadata on several sources compared to the individual `common-pile/<source>_filtered` and `common-pile/<source>` repositories.

Common Knowledge constructs its Phase 0 corpus directly from pinned Git commit SHAs of the per-source Common Pile v0.1 repositories and enforces **affirmative per-document provenance across every Tier 1 and Tier 2 source** (zero "unconditionally trusted" blind ingestion):

#### Canonical Ring 2 Dataset License and Provenance Gate (`OL9`)
- **Accepted `dataset_and_base_weights_spdx` values:** `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`.
- **Accepted `public_domain_provenance` values (required whenever a document is public domain rather than carrying an SPDX license string):** `us_gov_work`, `copyright_expired`, `cc0_dedication`, `pdm_1_0`.
- **Deterministic Normalization:** Map canonical Creative Commons URLs (`https://creativecommons.org/licenses/by/4.0/` mapped to `CC-BY-4.0`, `.../by/3.0/` mapped to `CC-BY-3.0`, `.../publicdomain/zero/1.0/` mapped to `CC0-1.0`, `.../publicdomain/mark/1.0/` mapped to `PDM-1.0`) via a fixed lookup table before validation. For compound SPDX expressions (`A AND B`, `A OR B`), require every `AND` conjunct (or at least one explicitly selected `OR` branch) to belong to the allowlist. For multi-license code files (`metadata.detected_licenses`), **every** detected license entry must belong to the allowlist.
- **Hard-Rejected Values:** Any document with `CC-BY-SA-*`, `CC-BY-NC-*`, `CC-BY-ND-*`, `ODbL-*`, `GPL-*`, `LGPL-*`, `AGPL-*`, `GFDL-*`, `MPL-*`, `EPL-*`, `CDDL-*`, `SSPL-*`, `BUSL-*`, `OPL-*`, `NOASSERTION`, `UNKNOWN`, empty string, missing provenance metadata, or unmapped custom URL is dropped immediately (`fail closed`).
- **Mandatory Legal Sidecars (`LICENSE`, `NOTICE`, `ATTRIBUTIONS.jsonl`):** Every emitted `DatasetManifest` and checkpoint bundle includes `LICENSE`, `NOTICE`, and a per-document `ATTRIBUTIONS.jsonl` sidecar recording `{doc_hash, source, source_commit_sha, title, author, source_url, license_spdx, public_domain_provenance, copyright_notice, modifications}` so every `CC-BY-3.0`, `CC-BY-4.0`, and `ODC-By-1.0` attribution requirement is preserved machine-verifiably.

#### Complete 31-Source Common Pile v0.1 Classification Matrix (Affirmative Per-Document Provenance)

| Tier | Common Pile v0.1 Source(s) | Affirmative Per-Document Provenance Gate | Target Post-Filter Share in 3.146B Mix |
| --- | --- | --- | --- |
| **Tier 1: Permissive / Public Domain Curated Sources (13 sources)** | `usgpo`, `regulations`, `caselaw_access_project`, `uspto`, `pre_1929_books`, `project_gutenberg`, `biodiversity_heritage_library` (`BHL`), `library_of_congress` (`LoC`), `arxiv_abstracts`, `ubuntu_irc`, `python_enhancement_proposals`, `foodista`, `youtube` | **Affirmative per-document check required on every row (no blind retention):** verify `usgpo`/`regulations`/`caselaw_access_project`/`uspto` rows carry verified `us_gov_work` or `CC-BY-4.0` metadata; verify `pre_1929_books`/`project_gutenberg`/`biodiversity_heritage_library`/`library_of_congress` rows carry verified `copyright_expired` or `pdm_1_0` publication-year/PD catalog records; verify `arxiv_abstracts` OAI `CC0-1.0` metadata; verify `ubuntu_irc` and `python_enhancement_proposals` explicit public-domain provenance (`cc0_dedication`/`pdm_1_0`, dropping the 5 OPL PEPs); verify `foodista` `CC-BY-4.0` metadata; bind `youtube` transcripts strictly to snapshotted per-video ID `CC-BY-3.0`/`CC-BY-4.0` license metadata (channel-level allowlists alone are insufficient; drop any video missing per-video CC-BY verification). | `35%` total: `10%` legal/gov (`caselaw` + `usgpo` + `regulations`), `8%` `uspto`, `6%` `pre_1929_books` + `project_gutenberg`, `5%` `biodiversity_heritage_library` + `library_of_congress`, `4%` `youtube` + `ubuntu_irc`, `2%` `arxiv_abstracts` + `python_enhancement_proposals` + `foodista` |
| **Tier 2: Mixed Sources Requiring Per-Document SPDX Filtering (13 sources)** | `peS2o`, `pubmed`, `arxiv_papers`, `stackv2_edu`, `stackv2_html`, `github_archive`, `cccc`, `doab`, `pressbooks`, `oercommons`, `libretexts`, `news`, `data_provenance_initiative` | **Strict per-document allowlist gate:** parse normalized `metadata.license` (and require every entry in `metadata.detected_licenses` plus `metadata.license_type == "permissive"` for `github_archive`); keep strictly `dataset_and_base_weights_spdx` or verified `public_domain_provenance` rows; drop all `CC-BY-SA`, `GFDL`, `GPL`/`LGPL`/`AGPL`/`MPL`/`EPL`, and missing/ambiguous rows. On `news`, explicitly deny `Oxpeckers`, `Propastop`, and `The Public Record`. | `65%` total: `25%` permissive code (`stackv2_edu` + `stackv2_html` + `github_archive`), `20%` permissive science (`peS2o` + `pubmed` + `arxiv_papers`), `14%` permissive `cccc`, `6%` permissive OER/news (`doab` + `pressbooks` + `oercommons` + `libretexts` + `news` + `data_provenance_initiative`) |
| **Tier 3: Unconditionally Excluded (5 sources, 0 rows retained)** | `wikimedia` (`CC-BY-SA`), `stackexchange` (`CC-BY-SA`), `public_domain_review` (`CC-BY-SA` essays despite name), `wikiteam` (predominantly `CC-BY-SA` + metadata-laundering risk), `uk_hansard` (UK Open Parliament Licence, non-SPDX custom text) | **Hard excluded (`0` tokens)** from Phase 0 shard builder | `0%` |

*(Note: Upstream Common Pile token counts were computed on Comma's 64k tokenizer; before launching Experiment 1, `ck-spdx-gate` publishes the exact post-filter per-source document counts, `ck-bpe-32k-cp01` token counts, and final shard allocations inside `DatasetManifest`.)*

#### Deterministic Three-Pool Split, `.tok16` Shards, and `dataset_manifest_blake3`
1. **Strict Three-Pool Document-Level Split (`0` overlap, zero validation contamination):** Compute `h = int(blake3(f"{source}:{doc_id}".encode()).hexdigest()[:16], 16) % 1000` and enforce pairwise disjointness across all three document hash sets:
   - **Pool 1 (Training Pool, `h < 960`, `96%` of documents):** Stratified to exact `3,145,728,000` training tokens (packed into `94` immutable `64 MiB` training shards = `3,154,116,608` tokens).
   - **Pool 2 (Private Rotating Screening Probes + Dev Validation, `960 <= h < 980`, `2%` of documents):** Packed into dedicated `.tok16` dev/probe shards (`~50M` tokens). All `LossScore` screening probes (`D_probe`) and hyperparameter dev checks draw exclusively from Pool 2 so screening NEVER leaks into final evaluation.
   - **Pool 3 (Permanently Untouched Final Held-Out Test Set, `h >= 980`, `2%` of documents):** Stratified and truncated to an exact **`50,331,648`-token** (`24,576` sequences of `2,048` tokens, `2` `.tok16` shards) final evaluation bundle (the exact token ratio relative to `3.146B` training tokens is `1.60%` due to fixed sequence-count truncation, recorded verbatim in `DatasetManifest`). Pool 3 is evaluated strictly once per finalized checkpoint after training completes.
2. **Validated `.tok16` Shards (`uint16_le`, Zero `pickle`):** Pack tokenized `uint16_le` token IDs into immutable `64 MiB` shards named `shard_000000.tok16` (`33,554,432` tokens = `67,108,864` bytes per full shard; final shard exact `2 * token_count` bytes). The Common Knowledge structural validator for `.tok16` verifies `byte_length == 2 * declared_token_count`, `byte_length % 2 == 0`, zero magic-byte polyglot headers, and every `uint16_le` token ID `< vocab_size` (`32,768`).
3. **Canonical `DatasetManifest` Digest (`A-V3`):** Compute **`dataset_manifest_blake3`** as the BLAKE3 digest of the signed `DatasetManifest` canonical JCS body (which pins `bundle_merkle_blake3` over all ordered `.tok16` shards, per-file `pieces_root`, optional `torrent_manifest_uri`, `tokenizer_blake3`, `ATTRIBUTIONS.jsonl`, `LICENSE`, and `NOTICE`, with bulk URN `urn:common-knowledge:dataset:{curatorPubkey}/{projectSlug}/{datasetId}`). Every `CheckpointManifest` pins `dataset_manifest_blake3`, `permutation_seed = 34521`, `sequence_length = 2048`, `global_batch_tokens = 524288`, and `global_tokens_consumed`.
4. **Logical-Slot Deterministic Data Order:** The dataloader permutes all Pool 1 sequence indices once with `permutation_seed = 34521` and slices each global step `s` into `64` contiguous microbatches of `4` sequences (`256` sequences = `524,288` tokens). In steady-state 4-worker execution, logical worker slots `0..3` receive `16` microbatches (`64` sequences = `131,072` tokens) each; during a 3-worker outage, the coordinator deterministically reassigns the `64` microbatches across the `3` surviving slots as `22 / 21 / 21` microbatches (`88 / 84 / 84` sequences = `524,288` tokens exact) and records every slot's exact cursor in `data_stream_cursor.json` (`worker_slot_cursors`).

### 2.4 Training Budget, Canonical SparseLoCo `safetensors` Wire Codec, Optimizer Equations, and Run Matrix

- **Exact Token Budget:** `6,000` inner steps x `524,288` global tokens/step (`4` logical slots x `64` sequences x `2,048` tokens, or single-site AdamW control at `256` sequences x `2,048` tokens) = **`3,145,728,000` tokens (`3.146B`, `21.10x` total params, `25.39x` non-embedding params)**.
- **Exact Outer Round Divisibility:** `6,000` inner steps divides cleanly into **`48` outer rounds at `H = 125`** (0-indexed rounds `0..47`) and **`12` outer rounds at `H = 500`** (0-indexed rounds `0..11`).
- **Inner Objective and Optimizer (Shared Across Control and Distributed Runs):**
  - *Loss with exact Z-loss reduction:* For non-padding target tokens `T_valid`, compute `L_total = L_CE + 1e-5 * (1 / |T_valid|) * sum_{i in T_valid} (logsumexp(logits_i))^2` in FP32 inside the chunked cross-entropy kernel.
  - *Inner AdamW:* `beta1 = 0.9`, `beta2 = 0.95`, `eps = 1e-8`, decoupled `weight_decay = 0.1` excluding 1D RMSNorm (`73` tensors) and tied embedding weights, global gradient norm clip `1.0`. Inner AdamW moments `m, v` and step counter **persist continuously across outer sync rounds** per logical slot (no reset at outer boundaries).
- **Learning Rate Schedule:** Linear warmup for `300` inner steps (`5.0%`) to peak `lr = 6e-4`, followed by cosine decay over `5,700` steps to minimum `lr = 6e-5` (`0.1 * peak_lr`).
- **Exact Outer Optimizer Equations:**
  - *Token-weighted pseudo-gradient aggregation:* Across the set `A_t` of surviving workers passing Section 2.7 hygiene screening on outer round `t`, compute normalized token weights `w_r = tokens_r^(t) / sum_{j in A_t} tokens_j^(t)` (`w_r = 0.25` for 4 equal workers; `w_r = 88/256, 84/256, 84/256` during a 3-worker churn round). Each worker defines local pseudo-gradient `Delta_r^(t) = theta^(t-1) - theta_r^(t)`.
  - *Dense DiLoCo Outer Nesterov SGD (`outer_lr = 0.7`, `mu = 0.9`, matching PyTorch `SGD(nesterov=True)`):*
    \[
    \Delta^{(t)} = \sum_{r \in A_t} w_r \Delta_r^{(t)}, \quad v^{(t)} = \mu v^{(t-1)} + \Delta^{(t)}, \quad \theta^{(t)} = \theta^{(t-1)} - \eta_{\text{out}}\bigl(\Delta^{(t)} + \mu v^{(t)}\bigr)
    \]
  - *SparseLoCo (`arXiv:2508.15706`) with Exact `500`-Step LCM EF Warmup (`LCM(125, 500) = 500`):* For each 2D parameter tensor on slot `r`, maintain FP32 error-feedback buffer `e_r`, update `e_r := beta_ef * e_r + Delta_r^(t)`, encode `hat_Delta_r^(t)` with the canonical codec below, update `e_r := e_r - hat_Delta_r^(t)`, and apply `theta^(t) = theta^(t-1) - alpha * sum_{r in A_t} w_r * hat_Delta_r^(t)` with `alpha = 0.7` (no duplicate outer Nesterov momentum, since OuterEF replaces local outer momentum). **Zero-Straddling `500`-Inner-Step EF Warmup:** During steps `1..500` (`4` complete outer rounds at `H = 125`: rounds `0..3`; `1` complete outer round at `H = 500`: round `0`), set `beta_ef = 0.0` and keep `e_r = 0` identically across BOTH `H = 125` and `H = 500`, transmitting uncompressed BF16 / unaccumulated outer deltas. Live SparseLoCo compression and error-feedback carry-over (`beta_ef = 0.95`) activate cleanly at the exact start of **inner step `501`** (round `4` at `H = 125`, round `1` at `H = 500`) with zero mid-round straddling and zero `H`-asymmetry.

#### Canonical SparseLoCo 200-Entry `safetensors` Wire Codec (Exact Fixed Byte Lengths, Golden-Vector Verified)

To make Section 2.7's pre-deserialization exact-byte gate 100% deterministic across all workers and platforms, every compressed SparseLoCo round artifact uses **one exact 200-entry `safetensors` layout**:

1. **Header Framing (Fixed `24,576 B` = `24 KiB`, Including the 8-Byte `u64_le` Length Prefix):**
   - Keys are serialized in strict deterministic lexicographical ASCII/UTF-8 order (`"__metadata__"` first, followed by the `200` sorted tensor entry names: `127` `<param_name>.sparseloco_blob` entries and `73` `<param_name>` 1D norm entries), using compact JSON (`separators=(",", ":")`, `ensure_ascii=True`).
   - `__metadata__` contains sorted keys `{"_pad": "<spaces>", "block_size": "4096", "codec": "ck-sparseloco-v1", "index_dtype": "U16_LE", "k": "<128|82|41>", "lut_dtype": "F16"}`.
   - Unpadded compact JSON header lengths are `23,195 B` (`k = 128`), `23,063 B` (`k = 82`), and `23,014 B` (`k = 41`), all strictly below `24,568 B`. Pad `__metadata__._pad` with exact ASCII space bytes (`0x20`: `1,373` / `1,505` / `1,554` spaces) so the JSON header is **exact `24,568 B`** and the total prefix + header (`8 + 24,568`) is **exact `24,576 B` (`24 KiB`, 8-byte aligned)**.
2. **73 Uncompressed 1D Norm Tensors (`<param_name>`, `dtype: "BF16"`, `61,440 B` Exact):**
   - Any tensor with `ndim == 1` or `numel < k` (`36` `[64]` QK-norms = `4,608 B`, `36` `[768]` layer RMSNorms = `55,296 B`, `1` `[768]` final RMSNorm = `1,536 B`) bypasses block chunking, `Top-k`, quantization, and error feedback (`e_r` omitted / `0`) and is stored directly as uncompressed `BF16` (`61,440 B` total; every entry byte length is a multiple of `8`).
3. **127 Packed 2D Raw Byte Blobs (`<param_name>.sparseloco_blob`, `dtype: "U8"`, Strict 8-Byte Alignment):**
   - Partition each 2D tensor into `B` contiguous row-major `64 x 64` blocks (`4,096` elements per block; `36,384` blocks total across all `127` 2D tensors; every `B` is divisible by `48`, zero padding, no DCT).
   - Within each block `b in 0..B-1`, select exact `Top-k` (`k in {128, 82, 41}`) coordinates by `|val|` in FP32, breaking exact ties deterministically by **strictly smaller flat block-local index `0..4095`** (sorted ascending by index after selection).
   - **Per-Block Statistical 2-Bit Quantization (`F16` LUT):** Over the `k` selected FP32 values of block `b`, compute mean `mu_b` and std `sigma_b`, clamp strictly to `[mu_b - 6*sigma_b, mu_b + 6*sigma_b]`, partition into `4` uniform bins `0..3` (if `sigma_b < 1e-12`, emit `4` identical centroids `[mu_b, mu_b, mu_b, mu_b]` and bin code `0`), compute each bin's empirical FP32 centroid mean (falling back to bin midpoint if empty), and cast the `4` centroids to IEEE 754 `float16_le` (`8` bytes per block).
   - **Exact Byte-Level Blob Concatenation (`[top_k_block_indices_u16_le || quant_codes_packed || per_block_fp16_lut || zero_pad_to_8B]`):**
     - `top_k_block_indices_u16_le`: `B * k * 2` bytes (`uint16_le`, block-major ascending indices)
     - `quant_codes_packed`: `ceil(B * k * 2 / 8)` bytes (2-bit bin codes packed `4` per `uint8` byte LSB-first)
     - `per_block_fp16_lut`: `B * 4 * 2 = B * 8` bytes (`4` `float16_le` centroids per block)
     - `zero_pad_to_8B`: `(-raw_blob_bytes) % 8` trailing `0x00` bytes inside the `U8` blob (`0 B` for `k = 128` and `k = 82`; `4 B` per layer 2D blob = `504 B` across `126` layer blobs for `k = 41`, `0 B` on `embed_tokens`) so every tensor's `[start, end)` offset in the `safetensors` data buffer is strictly 8-byte aligned with `prev_end == next_start` and zero unreferenced gaps.
   - **Exact Recomputed Wire Byte Totals (`24,576 + 61,440 + 127_blob_bytes`):**
     - `k = 128`: `24,576 + 61,440 + 10,769,664` = **`10,855,680 B`** (`10.86 MB`, `10.35 MiB`)
     - `k = 82`: `24,576 + 61,440 + 7,003,920` = **`7,089,936 B`** (`7.09 MB`, `6.76 MiB`)
     - `k = 41`: `24,576 + 61,440 + 3,648,000` (`3,647,496 B` raw + `504 B` 8-byte pad) = **`3,734,016 B`** (`3.73 MB`, `3.56 MiB`)
   - Wave 1 ships deterministic golden encode/decode byte-level vectors covering all `200` entries (including `[64]` QK-norms and `[768]` final RMSNorm).

- **Hardware Pool (`OL7`):** `2` stable operator GPUs (wired broadband/datacenter links) plus `2` heterogeneous consumer rigs across distinct residential/ISP networks (or kernel-enforced residential uplink profiles on real consumer GPUs).
- **Seed Replication Discipline:** Run the full matrix below once (`seed = 0`) for screening, then replicate `E1-CTRL` and the winning SparseLoCo/DiLoCo finalist(s) across **`>= 3` independent seeds (`seed in {0, 1, 2}`)** with paired document-level bootstrap `95%` confidence intervals on untouched Pool 3 before reporting final perplexity parity.

#### Experiment 1 Run Matrix (Exact Deterministic Wire Bytes and Realistic Goodput)

| Run ID | Mode | Workers (`R`) | Sync Interval (`H`) | Wire Codec & Sparsity | Exact Deterministic `safetensors` Wire Payload | 20 Mbps Wire Lower Bound / Realistic `16.5 Mbps` Goodput | Purpose |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `E1-CTRL` | Single-site AdamW | `1` (or local DDP) | `1` | N/A | N/A | N/A | Gold-standard quality floor (`3` seeds) at identical `3.146B` tokens |
| `E1-HM-125` | `hivemind` 1.1.12 bake-off | `4` | `125` | Dense BF16/FP16 (Hivemind DHT averager) | `298,119,168 B` (`298.12 MB`) | `119.2 s` raw / `144.5 s` goodput | Bounded bake-off control (`OL3`); killed immediately on fail gate |
| `E1-DENSE-125` | `ck diloco` (PyTorch DiLoCo) | `4` | `125` | Dense BF16 `safetensors` | `298,143,744 B` (`298.14 MB` incl. 24 KiB hdr) | `119.3 s` raw / `144.6 s` goodput | Dense baseline at `H = 125` |
| `E1-DENSE-500` | `ck diloco` (PyTorch DiLoCo) | `4` | `500` | Dense BF16 `safetensors` | `298,143,744 B` (`298.14 MB` incl. 24 KiB hdr) | `119.3 s` raw / `144.6 s` goodput | Measure quality/comm tradeoff at `4x` fewer syncs |
| `E1-SL-125-97` | `ck diloco` (SparseLoCo) | `4` | `125` | 2D `k = 128/4096` (`96.88%` sparse, `u16_le` idx + 2b + per-block `f16` LUT) + 1D BF16 | **`10,855,680 B`** (`10.86 MB`, `27.46x` vs dense) | `4.34 s` raw / `5.26 s` goodput | Primary SparseLoCo candidate (`3`-seed finalist candidate) |
| `E1-SL-125-98` | `ck diloco` (SparseLoCo) | `4` | `125` | 2D `k = 82/4096` (`98.00%` sparse, `u16_le` idx + 2b + per-block `f16` LUT) + 1D BF16 | **`7,089,936 B`** (`7.09 MB`, `42.05x` vs dense) | `2.84 s` raw / `3.44 s` goodput | Mid-sparsity sensitivity sweep |
| `E1-SL-125-99` | `ck diloco` (SparseLoCo) | `4` | `125` | 2D `k = 41/4096` (`99.00%` sparse, `u16_le` idx + 2b + per-block `f16` LUT) + 1D BF16 | **`3,734,016 B`** (`3.73 MB`, `79.84x` vs dense) | `1.49 s` raw / `1.81 s` goodput | Aggressive compression ceiling |
| `E1-SL-500-97` | `ck diloco` (SparseLoCo) | `4` | `500` | 2D `k = 128/4096` (`96.88%` sparse) + 1D BF16 | **`10,855,680 B`** (`27.46x` vs dense) | `4.34 s` raw / `5.26 s` goodput | Combined infrequent sync + sparse compression stress test |
| `E1-SL-500-99` | `ck diloco` (SparseLoCo) | `4` | `500` | 2D `k = 41/4096` (`99.00%` sparse) + 1D BF16 | **`3,734,016 B`** (`79.84x` vs dense) | `1.49 s` raw / `1.81 s` goodput | Extreme residential-bandwidth stress point |

*(Note: Goodput estimates apply an `82.5%` efficiency factor (`~16.5 Mbps`) accounting for TCP/TLS/BEP 52 framing, `0.2%` packet-loss retransmissions, and multi-peer fan-out. Round timeouts and utilization gates are calibrated on measured goodput rather than raw wire bounds.)*

### 2.5 Bounded `hivemind` 1.1.12 vs Clean PyTorch DiLoCo + SparseLoCo Bake-Off (`OL3`)

The bake-off evaluates `learning-at-home/hivemind` 1.1.12 (`MIT`) head-to-head against Common Knowledge's clean-room Ring 1 `Apache-2.0` PyTorch DiLoCo + SparseLoCo runner (`ck diloco`, staging round updates and full checkpoints as content-addressed `safetensors` bundles over BitTorrent v2 `BEP 52` + Mainline DHT and `BEP 19` HTTPS WebSeed mirrors, with optional `meta-pytorch/torchft` `BSD-3-Clause` quorum management on Linux LANs using a custom `SafetensorsHTTPTransport`).

#### Bake-Off Protocol
1. **Clean Environment Setup:** Install each candidate in a fresh Python 3.12 + PyTorch 2.7+ virtual environment using pinned Ring 2 permissive wheels only (zero manual source forks).
2. **Smoke Convergence Test:** Execute `250` inner steps (`2` outer rounds at `H = 125`) across `4` workers with the 20 Mbps uplink throttle enabled on the `2` consumer rigs.
3. **Fault-Injection Test:** Inject one hard `SIGKILL` on Consumer Worker 2 at inner step `160` and bring it back online at inner step `250` (round `2` boundary).

#### Explicit Kill Criteria (Immediate Automatic Elimination)
`hivemind` 1.1.12 (or any candidate transport) is dropped immediately without further debugging if **any** single criterion triggers:
- **K1 (Install / PyTorch Bitrot):** Fails clean `pip`/`uv` install on Python 3.12 + PyTorch 2.7+, fails protobuf/gRPC import, or crashes on `bfloat16` tensor averaging without patching upstream source.
- **K2 (Platform Exclusion Blocker):** Unable to participate from consumer Linux/macOS rigs cleanly, or blocks Common Knowledge's Windows consumer roadmap without an unmaintained Go `p2pd` cross-compile (`setup.py` in `hivemind` 1.1.12 explicitly rejects Windows targets).
- **K3 (Serialization Purity Violation):** Requires `pickle`, `torch.save`, or `torch.load` anywhere on the wire or on disk.
- **K4 (Goodput Utilization Floor):** Effective compute utilization (forward/backward/inner-step compute divided by total wall-clock time under measured `~16.5 Mbps` goodput) falls below `75%` at `H = 125`.
- **K5 (Recovery Failure):** A single `SIGKILL` on one consumer worker stalls the remaining `3` workers past `1` goodput-calibrated outer round timeout (`240` seconds for dense / `60` seconds for SparseLoCo), corrupts global state, or fails to let the killed peer rejoin cleanly at the next outer boundary.

**Winner Selection Rule:** Among survivors, select the transport with the highest measured compute utilization under the 20 Mbps throttle, `100%` fault-recovery success, native SparseLoCo + 4-slot checkpointed error-feedback support, and lowest maintenance risk.

### 2.6 Residential Uplink Throttle and Exact Mid-Run Peer Kill/Rejoin Schedules

When consumer GPUs are co-located on fast lab networks rather than distinct residential ISPs, apply kernel-enforced asymmetric residential shaping on the `2` consumer worker NICs (and verify identically on real residential ISP links when available):

```bash
# Apply on each consumer worker's egress interface (replace eth0 with actual NIC)
# Uplink cap: 20 Mbps sustained (tbf burst 64kbit, latency 400ms) + residential WAN jitter/loss
sudo tc qdisc del dev eth0 root 2>/dev/null || true
sudo tc qdisc add dev eth0 root handle 1: tbf rate 20mbit burst 64kbit latency 400ms
sudo tc qdisc add dev eth0 parent 1:1 handle 10: netem delay 40ms 10ms distribution normal loss 0.2%

# Verify active qdisc and measure achieved TCP goodput (target <= 20.0 Mbps wire, ~16.5 Mbps goodput)
tc -s qdisc show dev eth0
```

- **Asymmetric Downlink:** Leave ingress unthrottled (or cap at `100 Mbps` via `ifb0` for strict asymmetric cable profiles) so residential download speeds (`~100 Mbps`) and constrained upload speeds (`20 Mbps`) reflect real home broadband.
- **Exact Mid-Run Peer Kill and Rejoin Timelines (Separate per `H`, Exact `524,288` Tokens/Step Preserved):**
  - **For `H = 125` (0-indexed rounds `0..47`):**
    1. Start all `4` logical slots (`Op-1` slot 0, `Op-2` slot 1, `Cons-1` slot 2, `Cons-2` slot 3; `min_workers = 3`) from genesis step `0`.
    2. Terminate `Cons-2` (`slot 3`) with `kill -9 <pid>` mid-round at **round `15` + local step `60` = exact global inner step `1,935`** (round `15` spans inner steps `1,876..2,000`) and sever its NIC until the end of round `17` (`step 2,250`).
    3. **3-Worker Outage Reassignment (`steps 1,936..2,250`):** Immediately upon heartbeat timeout, the coordinator reassigns the `64` microbatches of `4` sequences (`256` sequences = `524,288` tokens) deterministically across the `3` surviving slots as **`22 / 21 / 21` microbatches (`88 / 84 / 84` sequences = `180,224 / 172,032 / 172,032` tokens = `524,288` tokens exact, zero dropped tokens)**, weights round aggregation by exact token share (`88/256`, `84/256`, `84/256`), completes rounds `15`, `16`, and `17`, and publishes `CheckpointManifest` records in step buckets `s000000002000` (`step 2,000`) and `s000000002000` (`step 2,250`).
    4. **Rejoin at Round `18` (`exact global inner step 2,250`):** Restart `Cons-2` with an empty local cache (keeping only its Pubky key and project URI). `Cons-2` fetches the `step 2,250` `CheckpointManifest` over BitTorrent v2 / HTTPS mirror, verifies `bundle_merkle_blake3`, **restores its checkpointed slot-3 SparseLoCo EF residual and inner AdamW state** alongside the global model weights and updated `data_stream_cursor.json`, returns to `16` microbatches/step, and resumes round `18` (`steps 2,251..2,375`) with zero loss spike (`<= 0.05` above trailing 20-step EMA).
  - **For `H = 500` (0-indexed rounds `0..11`):**
    1. Terminate `Cons-2` (`slot 3`) with `kill -9 <pid>` mid-round at **round `3` + local step `60` = exact global inner step `1,560`** (round `3` spans inner steps `1,501..2,000`) and sever its NIC across round `4` (`steps 2,001..2,500`).
    2. Surviving `3` workers preserve exact `524,288` tokens/step via the same `22 / 21 / 21` microbatch reassignment and token-weighted aggregation through `step 2,500`.
    3. `Cons-2` rejoins cleanly at **round `5` = exact global inner step `2,500`** (starting step `2,501`), restoring its checkpointed slot-3 EF residual and AdamW state from the `step 2,500` `CheckpointManifest` (`s000000002500`).

### 2.7 Four-Worker Numerical-Fault and Single-Peer Outlier Hygiene Gate

**Honest Threat-Model Scope:** At `N = 4` workers, median statistics cannot guarantee 2-Byzantine fault tolerance (two colluding peers control the median, and a single bounded peer staying below the clipping threshold still carries `25%` weight under dense `N = 4` averaging, or `100%` weight on any uniquely supported coordinate under coordinate-wise support-normalized 2D SparseLoCo aggregation, where the combined Pool-2 canary rollback check remains fail-closed). Common Knowledge therefore classifies Experiment 1 screening strictly as **numerical-fault and single-peer outlier hygiene** (catching diverged GPUs, bit flips, NaN/Inf explosions, stalled zero-update workers, and obvious single-peer poisoning) rather than cryptographic Byzantine consensus; adversarial multi-peer resistance belongs to larger-`N` phases plus Web-of-Trust post-round verification.

Before any peer update enters round `t` aggregation:
1. **Pre-Deserialization Structural Gate:** Reject any uploaded update whose exact byte length does not match the canonical fixed-header `safetensors` wire length for the declared SparseLoCo `k` (`10,855,680 B` for `k = 128`, `7,089,936 B` for `k = 82`, `3,734,016 B` for `k = 41`, or `298,143,744 B` for dense BF16), fails `safetensors` 200-entry structural header checks, fails `SHA-256`/`BLAKE3` digests, or carries an invalid strict RFC 8032 Ed25519 signature.
2. **Numerical Sanity and Non-Trivial Update Floor:** Reject any tensor containing `NaN`, `+Inf`, `-Inf`, or mismatched shape/dtype, AND reject stalled/no-op submissions whose global L2 pseudo-gradient norm falls below an explicit **minimum update-norm floor**: on round `1`, require `g_p >= 1e-8` (absolute nonzero floor before historical baseline exists); for rounds `t >= 2`, require `g_p >= 1e-6 * g_ema^(t-1)`.
3. **Bounded Median + Historical-EMA Norm Clipping (`g_ema` Initialization Defined):** Compute each peer `p`'s global L2 norm `g_p = ||hat_Delta_p||_2` and the round median `g_med^(t) = median_p(g_p)` over finite non-stalled peers. **Round-1 Initialization & EMA Update (`alpha_ema = 0.9`):** On round `1`, initialize `g_ema^(1) = g_med^(1)` (using median-only hard reject `g_p > 5.0 * g_med^(1)` and soft clip `2.0 * g_med^(1)` for round `1`). On every subsequent round `t >= 2`, hard-reject any peer with `g_p > min(5.0 * g_med^(t), 4.0 * g_ema^(t-1))`, scale surviving outliers with `g_p > min(2.0 * g_med^(t), 2.5 * g_ema^(t-1))` down to that ceiling, and update `g_ema^(t) = alpha_ema * g_ema^(t-1) + (1 - alpha_ema) * median_{p in A_t}(g_p)` strictly over accepted peers `A_t` (persisted in `trainer_state.json`).
4. **Rotating Private Pool-2 `LossScore` Screening and Combined-Update Canary Rollback:**
   - Draw a fresh rotating private probe `D_probe^(t)` (`16` sequences = `32,768` tokens, `0.25%` forward overhead at `H = 125` and `0.0625%` at `H = 500`) exclusively from **Pool 2** (NEVER touching Pool 3 final held-out test shards!).
   - Evaluate individual peer score:
     \[
     \text{LossScore}_p = L(\theta_{t-1}, D_{\text{probe}}^{(t)}) - L(\theta_{t-1} - \beta_t \hat{\Delta}_p^{(t)}, D_{\text{probe}}^{(t)}), \quad \beta_t = 0.5 \cdot \alpha_t
     \]
     Hard-reject any peer with \(\text{LossScore}_p < -0.02\) and log the exact score.
   - **Combined-Update Canary Check:** After aggregating surviving token-weighted updates into `Delta_agg^(t)`, evaluate full-step combined loss `L(theta_{t-1} - alpha_t * Delta_agg^(t), D_probe^(t))`. If combined probe loss degrades by `> +0.02` relative to `L(theta_{t-1}, D_probe^(t))`, roll back round `t`, quarantine all round-`t` submissions for operator inspection, and pause cleanly rather than committing a poisoned checkpoint.
   - **Bounded Assigned-Data Spot Check (`<= 0.06%` Forward Overhead):** On `1` in `4` rounds, sample a strictly bounded **`4`-sequence (`8,192`-token)** mini-probe from peer `p`'s assigned Pool 1 slice (`D_assigned_mini`) rather than running forward passes over the entire assigned shard, flagging persistent zero/negative `LossScore_p(D_assigned_mini) - LossScore_p(D_probe^(t))` margins for WoT review without token slashing.

### 2.8 Four-Slot Checkpoint Layout and LOCKED Cross-Spec Resume-Parity Matrix

To guarantee exact 4-worker continuation after churn AND on a single outside verifier GPU, every published Experiment 1 `CheckpointManifest` (stored under 12-digit bucket `/pub/common-knowledge/v1/checkpoints/{projectSlug}/{experimentId}/s{global_step // 500 * 500:012d}/{checkpointId}.json`) pins a self-contained, zero-`pickle` bundle verified by **`bundle_merkle_blake3`** (with per-file `pieces_root` and optional `torrent_manifest_uri`) containing:
- `model.safetensors` (in-training `FP32` master parameter tensor footprint `596,238,336 B = 149,059,584 * 4 B` / `596.24 MB`; published wire/release `BF16` `safetensors` checkpoints as illustrated in [`common-knowledge-v1.md`](common-knowledge-v1.md) use `149,059,584 * 2 B = 298,119,168 B` payload plus header, role `model_weights`)
- `inner_optim_slot_{0..3}.safetensors` (all **4** logical worker slots' FP32 AdamW `exp_avg`, `exp_avg_sq`, and step counters; `4 * 1,192.48 MB = 4,769,906,688 B` / `4,769.91 MB`, role `inner_optimizer_state`)
- `outer_state.safetensors` (DiLoCo outer Nesterov momentum buffer `596,238,336 B` / `596.24 MB`, or empty sentinel when SparseLoCo is active, role `outer_optimizer_state`)
- `sparseloco_ef_slot_{0..3}.safetensors` (all **4** logical worker slots' FP32 2D SparseLoCo error-feedback residual buffers; `4 * 596.12 MB = 2,384,461,824 B` / `2,384.46 MB`, role `error_feedback_residuals`, enabling exact churn rejoin and exact outside resumption)
- `rng_state.json` (mandatory per [`docs/spec/common-knowledge-v1.md`](common-knowledge-v1.md): per-slot CPU/Philox/PCG64/MT19937 JSON RNG snapshots, role `rng_state`, zero pickle)
- `data_stream_cursor.json` (matches `common-knowledge-v1.md` closed schema 1-for-1, role `data_stream_cursor`): exact keys `schema_version` (`"1.0.0"`), `dataset_manifest_blake3`, `permutation_seed`, `global_step`, `global_tokens_consumed`, `global_batch_tokens`, `shard_index`, `byte_offset`, `parent_round_hash`, and `worker_slot_cursors` (`[{slot_index, shard_index, token_offset, microbatches_assigned, rng_state_blake3}]`).
- `meta/records_bundle.jsonl` (role `records_bundle`): contains strictly **prior and referenced** signed RFC 8785 JCS records (`ProjectRecord`, `ExperimentRecord`, `DatasetManifest`, parent `CheckpointManifest`, `PublisherDelegation` if used, and included `ContributionRecord`s) sorted in ascending UTF-8 byte order by `(canonical_storage_path, author_pubkey)` with owner-qualified current-record self-exclusion. It **NEVER** contains the current `CheckpointManifest` (breaking the cryptographic self-hash cycle; any archival copy of the current manifest travels alongside the torrent outside the self-hashed bundle).
- `src/` (unpacked canonical UTF-8 training source-tree FileSet, role `source_file`, replacing banned archives)
- `trainer_state.json` (trailing 20-step logged metrics, LR schedule state, `g_ema`, active slot map), `config.json`, `tokenizer.json`, `cyclonedx-sbom.json` (`sbom_cyclonedx`), `LICENSE` (`license_text`), `NOTICE` and `ATTRIBUTIONS.jsonl` (`attribution_notice`)

*(Exact tensor-only 4-slot checkpoint totals: SparseLoCo 4-slot with empty `outer_state` sentinel is **`7,750,606,848 B` (`7.75 GB` / `7.22 GiB`)**, or **`8,346,845,184 B` (`8.35 GB` / `7.77 GiB`)** when an FP32 `outer_state` buffer is materialized alongside 4-slot EF; dense DiLoCo 4-slot is **`5,962,383,360 B` (`5.96 GB` / `5.55 GiB`)**. An outside verifier with **1 physical GPU** emulates all **4 logical worker slots sequentially** across the `20`-step launch-gate continuation by streaming one slot's AdamW/EF state onto GPU per microstep while holding inactive slots in host RAM, preserving the exact 4-worker mathematical trajectory independent of physical GPU count.)*

#### LOCKED Cross-Spec Resume-Parity Matrix (Identical Verbatim to `common-knowledge-v1.md`)

Define per-step relative loss delta verbatim across all specs and `ReproductionAttestation.checks.continuation_test`:
\[
\text{rel\_delta}(t) = \frac{|\text{loss\_resumed}(t) - \text{loss\_ref}(t)|}{\max(|\text{loss\_ref}(t)|, 10^{-8})}, \quad \text{abs\_delta}(t) = |\text{loss\_resumed}(t) - \text{loss\_ref}(t)|
\]
The Track C launch gate requires **`resumed_steps >= 20`** (`5` steps permitted only for fast CI smoke runs), selects `"same_arch_deterministic"` on matching GPU architecture/backend and `"heterogeneous_accel"` across heterogeneous accelerators, and enforces **all three step gates** (`Step-1`, `20-step mean`, and `20-step max`) simultaneously:

| Hardware Parity Profile ID | `Step-1` Gate (`rel` / `abs`) | `20-Step Mean` Gate (`rel` / `abs`) | `20-Step Max` Gate (`rel` / `abs`) | Additional Mandatory Checks |
| --- | :---: | :---: | :---: | --- |
| **`"same_arch_deterministic"`** | `<= 1e-5` / `<= 5e-5` | `<= 1e-4` / `<= 5e-4` | `<= 5e-4` / `<= 2e-3` | Exact LR (`rel_diff <= 1e-6`), zero `NaN`/`Inf`, zero spike (`<= 0.05` above 20-step EMA), both `A-V4-NEG` off-by-one controls (`s - 1` and `s + 1` shift `>= 1e-2`) |
| **`"heterogeneous_accel"`** | `<= 2e-3` / `<= 1e-2` | `<= 5e-3` / `<= 2e-2` | `<= 1e-2` / `<= 4e-2` | Exact LR (`rel_diff <= 1e-6`), zero `NaN`/`Inf`, zero spike (`<= 0.05` above 20-step EMA), both `A-V4-NEG` off-by-one controls (`s - 1` and `s + 1` shift `>= 1e-2`) |

#### Experiment 1 Gate Classification (Launch Gate vs Codec-Selection Research Gates)

| Gate ID | Verification Test | Pass Condition | Gate Class & Consequence |
| --- | --- | --- | --- |
| `A-V1` | Config, architecture (`149,059,584` exact), seeds, `OL9` SPDX + CycloneDX SBOM | Exact canonical JCS match; `0` Ring 1/2 violations | **Launch Gate:** Hard fail; reject manifest |
| `A-V3` | `dataset_manifest_blake3`, `.tok16` structural checks, `bundle_merkle_blake3`, `pieces_root` | Exact `SHA-256` and `BLAKE3` match | **Launch Gate:** Hard fail; refuse training start |
| `A-V4` | Single-step forward CE loss on rebuilt next batch `s` | Matches Step-1 gate of active profile (`"same_arch_deterministic"` or `"heterogeneous_accel"`) | **Launch Gate:** Hard fail; data cursor or weight mismatch |
| `A-V4-NEG` | Both off-by-one batch negative controls (`batch s - 1` AND `batch s + 1`) | `\|L_wrong - L_logged\| >= 1.0e-2` on BOTH | **Launch Gate:** Proves `A-V4` truly locks batch position |
| `A-V6-LR` | Resumed learning rate over `resumed_steps >= 20` | Relative diff `<= 1.0e-6` at every step | **Launch Gate:** Hard fail; scheduler desync |
| `A-V6-STEP1` & `A-V6-20` | 4-slot sequential 20-step resumed CE loss trajectory | Passes ALL 3 gates (`Step-1`, `20-step mean`, `20-step max`) of active profile + zero spike (`<= 0.05` above EMA) | **Launch Gate:** Hard fail; blocks `verdict = "pass"` attestation |
| `A-PPL-H125` | Untouched Pool 3 final test perplexity (`50.33M` tokens, 3-seed mean + 95% CI) at `H = 125` | `PPL(DiLoCo/SparseLoCo) <= 1.015 * PPL(E1-CTRL)` (`<= +1.5%`) | **Research / Codec-Selection Gate:** Governs Phase 1 scaling claims (does NOT block Track C protocol launch gate; publish candidly if missed and tune before scaling) |
| `A-PPL-H500` | Untouched Pool 3 final test perplexity at `H = 500` (3-seed mean) | `PPL <= 1.030 * PPL(E1-CTRL)` (`<= +3.0%`) | **Research / Pareto Gate:** Documents comm-quality frontier |
| `A-SL-GAP` | SparseLoCo (`96.88%` to `99%`) vs dense DiLoCo at matching `H` (3-seed mean) | `PPL(SparseLoCo) <= 1.010 * PPL(Dense DiLoCo)` (`<= +1.0%`) | **Research / Codec-Selection Gate:** Picks highest sparsity meeting `<= +1.0%` band |

---

## 3. Track B: Experiment 2 Harness Specification (`Qwen3 4B` `Q4_0` Collective Coding Loop)

Experiment 2 tests whether community-contributed, execution-verified coding traces and LoRA adapters improve a small local open model (`Qwen3 4B` `Q4_0`) on real Pubky developer workflows over pure open tooling, while enforcing an unbreakable honesty gate (`OL10`) that ships plain documentation if `base + docs` wins.

### 3.1 Base Model, Quantization Pin, and Pure Open Runtime (`OL1`, `OL6`, `OL9`)

- **Base Model:** `Qwen/Qwen3-4B` (`Apache-2.0`, exact tied parameter count `4,022,468,096`: `388.96M` embedding + `3,633.32M` linear + `0.19M` norms; `36` layers, GQA `32` Q heads / `8` KV heads, `head_dim = 128`, `32,768` recommended deployment profile context vs `40,960` `config.json` `max_position_embeddings`, released April 29, 2025).
- **Canonical `Q4_0` GGUF Artifact:** Converted deterministically from a pinned Hugging Face `Qwen/Qwen3-4B` `safetensors` revision using upstream `ggml-org/llama.cpp` (`MIT`) `convert_hf_to_gguf.py` plus `llama-quantize --pure Q4_0` so every quantizable tensor is pure `Q4_0` (`general.file_type = 2`, verified per-tensor rather than by cosmetic header alone). Pin exact byte length, `SHA-256`, and `BLAKE3` in `ExperimentRecord`.
- **Evaluation Context Ladder:** Every arm is benchmarked at **`contextLength = 2048`**, **`4096`**, and **`8192`** (with `--reasoning off` / non-thinking chat template pinned uniformly across arms unless testing a dedicated thinking ablation, preventing thinking-token length confounders across `2048`-token windows).
- **Pure Open Inference and LoRA Training Stack (Zero `QV.AC` Binaries, aligned with [`docs/spec/common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md)):**
  - *Inference (Canonical Evaluation and Offline Distribution):* Upstream `ggml-org/llama.cpp` (`MIT`) `llama-cli` and `llama-server` (wrapped by `ck serve`) loading `Qwen3-4B-Q4_0.gguf` and optional `--lora model.gguf`.
  - *Engine A (`gguf-native`, High-VRAM / Unified-Memory / Multi-GPU `-sm tensor` Nodes):* `tetherto/qvac-fabric` (`MIT` source fork of `llama.cpp`) compiled locally into `llama-finetune-lora` (`-m Qwen3-4B-Q4_0.gguf -f train.jsonl --lora-rank 16 --lora-alpha 32 --lora-modules "attn_q,attn_k,attn_v,attn_o,ffn_gate,ffn_up,ffn_down" --assistant-loss-only --lora-seed <seed> --checkpoint-save-steps 50 -c <C> -b <C> -ub <C> --train-flash-attn`). `ck lora train` enforces strict `n_ctx == n_batch == n_ubatch`, a step-1 non-zero `attn_k.lora_b` / `attn_v.lora_b` gradient canary (guarding against `tetherto/qvac#6429`), and `--train-flash-attn` on CUDA/Vulkan/CPU (because GGML lacks activation checkpointing, requiring `~29 to 38 GiB` at `C = 2048` and `~56 to 146 GiB` at `C = 4096..8192`).
  - *Engine B (`torch-qlora`, Consumer GPUs Across `2048` to `8192` Context):* Ring 1 `Apache-2.0` Python trainer (`ck lora`) over `torch` (`BSD-3-Clause`), `transformers` (`Apache-2.0`), `peft` (`Apache-2.0`), `bitsandbytes` (`MIT` NF4), and `safetensors` (`Apache-2.0`) with full per-layer activation checkpointing and chunked cross-entropy (requiring `12 GiB` VRAM at `C = 2048..4096` and `16 GiB+` at `C = 8192`, gated by measured `ck fit` calibration tables; any vendor CUDA driver bridge lives out-of-tree in Ring 3 `common-knowledge-accel-*`), targeting identical modules (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `r = 16`, `alpha = 32`), exporting `adapter_model.safetensors`, and auto-converting to `model.gguf` exclusively via Ring 1 zero-`pickle` `ck lora export-gguf`.

### 3.2 Isolated Two-Container `--internal` Sandbox and Oracle Separation Architecture

Every model-generated code solution and every candidate synthetic training example executes inside an ephemeral, rootless, `--read-only` sandbox with zero external internet/WAN egress:

- **Network Topology Split:**
  - **Two-Container `pubky-testnet` Tasks (`executed` tier + synthetic execution filter):** Run `ck-verifier` and `ck-candidate` on a dedicated Podman/Docker **`--internal` bridge network** (`podman network create --internal ck-eval-net`, zero default gateway, zero NAT, zero WAN/LAN egress) so `ck-candidate` reaches ONLY allowlisted non-admin service ports on `ck-verifier` while remaining completely severed from external networks.
  - **Single-Container Pure-CPU / Unit Tasks (no `pubky-testnet` required):** Run `ck-candidate` directly with **`--network none`** (loopback only, zero bridge interface).

1. **Canonical `0.20.0` Pubky SDK Baseline (with Optional `0.18` Legacy Lane):** The primary sandbox pins **`pubky/pubky-homeserver` `v0.20.0` (`a6ec75b4`)**, `@synonymdev/pubky` `0.20.x`, `@synonymdev/pubky-indexer` `0.3.0`, `pubky-social-specs` `1.0.0`, and `paykit-rs` `0.2.0-rc1` (Rust MSRV `1.91+`, Node `24+`) uniformly across the prebuilt `pubky-testnet` binary, vendored offline Cargo crates (`cargo --offline --frozen`), and vendored offline `node_modules`. An explicit optional **`0.18` legacy lane** image is maintained solely to run unmigrated `pubky/agent-skills` `0.18.0` snippets until upstream `agent-skills` aligns with `0.20.0`.
2. **Complete `--read-only` Boot Contract Inside `ck-verifier` (PostgreSQL 18 + `pubky-testnet`):**
   - **Mandatory Bounded `tmpfs` Mounts:**
     - `/var/lib/ck-pgdata`: `tmpfs,rw,nosuid,nodev,noexec,size=256m,uid=1001,gid=1001,mode=0700`
     - `/run/postgresql`: `tmpfs,rw,nosuid,nodev,noexec,size=16m,uid=1001,gid=1001,mode=0775`
     - `/var/lib/pubky-testnet`: `tmpfs,rw,nosuid,nodev,noexec,size=256m,uid=1001,gid=1001,mode=0700`
     - `/tmp`: `tmpfs,rw,nosuid,nodev,noexec,size=512m`
     - `/workspace/target` (inside `ck-candidate`, Rust build artifacts only): `tmpfs,rw,nosuid,nodev,size=2g,uid=65532,gid=65532`
   - **PostgreSQL 18 Hardened Auth (No `trust`):** Run `initdb -D /var/lib/ck-pgdata -U ck_verifier --auth-local=peer --auth-host=scram-sha-256` under UID `1001` with `io_method = 'sync'` (configured in `postgresql.conf` and passed via `pg_ctl -o "-c io_method=sync"`). Bind PostgreSQL strictly to `/run/postgresql` Unix socket (`peer` auth) and `127.0.0.1:5432` (`scram-sha-256` with a fresh per-run 256-bit CSPRNG password known only to the `pubky-testnet` process inside `ck-verifier`; NEVER `127.0.0.1/32 trust`, and pass strictly numeric IPv4 `127.0.0.1:5432` or Unix socket URI so `localhost` IPv6 `::1` mismatches cannot occur).
   - **Isolated Mainline DHT and Port Binding:** Configure `pubky-testnet` inside `ck-verifier` with loopback-only Mainline DHT bootstrap (`127.0.0.1:6881`, zero public Mainline bootstrap nodes), local PKARR/HTTP relays (`15411`/`15412`), public homeserver ICANN HTTP `6286` and Pubky HTTPS `6287`, and **admin port `6288` bound strictly to `127.0.0.1:6288` inside `ck-verifier` with a fresh per-run 256-bit CSPRNG `X-Admin-Password`** (NEVER bound to or exposed on the `--internal` bridge interface).
   - **Mandatory Cold-Boot Smoke Test (All Service & Admin Ports):** Before accepting any task batch, `ck-verifier`'s startup check asserts live listening sockets and roundtrip responses on **every port**: PostgreSQL (`127.0.0.1:5432` / `/run/postgresql` Unix socket), Mainline DHT `127.0.0.1:6881`, PKARR relay `127.0.0.1:15411`, HTTP relay `127.0.0.1:15412`, ICANN HTTP `127.0.0.1:6286`, Pubky HTTPS `127.0.0.1:6287`, **and internal-only admin health probe on `127.0.0.1:6288` authenticated with the per-run CSPRNG token** (plus a negative probe from `ck-candidate` confirming ports `5432` and `6288` are unreachable across the `--internal` bridge), followed by JS (`@synonymdev/pubky`) and Rust (`pubky`) signup/put/get roundtrips against deterministic homeserver pubkey `8pinxxgqs41n4aididenw5apqp1urfmzdztr8jt4abrkdn435ewo`.
3. **True Evaluation Oracle and Admin Port `6288` Isolation (Anti-Tamper Split):**
   - Generated candidate code NEVER runs inside `ck-verifier` and NEVER shares a writable workspace, UID, Postgres socket, or admin port `6288` reachability with the evaluation oracle:
     - **Control / Verifier Container (`ck-verifier`, UID `1001`, `--read-only`):** Hosts PostgreSQL 18, `pubky-testnet` (with loopback-only admin port `6288`), and the immutable evaluator-authored test suite (`maintenance/verify.mjs`, `vitest` tests, Rust integration tests, `package.json`, `Cargo.toml`, `vitest.config.ts`). Computes `SHA-256` over every oracle/test/config file before AND after execution; any discrepancy triggers an immediate hard fail (`oracle_tamper`). Never executes untrusted candidate/model code.
     - **Candidate Execution Container (`ck-candidate`, unprivileged UID `65532`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, default `seccomp`, `--pids-limit=256`):** Executes ALL untrusted candidate/model-generated code (both Track B evaluation candidates AND Section 3.5 synthetic-trace candidates). Mounts ONLY declared candidate source path(s) writable on a restricted `tmpfs` while mounting evaluator test harnesses, `Cargo.toml`, `package.json`, and `maintenance/verify.mjs` strictly `:ro`. Connects to `ck-verifier` over the `--internal` bridge with kernel firewall rules exposing strictly public homeserver endpoints (`6286`/`6287`, plus non-admin local relay/DHT ports `6881`/`15411`/`15412` where required by SDK resolution); PostgreSQL `5432` and admin port `6288` are kernel-dropped from the bridge. **Candidate-authored runtime assertions are banned:** every pass/fail verdict comes strictly from evaluator-authored assertions.
4. **Separate Inference vs Execution Resource Budgets:**
   - **Inference Service (`ck serve` / `llama-server`, dedicated container or host GPU):** `8 GiB` host RAM + `>= 6 GiB` GPU VRAM (`5.45 GiB` base / `5.58 GiB` with LoRA for `Qwen3-4B Q4_0` at `C = 8192`, matching [`docs/spec/common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md) Table B), completely isolated from execution containers so inference RAM never starves container builds.
   - **Execution Container (`ck-candidate`):**
     - TypeScript/Node tasks: `--memory=4g --memory-swap=4g --cpus=2`, hard timeout `60 s` (`SIGKILL`).
     - Rust compile + `pubky-testnet` tasks: `--memory=6g --memory-swap=6g --cpus=4`, pre-warmed read-only Cargo dependency artifact cache mounted into `/workspace/target` overlay, hard timeout `180 s` (calibrated against measured cold-start p99 compile duration before Phase 0 freeze).

### 3.3 `OL10` 320-Task Three-Pool Suite, Temporal Cutoffs, and Decontamination Wall

#### Verified Task Sources (100% `MIT`, Audited Against `Qwen3-4B` April 29, 2025 Release)

| Repository (Verified `MIT`) | Repo Created | Temporal Risk vs `Qwen3-4B` | Task Domains & Offline Verification Tier | Cutoff / Eligibility Rule |
| --- | --- | --- | --- | --- |
| `pubky/agent-skills` | Jun 26, 2026 | Zero (born post-cutoff) | `SKILL.md` routing/invariant tasks (`node maintenance/verify.mjs --json`), JS/Rust snippet execution against `pubky-testnet` (`executed` + `compiled` tiers) | Split by skill/reference file ID; pin exact `sources.lock.json` commit |
| `pubky/pubky-indexer` (`@synonymdev/pubky-indexer` v0.3.0) | Dec 10, 2026 | Zero (born post-cutoff) | Zero-dep client-side indexer, pluggable `Domain<D>` (`CommonKnowledgeDomain`), custom `IndexerTransport`, memory store queries, `:rwe` `AES-256-GCM` saved index v8 (`tsc` + `vitest run`) | Eligible in full; ideal tasks for Nexus-less discovery patterns |
| `pubky/paykit-rs` (`0.2.0-rc1`) | Nov 19, 2025 | Zero (born post-cutoff) | `paykit-lib` / `paykit-sdk` v0.2 normative Rust data models, `/pub/pubky-dispatch/v1/identity.json` and `/pub/pubky-dispatch/v1/apps/<app_id>.json` (`protocols.paykit`) discovery, 19 normative asset/unit/network endpoint entries, `PaymentRequest`/`PaymentProof`/`PaymentReceipt` (`cargo test --offline -p paykit-lib`; draft `routed-fill-v1` excluded from normative v0.2 conformance) | Pure unit/protocol crates only; no live Lightning/staging network calls |
| `pubky/pubky-homeserver` (`v0.20.0`, `pubky` SDK + `pubky-testnet`) | Dec 7, 2023 | **Pre-cutoff history exists** | Post-`v0.10`/`v0.20` breaking API tasks: path-addressed `https://_pubky.<z32>/storage/<z32><path>` (`GET /info`), quoted 44-char standard Base64 BLAKE3 ETags, `/events-stream` numeric `BIGINT` cursors (`<= i64::MAX`, max 50 users, max 5 paths, `live` incompatible with `reverse`), `signedApprovalV1` `:rwe` grants, `signer.signup`/`signin(ClientId)`, `EphemeralTestnet::builder()`, `/pub` vs `/priv` (`cache: 'no-store'`), `homeservercli` (`executed` tier) | **Strict temporal gate:** ONLY tasks derived from commits/APIs merged `>= 2025-06-01` (v0.10+ through v0.20.0) that break pre-2025 Pubky idioms |
| `pubky/pubky-social-specs` (`v1.0.0`) | Nov 26, 2024 | **Pre-cutoff history exists** | `v1.0.0` `/pub/social/v1/` builders, `buildTag(owner, targetUri, label)`, BLAKE3 `HashId`, `TimestampId`, `surface_oracle` validation (`cargo test --offline` + TS pkg tests) | **Strict temporal gate:** ONLY v1.0.0 post-cutoff schema/API tasks (`commit_date >= 2025-06-01`), rejecting deprecated v0 `/pub/pubky.app/` tasks |
| `pubky/pubky-marketplace` | Aug 20, 2026 | Zero (born post-cutoff) | Isolated TypeScript/Pubky SDK utility and schema unit tests (`vitest run --project unit`) | Strict scope isolation: pure unit tests only, zero live Market services, zero Stripe/PayPal/external payment code |

#### `OL10` Deterministic 320-Task Three-Pool Architecture

To eliminate adaptive leakage on public repos AND achieve statistically rigorous promotion power, Experiment 2 partitions `320` deterministic tasks across three sealed pools:

1. **Pool A: Dev Calibration Suite (`60` tasks, open to contributors):** `30` live-executed `pubky-testnet` / `agent-skills` tasks + `30` deterministic URI/PKARR/`:rwe`/schema tasks. Used freely for prompt design, BM25 retrieval tuning, and training-data error analysis. Never counted toward adapter promotion.
2. **Pool B: Frozen Untouched Paired Pubky Confirmation Suite (`N = 200` tasks, sealed until candidate freeze):**
   - **`100` live-executed `pubky-testnet` and `pubky/agent-skills` tasks:**
     - Explicit **`40`-task `pubky/agent-skills` executed slice** (`20` TypeScript/Node + `20` Rust live roundtrips against `pubky-testnet` + `maintenance/verify.mjs`; Track C `C-07` draws its deterministic `20`-task smoke slice from this exact allocation).
     - **`60` live `v0.20` ecosystem execution tasks** spanning `pubky-homeserver` `v0.20`, `pubky-social-specs` `v1.0`, `@synonymdev/pubky-indexer` `v0.3`, `paykit-rs` `v0.2`, and `pubky-marketplace` unit suites.
   - **`100` deterministic protocol and schema tasks:** canonical `pubky://` URI parsing/canonicalization, PKARR `SignedPacket` DNS/wire validation, `:rwe` `AES-256-GCM` AAD and `signedApprovalV1` byte-budget verification, RFC 8785 JCS + strict RFC 8032 Ed25519 signing/verification, BLAKE3 `HashId`/`TimestampId` encoding, and `common-knowledge.*.v1` schema conformance.
   - **Single-Shot Freeze Rule and Cluster Tagging:** Every Pool B task carries an explicit `repo_family_id` (`pubky/agent-skills`, `pubky/pubky-homeserver`, `pubky/pubky-social-specs`, `pubky/pubky-indexer`, `pubky/paykit-rs`, `pubky/pubky-marketplace`) for repo/task-family cluster bootstrap uncertainty reporting ([`OL11`](../decisions.md)). Every candidate adapter and retrieval configuration is frozen and hashed BEFORE Pool B is unsealed for one clean confirmation run, preventing iterative overfitting to public repositories.
3. **Pool C: Frozen General Coding Non-Regression Floor (`N = 60` non-Pubky tasks):**
   - `30` standalone Rust algorithmic/data-structure/async unit-test tasks + `30` standalone TypeScript strict-mode unit-test tasks drawn exclusively from Ring 2 permissive `MIT`/`Apache-2.0` sources (such as MultiPL-E `MIT` subsets or clean-room Common Knowledge stdlib tasks), executed offline via `cargo test --offline` and `vitest run`.

#### Anti-Contamination Wall (AST + Token-Winnowing Decontamination)
- **Commit-SHA Freeze:** Every `ExperimentRecord` pins `train_cutoff_sha` and `eval_cutoff_sha` per upstream repository; training generation reads strictly `<= train_cutoff_sha` while Pool B tasks derive strictly from post-`train_cutoff_sha` commits or freshly authored clean-room specifications never exposed to synthetic generators.
- **Hardened Multi-Layer Decontamination (Defeating Identifier Renaming, Reformatting, `< 6`-Line Snippets, and Every-8th-Word Substitution):** Reject any candidate training example failing **any** of three checks against the entire `260`-task Pool B + Pool C suite (prompts, fixtures, and reference solutions):
  1. **Normalized AST-Token Winnowing:** Parse JS/TS/Rust/Python code to AST tokens with all user identifiers and string/numeric literals alpha-renamed to canonical placeholders (`ID`, `STR`, `NUM`), compute `5`-token winnowed fingerprints, and reject Jaccard overlap `>= 0.20`.
  2. **Short-Window Shingle Check:** Compute normalized `5`-gram token shingles over whitespace-collapsed lowercase text and reject Jaccard overlap `>= 0.15`.
  3. **Short-Snippet AST Match:** For code blocks shorter than `6` lines, reject any exact normalized AST-token subsequence match of length `>= 18` tokens against any Pool B/C reference file.

### 3.4 Head-to-Head Evaluation Protocol, `OL10` Statistical Power Table, and Honesty Gate

Evaluate `4` arms at each of `contextLength = 2048`, `4096`, and `8192` using identical prompts, two-container sandboxes, and deterministic decoding (`temperature = 0.0` greedy for canonical `pass@1`; secondary `temperature = 0.2`, `top_p = 0.95`, `n = 5` with fixed seeds `101..105` for `pass@5` variance bounds):

| Arm | Model Weights | Injected Context (`pubky/agent-skills`) | Purpose |
| --- | --- | --- | --- |
| **Arm 0: `base`** | `Qwen3-4B-Q4_0.gguf` | None (task specification + pinned `0.20.0` API target only) | Zero-shot baseline |
| **Arm 1: `base + docs`** | `Qwen3-4B-Q4_0.gguf` | Versioned deterministic BM25 retrieval CLI + prebuilt index over `pubky/agent-skills` `SKILL.md` + top reference chunks fitting `<= 50%` of active `contextLength` (`1024`, `2048`, or `4096` doc tokens) | Retrieval-only baseline; tests whether great docs beat weight adaptation |
| **Arm 2: `docs + adapter`** | `Qwen3-4B-Q4_0.gguf` + `--lora model.gguf` | Identical deterministic BM25 retrieval CLI, index, and docs budget as Arm 1 | Primary collective coding candidate |
| **Arm 3: `adapter_only` (Ablation)** | `Qwen3-4B-Q4_0.gguf` + `--lora model.gguf` | None | Isolates true parametric retention when context is tight (`contextLength = 2048`) |

#### `OL10` Quantitative Promotion Criteria (ALL Mandatory)
Compare Arm 2 (`docs + adapter`) against Arm 1 (`base + docs`) via paired contingency counts `(n10 = Arm 2 pass / Arm 1 fail, n01 = Arm 2 fail / Arm 1 pass)` on the **`N = 200` frozen Pool B confirmation suite**:

1. **Primary Confirmation Win (`OL10`):** Arm 2 beats Arm 1 by **`>= +8.0 pp` (`n10 - n01 >= 16` net paired wins on `N = 200`)** AND achieves **exact two-sided binomial McNemar `p < 0.05`** at the target context length (`4096` primary, and non-regressive at `2048` and `8192`).
2. **Executed-Tier Integrity:** On the `100`-task live-executed `pubky-testnet`/`agent-skills` subset of Pool B, Arm 2 achieves `n10_exec - n01_exec >= +6` net paired wins (`>= +6.0 pp`) and is non-regressive (`n10 - n01 >= 0`) on the `40`-task `agent-skills` slice.
3. **General Coding Non-Regression Floor (`OL10`):** On the **`N = 60` frozen Pool C** general Rust/TypeScript suite, Arm 2 incurs **`<= 2` net losses (`n01 - n10 <= 2`, `<= 3.33 pp`)** relative to Arm 0 (`base`).
4. **Runtime Overhead Bound:** Tokens/sec latency with `--lora` on standalone `llama.cpp` degrades by **`<= 15%`** relative to Arm 1.

#### Python-Verified Exact Two-Sided McNemar Statistical Power Table (`N = 200`, `alpha = 0.05`, Synced with Amended `OL10`)

Verified exactly via unconditional trinomial summation over `(n10, n01)` in Python (reporting both pure exact two-sided binomial McNemar power `p < 0.05, n10 > n01` and the combined `OL10` dual promotion gate `observed n10 - n01 >= 16 AND exact two-sided binomial p < 0.05`):

| Paired Discordance `q = p10 + p01` | Power at True `+6.0 pp` (Pure / Combined) | Power at True `+8.0 pp` (Pure / Combined) | Power at True `+10.0 pp` (Pure / Combined) | Power at True `+12.0 pp` (Pure / Combined) | 80%-Power MDE (Pure / Combined) | Null Type-I Error (`delta = 0`, Combined) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10.0%` | `73.35%` / `21.00%` | `96.45%` / `53.67%` | `100.00%` / `85.69%` | N/A (`delta > q`) | `6.5 pp` / `9.6 pp` | `0.030%` (`0.0301%`) |
| `12.0%` | `63.27%` / `23.16%` | `90.50%` / `53.55%` | `99.35%` / `83.15%` | `100.00%` / `97.33%` | `7.1 pp` / `9.8 pp` | **`0.083%`** (`0.0828%`) |
| **`16.0%` (`OL10` design point)** | `49.77%` / `26.39%` | **`77.68%` / `53.27%`** | **`94.39%` / `79.39%`** | **`99.41%` / `94.52%`** | **`8.3 pp` / `10.1 pp`** | **`0.312%`** (`0.3116%`) |
| `20.0%` | `41.88%` / `28.71%` | `67.70%` / `53.02%` | `87.53%` / `76.69%` | `97.04%` / `91.99%` | `9.2 pp` / `10.4 pp` | `0.713%` (`0.7134%`) |
| `25.0%` | `34.88%` / `30.46%` | `57.75%` / `52.44%` | `78.68%` / `73.99%` | `92.17%` / `89.22%` | `10.2 pp` / `10.7 pp` | **`1.367%`** (`1.3675%`) |
| `30.0%` | `29.79%` / `29.28%` | `49.88%` / `49.22%` | `70.34%` / `69.66%` | `86.10%` / `85.55%` | `11.2 pp` / `11.3 pp` | `1.805%` (`1.8053%`) |

*(Interpretation, aligned verbatim with amended [`OL10`](../decisions.md): At `N = 200` and `q = 16%` paired discordance, pure exact two-sided binomial McNemar power is **`77.68%`** at true `+8.0 pp` and reaches `>= 80%` at `+8.3 pp`. Adding the observed point-gain floor `>= +8.0 pp` (`>= 16` net paired wins) on top of exact two-sided `p < 0.05` drives null Type-I error down to **`0.312%`**, yields **`53.27%`** combined power when the true lift sits right on the `+8.0 pp` threshold, achieves an `80%`-power combined minimum detectable true effect of **`+10.1 pp`**, and delivers `94.52%` combined power at true `+12.0 pp`. On the `N = 60` general floor, the `<= 2` net-loss rule rejects a true `-10 pp` regression with `85.17%` to `94.70%` probability across `q = 10%..20%`.)*

#### Mandatory Supplementary Experiment 2 Reporting (`OL11`)
Alongside the primary `OL10` exact two-sided McNemar binomial test (`N = 200`, `>= +8.0 pp`, `p < 0.05`, `<= 2` general net losses), every signed Experiment 2 evaluation ledger and `ReproductionAttestation` MUST also report:
1. **Repo / Task-Family Cluster Bootstrap Uncertainty:** Resample `repo_family_id` clusters (10,000 stratified cluster-bootstrap draws) across Pool B and report the `95%` cluster-bootstrap confidence interval for Arm 2 minus Arm 1 (`pass@1`) so single-repository correlation cannot mask generalization variance.
2. **Human Review Cost (`review_hours`):** Log exact cumulative human curation and review effort (`review_hours`, numeric hours rounded to `0.1`) spent assembling and auditing the candidate dataset/documentation pack, enabling transparent cost-per-lift comparison against plain documentation curation.

#### Enforced Honesty Rule and Documentation-Only `ReleaseRecord` (`PG-P1-14`, `OL12`)
- If Arm 1 (`base + docs`) ties or beats Arm 2 (`docs + adapter`), OR Arm 2 fails any criterion above, Common Knowledge **MUST NOT ship the LoRA adapter** as the recommended release.
- Instead, Common Knowledge publishes a schema-valid **`ReleaseRecord`** (`common-knowledge.release.v1`) with **`release_kind = "documentation_bundle"`** (where training-only fields `source_checkpoint_uri`, `source_bundle_merkle_blake3`, and `dataset_manifest_blake3` are omitted/null per `common-knowledge-v1.md`'s conditional schema, while `artifacts[]` pins the versioned `pubky/agent-skills` documentation bundle, deterministic BM25 retrieval CLI + prebuilt index, tokenizer/chat template, exact prompt templates, decoding config, `LICENSE`, `NOTICE`, and `ATTRIBUTIONS.jsonl`), alongside a signed `ReproductionAttestation` (`verdict = "pass"`) publishing the complete 4-arm evaluation ledger, cluster-bootstrap CIs, `review_hours`, and negative adapter findings candidly. Per [`OL12`](../decisions.md), this outcome also triggers an automatic retrieval-first pivot for Phase 1 (`Experiment 2B`) Research Perspectives (Section 3.7).

### 3.5 Execution-Grounded Synthetic Filtering, Case C Quarantine, and Hardened `SCRUB-01`..`SCRUB-08` Checklist (`OL11`, `OL13`)

#### Execution-Grounded Synthetic Trace Filter, Case C Conflict Quarantine, and Zero-RCE Tag Boundary
Contributor-submitted or synthetically generated `(system, user, assistant)` SFT examples (JSONL for `--assistant-loss-only`) enter the verified pool **only** if they pass six deterministic gates inside the two-container isolated sandbox:
1. **License & Provenance Gate (`OL9`):** Source repository commit SHA and prompt author carry an explicit Ring 2 permissive SPDX tag (`MIT`, `Apache-2.0`, `BSD-*`); zero headerless copied copyleft code, proprietary SDKs, `ODbL-*`, or `CC-BY-NC` traces.
2. **Zero-RCE Discovery-Only Tag Boundary (`OL11`, `OL13`):** Social tags under `/pub/social/v1/tags/` (`pubky-social-specs` `v1.0.0`) and optional `pubky-nexus` / Nexus Scout lookups are untrusted candidate-discovery hints ONLY. A social tag NEVER authorizes code execution, NEVER bypasses `code_pin.container_digest_sha256` or `ck-verifier`, and NEVER triggers a Credible-Exit hard violation.
3. **Hardened Redaction Scrubber Gate (`ck scrub`):** Zero unresolved hits across all four decoded views of `ck scrub` (`SCRUB-01` through `SCRUB-08`, including the unsalted private-answer hash ban). Contributors run **`ck scrub --preview`** locally to inspect exact redaction diffs and rule hits before signing or publishing any example.
4. **AST + Token-Winnowing Decontamination Gate:** Passes all three contamination checks in Section 3.3 against the entire `260`-task Pool B + Pool C confirmation/regression suite.
5. **Evaluator-Owned Execution Oracle (Strictly Isolated Inside `ck-candidate`, Zero Case A Bypass):** Every synthetic or contributor candidate code block compiles and executes **strictly inside unprivileged `ck-candidate`** (UID `65532`, NEVER inside `ck-verifier` where PostgreSQL 18 and admin port `6288` reside), connecting over the `--internal` bridge strictly to public homeserver ports `6286`/`6287` (and non-admin local relay/DHT ports where required). Candidate code MUST compile cleanly (`tsc --noEmit` or `cargo clippy --all-features -- -D warnings`) AND pass **evaluator-authored** assertions (never candidate-authored assertions) mounted `:ro` and verified by pre/post `SHA-256` oracle hashes in `ck-verifier`, with exit code `0` and corroborated stdout evidence. **Zero Case A author-only bypass:** maintainer approval or positive tags NEVER exempt an example from deterministic `ck-verifier` / `ck-candidate` execution.
6. **Case C Contradicting-Example Quarantine, Deduplication, and Selection Audit (`OL11`):**
   - **Case C Conflict Quarantine:** If any candidate task/correction pair has a verified failing rerun (`verdict = "hard_fail"` or non-zero `ck-candidate` exit) despite positive tags/approvals, OR two submissions assert mutually contradicting patches/expected outputs for the same canonical task specification, **quarantine the conflicting pair out of the training set unconditionally**. Additional positive endorsements or tags NEVER clear an unresolved Case C conflict; resolution requires a fresh deterministic passing execution recorded under a new signed `ContributionRecord`.
   - **Selection Provenance Audit (`selection_report.jsonl`):** Log every accepted and excluded/quarantined example ID with its exact machine-readable reason (`case_c_conflict`, `verifier_fail`, `scrub_reject`, `decontam_hit`, `spdx_reject`, `duplicate`) into `selection_report.jsonl` (FileSet role `"selection_report"` carried in `BEP 52`/`BEP 19` bundles, referenced via optional `DatasetManifest.selection_provenance` to keep homeserver manifests within the 20 MB Homegate budget).
   - **Deduplication and Diversity Cap:** Apply exact SHA-256 + MinHash (`threshold = 0.85`) deduplication across the pooled dataset, and cap any single contributor Pubky key to `<= 35%` of total training examples in a pooled round.

#### Hardened `ck scrub` Pipeline (`SCRUB-01` through `SCRUB-08`, Pinned Unicode 16.0.0 & `--preview`)

Contributors inspect candidate records locally via **`ck scrub --preview`** (non-mutating dry run emitting per-field line diffs, matched rule IDs, and exit code `0` only when clean) before signing or publishing. To defeat obfuscation, split-string concatenation, Unicode smuggling, symlink escapes, digest false positives, and private-answer hash reversal, `ck scrub` MUST enforce **canonical `realpath` containment** (rejecting all symlinks, hardlinks with `st_nlink > 1`, FIFO/device files, and `..` paths) and scan **four deterministic representations** of every file with strict resource limits (`max_decode_depth = 3`, `max_expanded_bytes = 2 MiB`, `max_cpu_ms = 500` per file):
1. Raw UTF-8 bytes
2. **Unicode NFKC-normalized** text after stripping **every code point carrying the pinned Unicode 16.0.0 `Default_Ignorable_Code_Point` property** from `DerivedCoreProperties.txt` (enforced via Python `regex` `\p{Default_Ignorable_Code_Point}` / Rust `unicode-security` backed by a SHA-256-pinned `DerivedCoreProperties-16.0.0.txt` lookup table; never a handwritten partial range list), which automatically catches `U+FEFF`, `U+00AD`, `U+034F`, `U+061C`, `U+115F..U+1160`, `U+17B4..U+17B5`, `U+180B..U+180F`, `U+200B..U+200F`, `U+202A..U+202E`, `U+2060..U+206F`, **`U+3164`** (Hangul Filler), `U+FE00..U+FE0F`, **`U+FFA0`** (Halfwidth Hangul Filler), **`U+FFF0..U+FFF8`**, **`U+1BCA0..U+1BCA3`** (Shorthand Format Controls), **`U+1D173..U+1D17A`** (Musical Symbol Format Controls), and Unicode tag characters `U+E0000..U+E0FFF`.
3. **Recursively decoded** Base64, Base64url, hex, and URL-percent-encoded substrings (depth `<= 3`)
4. **AST string-constant-folded** JS/TS/Rust/Python literals (evaluating `"ghp_" + "..."`, template literals, and byte-array joins prior to regex/entropy inspection)

| Check ID | Target Pattern / Artifact | Action and Context-Aware Exception Rule |
| --- | --- | --- |
| `SCRUB-01` | Ed25519 / Pubky private keys (64-char hex secrets, `nsec1...`, BIP-39 12/24-word mnemonics, `.pkarr` / `sample_recovery.key` blobs) | **Hard reject.** *Context-aware digest allowlist:* do NOT false-positive on legitimate 64-char hex digests inside explicitly named manifest/hash fields (`sha256`, `blake3`, `bundle_merkle_blake3`, `dataset_manifest_blake3`, `infohash_v2`, `pieces_root`, `commit_sha`) or documented zero-seed testnet pubkey `8pinxxgqs41n4aididenw5apqp1urfmzdztr8jt4abrkdn435ewo`; reject any 64-char hex near key/secret/seed/sk/priv/keypair identifiers or raw uncontextualized key constructors. |
| `SCRUB-02` | Pubky session secrets (`<52-char-z32>:<cookie>`), signup tokens (`XXXX-XXXX-XXXX`), `X-Admin-Password` values, and `TEST_PUBKY_CONNECTION_STRING` carrying non-empty passwords | **Hard reject** (mitigates `pubky-testnet` `0.18.0` connection-string echo leak and admin credential leakage) |
| `SCRUB-03` | Cloud/VCS/LLM credentials (GitHub `ghp_`/`github_pat_`, AWS `AKIA`, bearer JWTs, PEM private keys `-----BEGIN * PRIVATE KEY-----`, `.env` secrets, including split/encoded forms caught by Views 3 & 4) | **Hard reject** |
| `SCRUB-04` | PII (non-example email addresses outside `@example.com`/`@example.org`, E.164 phone numbers, government ID patterns) | **Hard reject** or deterministic placeholder substitution (`user@example.com`) verified not to break tests |
| `SCRUB-05` | Local machine leakage (`/Users/<name>/`, `/home/<name>/`, `C:\Users\<name>\`, private RFC1918 IPs other than `127.0.0.1`, LAN hostnames) | **Rewrite** to canonical `/workspace/...` and `127.0.0.1` + re-verify compilation |
| `SCRUB-06` | Prompt-injection markers, any stripped Unicode 16.0.0 `Default_Ignorable_Code_Point` / bidi / tag control chars detected in View 2, and malicious shell payloads (`curl \| sh`, reverse shells, `/etc/shadow` reads) | **Hard reject** |
| `SCRUB-07` | Any non-allowlisted SPDX / restrictive license header (`GPL-*`, `LGPL-*`, `AGPL-*`, `MPL-*`, `EPL-*`, `CDDL-*`, `SSPL-*`, `BUSL-*`, `GFDL-*`, `CC-BY-SA-*`, `CC-BY-NC-*`, `CC-BY-ND-*`, `ODbL-*`, `All Rights Reserved`) OR headerless external code lacking verified Ring 2 origin commit SHA + permissive SPDX provenance | **Hard reject** (`OL4`, `OL9`) |
| `SCRUB-08` | **Unsalted public hashes over private holdout oracle answers or private prompts/answers** (for example, `answer_sha256`, `expected_output_blake3`, or bare digests of short private responses in public manifests, `selection_report.jsonl`, or tags) | **Hard reject (`OL11`):** hashing a low-entropy private answer does NOT make it safe to publish; private holdout oracle answers remain sealed inside private/encrypted storage until single-shot confirmation, and public records commit only to full encrypted/salted bundle commitments or post-eval pass/fail verdicts. |

Wave 1 CI includes a mandatory adversarial scrubber test suite verifying split-string PEM/token concatenation, nested Base64/hex encoding, credential-splitting via **`U+3164`**, **`U+FFA0`**, **`U+FFF0..U+FFF8`**, **`U+1BCA0..U+1BCA3`**, **`U+1D173..U+1D17A`**, `U+FEFF`, and tag characters, symlink/hardlink escape attempts, copyleft headers, unsalted private-answer hash leaks (`SCRUB-08`), `ck scrub --preview` non-mutating output, and legitimate SHA-256/BLAKE3 manifest-digest preservation.

### 3.6 Multi-Contributor Combination: Verified Dataset Pooling vs LOCKED `ck merge` (`OL6`)

Common Knowledge evaluates every individual contributor's adapter separately first, then combines winning contributions via two deterministic Ring 1 `Apache-2.0` paths (explicitly banning `LGPL-3.0` `mergekit`):

1. **Primary Path: Verified Dataset Pooling + Clean Retrain:**
   - Collect all execution-verified, scrubbed JSONL datasets referenced by passing `ContributionRecord` manifests whose individual adapters beat Arm 1 (`base + docs`) or demonstrated positive per-domain lift on Pool A.
   - Union the datasets, run `ck scrub` + global MinHash deduplication + AST/winnowing decontamination against Pools B and C, pin the pooled `dataset_manifest_blake3` (`DatasetManifest`), and run one clean deterministic LoRA training pass on `Qwen3-4B-Q4_0.gguf` (`--lora-seed 202601`).
   - **Why Primary:** Eliminates cross-adapter subspace interference, guarantees exact reproducibility from public data + seed, and keeps the final adapter rank compact (`r = 16`).
2. **Secondary Path: LOCKED Ring 1 `Apache-2.0` Full-Delta `B @ A` TIES-DARE Merge (`ck merge`, 1-for-1 with [`docs/spec/common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md) Section 4.5.2):**
   - Used when contributors publish passing LoRA adapters (`model.gguf` or `adapter_model.safetensors`) without full raw traces or for rapid ablation across specialist adapters.
   - **Mathematical Invariant:** Never linearly average raw low-rank matrices `A_i` and `B_i` independently, because `(\sum B_i)(\sum A_i)` introduces destructive cross-terms `B_i A_j` (`i != j`).
   - **Exact Cross-Spec Contract (Single-Threaded Deterministic CPU IEEE-754 `float64`):**
     1. Assert identical `base_model_sha256` across all input adapters (architecture-only fallback forbidden), reject duplicate `adapter_sha256` entries, reject `NaN`/`Inf` and invalid domains (`w_k < 0`, `sum(w_k) <= 0`, `drop_rate` outside `[0, 1)`, `density` outside `(0, 1]`, `lambda <= 0`), and **sort all `M` input adapters strictly in ascending lexicographic order of lowercase 64-char hex `adapter_sha256`**.
     2. Stream one canonical target tensor `layer_name` at a time (**GPU matmul is strictly forbidden in `ck merge`**). Materialize exact single-threaded CPU IEEE-754 `float64` (`f64`) dense deltas \(\Delta W_i^{(m)} = \text{scale}_i (B_i^{(m)} A_i^{(m)})\) (supporting standard `alpha_i / r_i` and `rslora` `alpha_i / sqrt(r_i)`) using **Kahan-Babushka-Neumaier (KBN) compensated summation** across the inner rank contraction `sum_{k=0..r_i-1} B_i[row, k] * A_i[k, col]`.
     3. **DARE (`BLAKE3 XOF`):** Derive the per-adapter, per-layer mask stream verbatim as `BLAKE3_XOF(b"common-knowledge-dare-v1\x00" || utf8(merge_seed_hex) || b"\x00" || utf8(adapter_sha256) || b"\x00" || utf8(layer_name))` (where `merge_seed_hex` and `adapter_sha256` are lowercase 64-char hex strings and `layer_name` is the canonical target tensor name), reading `d_out * d_in` `uint32_le` words in strict row-major `[d_out, d_in]` order (`keep = 1` iff `word >= ceil(drop_rate * 2^32)`), and rescale by `1 / (1 - drop_rate)` in CPU `f64`.
     4. **TIES & Compensated Reductions:** Trim top `floor(density * numel)` entries by `|val|` (breaking exact magnitude ties by ascending row-major `(row, col)` index), then execute all cross-adapter `linear`, TIES sign-mass (`elect_sign`), and disjoint-mean reductions strictly on **CPU in single-threaded IEEE-754 `float64` (`f64`) using sequential Kahan-Babushka-Neumaier (KBN) compensated summation** in sorted `adapter_sha256` order (eliminating cross-GPU/thread reduction non-associativity). Output `0.0` wherever `denom == 0.0`.
     5. **Deterministic SVD & Hard Per-Layer Energy Floor (`--min-energy >= 0.95`):** If `||Delta_merged||_F == 0`, emit exact zero `A_out`/`B_out` (`retained_frobenius_energy_sq = 1.0`). Otherwise:
        - For `min(d_out, d_in) <= 4096` (covers all `Qwen3-4B` layers): compute **primary deterministic single-threaded CPU `f64` LAPACK `dgesdd`** thin SVD (`full_matrices = False`).
        - For oversized layers with `min(d_out, d_in) > 4096`: compute **fallback deterministic randomized Halko-Martinsson-Tropp (HMT) SVD** (`q = 2` power iterations, `p = 16` oversampling columns, `l = r_out + 16`), streaming `BLAKE3_XOF(b"common-knowledge-svd-v1\x00" || utf8(merge_seed_hex) || b"\x00" || utf8(layer_name))` in **strict row-major `(row, col)` order** (`row` outer `0 .. in_dim - 1`, `col` inner `0 .. l - 1` stepping by `2`). For each pair `(col, col + 1)` in row `row`, read two consecutive `uint64_le` words `(w_1, w_2)` (`16 B`), map strictly into open `(0, 1)` via the exact 53-bit odd-integer midpoint formula `u_1 = (f64(w_1 >> 12) + 0.5) * 2.0^-52` and `u_2 = (f64(w_2 >> 12) + 0.5) * 2.0^-52` (equivalently `f64(((w_i >> 12) << 1) | 1) * 2.0^-53`, guaranteeing `2^-53 <= u_i <= 1.0 - 2^-53` with zero IEEE-754 round-to-nearest-even `1.0` overflow and zero `0.0` endpoint), compute `r = sqrt(-2.0 * ln(u_1))`, `z_0 = r * cos(2.0 * pi * u_2)`, `z_1 = r * sin(2.0 * pi * u_2)`, and assign `Omega[row, col] = z_0` and `Omega[row, col + 1] = z_1` when `col + 1 < l` (discarding `z_1` at `col = l - 1` if `l` is odd before starting `row + 1` on the next `16 B` pair from the continuous XOF stream), using single-threaded CPU `f64` KBN matmuls and Householder QR.
          - **Pinned `test_merge_ties_dare.py` HMT SVD XOF Golden Vector** (`merge_seed_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"`, `layer_name = "blk.0.attn_q.weight"`, first `32 B` XOF `cd7f7daf0c2cf676f02d4879edea98a1dc46dd7bdedc89d661a0e8454216c7eb`, matching [`docs/spec/common-knowledge-runtime-p2p.md`](common-knowledge-runtime-p2p.md) Section 5.4 verbatim):
            - `w_1 = 0x76f62c0caf7d7fcd`, `w_2 = 0xa198eaed79482df0`, `w_3 = 0xd689dcde7bdd46dc`, `w_4 = 0xebc7164245e8a061` (exact bit match)
            - `u_1 = 0x1.dbd8b032bdf5ep-2` (`0.46469378766732017`), `u_2 = 0x1.4331d5daf2905p-1` (`0.6312395887155452`), `u_3 = 0x1.ad13b9bcf7ba9p-1` (`0.83804111892446997`), `u_4 = 0x1.d78e2c848bd15p-1` (`0.92100657575602674`) (exact `f64` bit match)
            - `Omega[0, 0] = -0x1.ae4ec5bafa1e6p-1` (`-0.84044473559793853`), `Omega[0, 1] = -0x1.d17173497b706p-1` (`-0.90906868240355787`), `Omega[0, 2] = 0x1.0ba2a613cb264p-1` (`0.52272528640385163`), `Omega[0, 3] = -0x1.21dfd25ccbb3bp-2` (`-0.28308037463550634`) (`abs_diff <= 1e-15` cross-libm tolerance).
        - Apply **canonical singular-vector sign fixing** (forcing the largest-magnitude coordinate in each column of `U` positive, breaking ties by lowest row index), set `B_out = U_r sqrt(Sigma_r)`, `A_out = sqrt(Sigma_r) V_r^T`, `alpha_out = r_out`, enforce the **hard per-layer energy floor `--min-energy >= 0.95` (`[0.95, 1.0]`, default `0.95`, aborting with exit code `25` if any adapted layer falls below `min_energy`; passing `--min-energy < 0.95` fails closed at CLI parse time with exit code `2`, verified by mandatory negative CLI conformance test `ck merge --min-energy 0.94` exiting with code `2`)**, export dual `adapter_model.safetensors` + `model.gguf` strictly via Ring 1 **`ck lora export-gguf`**, and gate publication on the full Pool B + Pool C `OL10` confirmation run.

### 3.7 Phase 1 (`Experiment 2B`) Research Perspectives Staging and Retrieval-First Pivot (`OL11`, `OL12`, `OL13`)

Per [`OL11`](../decisions.md), [`OL12`](../decisions.md), and [`OL13`](../decisions.md), interactive Pubky Research Perspectives stage cleanly into **Phase 1 (`Experiment 2B`)** immediately after Phase 0 Waves 1 through 3 pass Track C:
- **Staged Phase 1 Capabilities:** Forkable signed declarative `PerspectiveRule` ASTs (never executing raw LLM Cypher), `ck perspective diff` ("Compare selections"), pre-training dataset-diff short-circuiting, "Follow this problem" nightly idle-GPU volunteer matching (`PrivateNodePolicy` v1.1), a 3-arm Perspective ablation, and Perspective Track C disconnect coverage.
- **Automatic Retrieval-First Pivot (`OL12`):** Whenever candidate LoRA adapters fail to clear the full [`OL10`](../decisions.md) promotion gate over `base + docs` in Phase 0 Experiment 2 (including ties, insufficient margin `< +8.0 pp`, `p >= 0.05`, `> 2` general net losses, or `base + docs` outright wins), Phase 0 ships a `documentation_bundle` `ReleaseRecord` and Phase 1 (`Experiment 2B`) Research Perspectives **automatically pivot to curating versioned BM25 documentation packs and held-out coding benchmarks** rather than LoRA training sets.
- **Untrusted Accelerator & Optional Display Boundary (`OL13`):** Optional `pubky-nexus` / Nexus Scout discovery remains strictly opt-in and untrusted (requiring local strict RFC 8032 Ed25519 + `OL9` verification and `@synonymdev/pubky-indexer` fallback, banning `ODbL-*`/web ingestion), and `pubky/pinakes` (`MIT`) stays untouched in Phase 0 (revisited in Phase 1+ strictly as an optional digest-pinned UI display profile, never replacing file digests with repo-only Hugging Face cards).

---

## 4. Track C: Launch Gate Specification (Credible-Exit Disconnect Drill Runbook)

Track C is the mandatory binary launch gate before Common Knowledge activates mainnet Paykit sponsorships (`OL8`) or scales model size beyond Phase 0. It proves empirically that an unrelated outside party can discover, retrieve, verify, resume, fork, and execute both Experiment 1 and Experiment 2 when Synonym homeservers, Nexus, Synonym PKARR relays/bootstraps, external catalogs, Hugging Face, and the original coordinator disappear simultaneously.

### 4.1 Mandatory Independent Test Topology and Cold-Cache Attestation

| Machine / Role | Owned By | State at Start of Drill | Network Connectivity During Drill |
| --- | --- | --- | --- |
| **Disconnected Infrastructure (Blocked)** | Synonym homeserver & Nexus, Synonym PKARR relays (`pkarr.pubky.app`, `pkarr.pubky.org`) & bootstrap (`relay.pkarr.org`), Tether/QVAC registries, `huggingface.co` / `hf.co`, original Experiment 1 coordinator/lighthouse | Online or offline externally, **100% kernel-unreachable from `clean-exit-node` and `observer-node`** | Kernel-dropped via `inet` IPv4 + IPv6 `nftables` sets on BOTH `output` and container `forward` chains + local DNS sinkhole |
| **Independent Community Infrastructure (MANDATORY)** | Non-Synonym operators (independent VPS + residential peer + independent mirror host) | (a) `>= 2` independent BitTorrent v2 (`BEP 52`) seeders announcing Experiment 1 & 2 bundles on Mainline DHT (`btih_v2[0..20]`); (b) **`>= 1` mandatory independent non-Synonym static HTTPS `BEP 19` Range mirror** (required by `common-knowledge-v1.md` and `C-03`); (c) `>= 1` independent non-Synonym **open-registration `pubky-homeserver` `v0.20.0`** (accepting fresh-identity signup with zero invite token and zero Synonym admin); (d) `>= 2` independent non-Synonym Mainline DHT bootstrap nodes for the hermetic DHT proof | Reachable over direct IP / independent DHT; zero Synonym domains |
| **Clean Outside Machine (`clean-exit-node`)** | Unrelated fresh VM or bare-metal GPU host | Fresh OS + open `ck` CLI + standalone `llama.cpp` + Ring 2 Python PyTorch/`safetensors` runtime. **Cold-Cache Attestation (mandatory pre-Step-1 receipt):** prove empty `~/.cache/huggingface`, `~/.cache/pip`, `~/.cargo/registry`, `~/.npm`, `$CK_HOME/store`, verify container image digests hold zero baked model weights or eval fixtures, and zero Synonym/HF auth tokens. Holds **only** `PROJECT_PUBKY` and one exported signed JSON `CheckpointManifest` / `ReleaseRecord` backup file. | Restricted by `ck-disconnect-drill-isolate.sh` during Steps 1 through 4; escalated to total `--network none` air-gap for Step 5 |
| **Third-Party Observer (`observer-node`)** | Separate independent machine/container | Subscribed to the project via `@synonymdev/pubky-indexer` `0.3.0` (`CommonKnowledgeDomain`) under the same Synonym disconnect policy, holding the auto-pause FSM in `PAUSED` state | Resolves `_pubky.<FORK_PUBKY>` via independent Mainline DHT PKARR, validates complete fork chain, transitions `PAUSED` to `FORKED` upon explicit operator approval |

### 4.2 Step 0: Hardened IPv4 + IPv6 + Forward `nftables`, Wildcard `dnsmasq` Sinkhole, Default-Drop HTTP/Proxy, and Multi-Chain Drop Proof

Execute as root on both `clean-exit-node` and `observer-node` before Step 1. This script:
1. Forces ALL DNS exclusively to a local `127.0.0.1:53` `dnsmasq` wildcard sinkhole (`no-resolv`, NXDOMAIN on `pubky.app`, `pubky.org`, `pkarr.org`, `huggingface.co`, `hf.co`, `synonym.to`, `qv.ac`, `tether.io`, forwarding only allowlisted non-Synonym mirror/homeserver domains or static `/etc/hosts`), dropping ALL other outbound TCP/UDP port `53` and `853` traffic on both `output` and container `forward` chains.
2. Default-drops ALL outbound TCP/UDP ports `80`, `443`, `3128`, `8080`, and `1080` except to explicitly pinned non-Synonym `BEP 19` mirror + independent non-Synonym homeserver IP sets (`@allowed_https_v4` / `@allowed_https_v6`), blocking hardcoded HTTP/SOCKS proxies, DoH endpoints, and unpinned HTTPS hosts simultaneously.
3. Requires non-empty `@blocked_v6` IPv6 drop sets whenever host IPv6 is enabled (or enforces `sysctl -w net.ipv6.conf.all.disable_ipv6=1` plus an `inet` IPv6 default-drop policy on `output` and `forward` chains so IPv6 can never silently bypass isolation).
4. Proves isolation by asserting **non-zero kernel drop-counter deltas across `blocked_v4` (`output` + bridged container `forward`) AND `blocked_v6` (`output` + IPv6 container `forward` whenever `sysctl -n net.ipv6.conf.all.disable_ipv6 != 1`)** for **every** blocked Synonym/PKARR/Hugging Face/coordinator endpoint.

```bash
#!/usr/bin/env bash
# ck-disconnect-drill-isolate.sh
# Hermetically blocks Synonym (incl. pkarr.pubky.app, pkarr.pubky.org, relay.pkarr.org),
# Hugging Face, catalogs, coordinator, unpinned HTTP/HTTPS/proxies, and external DNS/DoH/DoT.
set -euo pipefail

ORIG_COORDINATOR_IPV4="${ORIG_COORDINATOR_IPV4:?Set ORIG_COORDINATOR_IPV4}"
ORIG_COORDINATOR_IPV6="${ORIG_COORDINATOR_IPV6:-}"
ORIG_HOMESERVER_IPV4S="${ORIG_HOMESERVER_IPV4S:?Set comma-separated Synonym homeserver/Nexus/relay IPv4s}"
ORIG_HOMESERVER_IPV6S="${ORIG_HOMESERVER_IPV6S:-}"
ALLOWED_MIRROR_IPV4S="${ALLOWED_MIRROR_IPV4S:?Set comma-separated pinned non-Synonym BEP 19 mirror/homeserver IPv4s}"
ALLOWED_MIRROR_IPV6S="${ALLOWED_MIRROR_IPV6S:-}"
ALLOWED_MIRROR_DOMAINS="${ALLOWED_MIRROR_DOMAINS:-}"
UPSTREAM_RESOLVER_IPV4="${UPSTREAM_RESOLVER_IPV4:-127.0.0.53}"
DISABLE_IPV6="${DISABLE_IPV6:-0}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 DO_NOT_TRACK=1
export CK_PKARR_RELAYS="none"

BLOCKED_DOMAINS=(
  "homeserver.pubky.app" "nexus.pubky.app" "nexus-scout.pubky.app"
  "pkarr.pubky.app" "pkarr.pubky.org" "relay.pkarr.org"
  "pubky.app" "pubky.org" "pkarr.org" "synonym.to"
  "staging.pubky.app" "dispatch.staging.pubky.app"
  "huggingface.co" "hf.co" "cdn-lfs.huggingface.co" "cdn-lfs-us-1.huggingface.co" "cdn-lfs.hf.co"
  "tether.io" "qv.ac" "www.qv.ac" "qvac.tether.io" "registry.qvac.tether.io"
  "pypi.org" "files.pythonhosted.org" "crates.io" "index.crates.io" "static.crates.io" "registry.npmjs.org"
)

# 1. Clear any prior drill table and resolve blocked A/AAAA records BEFORE switching host resolver to local sinkhole
nft delete table inet ck_drill 2>/dev/null || true
RESOLVED_V4=("${ORIG_COORDINATOR_IPV4}")
RESOLVED_V6=()
[ -n "${ORIG_COORDINATOR_IPV6}" ] && RESOLVED_V6+=("${ORIG_COORDINATOR_IPV6}")
IFS=',' read -ra HS4 <<< "${ORIG_HOMESERVER_IPV4S}"
for ip in "${HS4[@]}"; do [ -n "${ip}" ] && RESOLVED_V4+=("${ip}"); done
IFS=',' read -ra HS6 <<< "${ORIG_HOMESERVER_IPV6S}"
for ip in "${HS6[@]}"; do [ -n "${ip}" ] && RESOLVED_V6+=("${ip}"); done

for d in "${BLOCKED_DOMAINS[@]}"; do
  for ip4 in $(dig +short A "${d}" @"${UPSTREAM_RESOLVER_IPV4}" 2>/dev/null | grep -E '^[0-9]+\.' || true); do
    RESOLVED_V4+=("${ip4}")
  done
  for ip6 in $(dig +short AAAA "${d}" @"${UPSTREAM_RESOLVER_IPV4}" 2>/dev/null | grep ':' || true); do
    RESOLVED_V6+=("${ip6}")
  done
done

# 2. Write and launch executable wildcard dnsmasq sinkhole on 127.0.0.1:53
cat > /etc/dnsmasq.d/ck-drill.conf <<EOF
no-resolv
no-poll
listen-address=127.0.0.1
bind-interfaces
address=/pubky.app/
address=/pubky.org/
address=/pkarr.org/
address=/huggingface.co/
address=/hf.co/
address=/synonym.to/
address=/qv.ac/
address=/tether.io/
address=/pypi.org/
address=/files.pythonhosted.org/
address=/crates.io/
address=/index.crates.io/
address=/static.crates.io/
address=/registry.npmjs.org/
EOF
IFS=',' read -ra ALLOW_DOMS <<< "${ALLOWED_MIRROR_DOMAINS}"
for ad in "${ALLOW_DOMS[@]}"; do
  [ -n "${ad}" ] && echo "server=/${ad}/${UPSTREAM_RESOLVER_IPV4}" >> /etc/dnsmasq.d/ck-drill.conf
done
systemctl restart dnsmasq
printf 'nameserver 127.0.0.1\noptions edns0\n' > /etc/resolv.conf

# 3. Create inet nftables table covering host output AND container forward chains
nft delete table inet ck_drill 2>/dev/null || true
nft add table inet ck_drill
nft add set inet ck_drill blocked_v4 '{ type ipv4_addr; flags interval; }'
nft add set inet ck_drill blocked_v6 '{ type ipv6_addr; flags interval; }'
nft add set inet ck_drill allowed_https_v4 '{ type ipv4_addr; flags interval; }'
nft add set inet ck_drill allowed_https_v6 '{ type ipv6_addr; flags interval; }'

for ip in "${RESOLVED_V4[@]}"; do nft add element inet ck_drill blocked_v4 "{ ${ip} }" 2>/dev/null || true; done
for ip in "${RESOLVED_V6[@]}"; do nft add element inet ck_drill blocked_v6 "{ ${ip} }" 2>/dev/null || true; done
IFS=',' read -ra AM4 <<< "${ALLOWED_MIRROR_IPV4S}"
for ip in "${AM4[@]}"; do [ -n "${ip}" ] && nft add element inet ck_drill allowed_https_v4 "{ ${ip} }" 2>/dev/null || true; done
IFS=',' read -ra AM6 <<< "${ALLOWED_MIRROR_IPV6S}"
for ip in "${AM6[@]}"; do [ -n "${ip}" ] && nft add element inet ck_drill allowed_https_v6 "{ ${ip} }" 2>/dev/null || true; done

nft add chain inet ck_drill output '{ type filter hook output priority 0; policy accept; }'
nft add chain inet ck_drill forward '{ type filter hook forward priority 0; policy accept; }'

if [ "${DISABLE_IPV6}" = "1" ]; then
  sysctl -w net.ipv6.conf.all.disable_ipv6=1 >/dev/null
  sysctl -w net.ipv6.conf.default.disable_ipv6=1 >/dev/null
else
  if [ "${#RESOLVED_V6[@]}" -eq 0 ]; then
    echo "FAIL: IPv6 is enabled but blocked_v6 is empty; set ORIG_*_IPV6 or DISABLE_IPV6=1" >&2
    exit 1
  fi
fi

for ch in output forward; do
  # Allow loopback (includes local dnsmasq on 127.0.0.1:53)
  nft add rule inet ck_drill "${ch}" oifname "lo" accept
  # Explicit blocked IPv4 and IPv6 counters (checked individually in Step 4)
  nft add rule inet ck_drill "${ch}" ip daddr @blocked_v4 counter drop comment "ck_${ch}_blocked_v4"
  nft add rule inet ck_drill "${ch}" ip6 daddr @blocked_v6 counter drop comment "ck_${ch}_blocked_v6"
  [ "${DISABLE_IPV6}" = "1" ] && nft add rule inet ck_drill "${ch}" meta nfproto ipv6 counter drop comment "ck_${ch}_drop_all_v6"
  # Force ALL DNS strictly to 127.0.0.1:53 (drop all other outbound TCP/UDP 53 and DoT 853)
  nft add rule inet ck_drill "${ch}" ip daddr != 127.0.0.1 udp dport '{ 53, 853 }' counter drop comment "ck_${ch}_block_ext_dns_udp"
  nft add rule inet ck_drill "${ch}" ip daddr != 127.0.0.1 tcp dport '{ 53, 853 }' counter drop comment "ck_${ch}_block_ext_dns_tcp"
  nft add rule inet ck_drill "${ch}" meta nfproto ipv6 udp dport '{ 53, 853 }' counter drop comment "ck_${ch}_block_ext_dns_v6_udp"
  nft add rule inet ck_drill "${ch}" meta nfproto ipv6 tcp dport '{ 53, 853 }' counter drop comment "ck_${ch}_block_ext_dns_v6_tcp"
  # Default-drop outbound HTTP/HTTPS/proxy ports (80, 443, 3128, 8080, 1080) except to pinned non-Synonym mirrors
  nft add rule inet ck_drill "${ch}" ip daddr @allowed_https_v4 tcp dport '{ 80, 443 }' accept
  nft add rule inet ck_drill "${ch}" ip6 daddr @allowed_https_v6 tcp dport '{ 80, 443 }' accept
  nft add rule inet ck_drill "${ch}" tcp dport '{ 80, 443, 3128, 8080, 1080 }' counter drop comment "ck_${ch}_drop_http_proxy_tcp"
  nft add rule inet ck_drill "${ch}" udp dport '{ 80, 443, 3128, 8080, 1080 }' counter drop comment "ck_${ch}_drop_http_proxy_udp"
done

# 4. Assert non-zero kernel drop deltas across blocked_v4, blocked_v6 (if enabled), AND forward chains
get_drops() {
  local cmt="$1"
  nft -j list table inet ck_drill | python3 -c "import sys,json; d=json.load(sys.stdin); print(sum(e['counter']['packets'] for item in d['nftables'] if 'rule' in item and item['rule'].get('comment')=='${cmt}' for e in item['rule']['expr'] if 'counter' in e))"
}

# Probe EVERY unique blocked IPv4 from host (output chain) and from bridged test container (forward chain)
mapfile -t UNIQUE_V4 < <(printf '%s\n' "${RESOLVED_V4[@]}" | sort -u)
for ip4 in "${UNIQUE_V4[@]}"; do
  b="$(get_drops ck_output_blocked_v4)"
  nc -4 -z -w 1 "${ip4}" 443 2>/dev/null && { echo "FAIL: connected to blocked IPv4 ${ip4}" >&2; exit 1; }
  a="$(get_drops ck_output_blocked_v4)"
  [ "${a}" -gt "${b}" ] || { echo "FAIL: output blocked_v4 delta=0 for ${ip4}" >&2; exit 1; }

  # Bridged container forward-chain probe (do NOT mask podman run startup errors; tolerate only inner nc drop exit)
  fb4="$(get_drops ck_forward_blocked_v4)"
  podman run --rm --pull=never --network bridge alpine:3.21 sh -c 'nc -n -z -w 1 "$1" 443; rc=$?; [ "$rc" -ne 0 ]' sh "${ip4}"
  fa4="$(get_drops ck_forward_blocked_v4)"
  [ "${fa4}" -gt "${fb4}" ] || { echo "FAIL: forward blocked_v4 delta=0 (${fb4} to ${fa4}) for ${ip4}" >&2; exit 1; }
done

# Whenever IPv6 is NOT kernel-disabled, assert positive drop deltas on BOTH output AND container forward IPv6 chains
if [ "$(sysctl -n net.ipv6.conf.all.disable_ipv6)" != "1" ]; then
  mapfile -t UNIQUE_V6 < <(printf '%s\n' "${RESOLVED_V6[@]}" | sort -u)
  [ "${#UNIQUE_V6[@]}" -gt 0 ] || { echo "FAIL: kernel IPv6 active with empty blocked_v6 set" >&2; exit 1; }
  cleanup_v6_net() { podman network rm -f ck-probe-v6 >/dev/null 2>&1 || true; }
  trap cleanup_v6_net EXIT
  podman network exists ck-probe-v6 || podman network create --ipv6 --subnet fd00:c006::/64 ck-probe-v6 >/dev/null
  for ip6 in "${UNIQUE_V6[@]}"; do
    b6="$(get_drops ck_output_blocked_v6)"
    nc -6 -z -w 1 "${ip6}" 443 2>/dev/null && { echo "FAIL: connected to blocked IPv6 ${ip6}" >&2; exit 1; }
    a6="$(get_drops ck_output_blocked_v6)"
    [ "${a6}" -gt "${b6}" ] || { echo "FAIL: output blocked_v6 delta=0 for ${ip6}" >&2; exit 1; }

    # Matching IPv6 container-forward probe across EVERY blocked IPv6 endpoint (do NOT mask podman run errors)
    fb6="$(get_drops ck_forward_blocked_v6)"
    podman run --rm --pull=never --network ck-probe-v6 alpine:3.21 sh -c 'nc -n -z -w 1 "$1" 443; rc=$?; [ "$rc" -ne 0 ]' sh "${ip6}"
    fa6="$(get_drops ck_forward_blocked_v6)"
    [ "${fa6}" -gt "${fb6}" ] || { echo "FAIL: forward blocked_v6 delta=0 (${fb6} to ${fa6}) for ${ip6}" >&2; exit 1; }
  done
  cleanup_v6_net
  trap - EXIT
fi
echo "PASS: Step 0 IPv4 + IPv6 (output + forward across all endpoints) + dnsmasq sinkhole + default-drop HTTP/proxy verified"
```

### 4.3 Step-by-Step Verification Sequence (Steps 1 through 5)

#### Step 1: Independent Manifest, Hermetic Independent-DHT, and Public-Mainline Peer Discovery
Execute **both** manifest discovery paths plus **both** DHT proof modes on `clean-exit-node`:
- **Path 1A (Nexus-less Crawl via `@synonymdev/pubky-indexer` v0.3.0 `CommonKnowledgeDomain`):** Crawl independent non-Synonym community homeservers over path-addressed storage (`https://_pubky.<z32>/storage/<z32><path>`, `GET /info`), checking quoted 44-char standard Base64 BLAKE3 ETags and reading `/events-stream` with numeric Postgres `BIGINT` cursors (`<= i64::MAX`, max `50` users, max `5` paths, never combining `live` with `reverse`). Any browser `/priv/common-knowledge/v1/` policy or state reads pass `cache: 'no-store'` and decrypt with `:rwe` `AES-256-GCM` (`b"ck-priv-v1\x00"` 11 B wire prefix, versioned `AAD = "common-knowledge-priv-aes256gcm/v1|{owner_z32}|{full_storage_path}"`, exempting `/priv/common-knowledge/v1/index/8/`). Retrieve the latest `ProjectRecord`, `ExperimentRecord`, `DatasetManifest`, `CheckpointManifest`, `ReleaseRecord`, and WoT `ReproductionAttestation` records.
- **Path 1B (Cold-Start Saved Manifest Fallback):** Verify offline ingestion of a single saved signed JSON `CheckpointManifest` and `ReleaseRecord` with zero Pubky homeserver connectivity.
- **Canonical Signature Verification (Strict RFC 8032 Ed25519 over RFC 8785 JCS):** On both paths, verify every record's embedded `signature` object using `verify_strict` over `b"common-knowledge-record-v1\x00" || utf8(canonical_storage_path) || b"\x00" || utf8(jcs_without_signature)`. Reject any record relying on origin TLS, unsigned BLAKE3 hashes, or non-JCS carrying envelopes.
- **Two-Mode Mainline DHT Peer Proof (`ck p2p peers`, `crates/ck-dht` as Sole DHT Owner):**
  1. **Hermetic Independent-DHT Proof:** Run in an isolated UDP-allowlisted namespace permitting UDP strictly to the `>= 2` independent non-Synonym bootstrap nodes and `>= 2` community seeders (zero public WAN UDP), proving `ck-dht` resolves `btih_v2[0..20]` (`BEP 5`) and `_pubky.<z32>` (`BEP 44`, `SignedPacket::from_relay_payload`) with zero reliance on `relay.pkarr.org` or `pkarr.pubky.app`.
  2. **Public Mainline Interoperability Test:** With Synonym relays and `relay.pkarr.org` kernel-dropped by Step 0, confirm `ck-dht` (`libtorrent` configured with `enable_dht = false`) resolves `>= 2` non-Synonym seeders on `btih_v2[0..20]` over public Mainline DHT (`trackers: []`).
- **Pass Criteria:** Strict RFC 8032 JCS signatures pass on Path 1A and 1B; `0` `OL9` SPDX violations; both hermetic independent-DHT and public-Mainline proofs resolve `>= 2` non-Synonym seeders; `nftables` confirms zero leaked connections to any blocked host.

#### Step 2: BitTorrent v2 (`BEP 52`) Chunk-Verified P2P Retrieval and Mandatory `BEP 19` HTTPS Mirror Parity
Test **pure BitTorrent v2 over Mainline DHT** first (`--transport bt`, WebSeeds disabled) and **mandatory non-Synonym HTTPS `BEP 19` mirror fallback** second (`--transport https`, UDP disabled) into isolated staging directories (`/tmp/drill/btv2/` and `/tmp/drill/https/`):
- **Transport 2A (Pure BitTorrent v2 `BEP 52`):** Run `ck-p2p p2p fetch <descriptor.json> --expect-bundle <bundle_merkle_blake3> --store /tmp/drill/btv2 --transport bt --torrent <bundle.torrent> --expect-torrent-sha256 <torrent_sha256>` (`arvidn/libtorrent`, `enable_dht = false` fed by `ck-dht`, `seed: false` default) to retrieve:
  - Experiment 1 4-slot checkpoint bundle (`model.safetensors`, `inner_optim_slot_{0..3}.safetensors`, `outer_state.safetensors`, `sparseloco_ef_slot_{0..3}.safetensors`, `rng_state.json`, `data_stream_cursor.json`, `meta/records_bundle.jsonl` containing strictly prior/referenced signed JCS records and NEVER the current `CheckpointManifest`, `trainer_state.json`, `config.json`, `tokenizer.json`, **unpacked canonical UTF-8 `src/` training source tree**, `cyclonedx-sbom.json`, `LICENSE`, `NOTICE`, `ATTRIBUTIONS.jsonl`, and `.tok16` Common Pile shards for steps `s+1..s+20` plus Pool 3 test shards).
  - Experiment 2 release bundle (`Qwen3-4B-Q4_0.gguf`, winning docs bundle and/or `model.gguf` LoRA, **versioned deterministic BM25 retrieval CLI + prebuilt index + prompt/chat template + decoding config**, `LICENSE`/`NOTICE`/`ATTRIBUTIONS.jsonl`, and the 20-task `agent-skills` eval slice).
  - Inject a `1`-byte piece corruption test and assert `BEP 52` `16 KiB` SHA-256 Merkle verification (`HashRequest`/`Hashes`) rejects the corrupt block without writing corrupt bytes to `$CK_HOME/store`.
- **Transport 2B (Mandatory Independent HTTPS `BEP 19` Mirror):** Run `ck-p2p p2p fetch <descriptor.json> --expect-bundle <bundle_merkle_blake3> --store /tmp/drill/https --transport https` against the non-Synonym static HTTPS mirror and confirm identical verified files.
- **Cryptographic and Purity Verification (`ck verify`):**
  1. Recompute exact `byte_length`, per-file `pieces_root` (verified against `torrent_manifest_uri` piece layers), `SHA-256`, `BLAKE3`, `dataset_manifest_blake3`, and aggregate **`bundle_merkle_blake3`** across both `/tmp/drill/btv2/` and `/tmp/drill/https/`.
  2. Assert byte-for-byte equality across Transport 2A, Transport 2B, and the signed manifests, with `1.0x` steady-state in-place POSIX disk layout.
  3. Assert **zero banned extensions or pickle artifacts** (`0` `.pt`/`.pth`/`.pkl`/`.bin`/`.tar`/`.gz`/`.zip` files, `0` pickle/ZIP polyglot magic bytes; only verified `safetensors`, `GGUF`, `.tok16`, JSON/JSONL, and canonical UTF-8 source files).
  4. Assert **zero `OL9` Ring 1/2 SPDX violations** across `cyclonedx-sbom.json`, `LICENSE`, `NOTICE`, and `ATTRIBUTIONS.jsonl`.

#### Step 3: Experiment 1 `20`-Step 4-Slot Continuation Resumption (`C-05`, LOCKED Parity Matrix)
On `clean-exit-node`, run `ck parity` using ONLY the P2P-retrieved unpacked `src/` tree, 4-slot checkpoint (`step = s`), tokenizer, and `.tok16` shards (emulating all `4` logical slots sequentially if `clean-exit-node` has 1 GPU), selecting profile `"same_arch_deterministic"` on matching GPU arch/backend and `"heterogeneous_accel"` cross-arch:
1. `A-V3`: exact `dataset_manifest_blake3`, `.tok16` structural checks, `meta/records_bundle.jsonl` signature checks, and `bundle_merkle_blake3` match.
2. `A-V4` + **both negative controls (`A-V4-NEG`)**: batch `s` forward CE loss passes the active profile's Step-1 bound (`rel_delta(t) = |loss_resumed(t) - loss_ref(t)| / max(|loss_ref(t)|, 1e-8)`), AND both off-by-one batches (`s - 1` and `s + 1`) shift loss by `>= 1.0e-2`.
3. `A-V6-LR`, `A-V6-STEP1`, `A-V6-20` (`resumed_steps >= 20`, **all three gates enforced**): exact LR (`rel_diff <= 1.0e-6`), zero `NaN`/`Inf`, zero loss spike (`<= 0.05` above trailing 20-step EMA), and:
   - **`"same_arch_deterministic"`:** `Step-1: rel <= 1e-5 / abs <= 5e-5`, `20-step mean: rel <= 1e-4 / abs <= 5e-4`, `20-step max: rel <= 5e-4 / abs <= 2e-3`.
   - **`"heterogeneous_accel"`:** `Step-1: rel <= 2e-3 / abs <= 1e-2`, `20-step mean: rel <= 5e-3 / abs <= 2e-2`, `20-step max: rel <= 1e-2 / abs <= 4e-2`.
4. Save a new self-contained 4-slot checkpoint at `step = s + 20` (with `meta/records_bundle.jsonl` containing strictly prior/referenced signed JCS records, never the new `CheckpointManifest` itself), pack via `ck p2p pack` (`bundle_merkle_blake3` + pure `BEP 52` `.torrent` + `btih_v2`), upload to the independent non-Synonym HTTPS `BEP 19` mirror, and opt in to seed via `ck seed add <artifact_id> --ack-ip-exposure`.

#### Step 4: Independent Signup, PKARR Publication, Schema-Valid Fork Chain, and Operator-Approved Handoff (`C-06`)
Prove zero-Synonym identity onboarding, publication, and permissionless forking:
1. **Fresh Identity Signup and Scoped Grant (Zero Synonym Involvement):** Generate a brand-new Ed25519 keypair (`FORK_PUBKY`) on `clean-exit-node`, sign up directly on the independent non-Synonym open-registration `pubky-homeserver` `v0.20.0` (asserting zero invite token and zero Synonym admin call), obtain a narrow `:rw`/`:rwe` capability grant (`signedApprovalV1`, preflight-checked `<= 2,048 B`), and publish a signed **`_pubky.<FORK_PUBKY>`** PKARR DNS packet (`BEP 44`) pointing to the independent homeserver directly via `ck-dht` (no `pkarr.pubky.app` / `pkarr.pubky.org`).
2. **Complete Schema-Valid Common Knowledge v1 Record Chain:** Sign every record with `b"common-knowledge-record-v1\x00" || utf8(canonical_storage_path) || b"\x00" || utf8(jcs_without_signature)` (strict RFC 8032 Ed25519) and publish in strict dependency order under `pubky://<FORK_PUBKY>/pub/common-knowledge/v1/`:
   - `ProjectRecord` (`common-knowledge.project.v1`, `new_project_uri`)
   - `ExperimentRecord` (`common-knowledge.experiment.v1`, `new_experiment_uri`)
   - New `CheckpointManifest` (`common-knowledge.checkpoint.v1`) at step `s + 20` under 12-digit bucket `s{(s + 20) // 500 * 500:012d}`
   - `ReproductionAttestation` (`common-knowledge.attestation.v1`, lowercase **`verdict = "pass"`**, `continuation_test.executed = true`, `passed = true`, `resumed_steps = 20`, exact `relative_loss_delta`, `spdx_transitive_clean = true`, `zero_pickle_verified = true`, `bundle_hashes_verified = true`, `state_roles_complete = true`)
   - `ForkRecord` (schema `common-knowledge.fork.v1`, stored at `/pub/common-knowledge/v1/forks/{parentProjectSlug}/{timestampId}.json`, exact required schema fields: `parent_project_slug`, `parent_project_uri`, `parent_project_blake3`, `parent_experiment_uri`, `parent_experiment_blake3`, `parent_checkpoint_uri`, `parent_checkpoint_blake3`, `parent_bundle_merkle_blake3`, `parent_global_step`, `fork_lineage`, `new_project_uri`, `new_project_blake3`, `new_experiment_uri`, `new_experiment_blake3`, `new_checkpoint_uri`, `new_checkpoint_blake3`, **`reason_code = "infrastructure_outage"`** or **`"credible_exit_drill"`**, `rationale`, `inherited_checkpoint_locators` with `btih-v2` + `https`, `license_spdx = "Apache-2.0"`, and embedded JCS `signature`)
   - `ReleaseRecord` (`common-knowledge.release.v1`, pinning `step = s + 20` `bundle_merkle_blake3`, `btih-v2`, mandatory `https` mirror, and `LICENSE`/`NOTICE`/`ATTRIBUTIONS.jsonl`; if advertising optional `paykit-rs` v0.2 endpoints, use `/pub/pubky-dispatch/v1/identity.json` and `/pub/pubky-dispatch/v1/apps/<26-char-z32-app-id>.json`).
3. **Observer PKARR Resolution and Explicit Operator-Approved FSM Transition:** On `observer-node` (holding `PAUSED`), resolve `_pubky.<FORK_PUBKY>` independently via `ck-dht` PKARR (`BEP 44`), crawl `/pub/common-knowledge/v1/` via `@synonymdev/pubky-indexer` `0.3.0` (`CommonKnowledgeDomain`), verify every strict RFC 8032 signature, schema constraint, and cycle-free `fork_lineage`, retrieve and hash-verify the `step = s + 20` checkpoint over BitTorrent v2, and issue **explicit operator approval** (`ck fsm approve-fork <fork_uri>`) to transition cleanly from `PAUSED` to `FORKED` (confirming zero automatic silent Paykit fund transfer).

#### Step 5: Zero-Account Air-Gapped Experiment 2 Execution with Bundled Retrieval CLI (`C-07`)
Escalate `clean-exit-node` to **total air-gap** (zero internet, zero LAN, zero accounts, zero login tokens: standalone `--network none` for `llama-server` / pure-CPU tasks, and `--internal` zero-egress bridge for the two-container `ck-verifier` / `ck-candidate` `pubky-testnet` pair) using ONLY the P2P-retrieved Experiment 2 release bundle:
1. Boot standalone `ggml-org/llama.cpp` (`ck serve` / `llama-server` on `127.0.0.1` loopback only, verified via `ss -tunap` showing zero outbound sockets), loading `Qwen3-4B-Q4_0.gguf` (plus `--lora model.gguf` if Arm 2 won Track B) across `contextLength = 2048`, `4096`, and `8192`.
2. For each of the **`20` deterministic smoke tasks** drawn from Pool B's explicit `40`-task `pubky/agent-skills` executed slice, invoke the **bundled deterministic BM25 retrieval CLI + prebuilt index + pinned prompt/chat template + decoding config** from the release bundle to reconstruct the exact published Arm 1 (`base + docs`) or Arm 2 (`docs + adapter`) prompt before calling `llama-server`.
3. Execute every generated candidate patch strictly inside unprivileged `ck-candidate` over the offline `--internal` bridge against `ck-verifier`'s `pubky-testnet` (with admin port `6288` and PostgreSQL `5432` unreachable from `ck-candidate`).
- **Pass Criteria:** Zero sign-in prompts, zero external sockets, valid code generation at `2048`, `4096`, and `8192`, exact prompt reconstruction matching the published Experiment 2 ledger, and `pass@1` matching the published `ReleaseRecord` on that 20-task slice exactly (same backend, greedy `temp = 0.0`) or within `+/- 1` task (`<= 5%`) across differing hardware backends.

### 4.4 Launch Gate Binary Pass/Fail Scorecard

Every row below is mandatory. Any single `FAIL` halts the launch gate and blocks mainnet Paykit sponsorship enablement (`OL8`) and Phase 1 model scaling until remediated and re-run cleanly end to end.

| Gate ID | Verification Check | Pass Condition |
| --- | --- | --- |
| `C-01` | Hardened IPv4 + IPv6 + Forward Isolation, DNS Sinkhole & Cold-Cache Proof | Executable `dnsmasq` wildcard sinkhole on `127.0.0.1:53`, external port `53`/`853` dropped, default-drop `80`/`443`/`3128`/`8080`/`1080` except pinned non-Synonym mirrors, all Synonym (`pkarr.pubky.app`, `pkarr.pubky.org`, `relay.pkarr.org`), Hugging Face, QVAC/Tether, and coordinator IPs blocked; non-zero `nftables` drop deltas proven across `blocked_v4` (`output` + `forward`) AND `blocked_v6` (`output` + IPv6 container `forward`, whenever `sysctl -n net.ipv6.conf.all.disable_ipv6 != 1`) for EVERY blocked endpoint; cold-cache attestation proves empty caches and zero baked weights/evals |
| `C-02` | Independent Manifest, Strict RFC 8032 JCS & Two-Mode DHT Discovery | `@synonymdev/pubky-indexer` `0.3.0` (`CommonKnowledgeDomain`) AND cold-start saved manifest verify embedded `common-knowledge-record-v1` JCS signatures (`verify_strict`, zero legacy carrying envelopes); both hermetic independent-DHT and public-Mainline proofs resolve `>= 2` non-Synonym seeders via `ck-dht` (`libtorrent` `enable_dht = false`) |
| `C-03` | BitTorrent v2 (`BEP 52`) + Mandatory Independent `BEP 19` Mirror Retrieval | `100%` of Experiment 1 (4-slot checkpoint, `meta/records_bundle.jsonl`, unpacked `src/`, `.tok16` shards) and Experiment 2 (weights, bundled BM25 retrieval CLI + index + prompt template) bundles retrieved independently via pure `--transport bt` AND mandatory non-Synonym `--transport https`, rejecting injected 1-byte corruption at the 16 KiB Merkle layer |
| `C-04` | Cryptographic Digest, Zero-`pickle`, and `OL9` Three-Ring SPDX Purity | `100%` exact per-file `pieces_root` (verified via `torrent_manifest_uri`), `SHA-256`, `BLAKE3`, `dataset_manifest_blake3`, and `bundle_merkle_blake3` matches; `0` `.pt`/`.pkl`/`.bin`/`.tar`/`.zip` files; `0` Ring 1/2 SPDX violations across CycloneDX SBOM, `LICENSE`, `NOTICE`, and `ATTRIBUTIONS.jsonl` |
| `C-05` | Experiment 1 `20`-Step 4-Slot Continuation Parity + Negative Controls | `A-V3` exact match; `A-V4` + **both `A-V4-NEG` off-by-one controls (`s - 1`, `s + 1` >= `1e-2`)** pass; `A-V6-LR` + ALL 3 locked parity gates (`Step-1`, `20-step mean`, `20-step max`) pass under `"same_arch_deterministic"` (`1e-5`/`1e-4`/`5e-4` rel) or `"heterogeneous_accel"` (`2e-3`/`5e-3`/`1e-2` rel) + zero spike (`<= 0.05`) via 4-slot sequential emulation |
| `C-06` | Open-Reg Signup, Independent PKARR, Schema-Valid Fork Chain & Explicit Approval | Fresh `FORK_PUBKY` signs up on open-reg non-Synonym `v0.20.0` homeserver, publishes `_pubky.<FORK_PUBKY>` PKARR via `ck-dht`, publishes complete schema-valid `ProjectRecord`/`ExperimentRecord`/`CheckpointManifest` (`s{...012d}`)/`ReproductionAttestation` (`dYYYYMMDD`, `verdict = "pass"`)/`ForkRecord` (`reason_code = "infrastructure_outage"` or `"credible_exit_drill"`)/`ReleaseRecord` chain; `observer-node` resolves PKARR independently, verifies lineage, and transitions `PAUSED` to `FORKED` under explicit operator approval |
| `C-07` | Air-Gapped Offline Experiment 2 Execution with Bundled Retrieval CLI | Under zero-egress isolation (`--network none` inference + `--internal` zero-egress two-container `ck-verifier` / `ck-candidate` bridge), bundled BM25 retrieval CLI + index + prompt template reconstruct exact winning arm prompts for standalone `ggml-org/llama.cpp` at `contextLength` `2048`, `4096`, and `8192`, passing the 20-task `agent-skills` smoke slice matching published `pass@1` with zero login or external sockets |

---

## 5. Summary of Clean-Room Ring 1 Implementation Deliverables for Wave 1

All Wave 1 core modules live in `BitcoinErrorLog/common-knowledge` under Ring 1 `Apache-2.0` (`SPDX-License-Identifier: Apache-2.0`), unified behind the `ck` CLI, with zero `MPL-2.0`/copyleft/pickle dependencies and Ring 3 vendor GPU acceleration isolated out-of-tree under `common-knowledge-accel-*`:

1. `ck-contract-gen` and `ck-spdx-gate`: Single machine-readable contract generator (emitting all 8 `common-knowledge.*.v1` JSON Schemas including optional `ReleaseRecord` quantized-copy parent lineage `parent_release_*` and optional `DatasetManifest` `selection_provenance` + `"selection_report"` role, `OL9` three-ring SPDX allowlist including `PostgreSQL`/`PSF-2.0`/`curl`, 12-digit bucket path builders, and cross-language RFC 8785 JCS + strict RFC 8032 Ed25519 golden vectors) plus affirmative-provenance Common Pile v0.1 `.tok16` builder (`LICENSE`, `NOTICE`, `ATTRIBUTIONS.jsonl`, `DatasetManifest`).
2. `ck-diloco`: Clean-room `Apache-2.0` PyTorch DiLoCo + SparseLoCo (canonical 200-entry fixed-`24,576 B`-header `safetensors` wire codec with `36,384` `64 x 64` 2D blobs + 73 uncompressed BF16 1D norms and 200-entry golden vectors, zero-straddling `500`-step LCM EF warmup, 4-slot checkpointing + `meta/records_bundle.jsonl` + locked `data_stream_cursor.json`, 3-worker `22/21/21`-microbatch token preservation, Pool-2 rotating `LossScore` + combined-update canary hygiene + initialized `g_ema`, and `SafetensorsHTTPTransport` if composed with `torchft`).
3. `ck-parity`: Standalone `A-V1` through `A-V6` 4-slot sequential emulation verifier enforcing the locked `"same_arch_deterministic"` / `"heterogeneous_accel"` parity matrix and emitting strict RFC 8032 signed `ReproductionAttestation` records (`verdict = "pass"`).
4. `ck-eval-sandbox`: Two-container rootless `--read-only` `--internal` bridge harness (`ck-verifier` hosting SCRAM-SHA-256/Unix-socket PostgreSQL 18 + `pubky-testnet` `v0.20.0` + loopback-only admin port `6288` + hashed evaluator oracle; `ck-candidate` unprivileged runner executing 100% of candidate and synthetic code with zero Case A bypass and Case C conflict quarantine; `--network none` for pure-CPU tasks) executing the `OL10` 320-task three-pool suite, exact two-sided McNemar promotion gate, repo/task-family cluster bootstrap CIs, and `review_hours` accounting.
5. `ck-scrub`, `ck-fit`, `ck-lora`, and `ck-merge`: Four-view adversarial `SCRUB-01`..`SCRUB-08` (pinned Unicode 16.0.0 `DerivedCoreProperties.txt` `Default_Ignorable_Code_Point`, unsalted private-answer hash ban, and `ck scrub --preview`) + AST-winnowing decontamination engine; measured calibration `ck fit`; dual-engine `gguf-native` / `torch-qlora` trainer (`ck lora`) with Ring 1 zero-`pickle` `ck lora export-gguf`; and locked Ring 1 `Apache-2.0` `ck merge` (`adapter_sha256` sort, BLAKE3 XOF `common-knowledge-dare-v1` over `merge_seed_hex || adapter_sha256 || layer_name`, single-threaded CPU `f64` KBN inner `B @ A` & TIES reductions, deterministic single-threaded CPU `f64` LAPACK `dgesdd` / BLAKE3-XOF `common-knowledge-svd-v1` HMT `q=2, p=16` row-major `(row, col)` SVD with canonical sign fixing, and hard `--min-energy >= 0.95` CLI parse floor with exit code `2` on `< 0.95`).
6. `ck-p2p`, `ck-dht`, `ck-serve`, and `ck-drill`: Single-DHT `crates/ck-dht` (`pubky/mainline` + `pkarr::SignedPacket::from_relay_payload`) paired with `arvidn/libtorrent` (`enable_dht = false`, `BEP 52` + mandatory `BEP 19` WebSeed), `@synonymdev/pubky-indexer` `0.3.0` `CommonKnowledgeDomain` (enforcing zero-RCE discovery-only `/pub/social/v1/tags/` and untrusted `pubky-nexus` accelerator boundaries) + 4-state auto-pause daemon, standalone offline `ck serve` + bundled BM25 retrieval CLI, and hardened Track C disconnect drill harness (`ck drill`).
