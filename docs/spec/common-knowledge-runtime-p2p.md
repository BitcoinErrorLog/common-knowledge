<!-- SPDX-License-Identifier: Apache-2.0 -->

# Common Knowledge Runtime, LoRA, and P2P Distribution Engineering Specification

- **Repository Target:** `BitcoinErrorLog/common-knowledge` (`Apache-2.0`)
- **Unified CLI:** `ck`
- **Pubky Namespace:** `/pub/common-knowledge/v1/` (public manifests) and `/priv/common-knowledge/v1/` (local encrypted state)
- **Governing Decisions:** [OL0](../decisions.md), [OL1](../decisions.md), [OL2](../decisions.md), [OL3](../decisions.md), [OL4](../decisions.md), [OL5](../decisions.md), [OL6](../decisions.md), [OL7](../decisions.md), [OL8](../decisions.md), [OL9](../decisions.md), [OL10](../decisions.md)
- **Normative Companion Specifications:** [Project Context](../project-context.md), [Common Knowledge v1 Protocol Specification](common-knowledge-v1.md), [Pubky and PKARR Architecture Grounding](pubky-pkarr-architecture-grounding.md), [Phase 0 Harnesses Specification](phase-0-harnesses.md), [Phase 0 Implementation Plan](../../plans/common-knowledge-phase-0.plan.md)

---

## 1. Scope and Verified Technical Audit Findings

This specification defines the clean-room `Apache-2.0` runtime, P2P distribution, hardware preflight, LoRA fine-tuning, adapter merging, and offline OpenAI-compatible HTTP serving subsystems for **Common Knowledge**. Every library, binary, weight checkpoint, and dataset complies with the three-ring permissive license and packaging boundary established in [OL0](../decisions.md), [OL4](../decisions.md), and [OL9](../decisions.md): Ring 1 first-party core is 100% `Apache-2.0`; Ring 2 consumed dependencies and datasets pass machine-enforced per-category permissive SPDX allowlists verified via lockfiles and CycloneDX 1.6 SBOMs (zero `GPL`/`LGPL`/`AGPL`/`MPL-2.0`, zero Intel MKL ISSL, zero `CC-BY-NC`, zero proprietary binaries); Ring 3 isolates optional vendor GPU drivers strictly out-of-tree behind dynamic `common-knowledge-accel-*` runtime plugins. Zero Python `pickle` or `torch.load` deserialization is permitted anywhere in the toolchain; every tensor artifact uses structurally validated `GGUF` or `safetensors` (plus validated `.tok16` `uint16_le` token shards and unpacked UTF-8 source, license, attribution, SBOM, and retrieval-index roles) paired with SHA-256 and BLAKE3 verified JSON manifests.

### 1.1 Primary-Source Audit: `ggml-org/llama.cpp` vs `tetherto/qvac-fabric`

Direct inspection of `ggml-org/llama.cpp` (`MIT`) and `tetherto/qvac-fabric` (`MIT`) establishes the following facts that govern Common Knowledge's runtime design:

1. **Upstream `ggml-org/llama.cpp` (`MIT`) lacks LoRA training and optimizer checkpointing.** Upstream `examples/training/finetune.cpp` performs full-parameter FP32 training (`llama_opt_param_filter_all`) with Flash Attention disabled, no LoRA adapter training, no assistant-only SFT loss masking, and no optimizer state persistence. Upstream `llama.cpp` provides production inference and quantization binaries (`llama-server`, `llama-quantize`, `llama-fit-params`, `llama-export-lora`, and the `gguf` Python library). Upstream `convert_lora_to_gguf.py` falls back to `torch.load("adapter_model.bin", weights_only=True)` whenever `adapter_model.safetensors` is absent; Common Knowledge bans calling upstream `convert_lora_to_gguf.py` and replaces it with a clean-room `Apache-2.0` safetensors-only exporter (Section 4.5.1).
2. **`tetherto/qvac-fabric` (`MIT`) adds native GGUF LoRA training and optimizer checkpointing.** Because `qvac-fabric` carries the identical `MIT` `LICENSE` as `ggml-org/llama.cpp`, Common Knowledge pins its exact git commit SHA and tarball SHA-256 in `runtime/llama-fabric/pin.json` and compiles its C++ sources locally with zero dependency on proprietary `QV.AC` binaries or `@qvac/*` packages ([OL0](../decisions.md), [OL1](../decisions.md)). Specifically, `qvac-fabric` provides:
   - `examples/training/finetune-lora.cpp` (`llama-finetune-lora`), `src/llama-lora-training.h`, `src/llama-lora-training.cpp`, and `common/finetune.cpp`.
   - Zero-pickle GGUF optimizer persistence (`ggml_opt_save_state`, `ggml_opt_load_state`, `ggml_opt_load_tensors` in `ggml/src/ggml-opt.cpp`) writing `general.type = "optimizer"`, `optimizer.iteration`, `optimizer.n_params`, `optimizer.loss_scale`, and FP32 AdamW moment tensors (`grad_m`, `grad_v`) with automatic moment rescaling when `loss_scale` changes across resumes.
   - Merged **PR `#337` (`TP RPC finetuning support`)**: adds `-sm tensor` tensor-parallel split rules for training operations (backward passes, optimizer steps, loss ops, MoE `MUL_MAT_ID_BACK`, SSM/GatedDeltaNet backward, `ACC`) across `ggml-backend-meta.cpp`, `ggml-opt.cpp`, `llama-model.cpp`, and `llama-lora-training.cpp`, and fixes two single-node bugs (CPU-buffer LoRA params previously dropped AdamW moments, and the meta backend retained stale per-device subgraphs across resets).
   - `--train-flash-attn`: enables `FLASH_ATTN_EXT_BACK` on CPU, CUDA, and Vulkan (including `-sm tensor` and RPC); disabled by default (`-fa off`) and not yet supported on Metal.
3. **Critical `qvac-fabric` training invariants and constraints uncovered in audit:**
   - **Per-tensor quantization allowlist (`--pure` required):** Only GGML tensor types `F32`, `F16`, `Q4_0`, `Q8_0`, `TQ1_0`, and `TQ2_0` (header `general.file_type` in `{0, 1, 2, 7, 36, 37}`) support GGML LoRA backward passes. Default `llama-quantize Q4_0` without `--pure` silently promotes fallback tensors (such as `token_embd` or `output`) to `Q6_K` while still stamping `general.file_type = 2`, which fools cosmetic header checks and crashes backward kernels. Common Knowledge mandates `llama-quantize --pure` and per-tensor `ggml_type` inspection (Section 4.3, Gate 1).
   - **Mandatory `n_ctx == n_batch == n_ubatch` invariant:** `src/llama-context.cpp` (lines 4706 to 4733) enforces `n_ctx_train % n_batch == 0` and `n_batch % n_ubatch == 0`, and warns that whenever `n_ubatch != n_ctx`, `attn_k` and `attn_v` LoRA `lora_b` tensors receive zero gradients and stay at `0.00` (independently corroborated by open `tetherto/qvac` PR `#6429`).
   - **Silent SFT truncation and hardcoded split:** `common/finetune.cpp` (lines 240 to 270) skips any conversation exceeding `n_ctx` while padding shorter samples to full `n_ctx`, and `finetune-lora.cpp` hardcodes `val_split = 0.05f` with substring role-marker matching (`<|im_start|>assistant\n` to `<|im_end|>`).
   - **No activation or gradient checkpointing in GGML:** Neither `src/` nor `ggml/src/ggml-opt.cpp` implements backward activation rematerialization. Every forward tensor required by backward remains resident across all 36 layers of `Qwen3 4B`. As proved mathematically in Section 4.2, `--train-flash-attn` is mandatory on GGML at `contextLength >= 2048`, and a dual-engine design (`gguf-native` plus `torch-qlora` with activation checkpointing and paged 8-bit AdamW) is essential so 12 GiB consumer GPUs cover `contextLength <= 4096` and `>= 16 GiB` GPUs cover `contextLength = 8192` ([OL6](../decisions.md), [OL7](../decisions.md)).
   - **Incomplete checkpoint metadata:** `finetune-lora.cpp` writes `metadata.txt` with only `epoch`, `lora_rank`, `lora_alpha`, and `target_modules`. It omits base model hash, dataset hash, deterministic PRNG seed, step/token cursor, and LR scheduler state.
   - **Unauthenticated `ggml-rpc`:** Tensor-parallel RPC carries no TLS or authentication and exhibits roughly 10x latency overhead versus NCCL over localhost; `ck lora` disables `ggml-rpc` by default and permits non-local RPC solely over loopback-bound authenticated SSH or mTLS tunnels (never bare LAN CIDRs).

### 1.2 Primary-Source Audit: `tetherto/qvac` PRs `#6403`, `#6363`, `#6292`, `model-fit`, and `QV.AC`

Direct inspection of `tetherto/qvac` and `https://www.qv.ac/terms/application/` confirms why Common Knowledge does not depend on upstream QVAC PRs, default registries, or binaries ([OL0](../decisions.md), [OL1](../decisions.md)):

| Upstream Item | Verified Audit Finding | Common Knowledge Clean-Room Response |
| :--- | :--- | :--- |
| `QV.AC` application binary | Proprietary all-rights-reserved terms (Tether Data, S.A. de C.V.) forbidding commercial redistribution, sublicensing, modification, and reverse engineering, with unilateral suspension rights. | Hard ban. Use `llama-server` (`MIT`) plus `ck` CLI (`Apache-2.0`) directly. |
| `tetherto/qvac` PR `#6403` (Open, `dirty` merge conflicts) | Adds `keepBlocks`, `seedBlob`, `unseedBlob`, `getSeededBlobs`, and `maxSeedPeers` (default `32`) to `@qvac/registry-client`. Single-blob only and coupled to QVAC's Autobase/HyperDB single-core `blobs-models` registry server. | Build `ck-p2p` (`Apache-2.0`) over **BitTorrent v2 (`BEP 52`) + Mainline DHT (`BEP 5`) + HTTPS `BEP 19` WebSeeds** for multi-file `TorrentBundleDescriptor` distribution without Autobase, Holepunch, or any centralized catalog. |
| `tetherto/qvac` PR `#6363` (Open, `dirty` merge conflicts) | Adds SHA-256 verification and `registry://<source>/sha256/<hex>` loads, tested on Windows 11 only (no Linux or macOS verification), covers single files only, scans catalog linearly without a hash index, writes extensionless cache files with no engine-load verification, and leaves `pear://` and `https://` unverified. | Verify 16 KiB Merkle SHA-256 (`BEP 52`) and full-file SHA-256/BLAKE3 across both BitTorrent v2 and HTTPS `Range` transports, preserve canonical extensions inside atomic multi-file cache directories, and enforce Linux/macOS/Windows CI parity. |
| `tetherto/qvac` Issue `#6292` (Open bug, not a PR) | `downloadAsset({ seed: true })` silently returned before reaching `SeedingNotSupportedError` for `registry://` assets (including `examples/seed-p2p.ts`), leaving users believing they were seeding while seeding nothing. | Make `seed: false` the strict default and throw `SeedingUnavailableError` (exit code `24`) unconditionally if seeding is requested for any transport or artifact lacking a seedable `bittorrent_v2` locator. |
| `tetherto/qvac` `packages/registry-server` | Centralized Autobase writer allowlist hosting non-permissive weights (`llama3.2`, `gemma`, `openrail`, `MPL-2.0`) and vendor-coupled `fitBlobBinding` metadata. | Publish small signed JSON manifests (`<= 64 KiB` / `<= 512 KiB`) on user-owned Pubky homeservers (`/pub/common-knowledge/v1/`) resolved via `pkarr` on Mainline DHT, with universal [OL9](../decisions.md) SPDX enforcement. |
| `tetherto/qvac` `packages/model-fit` (`LlamaLoadConfig.cpp`) | Explicitly blocks `"lora"`, `"finetune"`, `"training"`, `"rpc"`, and `"shard"` in `UNSUPPORTED_KEY_PARTS`, and requires full or weightless GGUF files via QVAC registry bindings. | Build `ck-fit` (`Apache-2.0`), a header-only calculator (local file, signed manifest `architecture_summary`, or progressive HTTPS `Range` read up to `4 MiB` default cap) supporting `GGUF` inference, `GGUF` LoRA training, `PyTorch` QLoRA training, and `safetensors` DiLoCo pretraining plus uplink bandwidth estimates. |

---

## 2. Three-Ring License Boundary (`OL9`), Verified Dependencies, and Rejected Components

### 2.1 Three-Ring Open-Source License and Packaging Architecture ([OL9](../decisions.md))

To guarantee complete transitive license closure without blocking optional host hardware drivers, Common Knowledge enforces a strict three-ring boundary:

1. **Ring 1 (First-Party Common Knowledge Core in `BitcoinErrorLog/common-knowledge`):**
   - 100% `Apache-2.0` (`SPDX-License-Identifier: Apache-2.0` on every source file, schema, spec, CLI, and Common Knowledge-trained weight or adapter).
   - Zero vendored non-`Apache-2.0` source files inside core packages. Upstream `MIT` runtime C++ sources (`ggml-org/llama.cpp`, `tetherto/qvac-fabric`) are fetched strictly at build time from exact pinned git commit SHAs and SHA-256 tarball hashes declared in `runtime/llama-fabric/pin.json`.
2. **Ring 2 (Consumed Permissive Open Dependencies and Open Datasets):**
   - Linked strictly via lockfiles (`pnpm-lock.yaml`, `Cargo.lock`, `uv.lock`), audited end-to-end (including bundled wheels and shared libraries) with generated **CycloneDX 1.6 SBOMs**, `THIRD_PARTY_NOTICES`, and per-document `ATTRIBUTIONS.jsonl` sidecars.
   - **Machine-enforced `third_party_code_spdx` allowlist:** `Apache-2.0`, `MIT`, `MIT-0`, `BSD-1-Clause`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`, `CC0-1.0`, `Unlicense` (matching [OL9](../decisions.md); Boost `BSL-1.0` required by `arvidn/libtorrent`, PostgreSQL 18, Python 3.11+ `PSF-2.0`, and `curl` are explicitly allowed; Business Source `BUSL-*` is explicitly rejected). Any bundled OpenSSL MUST be `>= 3.0` (`Apache-2.0`). Any transitive `MPL-2.0` package (`tqdm`, `certifi`), Intel MKL ISSL BLAS wheel, copyleft (`GPL-*`, `LGPL-*`, `AGPL-*`, `SSPL-*`, `EPL-*`, `CDDL-*`), or `LicenseRef-*` proprietary package is stripped or replaced before entering any Common Knowledge lockfile (use OpenBLAS `BSD-3-Clause`, OS native truststore / `truststore` `MIT` instead of `certifi`, and Common Knowledge's pure `Apache-2.0` progress logger instead of `tqdm`, disabling `transformers`/`huggingface_hub` `tqdm` extras or using `ck-lora`'s local-file loader with zero `requests`/`certifi`/`tqdm` runtime imports).
   - **Machine-enforced `dataset_and_base_weights_spdx` allowlist:** `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`, plus explicit public-domain provenance codes (`us_gov_work`, `copyright_expired`, `cc0_dedication`, `pdm_1_0`). Zero `CC-BY-NC-*`, `CC-BY-SA-*`, `CC-BY-ND-*`, or `ODbL-*`.
   - **Hash-bound wheel metadata overrides:** Upstream packages whose wheel metadata omits a valid SPDX expression despite a verified permissive `COPYING` file (specifically `libtorrent` Python wheels tagging `BSD` rather than `BSD-3-Clause`) may only pass CI via an explicit SHA-256-pinned entry in `ci/spdx_overrides.json` citing the exact upstream `COPYING` commit SHA.
3. **Ring 3 (Out-of-Tree Optional Hardware Acceleration Boundary, `common-knowledge-accel-*`):**
   - Default `BitcoinErrorLog/common-knowledge` lockfiles, container images, and Credible-Exit bundles remain **100% pure permissive open source** (CPU, Apple Metal, Vulkan, ROCm open-source stack, OpenBLAS, and open `llama.cpp`) with **zero `nvidia-*` CUDA/cuBLAS/cuDNN/NVML wheels, zero `pynvml`, and zero proprietary vendor blobs**.
   - Any optional proprietary host GPU driver bridge (such as NVIDIA CUDA/NVML acceleration) lives strictly out-of-tree in a separate optional plugin package (`common-knowledge-accel-cuda`, discovered dynamically at runtime via Python entry point `common_knowledge.accel.v1` or explicit `--accel-plugin` flag) outside `BitcoinErrorLog/common-knowledge`. Default installs operate with zero vendor-proprietary dependencies, and `ck fit` probes open system interfaces natively (Linux `sysfs`/DRM, `vulkaninfo`, `rocm-smi`, macOS `sysctl hw.memsize` + `iogpu.wired_limit_mb`, host RAM/disk) while querying an installed `common-knowledge-accel-*` plugin only if present on the operator's host.

### 2.2 Approved Ring 2 Permissive Dependency Matrix

Every component below was verified against its upstream repository `LICENSE`, `COPYING`, `package.json`, or `pyproject.toml`.

| Component / Repository | Ring | Category | SPDX License | Verification Source & Provenance Rule | Role in Common Knowledge | OS Parity |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `ggml-org/llama.cpp` | 2 | C++ runtime | `MIT` | Repo `LICENSE`; exact commit SHA + tarball SHA-256 in `pin.json` | `llama-server`, `llama-quantize --pure`, `llama-fit-params`, `llama-export-lora` | Linux, macOS, Windows |
| `tetherto/qvac-fabric` | 2 | C++ runtime fork | `MIT` | Repo `LICENSE`; exact commit SHA + tarball SHA-256 in `pin.json` | Pinned `llama-finetune-lora`, `llama-lora-training`, `ggml_opt_save_state`, PR `#337` `-sm tensor`, `--train-flash-attn` | Linux, macOS, Windows |
| `gguf` (`ggml-org/llama.cpp` `gguf-py`) | 2 | Python library | `MIT` | `gguf-py/pyproject.toml` | GGUF v3 header parsing, zero-pickle LoRA GGUF read/write | Linux, macOS, Windows |
| `Qwen/Qwen3-4B` | 2 | Base weights | `Apache-2.0` | Hugging Face raw `LICENSE` | Canonical Phase 0 LoRA base model (`4.0225B` tied params) | Platform-neutral |
| `arvidn/libtorrent` (+ Boost `BSL-1.0`, OpenSSL `>= 3.0` `Apache-2.0`) | 2 | C++ / Python P2P | `BSD-3-Clause` | Repo `COPYING` (+ hash-pinned `spdx_overrides.json` for wheel `BSD` tag) | Primary BitTorrent v2 (`BEP 52`) transfer engine (16 KiB SHA-256 Merkle proofs, `BEP 11` PEX, `BEP 19` WebSeeds, `BEP 29` uTP, `BEP 55` holepunch; internal DHT/UPnP/NAT-PMP/LSD disabled) | Linux, macOS, Windows |
| `pubky/mainline` (`v8.0.1`) | 2 | Rust DHT crate | `MIT` | Repo `Cargo.toml` / `LICENSE` | Sole Mainline DHT owner (`mainline::AsyncDht`: `BEP 5`, `BEP 42`, `BEP 43`, `BEP 44`, vertical Sybil defense) | Linux, macOS, Windows |
| `pubky/pkarr` (`v9.0.0`) | 2 | Rust / JS identity | `MIT` | Repo `Cargo.toml` / `LICENSE` | Sovereign public-key DNS records over Mainline DHT via `from_relay_payload` / `MutableItem` bridge | Linux, macOS, Windows |
| `pubky/pubky-homeserver`, `pubky/pubky-indexer`, `pubky/agent-skills` | 2 | Identity & manifests | `MIT` | Repo `LICENSE` | Self-sovereign `/pub/common-knowledge/v1/` manifest hosting, indexing, and Experiment 2 evaluation targets | Linux, macOS, Windows |
| `BLAKE3-team/BLAKE3` (`blake3`) | 2 | Hashing & XOF | `Apache-2.0` OR `CC0-1.0` | Repo `LICENSE` | Fast BLAKE3 bundle Merkle hashing and `common-knowledge-dare-v1` XOF mask generation | Linux, macOS, Windows |
| `paulmillr/noble-hashes` (`@noble/hashes`) | 2 | JS crypto | `MIT` | Repo `package.json` / `LICENSE` | Pure-JS SHA-256 and BLAKE3 verification in Node/CLI | Linux, macOS, Windows |
| `huggingface/safetensors` | 2 | Tensor I/O | `Apache-2.0` | Repo `LICENSE` | Zero-pickle tensor storage and header-only metadata parsing | Linux, macOS, Windows |
| `pytorch/pytorch` (CPU / open ROCm / MPS build; OpenBLAS `BSD-3-Clause`, zero MKL/CUDA wheels in Ring 2) | 2 | ML framework | `BSD-3-Clause` | Repo `LICENSE` + ELF/SBOM closure audit | Optional `torch-qlora` training engine, `ck-merge` tensor ops, Experiment 1 pretraining | Linux, macOS, Windows |
| `numpy/numpy` (OpenBLAS `BSD-3-Clause`) | 2 | Numeric library | `BSD-3-Clause` | Repo `LICENSE.txt` | CPU math for `ck-merge`, `ck-fit`, and `.tok16` validation | Linux, macOS, Windows |
| `huggingface/peft` & `huggingface/transformers` (offline-mode subset; `tqdm`/`certifi` stripped) | 2 | ML libraries | `Apache-2.0` | Repo `LICENSE` + lockfile closure verification | Qwen3 tokenizer (`tokenizers` `Apache-2.0`), PEFT config schema, and `torch-qlora` local loader (`HF_HUB_OFFLINE=1`) | Linux, macOS, Windows |
| `bitsandbytes-foundation/bitsandbytes` | 2 | Quantization | `MIT` | Repo `LICENSE` | 4-bit NF4 QLoRA and paged 8-bit AdamW (`state1`/`state2`/`absmax`/`qmap` full safetensors persistence) | Linux, Windows (open ROCm/XPU, or Ring 3 `common-knowledge-accel-cuda`) |
| `meta-pytorch/torchft` | 2 | Distributed ML | `BSD-3-Clause` | Repo `LICENSE` | Optional Linux LAN helper for Experiment 1 ([OL3](../decisions.md)) with clean `Apache-2.0` `SafetensorsHTTPTransport` | Linux |
| `anomalyco/opencode` | 2 | Coding agent CLI | `MIT` | Repo `LICENSE` | Reference offline coding agent running inside the isolated eval sandbox against `ck serve` | Linux, macOS, Windows |
| `@ai-sdk/openai-compatible` (`vercel/ai`) | 2 | Agent provider | `Apache-2.0` | `packages/openai-compatible/package.json` | Standard OpenAI-compatible HTTP client adapter inside sandboxed `opencode.json` (used strictly against local open weights) | Linux, macOS, Windows |

### 2.3 Rejected or Excluded Components and Clean-Room Replacements

| Component | Status and Reason | Clean-Room Common Knowledge Replacement (`Apache-2.0`) |
| :--- | :--- | :--- |
| `QV.AC` application binary | **Rejected (License).** Proprietary terms forbidding commercial redistribution, modification, and reverse engineering ([OL0](../decisions.md), [OL4](../decisions.md)). | `ck-serve` wrapping `llama-server` (`MIT`) + `ck-lora` wrapping pinned `qvac-fabric` (`MIT`). |
| `nvidia-*` CUDA/cuBLAS/cuDNN/NVML wheels, `pynvml`, Intel MKL (ISSL) | **Excluded from Ring 1/2 ([OL9](../decisions.md)).** Proprietary vendor redistribution licenses violate Ring 2 transitive purity. | OpenBLAS (`BSD-3-Clause`) + CPU/Metal/Vulkan/ROCm in Ring 2; optional out-of-tree `common-knowledge-accel-cuda` plugin in Ring 3. |
| `tqdm` (`MPL-2.0 AND MIT`), `certifi` (`MPL-2.0`) | **Rejected (Weak Copyleft `MPL-2.0`).** Excluded under [OL4](../decisions.md) and [OL9](../decisions.md). | Pure `Apache-2.0` progress logger (`ck_lora.progress`) + OS system truststore (`ssl.create_default_context()` / `truststore` `MIT`); enforce `HF_HUB_OFFLINE=1` with `tqdm`/`certifi` absent from `uv.lock`. |
| Upstream `llama.cpp` `convert_lora_to_gguf.py` | **Rejected (Zero-`pickle` Violation).** Falls back to `torch.load("adapter_model.bin", weights_only=True)` when `.safetensors` is missing. | Clean-room `Apache-2.0` `packages/ck-lora/src/ck_lora/convert.py` reading strictly `adapter_model.safetensors` + `adapter_config.json` + local `--base` header. |
| `@qvac/registry-client`, QVAC catalog, PRs `#6403`, `#6363`, `#6292`, `model-fit` | **Rejected (Vendor Coupling / Incomplete).** Autobase registry hosting non-permissive weights; unmerged Windows-only/single-file PRs; `model-fit` blocks `lora`/`training`. | `ck-p2p` (`BEP 52` + Mainline DHT + `BEP 19` HTTPS) and `ck-fit` (`Apache-2.0`), indexed by `/pub/common-knowledge/v1/` manifests. |
| Holepunch / Hypercore (`hyperswarm`, `hyperdrive`, `hyperblobs`, `corestore`, `rocksdb-native`, `udx-native`, `sodium-native`, `bare`) | **Excluded (Architecture, [OL5](../decisions.md)).** Redundant second DHT vs Pubky's Mainline DHT, 2x Corestore disk amplification on large checkpoints, 12+ Node/native C++ bindings lacking mature Rust/Python clients. | Standardized single stack: BitTorrent v2 (`BEP 52`) over Mainline DHT (`BEP 5`) + HTTPS `BEP 19` WebSeeds. |
| `arcee-ai/mergekit` (`LGPL-3.0`), `rndusr/torf` (`GPL-3.0`), `pobrn/mktorrent` (`GPL-2.0-or-later`), `anacrolix/torrent` (`MPL-2.0`) | **Rejected (Copyleft).** Violate [OL0](../decisions.md), [OL4](../decisions.md), [OL9](../decisions.md). | Clean-room `Apache-2.0` `ck-merge`, `ck-p2p/bep52`, and `arvidn/libtorrent` (`BSD-3-Clause`). |
| `webtorrent` (`MIT`), `intermodal` (`CC0-1.0`), `ikatson/rqbit` (`Apache-2.0`) | **Rejected / Deferred (Missing full `BEP 52`).** `webtorrent`/`intermodal` are v1-only; `rqbit` validates hybrid pad files only and lacks full `BEP 52` wire protocol. | `arvidn/libtorrent` (`BSD-3-Clause`) now; keep `rqbit` and `spillrs/spill` (`Apache-2.0`) behind `BitTorrentV2Driver` for future Rust evaluation. |
| Tether Genesis (`CC-BY-NC-4.0`), `CrowdGPT` (`GPL-3.0`) | **Rejected (License / Provenance).** Violate [OL0](../decisions.md) and [OL4](../decisions.md). | Permissive-only open datasets gated by `dataset_and_base_weights_spdx` + per-document `ATTRIBUTIONS.jsonl`. |
| Python `pickle`, `.pkl`, `.pt`, `.pth`, `.ckpt`, `.bin`, `.tar`, `.gz`, `.zip`, `.whl`, `torch.load` | **Rejected (Security).** Arbitrary code execution, archive bomb, and polyglot risk on untrusted P2P artifacts. | Hard ban on `.bin`/`.pkl`/`.pt`/`.pth`/`.tar`/`.gz`/`.zip`/`.whl`; allow structurally validated `GGUF`, `safetensors`, `.tok16` (`uint16_le` token shards), validated JSON/JSONL, and unpacked UTF-8 `source_file`/`license_text`/`attribution_notice`/`sbom_cyclonedx`/`retrieval_index` roles. |

### 2.4 Automated CI Purity, SBOM, Static/Runtime `dlopen` Closure, and Zero-Pickle Gate (`ci/check_purity.py`)

Every PR in `BitcoinErrorLog/common-knowledge` runs `ci/check_purity.py` as a mandatory blocking gate:
1. **SPDX Expression, SBOM, and Dynamic-Loader Closure Check:**
   - Parses real SPDX boolean expressions (`A OR B`, `A AND B`, `WITH`) across `pnpm-lock.yaml`, `Cargo.lock` (`cargo-deny`), `uv.lock`, installed Python wheel `METADATA`, CMake `pin.json` tarballs, and ELF/Mach-O/PE shared-library `DT_NEEDED` closures (`ldd`/`otool`/`dumpbin`). Emits a **CycloneDX 1.6 SBOM** and fails closed if any package falls outside `OL9`'s `third_party_code_spdx` allowlist (`Apache-2.0`, `MIT`, `MIT-0`, `BSD-1-Clause`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`, `CC0-1.0`, `Unlicense`), contains `BUSL-*` or `MPL-2.0` (`tqdm`/`certifi`), bundles OpenSSL `< 3.0`, links Intel MKL or `nvidia-*`/`libnvidia-ml` in Ring 1/2, or lacks a pinned commit SHA + tarball SHA-256 in `pin.json`.
   - **Static `dlopen`/`dlsym`/`LoadLibrary` Symbol and String Scan:** Inspects every Ring 1/2 binary, Python extension `.so`/`.pyd`, and Rust/C++ build artifact beyond `DT_NEEDED` by scanning dynamic symbol tables plus `.rodata` and `.dynstr` string sections for `dlopen`, `dlsym`, `LoadLibraryA`, `LoadLibraryW`, or `ctypes.CDLL` references targeting `libcuda`, `libcudart`, `libnvidia-ml`, `libcublas`, `libmkl`, or `nccl`. Fails CI immediately if any prohibited vendor library reference appears inside Ring 1/2 binaries outside the out-of-tree Ring 3 plugin loader boundary.
   - **Runtime Loaded-Module Smoke Audit and Negative Fixture:** Executes the Ring 1/2 CLI and trainer smoke suite while inspecting `/proc/self/maps` (Linux) and `_dyld_image_count` / `_dyld_get_image_name` (macOS) to assert zero mapped `libcuda`, `libcudart`, `libnvidia-ml`, `libcublas`, `libmkl`, or `nccl` images. CI also runs a mandatory negative test fixture containing a covert `dlopen("libnvidia-ml.so.1")` call and verifies that `ci/check_purity.py` detects and fails the build.
2. **Zero-Pickle and Safe-Artifact Check:** Rejects any `.pkl`, `.pickle`, `.pt`, `.pth`, `.ckpt`, `.bin`, `.joblib`, `.dill`, `.cloudpickle`, `.npz`, `.zip`, `.tar`, `.gz`, `.bz2`, `.xz`, `.zst`, `.whl`, `.so`, `.dll`, `.dylib`, or `.exe` artifact in repo or release bundles (explicitly allowing `.tok16` validated token shards and unpacked UTF-8 `source_file`/`license_text`/`attribution_notice`/`sbom_cyclonedx`/`retrieval_index` roles). Scans all first-party and build-fetched scripts (including `llama.cpp` helper directories) to forbid `import pickle`, `cloudpickle`, `dill`, `joblib.load`, `torch.load(`, `allow_pickle=True`, and `trust_remote_code=True`.
3. **Zero-QVAC and Zero-Redundant-P2P Check:** Fails if any `@qvac/` package, `qv.ac` domain, or Holepunch default dependency (`hyperswarm`, `hyperdrive`, `corestore`, `rocksdb-native`) enters Ring 1 or Ring 2 lockfiles.

## 3. Clean-Room `ck-p2p`: BitTorrent v2 over Mainline DHT and HTTPS WebSeeds (`Apache-2.0`)

### 3.1 Objective Engineering Comparison: BitTorrent v2 + Mainline DHT vs Holepunch/Hypercore

Because Pubky (`pkarr` and Synonym's `pubky/mainline` Rust crate) already operates on BitTorrent's Mainline DHT and Common Knowledge is not coupling to QVAC, adding a second P2P stack must clear a high technical bar: Holepunch/Hypercore is adopted only if it beats BitTorrent v2 (`BEP 52`) + Mainline DHT (`BEP 5`) + HTTPS WebSeeds (`BEP 19`) for Common Knowledge's workload.

| Evaluation Criterion | BitTorrent v2 (`BEP 52`) + Mainline DHT (`BEP 5`) + HTTPS WebSeeds (`BEP 19`) | Holepunch / Hypercore (`hyperswarm`, `hyperdrive`, `hyperblobs`, `corestore`) | Engineering Winner |
| :--- | :--- | :--- | :--- |
| **Multi-file 300 MiB to 100+ GiB immutable checkpoints (`safetensors`, `GGUF`)** | Native multi-file `info["file tree"]`. Seeds directly in place from POSIX files (`llama.cpp` and `safetensors` mmap the exact verified directory at **1.0x steady-state disk usage**, with transient `2.5x` free-space preflight covering `.staging` atomic promotion). Piece sizes scale cleanly (`256 KiB` / `1 MiB` / `4 MiB`). | Stores 64 KiB chunks inside RocksDB-backed `Corestore` logs, requiring a permanent duplicate materialized POSIX copy for `llama.cpp` / `safetensors` mmap (**2.0x steady-state disk usage**, e.g., 200 GB consumed for a 100 GB checkpoint). | **BitTorrent v2** (eliminates permanent 2x disk amplification at 100+ GiB scale). |
| **Per-piece / per-block cryptographic verification** | Native per-file **16 KiB leaf SHA-256 Merkle tree** (`pieces root` + `piece layers`), verified incrementally on the wire (`HashRequest` / `Hashes` / `HashReject`) before writing corrupt blocks. Pure content addressing deduplicates identical files across publishers. | BLAKE2b Merkle tree over 64 KiB chunks signed by a mutable Ed25519 drive key. Integrity is key-addressed (`drive_key` + `drive_version`), requiring an extra full-file SHA-256/BLAKE3 verification pass against the Pubky manifest. | **BitTorrent v2** (pure content-addressed 16 KiB SHA-256 proofs). |
| **Mainline DHT synergy with Pubky (`pkarr` / `pubky/mainline`)** | **Direct single-DHT convergence.** Pubky already runs on the ~10M+ node Mainline DHT via `pubky/mainline` (`MIT`: `BEP 5`, `BEP 42` security, `BEP 43` read-only nodes, `BEP 44`, vertical Sybil defense). `BEP 52` resolves peers on that exact DHT via `btih_v2[0..20]`. Zero second DHT. | Runs a completely separate `HyperDHT` network anchored by Holepunch bootstrap servers (`node1.hyperdht.org`), duplicating UDP sockets, peer tables, and bootstrap operations. | **BitTorrent v2 + Mainline** (zero redundant DHT). |
| **Permissive Rust / Python / JS library maturity** | `arvidn/libtorrent` (`BSD-3-Clause`, full `BEP 52`, prebuilt Linux/macOS/Windows wheels and C++ ABI) + `pubky/mainline` (`MIT`, Rust) + ~300-line clean-room `Apache-2.0` pure-TS/Python `BEP 52` builder/verifier. | 12+ interdependent JS + native C/C++ packages (`rocksdb-native`, `udx-native`, `sodium-native`, `corestore`, `hyperdrive`, `hyperblobs`, `hyperswarm`, `hyperdht`) tied to Node.js/Bare prebuilds, lacking mature native Rust or Python `Hyperdrive` clients. | **BitTorrent v2** (smaller native surface; first-class Rust/Python/C++). |
| **NAT traversal and residential seeding** | `libtorrent` supports `uTP` (`BEP 29` LEDBAT congestion control protecting home uplinks), `ut_holepunch` (`BEP 55`), `BEP 11` PEX, and transparent `BEP 19` HTTPS WebSeeds. Symmetric-NAT downloaders connect outbound to open peers, seedboxes, or HTTPS WebSeeds; only two mutually symmetric-NAT peers with zero open peers or mirrors cannot connect directly. | `HyperDHT` + `udx-native` offers stronger 3-party UDP holepunching between two residential nodes behind symmetric NATs, plus optional `blind-peer` relays. | **BitTorrent v2 sufficient and cleaner** (immutable swarms always have reachable seeders or `BEP 19` WebSeeds, and `uTP` LEDBAT prevents residential bufferbloat). |
| **Mutable low-latency append-only streams** | Requires publishing a new immutable `.torrent` per snapshot. | Purpose-built for mutable live append-only feeds. | **Holepunch** (irrelevant to `ck-p2p`, as Pubky homeservers already hold mutable signed state under `/pub/common-knowledge/v1/`). |

**Verdict ([OL5](../decisions.md)):** Common Knowledge standardizes `ck-p2p` exclusively on **BitTorrent v2 (`BEP 52`) over Mainline DHT (`BEP 5`) plus HTTPS `Range` / `BEP 19` WebSeed mirrors**, with Holepunch/Hypercore excluded from default dependencies.

### 3.2 Unified Wire Contract: Pubky Namespace, Embedded JCS Signatures, and Single-DHT Ownership

Aligned verbatim with [Common Knowledge v1 Protocol Specification](common-knowledge-v1.md) and [Pubky and PKARR Architecture Grounding](pubky-pkarr-architecture-grounding.md):

1. **Public Record Layout, Sharding, and Byte Ceilings:**
   - All **8** public record types (`ProjectRecord`, `ExperimentRecord`, `DatasetManifest`, `ContributionRecord`, `CheckpointManifest`, `ReproductionAttestation`, `ReleaseRecord`, `ForkRecord`) live under contributor-owned `/pub/common-knowledge/v1/` paths on Pubky Homeservers (`datasets/{projectSlug}/{datasetId}.json` for `DatasetManifest`; `attestations/{projectSlug}/{dayBucket}/{timestampId}.json` with `dayBucket = dYYYYMMDD` UTC for `ReproductionAttestation`).
   - **Sharded checkpoint and contribution directories:** High-volume step-indexed collections shard into fixed 12-digit ASCII directories `s{step // 500 * 500:012d}` (for example `/pub/common-knowledge/v1/checkpoints/{projectSlug}/{experimentId}/s000000000500/{checkpointId}.json`) so lexicographic Postgres `COLLATE "C"` reverse listing stays monotonic past `10^9` steps and avoids `DEFAULT_MAX_LIST_LIMIT = 1000` truncation.
   - **Explicit record byte ceilings:** Because `pubky-homeserver` `v0.20.0` streams HTTP `Body` without a fixed per-request PUT cap, Common Knowledge enforces explicit application-level JSON record ceilings of **`64 KiB`** for compact records (`ProjectRecord`, `ExperimentRecord`, `ContributionRecord`, `ReproductionAttestation`, `ForkRecord`) and **`512 KiB`** for `DatasetManifest`, `CheckpointManifest`, and `ReleaseRecord`, respecting per-user storage quotas (20 MB Homegate / 1 GiB Passport tiers), `FILE_METADATA_SIZE = 256 B`, and `max_concurrent_uploads_per_user_per_replica = 4`.
   - **HTTP storage, ETags, streams, and `/priv/`:** Use path-addressed `https://_pubky.<z32>/storage/<z32><path>` (feature-detected via `GET /info`), quoted 44-char standard Base64 `BLAKE3` ETags, numeric `BIGINT` `/events-stream` cursors (`<= i64::MAX`, max `50` users and `5` path prefixes, never combining `live` with `reverse`), and client-side `AES-256-GCM` encryption under `:rwe` per-path keys (`b"ck-priv-v1\x00"` 11 B wire prefix, versioned `AAD = "common-knowledge-priv-aes256gcm/v1|{owner_z32}|{full_storage_path}"`, per-device paths `/priv/common-knowledge/v1/policies/{deviceId}/...` and `/priv/common-knowledge/v1/state/{projectSlug}/{deviceId}.json.enc`, browser `cache: "no-store"`, exempting `/priv/common-knowledge/v1/index/8/` owned natively by `createIndexSealer`).
2. **Single Canonical Embedded-Signature RFC 8785 JCS Format:**
   - Every `/pub/common-knowledge/v1/` JSON record carries an embedded `"signature"` object over standards-compliant **RFC 8785 (JCS)** UTF-8 bytes; outer carrying envelopes and length-prefixed signature preimages are forbidden.
   - **Canonical Signing Preimage:** `b"common-knowledge-record-v1\x00" || utf8(canonical_storage_path) || b"\x00" || utf8(jcs_without_signature)`, where `canonical_storage_path` is the exact `/pub/common-knowledge/v1/...` storage path and `jcs_without_signature` is the RFC 8785 canonical JSON serialization of the record object with the top-level `"signature"` member removed.
   - **Strict RFC 8032 Ed25519 Verification:** All verifiers MUST enforce strict RFC 8032 verification (`ed25519-dalek::VerifyingKey::verify_strict`, rejecting non-canonical `S` and small-order points) and canonical 86-char unpadded base64url encoding (final char in `[AEIMQUYcgkosw048]`, verified by decode-then-reencode equality) against the author's 52-char lowercase z-base-32 `PubkyId`.
3. **Single-DHT Ownership (`ck-dht` as Sole DHT Owner, `libtorrent` DHT Disabled):**
   - `crates/ck-dht` (wrapping `pubky/mainline` `v8.0.1`, `MIT`) owns the **sole** `mainline::async_dht::AsyncDht` instance and UDP socket per node. It bridges `pkarr::SignedPacket` via the public verifying constructor `SignedPacket::from_relay_payload` to and from `mainline::MutableItem` (`BEP 44`, preserving `DhtClient` conflict/freshness semantics) alongside `BEP 5` `get_peers` / `announce_peer` lookups on `btih_v2[0..20]`.
   - `arvidn/libtorrent` does NOT accept an external Rust UDP socket and MUST NOT spawn a second DHT. Every `libtorrent` session launched by `ck-p2p` MUST explicitly set `enable_dht: false`, `enable_upnp: false`, `enable_natpmp: false`, `enable_lsd: false`, and explicit `listen_interfaces`, receiving peer endpoints strictly via explicit peer injection (`connect_peer`) from `ck-dht`'s `mainline::AsyncDht::get_peers(btih_v2[0..20])` plus `BEP 11` PEX and `BEP 19` WebSeeds.
   - Control separation: `ck-dht` separates three orthogonal toggles: `serve_dht` (routing-node server vs `BEP 43` read-only `ro=1`), `announce_peer` (disabled unless opted-in seeding is active, and MUST pass `libtorrent`'s explicit configured BitTorrent listen port, NEVER `None` / the DHT UDP port), and `publish_pkarr` (controlled solely by identity key actions).

### 3.3 Internal P2P Transfer Contract (`TorrentBundleDescriptor`) and `bundle_merkle_blake3`

To prevent schema-ID collision with the public `/pub/common-knowledge/v1/` `CheckpointManifest` (`common-knowledge.checkpoint.v1`), `ck-p2p` names its internal bulk-transfer descriptor **`TorrentBundleDescriptor`** (`schema: "common-knowledge.torrent-bundle.v1"`). Every public `CheckpointManifest`, `DatasetManifest`, and `ReleaseRecord` references the exact same `bundle_merkle_blake3` and per-file `pieces_root` values.

- **Allowed Artifact File Roles and Extensions:**
  - Structurally validated tensor formats: `.safetensors`, `.gguf`.
  - Structurally validated pre-tokenized dataset shards: **`.tok16`** (`uint16_le` packed token IDs; structural validator asserts `byte_length > 0`, `byte_length % 2 == 0`, `byte_length == 2 * token_count`, and every decoded `uint16_le` token `< vocab_size`).
  - Schema-validated metadata / corpora: `.json`, `.jsonl`.
  - Unpacked UTF-8 text roles for Credible Exit self-containment: `source_file`, `license_text`, `attribution_notice` (`ATTRIBUTIONS.jsonl`, `THIRD_PARTY_NOTICES`), `sbom_cyclonedx` (CycloneDX 1.6 JSON), and `retrieval_index` (deterministic BM25 index JSON/UTF-8).
  - **Hard-banned extensions:** `.bin`, `.pkl`, `.pickle`, `.pt`, `.pth`, `.ckpt`, `.joblib`, `.dill`, `.cloudpickle`, `.npz`, `.tar`, `.gz`, `.bz2`, `.xz`, `.zst`, `.zip`, `.whl`, `.so`, `.dll`, `.dylib`, `.exe`.
- **Canonical `bundle_merkle_blake3` Computation (Single Source of Truth with `common-knowledge-v1.md`):**
  1. Reject empty FileSets (`files.length == 0`) and reject any duplicate `relative_path`, case-fold duplicate, or Unicode NFC/NFD normalization collision.
  2. Sort `files[]` in strict ascending UTF-8 byte order by `relative_path`.
  3. Format each entry as the exact UTF-8 line `"{relative_path}\t{byte_length}\t{sha256}\t{blake3}\n"`, concatenate all lines in order, and compute `BLAKE3` (32 bytes, lowercase 64-char hex).
- **Per-File BEP 52 `pieces_root` Rule:** Each non-empty entry in `files[]` carries its own per-file `pieces_root` (`0`-byte files omit `pieces_root`). Multi-file bundles are authenticated at the bundle level by `bundle_merkle_blake3` and `btih_v2` (SHA-256 of the v2 `info` dictionary); Common Knowledge NEVER invents a non-standard multi-file BEP 52 `pieces_root`.

```json
{
  "schema": "common-knowledge.torrent-bundle.v1",
  "bundle_merkle_blake3": "4b92c7...",
  "info_name": "ck-4b92c7...",
  "total_bytes": 198432190,
  "file_count": 5,
  "bep52_piece_length": 262144,
  "files": [
    {
      "relative_path": "adapter_config.json",
      "role": "adapter_config",
      "byte_length": 1024,
      "sha256": "a1b2...",
      "blake3": "c3d4...",
      "pieces_root": "a1b2...",
      "media_type": "application/json"
    },
    {
      "relative_path": "adapter_model.safetensors",
      "role": "lora_adapter_safetensors",
      "byte_length": 47192064,
      "sha256": "1122...",
      "blake3": "3344...",
      "pieces_root": "5566...",
      "media_type": "application/x-safetensors"
    },
    {
      "relative_path": "local_checkpoint_meta.json",
      "role": "local_checkpoint_meta",
      "byte_length": 2480,
      "sha256": "7788...",
      "blake3": "99aa...",
      "pieces_root": "7788...",
      "media_type": "application/json"
    },
    {
      "relative_path": "model.gguf",
      "role": "lora_adapter_gguf",
      "byte_length": 47210496,
      "sha256": "bbcc...",
      "blake3": "ddee...",
      "pieces_root": "ff00...",
      "media_type": "application/x-gguf"
    },
    {
      "relative_path": "optimizer.gguf",
      "role": "inner_optimizer_state",
      "byte_length": 104026126,
      "sha256": "1234...",
      "blake3": "5678...",
      "pieces_root": "9abc...",
      "media_type": "application/x-gguf"
    }
  ],
  "transports": {
    "bittorrent_v2": {
      "btih_v2": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "mainline_dht_info_hash": "0123456789abcdef0123456789abcdef01234567",
      "piece_length": 262144,
      "torrent_sha256": "fedcba...",
      "torrent_manifest_uri": "https://mirror.example.org/ck/v1/torrents/4b92c7.torrent",
      "magnet": "magnet:?xt=urn:btmh:12200123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef&dn=ck-4b92c7",
      "trackers": []
    },
    "https_mirrors": [
      {
        "base_url": "https://mirror.example.org/ck/v1/bundles/",
        "bep19_webseed": true,
        "supports_range": true
      }
    ]
  }
}
```

### 3.4 Transport 1 (Primary P2P): Exact BEP 52 Algorithm, Golden Vectors, and Isolated `libtorrent`

1. **Exact Normative BEP 52 Merkle Algorithm (Verified Against `arvidn/libtorrent` `src/merkle.cpp` and `src/create_torrent.cpp`):**
   - Constants: leaf block size `B = 16,384` bytes (`16 KiB`), empty-block padding hash `ZERO32 = 0x00 * 32` (32 zero bytes; NOT `SHA256([0u8; 16384])`). `piece_length` MUST be a power of 2 in `[16384, 67108864]`, with `blocks_per_piece = piece_length / 16384` and depth `d = log2(blocks_per_piece)`.
   - **Deterministic piece length schedule:** `262,144` (`256 KiB`) for `total_bytes <= 512 MiB`; `1,048,576` (`1 MiB`) for `512 MiB < total_bytes <= 8 GiB`; `4,194,304` (`4 MiB`) for `total_bytes > 8 GiB`.
   - **Empty file (`file_size == 0`):** Omit `"pieces root"` from `info["file tree"]`; emit no `"piece layers"` entry.
   - **Single-piece file (`1 <= file_size <= piece_length`, including `<= 16 KiB` single-leaf files):** Split into `k = ceil(file_size / 16384)` block hashes `h_i = SHA256(block_i)`. Pad `[h_0, ..., h_{k-1}]` to `next_pow2(k)` leaves using `ZERO32`, fold pairs via `SHA256(left || right)` up to the single 32-byte `"pieces root"`, and emit **no** `"piece layers"` entry.
   - **Multi-piece file (`file_size > piece_length`):**
     1. Partition the `k` leaf block hashes into pieces of up to `blocks_per_piece` hashes. For **every** piece (including the partial final tail piece!), pad that piece's leaf list to the full **`blocks_per_piece`** leaves using `ZERO32` and fold to its 32-byte piece hash so every hash in `"piece layers"` sits at uniform depth `d = log2(blocks_per_piece)`. (Never pad a multi-piece file's partial tail piece to `next_pow2(tail_blocks)` instead of `blocks_per_piece`: doing so breaks BEP 52 and produces `18ac3e7343f01689...` instead of the valid `e2a496cae3dac088...` for a 1-byte `'d'` tail at `piece_length = 262,144`.)
     2. Concatenate the raw 32-byte piece hashes in order and store under `piece layers[raw_32B_pieces_root]`.
     3. Compute the depth-`d` zero-subtree pad hash `Z_d` by starting at `h = ZERO32` and applying `h = SHA256(h || h)` exactly `d` times (`merkle_pad(blocks_per_piece, 1)`; for `piece_length = 262,144`, `d = 4`, `Z_4 = 536d98837f2dd165a55d5eeae91485954472d56f246df256bf3cae19352a123c`).
     4. Pad the piece-hash list to `next_pow2(num_pieces)` using `Z_d` and fold pairs via `SHA256(left || right)` up to `"pieces root"` (mathematically identical to folding all `k` raw leaf hashes padded to `next_pow2(k)` with `ZERO32`).
   - **Deterministic `.torrent` Serialization and Pre-Peer Validation:**
     - Pure v2 only (`info["meta version"] = 2`, `info["name"] = "ck-" + bundle_merkle_blake3[:16]`, `info["piece length"]`, `info["file tree"]`, top-level `"piece layers"`).
     - Strict canonical bencode: keys sorted in ascending raw byte order, integers with no leading zeros or `-0`, raw 32-byte binary strings for `"pieces root"` and `"piece layers"` keys/values.
     - Before connecting to any peer or mirror, `ck-p2p` verifies `SHA256(bencode(info)) == btih_v2`, verifies `torrent_sha256`, verifies that every file's `"pieces root"` matches the signed manifest's `files[].pieces_root`, and folds every out-of-info `"piece layers"` entry up using `Z_d` to prove it reproduces its exact in-info `"pieces root"`.
   - **Exact Piece-Layer Hosting Math:** A `2.2 GiB` exact artifact at `1 MiB` piece length has `ceil(2.2 GiB / 1 MiB) = 2,253` pieces = `72,096 B` (`70.41 KiB`) of `piece layers`; `Qwen3-4B` `--pure Q4_0` (`2,158.46 MiB`) at `1 MiB` has `2,159` pieces = `69,088 B` (`67.47 KiB`); a `100 GiB` checkpoint at `4 MiB` has `25,600` pieces = `819,200 B` (`800.00 KiB`). `.torrent` binaries exceeding the `512 KiB` Pubky record ceiling are served from pinned HTTPS mirrors (authenticated by `torrent_sha256` and `btih_v2`) or exchanged via BEP 9 metadata extension over BitTorrent.

2. **Verified BEP 52 Golden Test Vectors (`piece_length = 262,144`, `blocks_per_piece = 16`, `d = 4`, fill byte `0x64` `'d'`):**

| File Size (Bytes) | `piece layers` Count | Exact BEP 52 `pieces_root` (64-char hex) | Exact `piece layers` Hashes (32 B each) |
| ---: | :---: | :--- | :--- |
| `0` | `0` (omitted) | Omitted (`None`) | None |
| `1` | `0` (omitted) | `18ac3e7343f016890c510e93f935261169d9e3f565436429830faf0934f4f8e4` | None (`<= piece_length`) |
| `16,384` | `0` (omitted) | `1632b84ca0759c5d457866e7849ed443aac9a95a042c551439868198d5dc5b41` | None (`<= piece_length`) |
| `16,385` | `0` (omitted) | `caf1e0ff8f67ae1a9f3387cb7c16b430689574f43134229d1b57e0b17f7a6dba` | None (`<= piece_length`, 2 leaves padded to 2) |
| `262,144` | `0` (omitted) | `98ec5530fe01fc4a7a656e4024f79a1cea2b50b0852be0ec4475cb454c49e191` | None (`== piece_length`) |
| `262,145` | `2` | `95f03806bfec3e98969e6f01ea02114d6944bf8b4e323d300bfabe2a0f98278f` | `piece[0] = 98ec5530fe01fc4a7a656e4024f79a1cea2b50b0852be0ec4475cb454c49e191`<br>`piece[1] = e2a496cae3dac0881605e2a4eda507d556953a8ea68dd92dc037fa061363c965` (tail padded to 16 leaves with `ZERO32`; wrong next-pow2 tail would be `18ac3e73...`) |
| `524,289` | `3` | `aca50d9d57bc7e54a09502e1f9a84fbb70f1678df1eb657bbb3f1e07ae5e7272` | `piece[0] = 98ec5530...`, `piece[1] = 98ec5530...`, `piece[2] = e2a496ca...` (folded with 4th sibling `Z_4 = 536d98837f2dd165a55d5eeae91485954472d56f246df256bf3cae19352a123c`) |

3. **Isolated `libtorrent` Session Configuration and True Zero-Upload Default (`ck_bt_worker.py`):**
   - Mandatory session settings on every invocation: `enable_dht = False`, `enable_upnp = False`, `enable_natpmp = False`, `enable_lsd = False`, `anonymous_mode = True`, `mixed_mode_algorithm = prefer_tcp` disabled in favor of `BEP 29` uTP LEDBAT.
   - **True zero-upload enforcement when `seed_enabled == False` (default):** Setting a non-zero `upload_rate_limit` still permits sending BitTorrent piece payloads (`msg_id == 7`) over outbound connections and is strictly forbidden. Under default `seed: false`, `ck-p2p` uses BEP 19 HTTPS `Range` retrieval unless `--p2p-leech` is explicitly passed; when `--p2p-leech` runs under `seed_enabled == False`, `ck_bt_worker.py` binds `listen_interfaces = "127.0.0.1:0"` (outbound-only), enforces `unchoke_slots_limit = 0`, explicit `seed_choking_algorithm = fastest_upload` (with zero unchoke slots), `seed_mode = False`, `upload_mode = False`, `share_mode = False`, AND installs a session peer-plugin filter that drops and rejects every incoming BEP 3 `request` message (`msg_id == 6`) before the piece-serving layer can ever enqueue a `piece` message (`msg_id == 7`). Peers discovered by `ck-dht` (`mainline::AsyncDht::get_peers(btih_v2[0..20])`) are injected via `handle.connect_peer(ip, port)` alongside `BEP 19` WebSeeds, and the torrent handle is removed immediately upon full verification.
   - **Explicit opt-in seeding (`seed_enabled == True`):** Binds `listen_interfaces` to the user-configured interface and explicit BitTorrent port `P_bt` (`0.0.0.0:<P_bt>` or pinned `bind_interface:<P_bt>`), restores configured `unchoke_slots_limit` and `max_upload_kib_s`, disables the `msg_id == 6` drop filter, and instructs `ck-dht` to call `announce_peer(btih_v2[0..20], P_bt)`.

### 3.5 Transport 2 (WebSeed Accelerator and Direct Fallback): Exact BEP 19 URLs and Hardened HTTPS `Range`

1. **Exact BEP 19 Multi-File vs Single-File Mirror URL Convention:**
   - **Multi-file bundle (default for checkpoints, datasets, and releases):** Mirror `base_url` MUST end with a trailing `/` (`<mirror_url_with_slash>`). Every file is hosted at the exact BEP 19 multi-file URL **`<mirror_url_with_slash><info["name"]>/<relative_path>`** (for example `https://mirror.example.org/ck/v1/bundles/ck-4b92c7.../model.gguf`). This guarantees 100% compatibility between `libtorrent` `url-list` WebSeeds and direct `https-range.ts` fallback with zero HTTP `404` mismatches.
   - **Single-file torrent:** When a `.torrent` contains exactly one file with no directory nesting, `base_url` points directly to the exact file URL (no trailing slash).
2. **Hardened HTTPS `Range` Fallback (`https-range.ts`):**
   - **HTTPS-only & SSRF IP Pinning:** Reject non-`https://` schemes, embedded `@` credentials, and URLs `> 2,048` chars. Resolve DNS explicitly before opening each TCP socket, connect strictly to the validated pinned IP (preserving TLS SNI and certificate hostname verification), and **reject** loopback (`127.0.0.0/8`, `::1`), RFC 1918 (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), link-local and cloud metadata (`169.254.0.0/16`, `fe80::/10`), CGNAT (`100.64.0.0/10`), IPv6 ULA (`fc00::/7`), multicast, unspecified (`0.0.0.0/8`, `::`), and IPv4-mapped IPv6 (`::ffff:0:0/96`) addresses on both initial resolution and every redirect (max `3` redirects; reject cross-scheme downgrades or redirects into private ranges; overrideable strictly via `--allow-private-mirror` in local CI harnesses).
   - **Strict `206` / `Content-Range` / `ETag` / Identity Framing:** Send `Accept-Encoding: identity` and reject any response whose `Content-Encoding` is not absent or `identity`. On every ranged window (`4 MiB` aligned to `piece_length`), require exact HTTP `206 Partial Content` (hard-reject `200 OK` on non-zero start offsets so offsets never corrupt), verify `Content-Range: bytes <start>-<end>/<expected_total_bytes>` and `Content-Length == end - start + 1`, and pin the mirror's strong `ETag` (non-`W/`) via `If-Range` / `If-Match` across every subsequent request (restarting the file cleanly or rotating mirrors on HTTP `412 Precondition Failed` or `200`). Quarantine any mirror after `3` consecutive protocol or Merkle hash failures.
   - **Crash-Safe `.part` Resume and Reverification:** Write received piece ranges into `<staging>/<relative_path>.part` with an atomic fsynced `.part.json` progress bitmap. On resume after crash or restart, **never trust `.part.json` blindly**: re-hash every piece marked completed in `.part.json` against the verified `piece layers` / `pieces_root` (clearing any unverified or corrupted piece bits before requesting remaining ranges), fsync the completed `.part` file, verify full `sha256` and `blake3`, and atomically rename `.part` to `<relative_path>`.

### 3.6 Unified Transport Orchestrator and Local Cache Integrity

`ck-p2p` supports `--transport auto|bt|https`:
- In `auto` mode under default `seed: false`, `ck-p2p` retrieves verified bundles over hardened BEP 19 HTTPS `Range` mirrors unless `--p2p-leech` is passed, in which case `ck-p2p` runs isolated `libtorrent` (`BEP 52`, `enable_dht: false`, `unchoke_slots_limit: 0`, `msg_id == 6` request drop filter, `ck-dht` peer injection, and `BEP 19` WebSeeds attached) with strict zero piece-upload enforcement. When `--seed` (or `--transport bt --seed`) is explicitly opted in, `ck-p2p` downloads and seeds over BitTorrent v2 + Mainline DHT + BEP 19 WebSeeds. If UDP/libtorrent is unavailable or `--transport https` is selected, `ck-p2p` executes `https-range.ts` directly.
- **Disk Usage Distinction (`1.0x` Steady-State vs `2.5x` Transient Staging):**
  - Incoming downloads stage under `$CK_HOME/store/.staging/<bundle_merkle_blake3>-<uuid>/<relative_path>`.
  - Before promotion, `ck-p2p` verifies every file's byte length, `sha256`, `blake3`, `pieces_root`, structural format validator (Section 4.3, Gate 7), and aggregate `bundle_merkle_blake3`.
  - Promotion fsyncs all files and parent directories, atomically renames the staging folder to `$CK_HOME/store/bundles/<bundle_merkle_blake3>/`, and writes a sibling `<bundle_merkle_blake3>.verified.json` receipt beside the bundle directory (leaving the bundle directory inventory byte-exact to its manifest).
  - **Steady-state storage is `1.0x`** (the single verified directory is directly mmap-ed by `llama.cpp`/`safetensors` and directly seeded in place by `libtorrent` with zero Corestore duplication), while `ck fit` enforces **`>= 2.5x` free disk space preflight** to accommodate transient staging, atomic promotion, and concurrent checkpoint writes safely.

### 3.7 Opt-In Seeding Privacy Controls

Seeding exposes a node's IP address on the public Mainline DHT and accepts inbound BitTorrent connections. Common Knowledge enforces strict opt-in privacy:

| Policy Control | Default Value | Enforcement Behavior |
| :--- | :--- | :--- |
| `seed_enabled` | `false` | Fresh installs NEVER announce to Mainline DHT (`ck-dht` uses `BEP 43` read-only mode, `announce_peer` disabled, zero DHT port `6881` egress when idle), retrieve via BEP 19 HTTPS unless `--p2p-leech` is passed, enforce true zero-upload (`unchoke_slots_limit = 0`, `upload_mode = false`, `share_mode = false`, `seed_mode = false`, plus session plugin rejecting all incoming BEP 3 `msg_id == 6` requests so `0` `msg_id == 7` piece bytes can ever be sent), keep `libtorrent` outbound-only (`127.0.0.1:0`), disable UPnP/NAT-PMP/PCP/LSD, and drop torrent handles immediately after verification. |
| First-time opt-in consent | Required once | Running `ck seed add <bundle_id>` without `--ack-ip-exposure` prints a plain-language IP-disclosure notice and prompts before persisting consent in `$CK_HOME/config.json`. |
| Loud error on unseedable bundle (fixes `#6292`) | Always enforced | Requesting `--seed` on any bundle or transport lacking a valid `bittorrent_v2` locator immediately fails with `SeedingUnavailableError` (code `CK_SEEDING_UNAVAILABLE`, exit code `24`). |
| Per-bundle allowlist | Explicit IDs only | Only `bundle_merkle_blake3` IDs recorded in `$CK_HOME/p2p/seeding.json` are seeded; downloading other artifacts never auto-enrolls them. |
| Bandwidth, congestion, and peer caps | `max_upload_kib_s: 2048`, `max_seed_peers: 32`, `prefer_utp_ledbat: true` | Enforced in `libtorrent` (`upload_rate_limit`, `max_connections`, `BEP 29` uTP LEDBAT) so residential contributors avoid uplink bufferbloat. |
| Network isolation flags | `enable_dht: false`, `enable_upnp: false`, `enable_natpmp: false`, `enable_lsd: false`, `anonymous_mode: true`, `socks5_proxy: null`, `bind_interface: null` | All port-mapping and multicast-discovery protocols stay off by default; UPnP/NAT-PMP may only be enabled explicitly alongside `seed_enabled: true` via `--allow-port-mapping`. |
| Instant revocation (`ck seed remove <id> --purge`) | Immediate | Drops the `libtorrent` handle and resume data, stops `ck-dht` re-announces for `btih_v2[0..20]`, removes `seeding.json` entry, and optionally deletes the verified bundle directory. |

#### 3.7.1 Network Metadata, Peer IP Visibility, and `/priv/` Homeserver Boundaries

Common Knowledge distinguishes clearly between cryptographic payload integrity/confidentiality and network-layer traffic metadata so operators in sensitive environments can choose an appropriate threat-model profile:

1. **BitTorrent v2 and Mainline DHT Peer IP Visibility:**
   - **Opt-in seeding (`seed_enabled: true`) and P2P leeching (`--p2p-leech`):** Calling `announce_peer`, accepting inbound BitTorrent connections, or connecting outbound to swarm peers exposes the node's routable IP address (and BitTorrent listen port when seeding) to swarm participants and DHT routing neighbors.
   - **Mainline DHT and PKARR resolution:** Direct UDP `BEP 5` / `BEP 44` lookups and publishes reveal the client's source IP address and queried/published key hashes to contacted DHT nodes; HTTP PKARR relay queries expose the same metadata to the relay operator.
   - **Recommended operator profiles for high-risk or censored jurisdictions:**
     - **HTTPS WebSeed-only consumer mode (default `seed_enabled: false`, `--transport https`):** Retrieves verified bundles exclusively over TLS `BEP 19` HTTPS mirrors with `BEP 52` piece-hash verification on disk and zero BitTorrent swarm connections or UDP port `6881` announcements.
     - **VPN, WireGuard, or SOCKS5 / Tor proxy routing:** Route HTTPS WebSeed fetches, homeserver requests, PKARR relay calls, and `libtorrent` sessions (`socks5_proxy`, `anonymous_mode: true`, `bind_interface` pinned to the tunnel interface, `enable_upnp: false`, `enable_natpmp: false`, `enable_lsd: false`) strictly through a trusted VPN/WireGuard egress or Tor SOCKS5 proxy. Because Tor carries TCP streams rather than raw UDP Mainline DHT packets, Tor-only operators MUST run in HTTPS WebSeed + HTTPS PKARR relay (or pinned-mirror) mode with UDP DHT disabled.
   - **Distributed training transport confidentiality:** Multi-host `ck diloco` deployments operating outside an already-encrypted private overlay MUST wrap worker-to-coordinator traffic in TLS or PubkyTLS (or WireGuard/SSH tunnels) so training cadence and outer pseudo-gradients are not exposed in plaintext HTTP.
2. **`/priv/common-knowledge/v1/` Homeserver Metadata Boundaries:**
   - Client-side `:rwe` `AES-256-GCM` encryption (`common-knowledge-priv-aes256gcm/v1` and `createIndexSealer`, see [common-knowledge-v1.md](common-knowledge-v1.md) Section 2.4) prevents a homeserver operator from reading, modifying, or cross-path swapping private policy, allowance, or FSM state payloads.
   - Encryption does **not** hide transport and storage metadata from the homeserver operator: the homeserver still observes `/priv/` storage path prefixes, object counts, ciphertext byte lengths, read/write timing and sync cadence, client source IP addresses (unless tunneled over VPN or Tor), and public social graph edges (`/pub/social/v1/follows/`, `/pub/social/v1/tags/`). Operators requiring strict metadata separation should self-host a Pubky homeserver or route client traffic through a VPN/Tor tunnel.

#### 3.7.2 Root `z-base-32` Key Compromise Blast Radius and `v1.1` Key Lifecycle Roadmap

1. **v1 Root Key Model and Blast Radius:**
   - Every Pubky identity is a self-certifying 52-character `z-base-32` Ed25519 public key with no central registry or certificate authority. Consequently, compromising a root `z-base-32` private key grants full authority to sign new public records under that key, issue or replace `PublisherDelegation` certificates, and publish new `_pubky.<z32>` PKARR records.
   - **v1 Mitigations:**
     - Keep root project and coordinator keys offline/cold and issue short-lived, role-scoped `PublisherDelegation` certificates (`checkpoint` or `release` roles bounded by `not_before` and `expires_at`) to hot training or CI signers so hot-key compromise is strictly time-bounded (with local `revokedDelegationIds` filtering already enforced in `packages/ck-indexer` and queued for Python/Rust `ck-core` parity).
     - Historical records and checkpoints remain tamper-evident through immutable `*_record_blake3` and `bundle_merkle_blake3` pins.
     - Malicious authorized manifests or equivocation under a compromised coordinator key trigger `P_hard_violation`, halting volunteer compute and sponsor allowances immediately and allowing the community to continue cleanly via a `ForkRecord` under a fresh coordinator `z-base-32` key.
   - **Known v1 Gap:** Common Knowledge v1 does not yet define a signed, discoverable voluntary key-rotation chain or on-protocol key-revocation tombstone for non-adversarial key loss or planned rotation of contributor, verifier, or project identities.
2. **`v1.1` Additive Key Lifecycle Roadmap (Post-Phase-0 Track C Launch Gate):**
   - **Signed `KeyRotationRecord` and Revocation Tombstones (`v1.1`):** Introduce a signed supersession record linking an existing `z-base-32` identity (or pre-committed recovery key) to a successor key alongside a signed discoverable revocation list for compromised `PublisherDelegation` IDs and compromised root keys.
   - **Scoped Sub-Key Delegations for Attestations and Contributions (`v1.1`):** Extend the time-bounded, revocable delegation envelope (`allowed_roles`) beyond `checkpoint` and `release` to include `attestation` and `contribution`, enabling human operators to delegate automated verification, mirroring, or AI-agent publishing to disposable sub-keys without exposing root PKARR keys.

### 3.8 Cross-Platform Parity Contract (Linux, macOS, Windows)

1. **Strict Path, Case, and Unicode Normalization Validation:** Bundle creation and verification both reject empty FileSets, exact duplicate `relative_path` values, backslashes, absolute paths, `"."` or `".."` segments, empty segments (`//`), control characters, Windows reserved names (`CON`, `PRN`, `AUX`, `NUL`, `COM1` through `COM9`, `LPT1` through `LPT9`), trailing dots/spaces, ASCII/Unicode case-fold collisions (`Model.gguf` and `model.gguf`), and Unicode NFC/NFD collisions (preventing silent file overwrites on macOS APFS).
2. **Atomic Replace on Windows:** Directory promotion retries transient `EACCES`/`EPERM` locks (up to 5 retries with 50 ms backoff) and invokes `MoveFileExW` with `MOVEFILE_REPLACE_EXISTING`.
3. **Zero-Copy Linking Fallback:** Exporting a verified bundle from `$CK_HOME/store/bundles/<bundle_merkle_blake3>/` to a working directory attempts `reflink` (macOS APFS `clonefile`, Linux Btrfs/XFS `FICLONE`), falls back to read-only hardlinks on the same volume, and falls back to streamed copy across volumes.
4. **Minimal Native Prebuild Matrix:** CI verifies prebuilt `libtorrent` wheels and compiled `ck-dht` (`pubky/mainline`) binaries across `ubuntu-24.04` (`x86_64`, `aarch64`), `macos-15` (`arm64`), and `windows-2025` (`x86_64`), with pure-TS/Python `bep52` and `https-range.ts` requiring zero native compilation.

## 4. Clean-Room `ck-lora`, Hardware Fit, Merging, and Offline Serving (`Apache-2.0`)

### 4.1 Dual-Engine Training Architecture (`gguf-native` and `torch-qlora`)

To satisfy [OL6](../decisions.md) (`Qwen3 4B` `Apache-2.0` `Q4_0` LoRA fine-tuning across `contextLength` `2048` to `8192`) and [OL7](../decisions.md) (heterogeneous consumer GPUs alongside unified-memory workstations), `ck-lora` implements a **single manifest, dual-engine architecture**:

| Dimension | Engine A: `gguf-native` (`tetherto/qvac-fabric`, `MIT`) | Engine B: `torch-qlora` (`PyTorch` `BSD-3-Clause` + `PEFT` `Apache-2.0` + `bitsandbytes` `MIT`) |
| :--- | :--- | :--- |
| Primary Hardware Target | 64 to 128+ GiB unified-memory workstations, 40 to 48+ GiB GPUs, 2x 24 GiB `-sm tensor` rigs, CPU-only fallback | Consumer GPUs: **12 GiB tier (`ctx <= 4096`)**, **16 GiB tier (`ctx <= 8192` with paged 8-bit AdamW)**, **24 GiB tier (`ctx <= 8192` NF4 or BF16)** |
| Base Weight Input | Direct `--pure` `Q4_0` GGUF (`2,158.46 MiB`, all trainable weights `Q4_0`) | `Qwen/Qwen3-4B` `safetensors` loaded in 4-bit NF4 (or `BF16` on `>= 24 GiB`) |
| Activation Checkpointing | **None in GGML** (all 36 layers stay resident in compute graph) | **Full per-layer gradient checkpointing** + SDPA + chunked cross-entropy (`chunk_size = 512`) |
| Runtime Dependencies | Zero Python required (standalone compiled C++ binary) | Ring 2 Python 3.11+ permissive wheels (CPU/ROCm/MPS) plus optional Ring 3 `common-knowledge-accel-cuda` plugin |
| Checkpoint Output | `model.gguf` + `optimizer.gguf` + auto-exported `adapter_model.safetensors` + `adapter_config.json` + `local_checkpoint_meta.json` | `adapter_model.safetensors` + `adapter_config.json` + `optimizer.safetensors` (full 8-bit or FP32 state) + `rng_state.safetensors` + auto-exported `model.gguf` + `local_checkpoint_meta.json` |
| Portability Scope | Direct hot-load into `llama-server --lora model.gguf` and `ck merge`; same-engine training continuation (`gguf-native` to `gguf-native`) | Direct hot-load into `llama-server --lora model.gguf` and `ck merge`; same-engine training continuation (`torch-qlora` to `torch-qlora`). NF4 and `Q4_0` are distinct numerical bases: portable for inference and merging, NOT bit-exact cross-engine training continuation. |

### 4.2 Exact `Qwen3 4B` (`Apache-2.0`) `Q4_0` Architecture, Per-Tensor LoRA Math, and Tier Matrix

Verified directly from `https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json`:

- **Architecture and Context Profiles:** `Qwen3ForCausalLM` (`general.architecture = "qwen3"`), `L = 36` layers, `H = 2560` hidden size, `N_Q = 32` query heads, `N_KV = 8` KV heads (4:1 GQA), `D = 128` head dim, `I = 9728` SwiGLU intermediate size, `V = 151936` vocab size, `tie_word_embeddings = true`, `attention_bias = false`, `rope_theta = 1000000`, per-layer QK-Norm (`attn_q_norm`, `attn_k_norm` of dim `128`). **Context metadata distinction:** `config.json` declares `max_position_embeddings = 40960` (divisible by `2048`, `4096`, and `8192`), whereas the Qwen3 model-card native deployment context profile (without YaRN scaling) is **`32,768`** tokens.
- **Exact Per-Tensor Dimension and LoRA Impact (`N_Q * D = 4096 != H = 2560`):**
  - `attn_q` is `2560 x 4096` (`6,656` LoRA params/rank, **`+30.0%`** vs naive `2560 x 2560` `5,120`/rank); `attn_o` is `4096 x 2560` (`6,656`/rank, **`+30.0%`**).
  - `attn_k` and `attn_v` are `2560 x 1024` (`3,584` LoRA params/rank each, **`-30.0%`** vs naive `5,120`/rank).
  - Across all four attention projections combined, the larger Q/O and smaller K/V cancel out to `20,480` LoRA params/rank per layer (matching a naive square sum), while **Q and O activation tensors are `+60.0%` larger** (`4,096` vs `2,560`) and K/V activation tensors are `-60.0%` smaller (`1,024` vs `2,560`). Estimators MUST compute per-tensor shapes rather than substituting `H` for `N_Q * D`.
- **Exact base parameter count (tied embeddings):** `4,022,468,096` (`4.0225B`: `388,956,160` embedding + `3,633,315,840` linear across 36 layers + `196,096` RMS/QK norms).
- **Canonical `--pure` `Q4_0` weight size (`0.5625 B/param`):** `2,158.46 MiB` (`2.11 GiB`, all quantized weights strictly `Q4_0`, norms `F32`). Non-`--pure` `llama-quantize Q4_0` files that silently retain `Q6_K` (`2,254.10 MiB`) or `Q8_0` (`2,343.93 MiB`) embeddings are rejected by Gate 1 for `gguf-native` training.

#### Table A: Exact LoRA Adapter and Optimizer Sizes (`Qwen3 4B`)

| Target Modules | Rank `r` | Trainable Params | `model.gguf` (`FP32`) | `FP32` AdamW (`m + v`) | Paged 8-Bit AdamW (`state1+2` + `absmax` + `qmap`) | Total Resident (`FP32` Opt / `8-Bit` Opt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Attention (`q, k, v, o`) | `8` | `5,898,240` | `22.50 MiB` | `45.00 MiB` | `11.27 MiB` | `90.00 MiB` / `56.27 MiB` |
| Attention (`q, k, v, o`) | `16` | `11,796,480` | `45.00 MiB` | `90.00 MiB` | `22.54 MiB` | `180.00 MiB` / `112.54 MiB` |
| Attention (`q, k, v, o`) | `32` | `23,592,960` | `90.00 MiB` | `180.00 MiB` | `45.09 MiB` | `360.00 MiB` / `225.09 MiB` |
| All 7 Linear (`q, k, v, o, gate, up, down`) | `8` | `16,515,072` | `63.00 MiB` | `126.00 MiB` | `31.56 MiB` | `252.00 MiB` / `157.56 MiB` |
| All 7 Linear (`q, k, v, o, gate, up, down`) | `16` | `33,030,144` | `126.00 MiB` | `252.00 MiB` | `63.13 MiB` | `504.00 MiB` / `315.13 MiB` |
| All 7 Linear (`q, k, v, o, gate, up, down`) | `32` | `66,060,288` | `252.00 MiB` | `504.00 MiB` | `126.25 MiB` | `1,008.00 MiB` / `630.25 MiB` |

#### Table B: `contextLength` 2048, 4096, and 8192 Analytical Peak Memory (`Qwen3 4B`, `r = 16`, All 7 Linear, Microbatch `1`, `slots = 1`)

| `contextLength` (`C`) | Offline Inference Pre-Reserve (`--pure Q4_0`, `slots = 1`, Base / `+r=16 LoRA`) | Offline Inference Total Budget (`+ B_ctx 0.65 GiB + R_gpu 1.0 GiB`, Base / `+r=16 LoRA`) | `gguf-native` Training with `--train-flash-attn` (No Grad Ckpt) | `gguf-native` Training with `-fa off` (Non-FA Explosion) | `torch-qlora` NF4 + Grad Ckpt + SDPA + Chunked CE (`512`) + Paged 8-Bit AdamW (incl. `B_ctx + R_gpu`) | `torch-lora` BF16 + Grad Ckpt + SDPA + Chunked CE (`512`) + FP32 AdamW (`F_frag = 1.15`, incl. `B_ctx + R_gpu`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2048` | `2.92 GiB` / `3.05 GiB` (`288 MiB` KV) | **`4.57 GiB`** / `4.70 GiB` | `~29 to 38 GiB` | `~65 to 74 GiB` (`+36.0 GiB` scores) | `6.33 GiB` analytical (`~7.5 to 8.5 GiB` empirical) | **`12.45 GiB`** analytical (`12.447 GiB`; `~14.0 GiB` empirical) |
| `4096` | `3.21 GiB` / `3.34 GiB` (`576 MiB` KV) | **`4.86 GiB`** / `4.99 GiB` | `~56 to 74 GiB` | `~200 to 218 GiB` (`+144.0 GiB` scores) | `7.26 GiB` analytical (`~9.5 to 10.8 GiB` empirical) | **`13.40 GiB`** analytical (`13.395 GiB`; `~15.5 GiB` empirical) |
| `8192` | `3.80 GiB` / `3.93 GiB` (`1,152 MiB` KV) | **`5.45 GiB`** / `5.58 GiB` | `~110 to 146 GiB` | `~686 to 722 GiB` (`+576.0 GiB` scores) | `9.10 GiB` analytical (`~12.5 to 15.0 GiB` empirical w/ allocator frag) | **`15.29 GiB`** analytical (`15.290 GiB`; `~18.5 to 20.5 GiB` empirical) |

#### Table C: Honest Hardware Tier Verdict Matrix (Including Mandatory `1,024 MiB` Per-GPU Reserve)

| Hardware Tier | `C = 2048` NF4 QLoRA | `C = 4096` NF4 QLoRA | `C = 8192` NF4 QLoRA | `C = 2048 / 4096 / 8192` BF16 LoRA | Offline Inference (`--pure Q4_0`, `slots = 1`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **12 GiB GPU** (e.g., RTX 3060/4070 12G) | **`FIT`** (paged 8-bit AdamW + grad ckpt + chunked CE `512`) | **`FIT`** (mandatory paged 8-bit AdamW + grad ckpt + chunked CE `512`) | **`NO_FIT`** (or `FIT_WITH_OFFLOAD`; exceeds 12 GiB once allocator fragmentation + `1 GiB` reserve are applied) | **`NO_FIT`** (requires `>= 16 GiB`) | **`FIT`** across `2048..8192` (`4.57` to `5.58 GiB`) |
| **16 GiB GPU** (e.g., RTX 4060 Ti/4080 16G) | **`FIT`** | **`FIT`** | **`FIT` (conditional)** (requires calibrated backend peak + paged 8-bit AdamW + grad ckpt + chunked CE `512`) | `2048`: `FIT` (conditional, `12.45 GiB` analytical); `4096/8192`: `NO_FIT` | **`FIT`** across `2048..8192` |
| **24 GiB GPU** (e.g., RTX 3090/4090 24G) | **`FIT`** | **`FIT`** | **`FIT`** (full headroom) | **`FIT`** across `2048`, `4096`, and `8192` (`12.45` to `15.29 GiB` analytical) | **`FIT`** across `2048..8192` |
| **8 GiB Unified-RAM Laptop** | `NO_FIT` | `NO_FIT` | `NO_FIT` | `NO_FIT` | **`FIT` at `C <= 4096`** (`3.21 GiB` pre-reserve / `4.86 GiB` budgeted leaves OS headroom); `C = 8192` (`3.80 GiB` pre-reserve / `5.45 GiB` budgeted) requires `>= 12 GiB` unified RAM or a dedicated `>= 6 GiB` GPU |

### 4.3 Mandatory `ck-lora` Runtime Invariants, Structural Validation, and Complete Resume (7 Gates)

`ck-lora` refuses to start training unless all seven preflight and runtime gates pass:

1. **Gate 1 (`--pure` Per-Tensor `Q4_0` Check):** Canonical base GGUF creation MUST invoke `llama-quantize --pure <qwen3-4b-f16.gguf> <qwen3-4b-q4_0.gguf> Q4_0`. For `gguf-native`, Gate 1 validates **every individual tensor's `ggml_type`** (never trusting `general.file_type` alone!), rejects any non-norm tensor outside `{F32, F16, Q4_0, Q8_0, TQ1_0, TQ2_0}` (specifically catching hidden `Q6_K`/`Q4_K` fallbacks with exit code `21`), asserts quantized row/block divisibility (`dim0 % 32 == 0` for `Q4_0`), and verifies target-module backward kernel support.
2. **Gate 2 (Strict `n_ctx == n_batch == n_ubatch` and Step-1 Gradient Canary):** For `gguf-native`, always invoke `llama-finetune-lora` with `-c <C> -b <C> -ub <C>` (verified `40960 % C == 0` for `C` in `{2048, 4096, 8192}`). After step 1, assert `L2(blk.0.attn_k.weight.lora_b) > 0` and `L2(blk.0.attn_v.weight.lora_b) > 0` (preventing `tetherto/qvac#6429` silent zero gradients).
3. **Gate 3 (Deterministic SFT Pre-Tokenization and Length Histogram):** Pre-tokenize JSONL with the pinned `Qwen/Qwen3-4B` tokenizer and pinned SHA-256 Qwen3 chat template, emit length quantiles (`p50`, `p95`, `p99`, `max`, `over_limit_count`), validate non-empty `<|im_start|>assistant\n`...`<|im_end|>` target spans (plus `--thinking-mode preserve|strip|require`), and write deterministic `train.jsonl` / `val.jsonl`. Default `--overflow-policy fail` aborts on any over-length row (preventing silent `common/finetune.cpp` drops); `--overflow-policy pack` records pack boundaries in `local_checkpoint_meta.json`.
4. **Gate 4 (Backend Flash-Attention Guard):** Enables `--train-flash-attn` on CUDA, Vulkan, and CPU in `gguf-native`. On Metal (lacking `FLASH_ATTN_EXT_BACK`), forces `-fa off` and evaluates `ck fit` against the non-FA budget so jobs fail cleanly at preflight rather than crashing macOS.
5. **Gate 5 (Atomic Accumulation-Boundary Checkpoint Save and Complete 8-Bit Optimizer Resume):** Every `save_every_steps` completed optimizer steps, `ck-lora` stages into `checkpoints/.tmp_step_XXXXXXXX/` and atomically renames to `checkpoints/step_XXXXXXXX/`. **Strict accumulation-boundary rule for signals (`SIGTERM`/`SIGINT`):** Checkpoints are written **exclusively on completed gradient-accumulation step boundaries** (when accumulated gradients have been applied and zeroed). If `SIGTERM` or `SIGINT` arrives mid-accumulation, `ck-lora` sets a `stop_after_step` flag, finishes the remaining micro-steps of the current `grad_accum_steps` boundary, applies the optimizer step, and writes an exact boundary checkpoint; if a hard shutdown grace timeout expires before the boundary finishes, `ck-lora` aborts cleanly without writing a partial mid-step checkpoint so resume always starts from the last completed step boundary with zero dropped gradient buffers. Each boundary checkpoint contains:
   - `model.gguf` (`FP32` GGUF LoRA adapter) and `adapter_model.safetensors` + `adapter_config.json` (PEFT format, auto-exported via Section 4.5.1).
   - **Complete zero-pickle optimizer state:**
     - For `gguf-native`: `optimizer.gguf` via `ggml_opt_save_state` (`optimizer.iteration`, `optimizer.loss_scale`, `grad_m`, `grad_v`).
     - For `torch-qlora`: `optimizer.safetensors` storing the **complete pinned optimizer state** for every trainable parameter tensor. When running pinned `paged_adamw_8bit`, serialize all seven per-parameter tensors: **`state1` (`uint8`), `state2` (`uint8`), `absmax1` (`float32`), `absmax2` (`float32`), `qmap1` (`float32`), `qmap2` (`float32`), and `step` (`int64`)** (for `adamw_fp32`, serialize `exp_avg`, `exp_avg_sq`, and `step`).
   - `rng_state.safetensors` storing typed CPU (`uint8`), GPU Philox/device generator (`uint8`), and dataloader permutation RNG state (zero `pickle`).
   - `local_checkpoint_meta.json` (`schema = "common-knowledge.local-checkpoint-meta.v1"`, distinct from public `common-knowledge.checkpoint.v1`) recording `engine`, `engine_git_sha`, `optimizer_kind` (`ggml_adamw_fp32` | `paged_adamw_8bit` | `adamw_fp32`), `param_groups`, `grad_accum_steps`, `base_model_sha256`, `dataset_merkle_blake3`, `seed`, `global_step`, `epoch`, `sample_cursor`, `tokens_seen`, `context_length`, `lora_rank`, `lora_alpha`, `use_rslora`, `target_modules`, `lr_scheduler`, `optimizer_loss_scale`, `last_train_loss`, `last_val_loss`, and per-file `sha256` and `blake3`.
   - **Resume acceptance contract:** Same-engine, fixed-seed, identical-hardware continuation MUST match uninterrupted step `N+1` loss within `<= 1e-4` relative delta; heterogeneous cross-hardware continuation adheres to the calibrated hardware parity matrix in [Phase 0 Harnesses Specification](phase-0-harnesses.md).
6. **Gate 6 (`ggml-rpc` Disabled by Default; Authenticated Loopback Tunnel Only):** Single-host multi-GPU `-sm tensor` uses direct local device enumeration without RPC. **`ggml-rpc` is disabled by default.** Passing `--rpc` is rejected unless `--allow-loopback-rpc-tunnel` is explicitly set AND every RPC target host resolves strictly to loopback (`127.0.0.1` or `::1`), requiring operators to wrap any remote RPC link inside an externally authenticated SSH port-forward or mutually authenticated TLS (mTLS) tunnel. Bare private LAN CIDR overrides are forbidden.
7. **Gate 7 (Closed-World `safetensors`, `GGUF`, and `.tok16` Structural and `NaN`/`Inf` Validator):** Shared verbatim across `ck-p2p`, `ck-fit`, `ck-lora`, `ck-merge`, and `ck-serve`, aligned 1-for-1 with [Common Knowledge v1 Protocol Specification](common-knowledge-v1.md) Section 3.2:
   - **`safetensors`:** Reject header `N < 2` or `N > 100 MiB` (`104,857,600 B` hard ceiling; `16 MiB` default warning threshold), non-UTF-8/BOM, **duplicate JSON keys**, **JSON nesting depth `> 4`**, **`tensor_count > 65,536`**, `NaN`/`Infinity` literals, `__metadata__ > 64 KiB`, non-allowlisted dtypes, integer-overflow shapes, overlapping/gapped `data_offsets`, or trailing bytes.
   - **`GGUF`:** Enforce magic `GGUF`, `version` in `{2, 3}`, `kv_count <= 65,536`, `tensor_count <= 65,536`, `string_len <= 1,048,576 B`, `array_len <= 1,048,576`, strict UTF-8 strings, **zero duplicate metadata keys and zero duplicate tensor names**, valid `general.alignment` power of 2 in `[32, 4096]`, exact quantized block/row divisibility, zero-byte alignment padding, zero trailing bytes, and `ggml_type` vs `general.file_type` agreement.
   - **`.tok16`:** Enforce `byte_length > 0`, `byte_length % 2 == 0`, `byte_length == 2 * token_count`, and every `uint16_le` value `< vocab_size`.
   - **Finite-Tensor Scan:** Scan 100% of floating-point elements (`F8_*`, `F16`, `BF16`, `F32`, `F64`) in every loaded adapter, optimizer state, or checkpoint tensor and abort immediately if any `NaN` or `Inf` is detected.

### 4.4 Clean-Room Hardware Fit Calculator (`ck-fit`)

1. **Progressive Remote GGUF and `safetensors` Header Preflight (Realistic Bounds):**
   - **Why `< 128 KiB` is impossible for `Qwen3-4B` GGUF:** `Qwen3-4B`'s `tokenizer.ggml.tokens` array holds `151,936` strings whose 8-byte uint64 length prefixes alone consume `1,215,488 B` (`1.159 MiB`); full token strings + types add `~1.6 MiB` (`~2.8 MiB` total without merges), and `tokenizer.ggml.merges` (`~151,387` BPE merges) expands a full GGUF header to `~5.8 MiB`.
   - **Progressive HTTP `Range` Strategy:**
     1. First check if the signed Common Knowledge manifest embeds a verified `architecture_summary` (zero remote weight range fetches required).
     2. Otherwise issue hardened HTTPS `Range` reads (applying Section 3.5 SSRF/IP-pinning and `206`/`Content-Range` rules) starting at `0..262143` (`256 KiB`) and doubling (`512 KiB`, `1 MiB`, `2 MiB`, **`4 MiB` default cap**) until all architecture KV keys and tensor descriptors are parsed. For full BPE-merge GGUFs exceeding `4 MiB` (such as `Qwen3-4B` with embedded merges before tensor descriptors), operators may raise `--max-gguf-header-mib` up to a hard ceiling of `16 MiB` (streaming/skipping tokenizer string payloads on the fly without retaining them in RAM).
     3. Enforce Gate 7 hard bounds on every remote parse (`kv_count <= 65,536`, `tensor_count <= 65,536`, `string_len <= 1,048,576 B`, `array_len <= 1,048,576`; `safetensors` header `<= 100 MiB` hard ceiling / `16 MiB` default, JSON nesting depth `<= 4`, and `tensor_count <= 65,536`).
2. **Closed-Form Op-Level Memory Formulas and Fail-Closed Calibration Matrix:**
   Let `B_base` = exact sum of base weight tensor bytes from header; `L, H, N_Q, N_KV, D, I, V` = architecture dims (`Q_out = N_Q * D`, `KV_out = N_KV * D`); `C` = `contextLength`; `m` = microbatch size (`1` default); `slots` = concurrent `llama-server` KV slots (**`slots = 1` default** for single-user serving; `slots = N` scales `B_kv` linearly); `n_lora` = exact trainable LoRA parameter count; `c_ce` = chunked cross-entropy token chunk (`512` default); `R_gpu = 1,024 MiB` reserve; `R_host = 2,048 MiB` host reserve; `F_frag` = allocator fragmentation factor (`1.12` calibrated NF4, `1.15` calibrated BF16); `B_ctx = 0.65 GiB` runtime context.
   - **`infer-gguf` (`slots = 1` default):**
     - `B_kv = 2 * L * N_KV * D * C * slots * sizeof(kv_dtype)` (`2 B` for `F16`).
     - `B_scratch = (2 * C_ubatch * (H + Q_out + 2 * I) + C_ubatch * V) * 4` (for `C_ubatch = min(C, 512)`).
     - `VRAM_pre_reserve = (B_base + B_lora_f32 + B_kv + B_scratch) * 1.05` (`2.92 / 3.21 / 3.80 GiB` base `--pure Q4_0` at `C = 2048 / 4096 / 8192`).
     - `VRAM_infer = VRAM_pre_reserve + B_ctx + R_gpu` (`4.57 / 4.86 / 5.45 GiB` base; `4.70 / 4.99 / 5.58 GiB` with `r = 16` all-7-linear LoRA).
   - **`train-lora-gguf` (`n_ctx = n_batch = n_ubatch = C`, no activation checkpointing, explicit per-op decomposition):**
     - `B_kv_f32 = 2 * L * N_KV * D * C * 4`; `B_lora_wgmv = 16 * n_lora` (`4 B` each for `W`, `G`, `M`, `V`).
     - **Explicit saved forward inputs per Qwen3 layer (`B_lin_fwd`, FP32 `4 B/elem`):** `input_layernorm` input + output (`2 * H`, feeding `q_proj`/`k_proj`/`v_proj`), `q_proj`/`k_proj`/`v_proj` outputs (`Q_out + 2 * KV_out`), SDPA / `o_proj` input + residual (`Q_out + H`), `post_attention_layernorm` input + output (`2 * H`, feeding `gate_proj`/`up_proj`), and `gate_proj` + `SiLU(gate)` + `up_proj` + SwiGLU `down_proj` input (`4 * I`). Sum = `5 * H + 2 * Q_out + 2 * KV_out + 4 * I = 61,952` floats/tok/layer; `B_lin_fwd = L * C * 61,952 * 4` (`17.02 GiB` at `C = 2048`).
     - **Explicit backward gradient buffers and peak workspace (`B_lin_bwd`, FP32 `4 B/elem`):** per-layer backward gradients for `down_proj` input (`I`), SwiGLU `d_gate` + `d_up` (`2 * I`), `post_attention_layernorm` (`H`), `o_proj` input (`Q_out`), `d_q` (`Q_out`), `d_k` + `d_v` (`2 * KV_out`), `input_layernorm` (`H`), and layer residual (`H`). Sum = `3 * H + 2 * Q_out + 2 * KV_out + 3 * I = 47,104` floats/tok/layer, plus peak single-op matmul/RMSNorm workspace `B_ws = 2 * max(I, Q_out) * C * 4`: `B_lin_bwd = L * C * 47,104 * 4 + B_ws` (`12.94 GiB` + `152 MiB` at `C = 2048`).
     - `B_logits = 2 * C * V * 4`; `B_attn_scores = 0` when `--train-flash-attn` is active, else `2 * L * N_Q * C * C * 4`.
     - **Exact `-sm tensor` split across `G` GPUs (replicated tensors outside `1/G`):** Partition base weights into `B_base_replicated` (tied `embed_tokens` / `lm_head` + `final_norm`: `208.66 MiB` in `--pure Q4_0`) and `B_base_sharded` (`36` transformer blocks: `1,949.80 MiB`). Then `B_replicated = B_base_replicated + B_logits`, `B_sharded = B_base_sharded + B_kv_f32 + B_lora_wgmv + B_lin_fwd + B_lin_bwd + B_attn_scores`, and **`B_per_gpu = B_replicated + (B_sharded / G) + B_ctx + R_gpu`**.
   - **`train-lora-torch` (`NF4` or `BF16`, activation checkpointing + SDPA + chunked CE `c_ce = 512`):**
     - `B_base_nf4 = 0.515625 * N_linear + 2 * N_embd + 4 * N_norms` (`2.470 GiB` for `Qwen3-4B`); `B_base_bf16 = 2 * N_total` (`7.492 GiB`).
     - `B_opt = 8 * n_lora` (`adamw_fp32`) or `2.0039 * n_lora` (`paged_adamw_8bit`); `B_wg = 8 * n_lora`.
     - `B_ckpt_bounds = L * m * C * H * 2` (`BF16` layer boundary inputs: `1.406 GiB` at `C = 8192`).
     - `B_one_layer_recomp = m * C * (5 * H + 2 * Q_out + 2 * KV_out + 4 * I) * 4` (the `4` bytes/element factor is an explicit conservative `FP32` temporary recomputation envelope covering 1-layer forward inputs for `q/k/v/o/gate/up/down`, RMSNorm, SwiGLU, backward gradients, and matmul workspace, rather than `BF16` storage).
     - `B_chunk_ce = 2 * m * c_ce * V * 4` (`0.580 GiB` at `c_ce = 512`, `V = 151,936`).
     - `VRAM_torch = (B_base + B_wg + B_opt + B_ckpt_bounds + B_one_layer_recomp + B_chunk_ce) * F_frag + B_ctx + R_gpu`.
   - **`train-pretrain-safetensors` (Experiment 1 150M DiLoCo/SparseLoCo, aligned verbatim with [Phase 0 Harnesses Specification](phase-0-harnesses.md) Section 2.1):**
     - Exact `149,059,584` params: `B_w_bf16 = 2 * P` (`298,119,168 B` = `298.12 MB`), `B_master_fp32 = 4 * P` (`596,238,336 B` = `596.24 MB`), `B_adamw_fp32 = 8 * P` (`1,192,476,672 B` = `1,192.48 MB`), **`B_grads_bf16 = 2 * P` (`298,119,168 B` = `298.12 MB`, unified BF16 gradients)** = **`2,384,953,344 B` (`2.22 GiB` static GPU state)**.
     - Plus activation-checkpointed layer boundaries (`L * m * S * H * 2`), 1-layer recompute, and chunked FP32 cross-entropy (`2 * m * c_ce * V * 4`, mandatory to fit 8 GiB consumer GPUs within `~5.5 to 6.5 GiB` peak). Outer DiLoCo snapshots, Nesterov momentum, and SparseLoCo EF residuals (`1.79 GB`) stay in pinned host RAM.
     - Uplink transfer time estimate: `sync_seconds = (pseudo_grad_bytes * sparse_ratio * 8) / (uplink_mbps * 1e6)` with wire/protocol framing overhead multiplier `1.15x`.
   - **Fail-Closed Empirical Calibration Gate (`ci/fit_calibration.json`):** `ck-fit` pins measured peak memory corrections keyed by exact `(backend, arch, quant, grad_ckpt)` tuple (`cuda-sm86/89`, `rocm-rdna3`, `vulkan`, `metal-apple-silicon`, `-sm tensor`). **Any configuration lacking a measured calibration entry MUST fail closed with `verdict: "UNMEASURED"` (non-zero exit code `22`), refusing training or serving launch.** Silent fallback multipliers are forbidden; operators may inspect the raw analytical estimate for offline capacity planning strictly via `--allow-uncalibrated-dry-run` (which prints `dry_run_only: true` and still refuses execution).
3. **Ring 3 Open Hardware Prober:** Probes open OS/hardware interfaces natively (`sysfs`/DRM, `vulkaninfo`, `rocm-smi`, macOS `sysctl hw.memsize` + `iogpu.wired_limit_mb`, host RAM, and `>= 2.5x` checkpoint free disk space). NVIDIA VRAM interrogation executes ONLY if the operator installed the out-of-tree Ring 3 `common-knowledge-accel-cuda` plugin (zero `pynvml` or `nvidia-*` in Ring 1/2).

### 4.5 Clean-Room Safetensors-Only LoRA Export and Hardened `ck-merge` (`Apache-2.0`)

#### 4.5.1 Clean-Room `Apache-2.0` Safetensors-Only LoRA-to-GGUF Converter (`convert.py`, CLI `ck lora export-gguf`)

Upstream `ggml-org/llama.cpp` `convert_lora_to_gguf.py` is **banned** because it falls back to `torch.load("adapter_model.bin", weights_only=True)`. Common Knowledge ships its own clean-room `Apache-2.0` converter (`packages/ck-lora/src/ck_lora/convert.py`, exposed as `ck lora export-gguf`) built strictly over `safetensors` (`Apache-2.0`), `gguf` (`MIT`), and `numpy` (`BSD-3-Clause`):
- Refuses any directory lacking `adapter_model.safetensors` or `adapter_config.json`, refuses any `.bin` file, requires local verified `--base` header (zero remote HF fetches), runs Gate 7 structural and `NaN`/`Inf` validation on inputs and outputs, and supports standard (`alpha / r`) and `rslora` (`use_rslora = true`, storing effective alpha `alpha * sqrt(r)` in `adapter.lora.alpha` so `llama.cpp`'s `alpha / r` formula equals `alpha / sqrt(r)` identically!).
- Bidirectional `Qwen3` tensor map (`layer i`): `self_attn.{q,k,v,o}_proj` maps to `blk.{i}.{attn_q,attn_k,attn_v,attn_output}.weight`; `mlp.{gate,up,down}_proj` maps to `blk.{i}.{ffn_gate,ffn_up,ffn_down}.weight`; `lora_A` (`[r, in]`) and `lora_B` (`[out, r]`) map to `.lora_a` and `.lora_b` in GGML column-major order with bit-exact `FP32` round-trip equality (`max_abs_diff == 0.0`).

#### 4.5.2 Hardened Deterministic Full-Delta `B @ A` TIES/DARE Merge Pipeline (`ck-merge`)

Per [OL6](../decisions.md), **dataset pooling plus a clean LoRA retrain** is the quality-first primary path. When merging independent adapters, `ck-merge` executes the following **locked cross-spec deterministic algorithm** (matched verbatim with [Phase 0 Harnesses Specification](phase-0-harnesses.md) Section 3.6):

1. **Mandatory Compatibility, Canonical Ordering, and Domain Gates:**
   - **Exact `base_model_sha256` match:** Every input adapter MUST carry the identical `base_model_sha256` (recorded in `local_checkpoint_meta.json` or manifest); architecture-only fallback is forbidden.
   - **Canonical adapter ordering:** Before all steps (mask generation, rank contraction, or cross-adapter reduction), compute each adapter's lowercase 64-char hex `adapter_sha256` (over its canonical `adapter_model.safetensors`) and **sort all `M` input adapters strictly in ascending lexicographic order of lowercase 64-char hex `adapter_sha256`** (`i = 0 .. M - 1`, rejecting duplicate `adapter_sha256` entries). Merge outputs are therefore 100% invariant to CLI argument ordering.
   - **Scaling support:** Supports vanilla LoRA (`scale_i = alpha_i / r_i`), `rslora` (`use_rslora = true`, `scale_i = alpha_i / sqrt(r_i)`), and PEFT per-layer `rank_pattern`/`alpha_pattern`; fails closed on unsupported adapter variants (`use_dora`, `pissa`, `olora`, non-linear modules).
   - **Numeric domain and `--min-energy` CLI gates:** Reject non-finite values, reject negative adapter weights (`w_i < 0`), require `sum(w_i) > 0`, require `0.0 <= drop_rate < 1.0`, `0.0 < density <= 1.0`, finite `lambda > 0`, and lowercase 64-char hex `merge_seed_hex`. **`--min-energy <float>` defaults to `0.95` and accepts values strictly in `[0.95, 1.0]`; passing any `--min-energy < 0.95` MUST fail closed at CLI parse time with exit code `2` (never allowing an override below `0.95`).** Run Gate 7 `NaN`/`Inf` scan on every input tensor before merging.
2. **Single-Threaded CPU IEEE-754 `float64` (`f64`) Compensated Reductions (Zero Multi-Threaded Reordering, Zero GPU Matmul):**
   - Process one canonical target tensor `layer_name` at a time (streaming; never loading all 36 layers simultaneously). **GPU matmul and multi-threaded non-associative reductions are strictly forbidden in `ck merge`** so `x86_64` and `arm64` CPUs produce bit-identical results regardless of BLAS thread count or vendor scheduling.
   - Execute **BOTH** the inner `B @ A` rank contraction (`Delta_i[row, col] = scale_i * KBN_sum_{k=0..r_i-1}(B_i[row, k] * A_i[k, col])`) **AND** all cross-adapter linear, TIES sign-mass, and TIES disjoint-mean sums strictly on CPU in **IEEE-754 `float64` (`f64`) single-threaded deterministic order using Kahan-Babushka-Neumaier (KBN) compensated summation** across sorted `i = 0 .. M - 1` (never averaging raw `A_i`/`B_i` matrices directly). Missing `layer_name` in adapter `i` contributes `Delta_i = 0.0`.
3. **Deterministic Merge Operators (Bit-Identical Across `x86_64` and `arm64`):**
   - **`linear`:** `Delta_merged = KBN_sum_{i=0..M-1}(w_i * Delta_i)`.
   - **`ties`:**
     1. *Trim:* Retain top `floor(density * numel)` (at least 1 if `Delta_i != 0`) entries by `|Delta_i|`, breaking exact magnitude ties deterministically by ascending row-major `(row, col)` index.
     2. *Elect Sign:* `S = sign(KBN_sum_{i=0..M-1}(w_i * Delta_i_trimmed))` (exact zero stays `0`).
     3. *Disjoint Merge:* Let `M_i = 1` where `sign(Delta_i_trimmed) == S` and `Delta_i_trimmed != 0`, else `0`. Let `denom = KBN_sum_{i=0..M-1}(w_i * M_i)`. Output `Delta_merged = 0.0` wherever `denom == 0.0`, else `lambda * KBN_sum_{i=0..M-1}(w_i * M_i * Delta_i_trimmed) / denom` (zero division-by-`eps` blowup).
   - **`dare_ties` (Deterministic BLAKE3 XOF Mask Stream):**
     1. Derive the per-adapter, per-layer XOF stream: `BLAKE3_XOF(b"common-knowledge-dare-v1\x00" || utf8(merge_seed_hex) || b"\x00" || utf8(adapter_sha256) || b"\x00" || utf8(layer_name))`, where `merge_seed_hex` is lowercase 64-char hex, `adapter_sha256` is lowercase 64-char hex, and `layer_name` is the canonical target tensor name.
     2. Read `d_out * d_in` `uint32_le` words in strict row-major `(row, col)` (`[d_out, d_in]`) tensor coordinate order; set `keep[m] = 1` iff `word[m] >= ceil(drop_rate * 2^32)`.
     3. Rescale `Delta_i_dare = (Delta_i * keep) / (1.0 - drop_rate)` in single-threaded CPU `f64` and pass into `ties`.
4. **Two Output Modes, Deterministic `dgesdd` / HMT SVD, Sign Fixing, and Hard Energy Floor (`>= 0.95`):**
   - **Mode A (`--output-kind adapter`, Re-Factored LoRA):**
     - If `||Delta_merged||_F == 0`: skip SVD cleanly, write exact zero `A_out`/`B_out`, and record `retained_frobenius_energy_sq = 1.0`, `zero_norm = true`.
     - **Primary SVD (`lapack_dgesdd_f64`):** Compute deterministic **single-threaded CPU `f64` LAPACK `dgesdd` (`full_matrices = False`)** (peak working set on `Qwen3-4B`'s largest `9,728 x 2,560` layer is **`430.02 MiB`**, vs `722.00 MiB` for a single full `U`; covers all `min(d_out, d_in) <= 4096`).
     - **Fallback SVD (`hmt_randomized_f64_q2_p16`):** When exact `dgesdd` is unavailable (or for `min(d_out, d_in) > 4096`), compute deterministic **randomized Halko-Martinsson-Tropp (HMT) SVD** with **`q = 2` power iterations** and **`p = 16` oversampling columns** (`l = r_out + 16`), generating standard-normal test matrix `Omega` (`[d_in, l]`) via the following exact endpoint-safe IEEE 754 `f64` procedure:
       1. Open one continuous stream `BLAKE3_XOF(b"common-knowledge-svd-v1\x00" || utf8(merge_seed_hex) || b"\x00" || utf8(layer_name))` and iterate in **strict row-major `(row, col)` order** (`row` outer `0 .. d_in - 1`, `col` inner `0 .. l - 1` stepping by `2`).
       2. For each column pair `(col, col + 1)` within row `row`, read two consecutive `uint64_le` words `(w_1, w_2)` (`16 B`), retain the top **52** bits of each word, and map strictly into the open interval `(0, 1)` via **`u_1 = (f64(w_1 >> 12) + 0.5) * 2.0^-52`** and **`u_2 = (f64(w_2 >> 12) + 0.5) * 2.0^-52`** (equivalently `f64(((w_i >> 12) << 1) | 1) * 2.0^-53`). Because every odd 53-bit integer `2 * (w_i >> 12) + 1` in `[1, 2^53 - 1]` is represented with zero rounding error in IEEE 754 `f64` and scaling by `2^-53` only adjusts the exponent, this guarantees `2^-53 <= u_i <= 1.0 - 2^-53` (`0x1.0000000000000p-53` to `0x1.fffffffffffffp-1`), bit-exact `u_i` values across `x86_64` and `arm64`, uniform `2^-52` spacing, and mathematically zero `0.0` or `1.0` endpoints. (Top-53 `w_i >> 11` with `+ 0.5` is explicitly forbidden because IEEE 754 round-to-nearest-even collapses every odd ULP in `[0.5, 1.0)` onto even ULPs and rounds `w_i >> 11 == 2^53 - 1` to `1.0`.)
       3. Compute Box-Muller standard normals in IEEE 754 `f64`: `r = sqrt(-2.0 * ln(u_1))`, `z_0 = r * cos(2.0 * pi * u_2)`, `z_1 = r * sin(2.0 * pi * u_2)`.
       4. Assign `Omega[row, col] = z_0`, and if `col + 1 < l` assign `Omega[row, col + 1] = z_1` (when `l` is odd, discard `z_1` at `col = l - 1` before starting `row + 1` on the next `16 B` pair `(w_1, w_2)` from the same continuous XOF stream).
       5. Execute all HMT power iterations and projections using single-threaded CPU `f64` KBN matmuls and Householder QR.
     - **Canonical Singular-Vector Sign Fixing:** For each singular component `j = 0 .. r_out - 1`, inspect left singular vector `u_j = U[:, j]`; select index `idx* = argmax_row |u_j[row]|` (breaking exact magnitude ties by lowest row index). If `u_j[idx*] < 0`, negate BOTH `U[:, j]` and `Vh[j, :]` so the output factorization is canonically unique up to bit-exact representation.
     - Set `B_out = U[:, :r_out] * sqrt(S[:r_out])`, `A_out = sqrt(S[:r_out])[:, None] * Vh[:r_out, :]`, `alpha_out = r_out` (cast to `FP32` at final export), and export both `adapter_model.safetensors` and `model.gguf` via `ck lora export-gguf` (`ck_lora/convert.py`).
     - **Mandatory Hard Per-Layer Energy Floor (`>= 0.95`, Non-Bypassable):** Assert **`retained_frobenius_energy_sq = ||Delta_r||_F^2 / ||Delta_merged||_F^2 >= min_energy` (where `min_energy` is strictly within `[0.95, 1.0]`, default `0.95`) on EVERY adapted layer**, aborting with non-zero exit code `25` if any adapted layer falls below `min_energy`. Passing `--min-energy < 0.95` fails closed immediately at CLI parse time with exit code `2`.
   - **Mode B (`--output-kind merged-model`, Full Base Release):** Add `Delta_merged` onto canonical `FP16`/`BF16` `Qwen/Qwen3-4B` base weights (forbidding double-quantization from `Q4_0` unless `--allow-dequant-merge` is set for offline tests), write merged `safetensors` + `GGUF`, and run `llama-quantize --pure` to emit `Q4_0` (trainable) and `Q4_K_M` (inference-only).
5. **Single Canonical Merge Receipt (`merge_manifest.json`):** Every merge run emits one standardized receipt `merge_manifest.json` (`schema: "common-knowledge.merge.v1"`) containing sorted input `adapter_sha256` list, `base_model_sha256`, scaling modes (`standard` | `rslora`), weights, method, `density`, `drop_rate`, `lambda`, `merge_seed_hex`, `svd_algorithm` (`lapack_dgesdd_f64` | `hmt_randomized_f64_q2_p16`), `min_energy_threshold` (`>= 0.95`), per-layer and global `retained_frobenius_energy_sq` (`zero_norm` flags), and output `sha256`/`blake3` hashes.

### 4.6 Standalone Offline Local Serving (`ck serve`) and Sandboxed `opencode`

`ck serve` wraps `llama-server` (`MIT`) to serve local open-weight models (`Qwen/Qwen3-4B` + adapters) over the standard `/v1/chat/completions` HTTP protocol with zero proprietary binaries, zero sign-in, and zero outbound network calls:

1. **Hardened Security, Template, and Metrics Defaults:**
   - Binds strictly to loopback `--host 127.0.0.1` (default port `8787`), enforcing `--api-key <key>` (auto-generated 32-byte hex token in `$CK_HOME/runtime/server.token` with `0600` permissions).
   - **Isolated metrics listener:** When `--allow-lan` is explicitly passed to bind inference on a LAN interface, Prometheus `/metrics` MUST remain bound on a **separate loopback-only listener** (`--metrics-host 127.0.0.1 --metrics-port 8788`, disabled on the LAN socket).
   - **Pinned Trusted Chat Template (Arbitrary Jinja Disabled by Default):** `ck serve` passes Common Knowledge's pinned, SHA-256-verified Qwen3 chat template (`templates/qwen3-ck-v1.jinja`, bounded render timeout and output token ceiling) and **rejects arbitrary user-supplied or untrusted model-supplied Jinja chat templates by default** (overridable strictly via `--unsafe-custom-chat-template` inside an offline sandbox).
   - Supports `--ctx-size <C>` (`2048..8192`, validated by `ck fit`), `--flash-attn on`, `--reasoning off|auto|on`, `--reasoning-format deepseek`, `--reasoning-budget <N>`, `--lora` / `--lora-scaled`, and dynamic `/lora-adapters`.
2. **Sandboxed `opencode` Execution Boundary (`anomalyco/opencode` `MIT` + `@ai-sdk/openai-compatible` `Apache-2.0`):**
   - Never run `opencode` with host-user filesystem or network privileges against untrusted prompts or repositories. Execute `opencode` inside Common Knowledge's rootless, `--read-only`, `--network none` evaluation container (`--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, bounded writable `tmpfs` workspace, zero host credentials, zero host mounts), bridged solely via loopback/Unix-socket proxy to `ck serve` (`127.0.0.1:8787/v1`).

```json
{
  "$schema": "https://opencode.ai/config.json",
  "enabled_providers": ["ck-local"],
  "model": "ck-local/qwen3-4b-ck",
  "provider": {
    "ck-local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Common Knowledge Local (llama.cpp)",
      "options": {
        "baseURL": "http://127.0.0.1:8787/v1",
        "apiKey": "{env:CK_LOCAL_API_KEY}"
      },
      "models": {
        "qwen3-4b-ck": {
          "name": "Qwen3 4B --pure Q4_0 + Common Knowledge LoRA",
          "limit": {
            "context": 8192,
            "output": 2048
          },
          "tool_call": true,
          "reasoning": true
        }
      }
    }
  }
}
```

## 5. Concrete Module Layout for `BitcoinErrorLog/common-knowledge`

Implementation workers can scaffold `BitcoinErrorLog/common-knowledge` (`Apache-2.0`) directly from this monorepo layout with zero ambiguity.

### 5.1 Repository Directory Tree

```text
common-knowledge/
├── LICENSE                                  # Apache-2.0 (Ring 1 core)
├── NOTICE                                   # Attribution for Ring 2 permissive dependencies
├── THIRD_PARTY_NOTICES                      # Generated full Ring 2 license notices
├── Cargo.toml                               # Rust workspace root (ck-dht over pubky/mainline)
├── package.json                             # pnpm workspace root (Node.js >= 22)
├── pnpm-workspace.yaml
├── pyproject.toml                           # uv / Python >= 3.11 workspace root (zero nvidia-*/MKL/tqdm/certifi)
├── runtime/
│   └── llama-fabric/
│       ├── pin.json                         # Exact git commit SHAs & SHA-256 tarballs for llama.cpp & qvac-fabric
│       ├── build.py                         # Cross-platform CMake builder (CPU, Metal, Vulkan, ROCm; Ring 3 CUDA opt-in)
│       └── patches/                         # Minimal auditable MIT patches (if any)
├── templates/
│   └── qwen3-ck-v1.jinja                    # SHA-256-pinned trusted Qwen3 chat template
├── schemas/
│   ├── common-knowledge.torrent-bundle.v1.schema.json       # Internal TorrentBundleDescriptor schema
│   ├── common-knowledge.local-checkpoint-meta.v1.schema.json # Local trainer checkpoint metadata schema
│   ├── common-knowledge.fit.v1.schema.json                  # Hardware preflight verdict schema
│   └── common-knowledge.merge.v1.schema.json                # Full-delta B@A TIES/DARE merge_manifest.json schema
├── crates/
│   └── ck-dht/                              # Rust (Apache-2.0) sole mainline::AsyncDht owner (BEP 44 + BEP 5)
│       └── src/
│           ├── lib.rs                       # Single AsyncDht bridging pkarr::SignedPacket::from_relay_payload + BEP 5 btih_v2[0..20]
│           └── main.rs                      # BEP 43 read-only swarm diagnostics & explicit peer injection feed
├── packages/
│   ├── ck-p2p/                              # TypeScript & Python BEP 52 + BEP 19 HTTPS WebSeed distribution
│   │   ├── src/
│   │   │   ├── bundle.ts                    # TorrentBundleDescriptor canonicalizer, NFC/NFD path validator, bundle_merkle_blake3
│   │   │   ├── bep52/
│   │   │   │   ├── bencode.ts               # Canonical BEP 3 / BEP 52 bencode encoder/decoder
│   │   │   │   ├── merkle.ts                # 16 KiB SHA-256 Merkle tree (ZERO32 tail-piece padding) & piece_layers verifier
│   │   │   │   └── torrent.ts               # Pure v2 .torrent generator (info["name"] = ck-<merkle[:16]>) & btmh magnet
│   │   │   ├── transports/
│   │   │   │   ├── interface.ts             # TransportDriver contract & SeedingUnavailableError
│   │   │   │   ├── libtorrent-bridge.ts     # IPC bridge (enable_dht/upnp/natpmp/lsd=false + ck-dht peer injection)
│   │   │   │   └── https-range.ts           # Hardened BEP 19 HTTPS Range client (DNS/IP pin, 206/ETag, .part verify)
│   │   │   ├── store.ts                     # Atomic staging, fsync, Windows MoveFileExW promote, reflink/hardlink
│   │   │   ├── seeding.ts                   # Opt-in seeding registry, consent guard, SeedingUnavailableError
│   │   │   └── orchestrator.ts              # Unified download/publish/telemetry controller
│   │   └── py/
│   │       ├── ck_bep52.py                  # Pure-Python BEP 52 .torrent creator & golden-vector verifier
│   │       └── ck_bt_worker.py              # Isolated libtorrent (BSD-3-Clause) worker (DHT/UPnP/NAT-PMP/LSD disabled)
│   ├── ck-fit/                              # Header-only GGUF & safetensors hardware preflight
│   │   └── src/
│   │       ├── gguf-header.ts               # Local & progressive HTTP-Range GGUF v3 parser (256 KiB to 4 MiB / 16 MiB cap)
│   │       ├── safetensors-header.ts        # Local & HTTP-Range safetensors parser (<= 100 MiB hard / 16 MiB default, depth <= 4, <= 65,536 tensors)
│   │       ├── probe.ts                     # Ring 2 open hardware prober + optional Ring 3 common-knowledge-accel-* discovery
│   │       └── calculator.ts                # Op-level closed-form formulas + fail-closed ci/fit_calibration.json loader
│   ├── ck-lora/                             # Python (Apache-2.0) unified LoRA trainer, validator, & converter
│   │   └── src/ck_lora/
│   │       ├── validate.py                  # Closed-world safetensors/GGUF/.tok16 structural & NaN/Inf validator (Gate 7)
│   │       ├── preflight.py                 # --pure per-tensor Q4_0 check, n_ctx==n_batch==n_ubatch, FA & RPC gates
│   │       ├── dataset.py                   # Qwen3 SFT pre-tokenizer, length histogram, deterministic split/pack
│   │       ├── progress.py                  # Pure Apache-2.0 progress logger (zero tqdm)
│   │       ├── engine_gguf.py               # Pinned qvac-fabric llama-finetune-lora runner + step-1 grad canary
│   │       ├── engine_torch.py              # PyTorch + PEFT + bitsandbytes NF4/BF16 checkpointed trainer
│   │       ├── checkpoint.py                # Accumulation-boundary atomic save/resume, full 8-bit AdamW optimizer.safetensors, rng_state.safetensors
│   │       └── convert.py                   # Clean-room Apache-2.0 safetensors-only bidirectional GGUF converter (zero .bin)
│   ├── ck-merge/                            # Python (Apache-2.0) single-threaded CPU f64 B@A TIES/DARE merger
│   │   └── src/ck_merge/
│   │       ├── loader.py                    # Streaming GGUF & safetensors loader (base_model_sha256 + adapter_sha256 sort + rslora + NaN check)
│   │       ├── operators.py                 # Single-threaded CPU IEEE-754 f64 KBN-compensated B@A & TIES + BLAKE3-XOF DARE (GPU matmul forbidden)
│   │       ├── refactor.py                  # Single-threaded CPU f64 LAPACK dgesdd / HMT (row, col) BLAKE3-XOF SVD + sign fixing + hard [0.95, 1.0] floor
│   │       └── export_model.py              # FP16/BF16 base merge + llama-quantize --pure Q4_0 / Q4_K_M pipeline
│   ├── ck-serve/                            # TypeScript (Apache-2.0) offline llama-server wrapper
│   │   └── src/
│   │       ├── server.ts                    # Loopback llama-server, pinned Jinja template, separate metrics port, LoRA hot-swap
│   │       └── opencode.ts                  # Generates locked-down sandboxed opencode.json (`ck-local`)
│   └── ck-cli/                              # Unified end-user CLI (`ck`)
│       └── src/index.ts
└── ci/
    ├── spdx_overrides.json                  # SHA-256-pinned metadata overrides (e.g., libtorrent wheel BSD mapped to BSD-3-Clause)
    ├── fit_calibration.json                 # Measured per-backend peak VRAM calibration table (fail-closed UNMEASURED)
    ├── check_purity.py                      # Blocking OL9 3-ring SPDX/SBOM/ELF + dlopen/dlsym + /proc/self/maps/dyld, zero-pickle scanner
    └── matrix/
        ├── test_p2p_parity.py               # BEP 52 golden vectors, BEP 19 URL, SSRF/206/ETag, zero-upload (msg_id 7 == 0) packet capture
        ├── test_lora_invariants.py          # --pure Q4_0, Gate 7 depth<=4/NaN fuzz, 8-bit AdamW boundary resume, safetensors export-gguf
        ├── test_merge_ties_dare.py          # base_model_sha256, rslora, CPU f64 KBN, dgesdd/HMT SVD, --min-energy <0.95 exit 2, x86_64 vs arm64 SHA-256
        └── test_offline_serve.py            # Loopback llama-server, pinned Jinja guard, split metrics port, sandboxed opencode
```

### 5.2 Public CLI Surface (`ck`)

| Command | Module | Purpose |
| :--- | :--- | :--- |
| `ck fit <model_or_url> --mode infer-gguf\|train-lora-gguf\|train-lora-torch\|train-pretrain --ctx 2048\|4096\|8192 [--allow-uncalibrated-dry-run]` | `ck-fit` | Manifest or progressive Range header-only VRAM/RAM/disk/uplink preflight (fail-closed `UNMEASURED` on uncalibrated configs). |
| `ck p2p pack <dir> --out <bundle.json> --spdx Apache-2.0` | `ck-p2p` | Validates paths/formats, computes `bundle_merkle_blake3` and per-file `pieces_root`, and builds deterministic v2 `.torrent`. |
| `ck-p2p p2p fetch <descriptor.json> --expect-bundle <blake3> --store ./models --transport auto\|bt\|https [--torrent <bundle.torrent>] [--expect-torrent-sha256 <sha256>]` | `ck-p2p` | Downloads via BEP 19 HTTPS Range or zero-upload isolated `libtorrent`. A signed anchor replaces `--expect-bundle` with `--release <record.json> --authorized-publisher <pubkey>`; `--expect-torrent-sha256` requires `--torrent`. |
| `ck p2p peers <manifest_uri>` | `ck-dht` | Performs a `BEP 43` read-only Mainline DHT peer lookup on `btih_v2[0..20]` using the node's single `mainline::AsyncDht`. |
| `ck seed add\|remove\|list <bundle_merkle_blake3> [--purge]` | `ck-p2p` | Explicit opt-in seeding with IP-exposure consent, explicit BitTorrent port announce, and instant revocation. |
| `ck lora train --base <pure_q4_0.gguf_or_hf_dir> --data <sft.jsonl> --ctx 2048\|4096\|8192 --rank 16 --engine auto\|gguf-native\|torch-qlora` | `ck-lora` | Enforces all seven gates, runs training, and writes accumulation-boundary atomic zero-pickle checkpoints with full optimizer/RNG state. |
| `ck lora resume <checkpoint_dir>` | `ck-lora` | Validates structural/hash integrity and restores model, complete 8-bit/FP32 optimizer state, RNG state, LR schedule, and cursor. |
| `ck lora export-gguf <input_adapter> --to gguf\|safetensors --base <local_base_header>` | `ck-lora` | Clean-room `Apache-2.0` safetensors-only bidirectional Qwen3 LoRA export and conversion (zero `.bin`, zero `torch.load`). |
| `ck merge --adapters <a1,a2,...> --method linear\|ties\|dare_ties --output-kind adapter\|merged-model [--min-energy <0.95..1.0>]` | `ck-merge` | Deterministic single-threaded CPU `f64` KBN-compensated full-delta `B @ A` merge (`adapter_sha256`-sorted, BLAKE3-XOF DARE/SVD, non-bypassable `--min-energy` in `[0.95, 1.0]`) writing `merge_manifest.json`. |
| `ck serve --model <pure_q4_0.gguf> [--lora <model.gguf>] --ctx 8192 [--slots 1] [--write-opencode-config]` | `ck-serve` | Launches offline loopback `llama-server` with SHA-256-pinned Qwen3 Jinja template and generates sandboxed `opencode.json`. |

### 5.3 Core TypeScript Contracts (`packages/ck-p2p/src/transports/interface.ts`)

```ts
export type TransportKind = "bittorrent_v2" | "https_mirror";

export interface BundleFileEntry {
  relative_path: string;
  role: string;
  byte_length: number;
  sha256: string;
  blake3: string;
  pieces_root?: string;
  media_type: string;
}

export interface BitTorrentV2TransportDescriptor {
  btih_v2: string;
  mainline_dht_info_hash: string;
  piece_length: number;
  torrent_sha256: string;
  torrent_manifest_uri: string;
  magnet: string;
  trackers: string[];
}

export interface HttpsMirrorDescriptor {
  base_url: string;
  bep19_webseed: boolean;
  supports_range: boolean;
}

export interface BundleTransports {
  bittorrent_v2?: BitTorrentV2TransportDescriptor;
  https_mirrors: HttpsMirrorDescriptor[];
}

export interface TorrentBundleDescriptor {
  schema: "common-knowledge.torrent-bundle.v1";
  bundle_merkle_blake3: string;
  info_name: string;
  total_bytes: number;
  file_count: number;
  bep52_piece_length: number;
  files: BundleFileEntry[];
  transports: BundleTransports;
}

export interface LibtorrentIsolationConfig {
  enable_dht: false;
  enable_upnp: false;
  enable_natpmp: false;
  enable_lsd: false;
  anonymous_mode: true;
  unchoke_slots_limit: number;
  seed_choking_algorithm: "fastest_upload";
  seed_mode: false;
  upload_mode: false;
  share_mode: false;
  reject_peer_requests: boolean;
  listen_interfaces: string;
  injected_peers: Array<{ ip: string; port: number }>;
}

export interface SeedingPolicy {
  enabled: boolean;
  acknowledged_ip_exposure: boolean;
  serve_dht: boolean;
  announce_peer: boolean;
  publish_pkarr: boolean;
  max_upload_kib_s: number;
  max_seed_peers: number;
  prefer_utp_ledbat: boolean;
  allow_port_mapping: boolean;
  bind_interface?: string;
  socks5_proxy?: string;
}

export interface FetchOptions {
  staging_dir: string;
  seed_after_fetch: boolean;
  p2p_leech?: boolean;
  seeding_policy: SeedingPolicy;
  allow_private_mirror?: boolean;
  timeout_ms: number;
  on_progress?(event: ProgressEvent): void;
}

export interface ProgressEvent {
  transport: TransportKind;
  verified_bytes: number;
  total_bytes: number;
  active_peers: number;
  bytes_per_sec: number;
}

export interface TransportDriver {
  readonly kind: TransportKind;
  canFetch(bundle: TorrentBundleDescriptor): boolean;
  canSeed(bundle: TorrentBundleDescriptor): boolean;
  fetch(bundle: TorrentBundleDescriptor, opts: FetchOptions): Promise<void>;
  startSeed(bundle: TorrentBundleDescriptor, verifiedDir: string, policy: SeedingPolicy): Promise<void>;
  stopSeed(bundleMerkleBlake3: string, purgeFiles: boolean): Promise<void>;
}

export class SeedingUnavailableError extends Error {
  readonly code = "CK_SEEDING_UNAVAILABLE";
  readonly exitCode = 24;
}
```

### 5.4 Acceptance Test Matrix (Wave 1 Implementation Definition of Done)

Every implementation worker PR must pass the following verification gates before merge:

1. **Three-Ring `OL9` Purity, SBOM, Static/Runtime `dlopen` Closure, and Zero-Pickle Gate (`ci/check_purity.py`):**
   - Generates CycloneDX 1.6 SBOM across JS, Python, Rust, and C++ targets; enforces `third_party_code_spdx` (including `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`, while blocking `BUSL-*`, `MPL-2.0` `tqdm`/`certifi`, OpenSSL `< 3.0`, Intel MKL ISSL, and Ring 1/2 `nvidia-*`/`pynvml`); scans Ring 1/2 symbol tables + `.rodata`/`.dynstr` for `dlopen`/`dlsym`/`LoadLibrary` targeting `libcuda`, `libcudart`, `libnvidia-ml`, `libcublas`, `libmkl`, or `nccl`; runs a runtime `/proc/self/maps` (Linux) and `dyld` (macOS) smoke audit PLUS a negative fixture with covert `dlopen("libnvidia-ml.so.1")` asserting CI failure; verifies exact `pin.json` commit SHAs and tarball SHA-256 digests; bans `.bin`/`.pkl`/`.pt`/`.pth`/`.tar`/`.gz`/`.zip`/`.whl` and all `pickle`/`torch.load` call sites while accepting validated `.tok16` and unpacked UTF-8 roles.
2. **BEP 52 Golden Vectors, BEP 19, SSRF, Single-DHT, and True Zero-Upload Parity (`test_p2p_parity.py`):**
   - Pure-TS and pure-Python `bep52` pass all 7 Section 3.4 golden vectors (`0`, `1`, `16,384`, `16,385`, `262,144`, `262,145`, `524,289` of `0x64` `'d'`, specifically confirming `piece[1] = e2a496cae3dac088...` and rejecting wrong `18ac3e73...`) and produce identical `.torrent` bytes, `btih_v2`, `pieces_root`, `torrent_manifest_uri`, and `bundle_merkle_blake3` across Linux, macOS, and Windows.
   - Rejects empty FileSets, duplicate paths, `"."`, case-fold collisions, and Unicode NFC/NFD collisions.
   - Verifies BEP 19 `<mirror_url_with_slash><info["name"]>/<relative_path>` in both `libtorrent` WebSeed and `https-range.ts`; verifies SSRF private-IP/redirect blocking, `200 OK` rejection on ranged offsets, `412` ETag-mismatch restart, and crash-resume bitmap reverification.
   - Packet-capture conformance test confirms **`0` uploaded BitTorrent piece payload bytes (`msg_id == 7`)**, **`0` DHT port `6881` packets**, zero `announce_peer`, zero UPnP/NAT-PMP/PCP, zero LSD, and zero second-DHT sockets under default `seed: false` (both HTTPS default and `--p2p-leech`), and verifies `ck-dht` peer injection into `libtorrent` (`enable_dht: false`) plus `SeedingUnavailableError` (exit code `24`) when `--seed` targets an HTTPS-only bundle.
3. **Fail-Closed `ck fit`, LoRA Invariants, Safetensors Alignment, and Boundary Resume (`test_lora_invariants.py`):**
   - `ck fit` reads remote GGUF headers progressively up to `4 MiB` cap (and `16 MiB` ceiling for full BPE-merge headers), fails closed with `verdict: "UNMEASURED"` (exit code `22`) on uncalibrated `(backend, arch, quant, grad_ckpt)` configs (refusing launch unless `--allow-uncalibrated-dry-run` is passed for planning only), rejects `12 GiB` GPU QLoRA at `C = 8192` (`NO_FIT`), and matches Experiment 1's BF16 gradient static budget (`2.22 GiB` / `2,384,953,344 B`).
   - Gate 1 rejects a non-`--pure` `Q4_0` file containing a hidden `Q6_K` tensor (exit code `21`); Gate 7 fuzz suite rejects duplicate JSON/GGUF keys, safetensors header `> 100 MiB`, JSON nesting depth `> 4`, `tensor_count > 65,536`, unaligned/gapped offsets, non-zero padding, and injected `NaN`/`Inf` floats.
   - `gguf-native` passes `n_ctx == n_batch == n_ubatch` and non-zero `attn_k.lora_b`/`attn_v.lora_b` step-1 canary; `torch-qlora` defers `SIGTERM`/`SIGINT` saves strictly to completed `grad_accum_steps` boundaries (or aborts cleanly to the last completed step boundary), restores all 7 `paged_adamw_8bit` state tensors + RNG state, and reproduces uninterrupted step `N+1` loss within `<= 1e-4` relative delta; `ck lora export-gguf` (`ck_lora/convert.py`) passes bit-exact `FP32` safetensors/GGUF round-trip with zero `.bin` fallback.
4. **Cross-Platform Bit-Identical Full-Delta `B @ A` TIES/DARE Merge (`test_merge_ties_dare.py`):**
   - Rejects mismatched `base_model_sha256`, duplicate `adapter_sha256`, negative weights, and `drop_rate = 1.0`; includes a **negative CLI conformance test asserting `ck merge --min-energy 0.94` fails closed at CLI parse time with exit code `2`** (enforcing `--min-energy` strictly in `[0.95, 1.0]`); verifies canonical lowercase 64-char hex `adapter_sha256` sorting invariance, vanilla LoRA and `rslora` scaling, single-threaded CPU IEEE-754 `f64` KBN-compensated `B @ A` and TIES reductions, BLAKE3-XOF `common-knowledge-dare-v1` and `common-knowledge-svd-v1` streams, single-threaded CPU `f64` LAPACK `dgesdd` SVD + HMT (`q = 2`, `p = 16`, row-major `(row, col)` `Omega`, odd-`l` `z_1` discard) randomized SVD with canonical sign fixing, zero-norm layer handling, **mandatory hard abort (`exit 25`) when any adapted layer has `retained_frobenius_energy_sq < min_energy` (`>= 0.95`)**, schema-valid `merge_manifest.json`, and **cross-platform (`x86_64` vs `arm64`) bit-identical SHA-256 verification** on full merged LoRA `.safetensors` and `.gguf` files.
   - **Pinned HMT `Omega` Golden Test Vector (`merge_seed_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"`, `layer_name = "blk.0.attn_q.weight"`):**
     - `XOF[0..32]` = `cd7f7daf0c2cf676f02d4879edea98a1dc46dd7bdedc89d661a0e8454216c7eb`
     - `w_1 = 0x76f62c0caf7d7fcd`, `w_2 = 0xa198eaed79482df0`, `w_3 = 0xd689dcde7bdd46dc`, `w_4 = 0xebc7164245e8a061`
     - Bit-exact `u_i = (f64(w_i >> 12) + 0.5) * 2.0^-52`:
       - `u_1 = 0x1.dbd8b032bdf5ep-2` (`0.46469378766732017`)
       - `u_2 = 0x1.4331d5daf2905p-1` (`0.6312395887155452`)
       - `u_3 = 0x1.ad13b9bcf7ba9p-1` (`0.83804111892446997`)
       - `u_4 = 0x1.d78e2c848bd15p-1` (`0.92100657575602674`)
     - Endpoint-safety boundary assertions: `w = 0x0000000000000000` maps bit-exact to `0x1.0000000000000p-53` (`> 0.0`); `w = 0xffffffffffffffff` maps bit-exact to `0x1.fffffffffffffp-1` (`< 1.0`).
     - Box-Muller `Omega[0, 0..3]` (exact reference `float.hex()`, cross-`libm` tolerance `<= 1e-15`):
       - `Omega[0, 0] = -0x1.ae4ec5bafa1e6p-1` (`-0.84044473559793853`)
       - `Omega[0, 1] = -0x1.d17173497b706p-1` (`-0.90906868240355787`)
       - `Omega[0, 2] = 0x1.0ba2a613cb264p-1` (`0.52272528640385163`)
       - `Omega[0, 3] = -0x1.21dfd25ccbb3bp-2` (`-0.28308037463550634`)
5. **Offline Local Serving, Pinned Jinja, Split Metrics, and Sandboxed `opencode` (`test_offline_serve.py`):**
   - `ck serve` rejects untrusted Jinja template overrides by default, isolates `/metrics` on loopback `127.0.0.1:8788` when `--allow-lan` is enabled, serves `/health`, `/v1/models`, and `/v1/chat/completions` offline with a LoRA adapter attached, and runs `opencode` (`ck-local`) cleanly inside the rootless `--network none --read-only` sandbox.
