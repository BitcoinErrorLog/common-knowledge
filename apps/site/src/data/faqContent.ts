// SPDX-License-Identifier: Apache-2.0
import { GITHUB_REPO_URL, SITE_URL } from "./siteContent";

export type FaqCategoryId =
  | "all"
  | "discovery-p2p"
  | "pubky-sovereignty"
  | "distributed-training"
  | "incentives-governance"
  | "licensing-security"
  | "local-runtime";

export interface FaqCategory {
  id: FaqCategoryId;
  label: string;
  accent: "cobalt" | "amber";
}

export interface FaqLink {
  label: string;
  href: string;
}

export interface FaqItem {
  id: string;
  category: Exclude<FaqCategoryId, "all">;
  question: string;
  paragraphs: string[];
  tags: string[];
  links?: FaqLink[];
}

export const PKARR_GITHUB_URL = "https://github.com/pubky/pkarr";

export const FAQ_PAGE_META = {
  title: "FAQ | Common Knowledge (ck)",
  description:
    "Technical FAQ for Common Knowledge (ck.tools): peer and project discovery, Pubky and PKARR sovereignty, BitTorrent v2 swarms, DiLoCo training, Credible Exit, OL9 licensing, and offline local execution.",
  ogDescription:
    "How Common Knowledge discovers peers and projects without central registries, trains models over residential links, enforces Apache-2.0 OL9 purity, and guarantees Credible Exit.",
  canonicalUrl: `${SITE_URL}/faq`,
};

export const FAQ_CATEGORIES: FaqCategory[] = [
  { id: "all", label: "All", accent: "cobalt" },
  { id: "discovery-p2p", label: "Discovery & P2P", accent: "cobalt" },
  { id: "pubky-sovereignty", label: "Pubky & Sovereignty", accent: "amber" },
  { id: "distributed-training", label: "Distributed Training", accent: "cobalt" },
  { id: "incentives-governance", label: "Incentives & Governance", accent: "amber" },
  { id: "licensing-security", label: "Licensing & Security", accent: "cobalt" },
  { id: "local-runtime", label: "Local Runtime", accent: "amber" },
];

export const FAQ_ITEMS: FaqItem[] = [
  {
    id: "how-do-i-discover-peers",
    category: "discovery-p2p",
    question: "How do I discover peers for model weights, datasets, and checkpoints?",
    paragraphs: [
      "Every `DatasetManifest`, `CheckpointManifest`, and `ReleaseRecord` pins a 32-byte SHA-256 BitTorrent v2 (`BEP 52`) `infohash_v2` alongside interchangeable `BEP 19` HTTPS Range WebSeed mirror URLs.",
      "Common Knowledge runs one shared `pubky/mainline` `AsyncDht` UDP actor (`crates/ck-dht`) and queries `BEP 5` `get_peers` and `announce_peer` using the 20-byte prefix (`btih_v2[0..20]`) of `infohash_v2`. Discovered peers are injected directly into the BitTorrent client (`enable_dht: false`), while opt-in seeders (`ck seed`) advertise their explicit BitTorrent listen port.",
      "At the same time, `BEP 19` HTTPS Range striping pulls cold-start byte slices from commodity mirrors alongside the peer swarm, verifying every 16 KiB block against the `BEP 52` SHA-256 Merkle tree before writing to disk. Compute and verifier peers are discovered through signed capability, contribution, and `ReproductionAttestation` records published under their own Pubky keys, with zero central tracker or matchmaking server.",
    ],
    tags: ["BEP 5", "BEP 52", "BEP 19 WebSeeds", "mainline::AsyncDht", "infohash_v2"],
  },
  {
    id: "how-do-peers-discover-projects",
    category: "discovery-p2p",
    question: "How do peers discover projects, experiments, and forks without a central registry?",
    paragraphs: [
      "Direct resolution begins from any canonical project URI such as `pubky://<z32>/pub/common-knowledge/v1/projects/<id>.json`. Your client resolves `_pubky.<z32>` via PKARR over the Mainline DHT, fetches records over anonymous HTTP `GET`, and tails live updates on `GET /events-stream` with decimal numeric cursors.",
      "For open discovery across independent authors, contributors annotate Common Knowledge `pubky://` URIs using `pubky-social-specs` v1 `PubkySocialTag` records (`/pub/social/v1/tags/`) and curated `PubkySocialCollection` lists. Social tags are strictly discovery hints and never authorize code execution or override deterministic verification.",
      "Instead of depending on a central Nexus server, every client runs `@synonymdev/pubky-indexer` (`CommonKnowledgeDomain`) locally to crawl homeservers directly, verifying `BLAKE3` content hashes, strict RFC 8032 Ed25519 signatures over `common-knowledge-record-v1`, and `OL9` licenses on your own machine. Optional remote indexers operate purely as untrusted accelerators, and if an origin homeserver disappears completely, peers can still fetch cached signed records over the offline `MetadataTorrentDescriptor` micro-torrent announced on the project URI's Mainline DHT topic hash.",
    ],
    tags: ["PKARR", "GET /events-stream", "PubkySocialTag", "PubkySocialCollection", "@synonymdev/pubky-indexer"],
    links: [{ label: "PKARR on GitHub", href: PKARR_GITHUB_URL }],
  },
  {
    id: "why-bittorrent-v2-instead-of-alternatives",
    category: "discovery-p2p",
    question: "Why BitTorrent v2 (BEP 52) and HTTPS WebSeeds (BEP 19) instead of Hugging Face, Git LFS, IPFS, or Holepunch?",
    paragraphs: [
      "Pubky already relies on the BitTorrent Mainline DHT (`pubky/mainline`), so standardizing bulk distribution on BitTorrent v2 eliminates duplicate P2P stacks, extra UDP sockets, and second routing tables required by IPFS/libp2p or Holepunch/Hypercore (`hyperswarm`, `hyperdrive`, `corestore`).",
      "`BEP 52` assigns every file its own SHA-256 Merkle tree (`pieces_root`) with 16 KiB block verification on the wire before disk commit, and seeds files cleanly in place at a `1.0x` disk footprint instead of Corestore's `2.0x` blob duplication.",
      "Pairing `BEP 52` with `BEP 19` HTTPS Range WebSeeds lets commodity object stores (S3, R2, university hosts, or personal static servers) serve identical verified byte ranges alongside the swarm for fast cold starts, with zero Hugging Face account gates and zero Git LFS bandwidth lock-in.",
    ],
    tags: ["BEP 52", "BEP 19", "1.0x In-Place Seeding", "Shared Mainline DHT", "OL5"],
  },
  {
    id: "how-does-ck-use-pubky-and-pkarr",
    category: "pubky-sovereignty",
    question: "How does Common Knowledge use Pubky and PKARR under the hood?",
    paragraphs: [
      "Every contributor, maintainer, and verifier is identified by a 52-character lowercase `z-base-32` Ed25519 public key with no central account registry or certificate authority. Each key publishes signed `BEP 44` DNS packets under `_pubky.<z32>` via PKARR on the Mainline DHT (with optional HTTP relays) pointing to the author's active homeserver.",
      "Native clients authenticate homeservers with `PubkyTLS` (RFC 7250 Raw Public Key TLS 1.3 pinned directly to the homeserver's Ed25519 public key) and fall back transparently to standard ICANN HTTPS behind restrictive firewalls. One shared `mainline::AsyncDht` UDP actor drives both `BEP 44` PKARR lookups and `BEP 5` BitTorrent peer discovery.",
      "Public signed provenance records (`ProjectRecord`, `ExperimentRecord`, `DatasetManifest`, `ContributionRecord`, `CheckpointManifest`, `ReproductionAttestation`, `ReleaseRecord`, and `ForkRecord`) live under `/pub/common-knowledge/v1/` with `BLAKE3` ETags and embedded RFC 8785 JCS Ed25519 signatures (`common-knowledge-record-v1`). Private node policies, sponsor spend ceilings, and crash-safe `ck-fsm` state live under `/priv/common-knowledge/v1/`, client-encrypted with `:rwe` HKDF-SHA-256 derived keys and `AES-256-GCM` so the homeserver operator cannot read them.",
    ],
    tags: ["z-base-32", "BEP 44 PKARR", "PubkyTLS RFC 7250", ":rwe AES-256-GCM", "ck-fsm"],
    links: [{ label: "PKARR on GitHub", href: PKARR_GITHUB_URL }],
  },
  {
    id: "what-happens-if-coordinator-disappears",
    category: "pubky-sovereignty",
    question: "What happens if a project coordinator disappears, stalls, or censors contributors (Credible Exit)?",
    paragraphs: [
      "Every distributed training checkpoint publishes complete 4-slot resumable state (`model`, `inner_opt`, `outer_opt` and SparseLoCo error-feedback residuals, and `rng_stream`), deterministic `.tok16` data cursors, unpacked training source files, and CycloneDX license metadata across BitTorrent v2 and HTTPS WebSeeds.",
      "If a coordinator misses checkpoint deadlines, goes offline, or refuses valid community work, local `ck-fsm` nodes automatically pause compute and sponsorship spending instead of burning resources on a stalled origin.",
      "Any participant can publish a signed `ForkRecord` under their own `z-base-32` key referencing the last clean `CheckpointManifest` (`bundle_merkle_blake3`), pull the 4-slot checkpoint from surviving peers or mirrors, and resume training within `<= 1e-5` step-1 relative loss parity on matching hardware, preserving full lineage without touching the original coordinator.",
    ],
    tags: ["Credible Exit", "ForkRecord", "4-Slot Checkpoint", "<= 1e-5 Parity", "ck-fsm"],
  },
  {
    id: "do-i-need-to-self-host-homeserver",
    category: "pubky-sovereignty",
    question: "Do I need to self-host a Pubky homeserver to participate?",
    paragraphs: [
      "No. You can start immediately on any community Pubky homeserver such as Homegate with zero server operations. Common Knowledge keeps homeserver storage lean (`64 KiB` client ceiling for core records, `512 KiB` for manifests) and applies byte-adaptive retention to keep genesis, anchor, and active release pointers comfortably within shared quotas while multi-gigabyte weights travel over BitTorrent v2 and HTTPS mirrors.",
      "Whenever you want more quota or full infrastructure control, copy your records to a self-hosted Pubky homeserver and publish a new signed `_pubky.<z32>` PKARR packet. Your 52-character `z-base-32` identity, signing key, and every `pubky://` URI remain identical.",
    ],
    tags: ["Homegate", "Byte-Adaptive Quota", "PKARR Migration", "Zero Lock-In"],
  },
  {
    id: "consumer-gpus-over-residential-internet",
    category: "distributed-training",
    question: "How can consumer GPUs over residential internet train models together without datacenter InfiniBand?",
    paragraphs: [
      "Classic distributed data-parallel training synchronizes dense gradients after every single step, requiring multi-hundred-gigabit datacenter interconnects. Common Knowledge replaces per-step all-reduce with `DiLoCo` and `SparseLoCo` outer synchronization.",
      "Each worker runs `H` local inner AdamW steps (`H = 125` to `500`) independently on its own GPU before computing an outer pseudo-gradient. `SparseLoCo` then compresses that outer delta using `top-k` sparsification paired with local error-feedback residuals so discarded coordinates accumulate cleanly into future rounds.",
      "This cuts cross-WAN communication by roughly 100x, allowing everyday `12 GB` and `24 GB` consumer GPUs on `16` to `20 Mbit/s` home uplinks to sustain high training utilization without colocation or InfiniBand.",
    ],
    tags: ["DiLoCo", "SparseLoCo", "top-k + Error Feedback", "~100x Less Bandwidth"],
  },
  {
    id: "volunteer-gpu-drops-mid-round",
    category: "distributed-training",
    question: "What happens when a volunteer or spot GPU drops mid-round?",
    paragraphs: [
      "Training draws microbatches from a deterministic `.tok16` (`uint16_le`) token stream mapped to logical worker slots. When a volunteer workstation reboots or a spot GPU disconnects mid-round, surviving peers deterministically reassign the unfinished microbatches across active slots so the round finishes with exact token coverage and zero duplicate or skipped data.",
      "Outer synchronization uses two-phase staging (`stage_round`, `commit_round`, and `abort_round`) so an interrupted or rejected round rolls back cleanly without corrupting weights or optimizer moments. Cold-rejoining workers sync atomically at the next committed checkpoint boundary.",
    ],
    tags: [".tok16 Token Stream", "Microbatch Reassignment", "Two-Phase Outer Sync", "Atomic Rejoin"],
  },
  {
    id: "can-i-train-adapters-rag-post-training",
    category: "distributed-training",
    question: "Can I train domain-specific adapters, RAG corpora, or post-training stages as well as base models?",
    paragraphs: [
      "Yes. Common Knowledge runs base pretraining (`ck diloco`), distributed or single-GPU SFT and preference post-training (`ck lora`), deterministic float64 CPU adapter merging (`ck merge` using `dare_ties` with minimum retained energy guardrails), verifiable `.tok16` datasets, bundled offline `BM25` knowledge packs (`ck bm25`), and deterministic `GGUF` packaging inside one signed provenance graph.",
      "Under `OL10` and `OL12`, candidate LoRA adapters must prove statistically significant paired gains and bounded decode latency over `base + docs` on held-out evaluations; when retrieval alone wins or matches, Common Knowledge ships a signed `documentation_bundle` `ReleaseRecord` rather than adding unnecessary adapter overhead.",
    ],
    tags: ["ck diloco", "ck lora", "ck merge", "BM25 Packs", "GGUF Packaging"],
  },
  {
    id: "why-no-native-token-or-blockchain",
    category: "incentives-governance",
    question: "Why is there no native token, blockchain, or per-gradient mining reward?",
    paragraphs: [
      "Per-gradient token mining optimizes for Sybil farms, recycled noise, fake compute proofs, and validator collusion rather than real model capability, while burdening open scientific collaboration with speculative tollbooths.",
      "Common Knowledge has zero native token, zero blockchain consensus layer, and zero token-gated access to datasets, checkpoints, benchmarks, or weights.",
      "When contributors or organizations choose to sponsor compute milestones, datasets, or verification bounties, participants publish static Bitcoin and Lightning payment endpoints (such as BOLT12 offers or on-chain addresses) on their Pubky homeservers via Paykit v0.2 (`/pub/pubky-dispatch/v1/apps/<app_id>.json`), paired with mandatory local encrypted spend caps (`max_total_sats_per_period` and `max_per_payment_sats`) enforced on the sponsor's own device.",
    ],
    tags: ["Zero Native Token", "Bitcoin & Lightning", "Paykit v0.2", "Local Spend Caps"],
  },
  {
    id: "how-to-prevent-poisoned-gradients-and-goodharting",
    category: "incentives-governance",
    question: "How do you prevent poisoned gradients and benchmark Goodharting?",
    paragraphs: [
      "Common Knowledge separates live training hygiene from release promotion across strictly isolated data pools. During distributed training, Layer 1 screens candidate outer updates against rotating private Pool 2 canary probes before merging, rejecting updates that degrade loss or trigger norm spikes before they touch committed weights.",
      "For release promotion, Layer 2 never trusts self-reported metrics or Pool 2 screening. Independent verifiers execute candidates inside rootless, network-isolated two-container sandboxes: `ck-verifier` holds immutable `SHA-256`-verified oracles and local `pubky-testnet` state while unprivileged `ck-candidate` runs untrusted code over a zero-egress `--internal` bridge against permanently untouched, single-shot sealed Pool 3 holdouts, emitting independently signed `ReproductionAttestation` records.",
    ],
    tags: ["Pool 2 Canary", "Sealed Pool 3", "ck-verifier Sandbox", "ReproductionAttestation"],
  },
  {
    id: "what-is-three-ring-ol9-licensing",
    category: "licensing-security",
    question: "What is the Three-Ring (OL9) open-source licensing boundary?",
    paragraphs: [
      "`OL9` is a machine-enforced three-ring license boundary verified automatically by `ci/check_purity.py`, lockfile audits, and deterministic CycloneDX 1.6 SBOMs on every build.",
      "Ring 1 covers 100% of first-party Common Knowledge code, schemas, specs, `ck` CLI commands, prompts, trained weights, and LoRA adapters strictly under `Apache-2.0`. Ring 2 restricts consumed third-party code (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Zlib`, `Unicode-3.0`, `BSL-1.0`, `PostgreSQL`, `PSF-2.0`, `curl`) and open datasets (`Apache-2.0`, `MIT`, `BSD`, `0BSD`, `Unlicense`, `CC0-1.0`, `PDM-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `ODC-By-1.0`, `CDLA-Permissive-2.0`), rejecting `GPL`, `LGPL`, `AGPL`, `MPL-2.0`, `BUSL`, and non-commercial `CC-BY-NC` datasets or base models.",
      "Ring 3 keeps optional proprietary GPU vendor drivers and bridges such as CUDA strictly out of tree behind a dynamic `common-knowledge-accel-*` runtime boundary, so default lockfiles, containers, and Credible-Exit bundles stay 100% permissive open source across CPU, Apple Metal, Vulkan, and `llama.cpp`.",
    ],
    tags: ["OL9", "Apache-2.0", "CycloneDX 1.6 SBOM", "Zero GPL / BUSL / CC-BY-NC", "common-knowledge-accel-*"],
    links: [{ label: "Inspect ci/check_purity.py on GitHub", href: `${GITHUB_REPO_URL}/blob/main/ci/check_purity.py` }],
  },
  {
    id: "why-pickle-and-torch-load-banned",
    category: "licensing-security",
    question: "Why are Python pickle and standard torch.load banned across the stack?",
    paragraphs: [
      "Python `pickle` is a stack-based bytecode virtual machine: deserializing an untrusted `.pt`, `.bin`, or `.pkl` file executes arbitrary Python code immediately on the listener's machine, turning peer-to-peer weight distribution into remote code execution.",
      "Common Knowledge enforces a zero-pickle rule across both static AST analysis (`ci/check_purity.py`) and runtime byte scanners, banning `pickle`, `torch.load`, `joblib`, `marshal`, `dill`, and disguised ZIP or ASCII protocol-0 pickle polyglots. Every shared artifact uses pure declarative data formats (`safetensors`, `GGUF`, `.tok16` `uint16_le` token shards, and strict I-JSON manifests) pinned by `BLAKE3` and `SHA-256` digests.",
    ],
    tags: ["Zero-Pickle", "safetensors", "GGUF", ".tok16", "BLAKE3 + SHA-256"],
  },
  {
    id: "how-are-private-data-and-holdouts-protected",
    category: "licensing-security",
    question: "How does Common Knowledge protect private node state, secrets, and benchmark holdouts?",
    paragraphs: [
      "Before publishing datasets or unpacked code snapshots, `ck scrub` audits files for leaked credentials, PII, license violations, and holdout contamination, providing safe redacted `--preview` diffs and forbidding unsalted public hashes of private holdout answers (`OL11`).",
      "Private operational records stored under `/priv/common-knowledge/v1/` (node policies, sponsor spend ceilings, and `ck-fsm` state) are encrypted client-side with `AES-256-GCM` using `:rwe` HKDF-SHA-256 per-path keys, versioned AAD path binding, and monotonic `state_seq` checks against a local WAL rollback anchor so homeserver operators cannot read, swap, or roll back your private state.",
    ],
    tags: ["ck scrub", ":rwe AES-256-GCM", "Versioned AAD", "WAL Rollback Anchor"],
  },
  {
    id: "how-to-run-models-locally-offline",
    category: "local-runtime",
    question: "How do I run Common Knowledge models locally offline?",
    paragraphs: [
      "First run `ck fit` to inspect only the model header and confirm your local RAM, VRAM, and disk headroom before downloading. Next run `ck p2p fetch` to verify the `ReleaseRecord` Ed25519 signature (`common-knowledge-record-v1`) and every `SHA-256` and `BLAKE3` digest while downloading the quantized `GGUF` bundle over BitTorrent v2 or HTTPS WebSeeds.",
      "Then start `ck serve` (`ck serve --model <bundle.gguf> --ctx 8192`), which launches standalone `ggml-org/llama.cpp` (`llama-server`) bound strictly to private loopback (`127.0.0.1:8787/v1/chat/completions`) with a pinned verified chat template, optional bundled `BM25` offline documentation retrieval, and OpenCode compatibility. Inference runs completely offline with zero cloud API calls, zero accounts, and zero telemetry.",
    ],
    tags: ["ck fit", "ck p2p fetch", "ck serve", "ggml-org/llama.cpp", "Loopback Offline"],
  },
  {
    id: "what-hardware-do-i-need",
    category: "local-runtime",
    question: "What hardware do I need to run models, contribute compute, or verify a release?",
    paragraphs: [
      "Local inference and documentation-assisted coding with `Qwen3 4B Q4_0` run comfortably on Apple Silicon or a modest `6 GB`+ VRAM consumer GPU (`5.45 GiB` base or `5.58 GiB` with LoRA at `8192` context), while `ck merge` computes bit-reproducible float64 adapter merges on ordinary CPUs.",
      "For collaborative pretraining (`ck diloco`) and LoRA fine-tuning (`ck lora`), everyday `12 GB` to `24 GB` consumer GPUs and unified-memory Apple Silicon workstations can join as soon as `ck fit` confirms memory headroom. Even a single-GPU verifier can execute full 20-step `ck parity` checks against a 4-slot distributed checkpoint by streaming one logical slot onto GPU at a time while holding inactive slots in host RAM.",
    ],
    tags: ["Consumer GPUs", "Apple Silicon", "CPU Float64 Merge", "4-Slot Single-GPU Verify"],
  },
];

export function stripInlineCodeTicks(text: string): string {
  return text.replace(/`([^`]+)`/g, "$1");
}

export function buildFaqJsonLd() {
  return {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "WebSite",
        "@id": `${SITE_URL}/#website`,
        url: `${SITE_URL}/`,
        name: "Common Knowledge",
        alternateName: "ck.tools",
        inLanguage: "en-US",
      },
      {
        "@type": "Organization",
        "@id": `${SITE_URL}/#organization`,
        name: "Common Knowledge",
        url: `${SITE_URL}/`,
        logo: {
          "@type": "ImageObject",
          url: `${SITE_URL}/icon-512.png`,
          width: 512,
          height: 512,
        },
        sameAs: [GITHUB_REPO_URL],
      },
      {
        "@type": "BreadcrumbList",
        "@id": `${SITE_URL}/faq#breadcrumb`,
        itemListElement: [
          {
            "@type": "ListItem",
            position: 1,
            name: "Home",
            item: `${SITE_URL}/`,
          },
          {
            "@type": "ListItem",
            position: 2,
            name: "FAQ",
            item: `${SITE_URL}/faq`,
          },
        ],
      },
      {
        "@type": "FAQPage",
        "@id": `${SITE_URL}/faq#faqpage`,
        url: `${SITE_URL}/faq`,
        name: FAQ_PAGE_META.title,
        description: FAQ_PAGE_META.description,
        inLanguage: "en-US",
        isPartOf: { "@id": `${SITE_URL}/#website` },
        mainEntity: FAQ_ITEMS.map((item) => ({
          "@type": "Question",
          "@id": `${SITE_URL}/faq#${item.id}`,
          name: item.question,
          acceptedAnswer: {
            "@type": "Answer",
            text: item.paragraphs.map(stripInlineCodeTicks).join(" "),
          },
        })),
      },
    ],
  };
}
