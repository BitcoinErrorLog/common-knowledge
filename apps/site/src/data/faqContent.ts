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
    "How Common Knowledge works: peer discovery, distributed training, privacy, local verification, licensing, and running open-source AI offline.",
  ogDescription:
    "How do peers discover a model, verify it, train together, and continue if the original coordinator disappears?",
  canonicalUrl: `${SITE_URL}/faq`,
};

export const FAQ_CATEGORIES: FaqCategory[] = [
  { id: "all", label: "All topics" },
  { id: "discovery-p2p", label: "Peer discovery" },
  { id: "pubky-sovereignty", label: "Identity & exit" },
  { id: "distributed-training", label: "Training" },
  { id: "incentives-governance", label: "Governance" },
  { id: "licensing-security", label: "Safety & licenses" },
  { id: "local-runtime", label: "Local tools" },
];

export const FAQ_ITEMS: FaqItem[] = [
  {
    id: "how-do-i-discover-peers",
    category: "discovery-p2p",
    question: "How do I discover peers for model weights, datasets, and checkpoints?",
    paragraphs: [
      "Start with a signed manifest. It identifies the files you need by content, so you can get them from a peer or an HTTPS mirror and check either copy against the same record.",
      "The `ck-dht` client joins the Mainline distributed hash table through public BitTorrent routers or community bootstrap nodes you configure. No single operator has to maintain a list of peers.",
      "For a BitTorrent v2 bundle, the lookup uses the first 20 bytes of its v2 infohash. That finds potential sources. The full SHA-256 hash and 16 KiB Merkle proofs establish whether the bytes match.",
      "Note on early signed proof manifests: `proofs/exp1-150m-wan/checkpoint_manifest.json` retains its run-time `mirror.example.org` placeholder web-seed entry solely to preserve its original Ed25519 signature for offline verification (`ck_core.cli verify`), not as a live HTTPS mirror. Likewise, the committed manifests under `proofs/` were signed with ephemeral run-time Ed25519 keys wiped on VM teardown, so their `pubky://` publisher URIs verify offline via `ck verify` rather than resolving on live PKARR relays or homeservers. Newly created manifests reject RFC 2606 placeholder domains by default, and live verification supplies real peer and mirror locations via `--bt-peer`, `--https-url` (`--https-mirror-url`), and `--bundle-dir` (`--checkpoint-dir`).",
    ],
    tags: ["Mainline DHT", "BitTorrent v2", "HTTPS Web Mirrors", "get_peers", "announce_peer", "infohash_v2"],
  },
  {
    id: "how-do-peers-discover-projects",
    category: "discovery-p2p",
    question: "How do peers discover projects, experiments, and forks without a central registry?",
    paragraphs: [
      "A project link contains the author’s public key. Your client uses PKARR to locate the current homeserver, fetches the signed record and can follow changes through `GET /events-stream`.",
      "To find projects you don’t know yet, browse tags and curated collections or build a local index with `@synonymdev/pubky-indexer`. A tag can point you to a project but cannot authorize execution. If the original host goes offline, a cached signed copy can still be verified.",
    ],
    tags: ["PKARR", "GET /events-stream", "PubkySocialTag", "PubkySocialCollection", "@synonymdev/pubky-indexer"],
    links: [{ label: "PKARR on GitHub", href: PKARR_GITHUB_URL }],
  },
  {
    id: "why-bittorrent-v2-instead-of-alternatives",
    category: "discovery-p2p",
    question: "Why combine BitTorrent v2 with HTTPS mirrors?",
    paragraphs: [
      "A new or rarely used model may have very few peers. An HTTPS web mirror can supply missing byte ranges from an ordinary web server. Popular bundles can draw on many independent seeders instead of one host.",
      "BitTorrent v2 reuses the Mainline DHT that Pubky already uses. Its Merkle trees cover each file in 16 KiB blocks. The same integrity checks apply regardless of the source.",
    ],
    tags: ["BitTorrent v2", "HTTPS Web Mirrors", "In-Place Seeding", "Shared Mainline DHT"],
  },
  {
    id: "how-does-ck-use-pubky-and-pkarr",
    category: "pubky-sovereignty",
    question: "How does Common Knowledge use Pubky and PKARR under the hood?",
    paragraphs: [
      "Your identity is an Ed25519 public key encoded as 52 lowercase `z-base-32` characters. You can change where your records live without changing that key.",
      "PKARR publishes a signed DNS packet over the Mainline DHT. The `_pubky` record points to the author’s homeserver. A client can verify the packet and then check the signatures on individual records.",
      "Public project, checkpoint and release records live under `/pub/common-knowledge/v1/`. Private settings such as spending limits live under `/priv/common-knowledge/v1/` and use client-side encryption. Large model files travel separately.",
    ],
    tags: ["z-base-32", "PKARR", "PubkyTLS RFC 7250", ":rwe AES-256-GCM", "ck-fsm"],
    links: [{ label: "PKARR on GitHub", href: PKARR_GITHUB_URL }],
  },
  {
    id: "what-happens-if-coordinator-disappears",
    category: "pubky-sovereignty",
    question: "What happens if a project coordinator disappears, stalls, or censors contributors (Credible Exit)?",
    paragraphs: [
      "If checkpoints stop arriving, local policy can pause training and limit further spending. Models you already have still run. Recovery depends on someone retaining a complete, verifiable checkpoint.",
      "A contributor can publish a signed `ForkRecord` referencing the last clean checkpoint. Its four slots preserve model weights, optimizer state, residuals and random streams. The data cursor and source files let a new group resume and check the result.",
      "The multi-device rule is sticky: once an operator or verified quorum approves a valid fork, `FORKED` is terminal for the original run. A later sync from a device still reporting a healthy origin must not switch you back.",
      "In the seven-step offline disconnect drill across four severed hosts with kernel `nftables` blocking all upstream bytes, all 7/7 verbatim signed gate receipts and 24/24 verifier task receipts are committed in git for offline checking. Specifically, the full 7.75 GB (150M) checkpoint was recovered over P2P (10.05 GB total across 5 bundles) and executed an offline CPU forward pass, the automated 20-step offline CPU parity check and offline CPU training fork used a separate 834 KB drill checkpoint, and the full 150M model's 20-step continuation ran in a separate GPU harness.",
    ],
    tags: ["Credible Exit", "ForkRecord", "4-Slot Checkpoint", "7/7 Offline Receipts", "ck-fsm"],
    links: [{ label: "Read disconnect drill report", href: `${GITHUB_REPO_URL}/blob/main/docs/proofs/track-c-credible-exit.md` }],
  },
  {
    id: "do-i-need-to-self-host-homeserver",
    category: "pubky-sovereignty",
    question: "Do I need to self-host a Pubky homeserver to participate?",
    paragraphs: [
      "No. You can use a community homeserver that accepts your account. It stores small records and manifests, while peers and mirrors carry the large model files.",
      "To move later, copy your records and publish an updated, signed PKARR packet pointing to the new homeserver. Your identity and `pubky://` links stay the same.",
    ],
    tags: ["Homegate", "Byte-Adaptive Quota", "PKARR Migration", "Zero Lock-In"],
  },
  {
    id: "consumer-gpus-over-residential-internet",
    category: "distributed-training",
    question: "How can GPUs train together over asymmetrical home internet links?",
    paragraphs: [
      "Distributed WAN pretraining (`ck diloco`) is an active experimental research track alongside Common Knowledge's verifiable release, merge, sealed evaluation and local serving tools. With `DiLoCo`, a worker takes many local training steps before sending an update (for example, 125 or 500 local steps per round) rather than synchronizing at every step.",
      "`SparseLoCo` reduces traffic further by sending selected coordinates and carrying the remaining error into later rounds. Across all 6 rounds of our 750-step 150M-parameter research run (4 dense warmup rounds plus 2 sparse rounds), cumulative update traffic dropped by 32.1% (1.21 GB vs 1.79 GB per slot). On the two sparse rounds after the 500-step dense warmup (rounds 5 and 6), `SparseLoCo k=128` delivered 27.46x per-round wire reduction (298.1 MB down to 10.86 MB per slot).",
      "The two Experiment 1 runs are distinct: the follow-up rerun ran across four 24 GB traffic-shaped cloud GPUs (2 unthrottled + 2 Linux `tc`-shaped at 17.8 to 19.1 Mbps) with no forced mid-run worker departure, lowering sealed validation perplexity to 32.0 versus 22.6 for the single-GPU AdamW control (+41.6%, 8.35 GB checkpoint, 10/11 parity checks passing with 0.0 step-1 replay delta and `reproduction_attestation.json` recording `hard_fail` solely on the 0.05 running-EMA spike cap at step 765, +0.0727 while overall loss fell from 3.4585 to 3.4379). The earlier four-GPU churn run (55.3 vs 22.6 perplexity, 7.75 GB checkpoint) separately verified the 5.58 GiB peak VRAM envelope on a 12 GiB consumer GPU and live mid-round `kill -9` worker departure and rejoin at steps 560 and 625. Controlled dense/sparse ablations and Byzantine-robust outer aggregation are next on the research roadmap before opening untrusted volunteer pretraining slots.",
    ],
    tags: ["Experimental Research", "DiLoCo", "SparseLoCo", "32.1% Lower Traffic", "Traffic-Shaped Cloud GPUs"],
    links: [{ label: "Read Experiment 1 report", href: `${GITHUB_REPO_URL}/blob/main/docs/proofs/experiment-1-150m-wan.md` }],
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
      "Yes. Today, Common Knowledge focuses on verifiable open model, merged-adapter, dataset and sealed-evaluation releases: distributed or single-GPU SFT and preference post-training (`ck lora`), deterministic float64 CPU adapter merging (`ck merge` using `dare_ties` with minimum retained energy guardrails), verifiable `.tok16` datasets, bundled offline `BM25` knowledge packs (`ck bm25`) and deterministic `GGUF` packaging inside one signed provenance graph, alongside the active experimental `ck diloco` WAN pretraining research track.",
      "Candidate LoRA adapters must prove statistically significant paired accuracy gains (+8.0 pp or more and p < 0.05), non-regression on general tasks and bounded decode latency (at most 15% overhead) over `base + docs` on a 320-task paired holdout benchmark (60 dev tasks and 260 sealed holdouts). In Experiment 2's original unmerged `--lora` run (`v1`), the Qwen3 4B adapter scored +20.5 pp (p = 1.673e-7) on its holdout and cleared general non-regression, but dropped decode throughput by 21.64% (125.29 down to 98.18 tok/s), a +27.62% increase in time per token (7.981 to 10.186 ms/tok, above the 15% cap), so the fail-closed release gate blocked adapter promotion.",
      "Follow-up runs verified that deterministic `Q4_0` weight fusion (`ck merge --output-kind merged-model --quantize-type Q4_0`) eliminated decode latency overhead (0.00% at primary 4096 context across `v2`, `v3`, and the fused `cffba0c4...` replication), yet all three fused adapters failed the accuracy gate and were blocked: `v2` scored +5.5 pp (p = 0.13, below the +8.0 pp and p < 0.05 bar), `v3` scored -6.0 pp on freshly sealed holdouts and -20.0 pp (12 net losses) on the general coding floor despite 60/60 on dev tasks, and fusing the original `cffba0c4...` adapter scored -1.5 pp (p = 0.71) on 200 fresh unseen holdouts and -25.0 pp (15 net losses) on the general coding floor. The original +20.5 pp lift did not replicate on unseen tasks, while plain offline BM25 retrieval (`base + docs`) beat the base model across all three context lengths (+4.0 to +8.5 pp) with zero general-coding forgetting, so the published Experiment 2 release remains the signed `documentation_bundle` `ReleaseRecord` carrying the offline 1,182-chunk BM25 retrieval pack.",
    ],
    tags: ["ck diloco", "ck lora", "ck merge", "BM25 Packs", "GGUF Packaging"],
    links: [{ label: "Read Experiment 2 report", href: `${GITHUB_REPO_URL}/blob/main/docs/proofs/experiment-2-qwen3-coding-loop.md` }],
  },
  {
    id: "why-no-native-token-or-blockchain",
    category: "incentives-governance",
    question: "Why is there no native token, blockchain, or per-gradient mining reward?",
    paragraphs: [
      "Counting updates rewards volume, not better models. Anyone can inspect the work or use a model without buying a token or joining a blockchain.",
      "Optional sponsorship is separate. Paykit v0.2 lets people publish Bitcoin or Lightning payment endpoints on Pubky homeservers. Interactive payment requests and recurring allowances use Pubky Dispatch, with spending limits enforced locally.",
    ],
    tags: ["Zero Native Token", "Bitcoin & Lightning", "Paykit v0.2", "Local Spend Caps"],
  },
  {
    id: "how-to-prevent-poisoned-gradients-and-goodharting",
    category: "incentives-governance",
    question: "How do you check for poisoned updates or misleading scores?",
    paragraphs: [
      "Training screens and release tests serve different purposes. A rotating canary probe during training can flag a harmful or corrupted update early, while Byzantine-robust outer aggregation is on the research roadmap for the experimental `ck diloco` track before opening untrusted volunteer pretraining slots.",
      "Before release, independent verifiers re-run candidate models on separate, sealed holdout tasks inside a two-container sandbox that isolates candidate code from reference answers. Each verifier signs its verdict in a `ReproductionAttestation`.",
    ],
    tags: ["Rotating Canary Probe", "Sealed Holdouts", "ck-verifier Sandbox", "ReproductionAttestation"],
  },
  {
    id: "what-is-three-tier-permissive-licensing",
    category: "licensing-security",
    question: "What is the three-tier permissive open-source licensing boundary?",
    paragraphs: [
      "Tier 1 (Core & weights) is the first-party work produced in this repository: code, specifications, trained weights and adapters use `Apache-2.0`.",
      "Tier 2 (Dependencies & data) covers third-party dependencies and datasets. They retain their own permissive licenses and attribution requirements. Automated CI checks SPDX identifiers, lockfiles and CycloneDX 1.6 software bills of materials against a 16-license code allowlist (including `CC0-1.0`, `Unlicense`, `MIT-0` and `BSD-1-Clause`) and a 12-license data allowlist so weak and strong copyleft (`MPL-2.0`, `GPL`, `LGPL`, `AGPL`), Business Source (`BUSL`), non-commercial and restrictive model licenses are blocked.",
      "Tier 3 (Optional acceleration) isolates optional vendor-specific GPU acceleration strictly out-of-tree behind `common-knowledge-accel-*` runtime boundaries. Default builds and recovery bundles never link or require proprietary plugins.",
    ],
    tags: ["Three-Tier License Gate", "Apache-2.0", "CycloneDX 1.6 SBOM", "Zero MPL-2.0 / GPL / BUSL / CC-BY-NC"],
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
      "Before publishing datasets or unpacked code snapshots, `ck scrub` runs an eight-rule secret and benchmark scrubber that checks files for leaked credentials, PII, license violations, and holdout contamination, providing safe redacted `--preview` diffs and forbidding unsalted public hashes of private holdout answers.",
      "Private operational records stored under `/priv/common-knowledge/v1/` (node policies, sponsor spend ceilings, and `ck-fsm` state) are encrypted client-side with `AES-256-GCM` using `:rwe` HKDF-SHA-256 per-path keys, versioned AAD path binding, and monotonic `state_seq` checks against a local WAL rollback anchor so homeserver operators cannot read, swap, or roll back your private state.",
    ],
    tags: ["ck scrub", "Eight-Rule Scrubber", ":rwe AES-256-GCM", "WAL Rollback Anchor"],
  },
  {
    id: "how-to-run-models-locally-offline",
    category: "local-runtime",
    question: "How do I run Common Knowledge models locally offline?",
    paragraphs: [
      "Clone the repository and start offline with `PYTHONPATH=python python3 -m ck_core.cli verify proofs/exp2-qwen3-coding-loop/release_record.json` and `PYTHONPATH=python python3 -m ck_core.cli fit qwen3-4b-q4_0 --mode infer-gguf --ctx 4096` to verify signatures and check memory and disk headroom before downloading weights.",
      "Once you have a verified publisher release and real peer or HTTPS web mirror locators, fetch the bundle with `ck-p2p p2p fetch <descriptor.json> --release <release_record.json> --authorized-publisher <publisher_pubkey> --store ./models`, or pin its digest with `--expect-bundle <bundle_merkle_blake3>` instead of `--release` and `--authorized-publisher`. Merge LoRA adapters on CPU with `ck merge` if needed, and with llama.cpp installed and the verified GGUF weights on disk, run `ck serve --model qwen3-4b-q4_0.gguf --ctx 4096` to start a loopback endpoint for local clients such as OpenCode completely offline.",
    ],
    tags: ["ck fit", "ck-p2p", "ck serve", "ggml-org/llama.cpp", "Loopback Offline"],
  },
  {
    id: "what-hardware-do-i-need",
    category: "local-runtime",
    question: "What hardware do I need to run models, contribute compute, or verify a release?",
    paragraphs: [
      "Local inference and documentation-assisted coding with `Qwen3 4B Q4_0` run comfortably on Apple Silicon or a modest `6 GB`+ VRAM consumer GPU (`5.45 GiB` base or `5.58 GiB` with LoRA at `8192` context), while `ck merge` computes bit-reproducible float64 adapter merges on ordinary CPUs.",
      "For LoRA fine-tuning (`ck lora`) and the active experimental WAN pretraining research track (`ck diloco`), everyday `12 GB` to `24 GB` consumer GPUs and unified-memory Apple Silicon workstations can run local experiments as soon as `ck fit` confirms memory headroom. Even a single-GPU verifier can execute full 20-step `ck parity` checks against a 4-slot distributed checkpoint by streaming one logical slot onto GPU at a time while holding inactive slots in host RAM.",
    ],
    tags: ["Consumer GPUs", "Apple Silicon", "CPU Float64 Merge", "4-Slot Single-GPU Verify"],
  },
  {
    id: "how-do-ai-agents-participate",
    category: "local-runtime",
    question: "Do AI agents need a separate protocol?",
    paragraphs: [
      "No. A person and an automated tool use the same kinds of keys, signed records and verification rules. They don’t need to share a private key. An agent can retrieve a signed `documentation_bundle` just as a person can.",
      "Automation grants no extra authority. A publisher needs the appropriate role and a valid, scoped delegation when acting for another signer. Generated examples face the same execution checks and conflict quarantine as human submissions.",
    ],
    tags: ["AI agents", "automation", "documentation_bundle", "shared protocol"],
  },
  {
    id: "what-network-metadata-is-visible",
    category: "discovery-p2p",
    question: "Who can see my IP address and private activity?",
    paragraphs: [
      "BitTorrent peers and Mainline DHT participants can see your IP address. Seeding requires explicit consent with `--ack-ip-exposure`. A lookup can reveal your address even if you never seed.",
      "If that exposure matters, avoid DHT lookups and swarms. Use HTTPS WebSeeds only. The mirror still sees the requesting address. A VPN shifts trust to its provider; Tor can proxy compatible HTTPS traffic, not the UDP DHT. The proposed `--transport https` selector is not a privacy control in the current CLI.",
      "Pubky’s `:rwe` envelope uses `AES-256-GCM` to encrypt `/priv/` contents on your device. The homeserver can still observe request timing and ciphertext sizes. Encryption does not make participation anonymous.",
    ],
    tags: ["privacy", "network metadata", "IP exposure", "Tor", "VPN"],
  },
  {
    id: "what-if-a-signing-key-is-compromised",
    category: "pubky-sovereignty",
    question: "Can I rotate or recover a compromised signing key?",
    paragraphs: [
      "Version 1 has no universal recovery authority. A `PublisherDelegation` limits a delegate to specific roles, records and a validity window. It does not recover a lost key or neutralize a stolen root key.",
      "Stop relying on the compromised signer. Independently verify a clean checkpoint and the new signer before following a signed `ForkRecord`. Neither a sticky `FORKED` decision nor a `hard_violation_locked` pause should clear just because another device reports progress.",
      "Signed rotation records and revocation tombstones are proposed for v1.1. They are not available as v1 recovery mechanisms.",
    ],
    tags: ["key compromise", "rotation", "revocation", "recovery", "KeyRotationRecord"],
  },
  {
    id: "can-i-trust-search-results",
    category: "discovery-p2p",
    question: "Does a search result mean a contribution is verified?",
    paragraphs: [
      "No. Nexus, Scout and Pinakes can suggest records. PKARR helps locate an author’s homeserver. None decides what to trust. The Perspective design uses a typed, declarative query tree (AST) in place of executing generated database queries.",
      "Your node checks strict RFC 8032 Ed25519 signatures, publisher authority, BLAKE3 digests and permissive open-source license rules locally. Remember that Ed25519 signatures prove tamper-evident authorship and artifact integrity, not independent correctness: a signed contribution still has to pass independent execution tests.",
      "Conflict quarantine isolates tasks where reference docs contradict live execution tests, or where an endorsed example fails a verified rerun. More tags or votes cannot clear a quarantined item. Resolution requires a fresh passing run recorded in a new signed `ContributionRecord`.",
    ],
    tags: ["aggregators", "local verification", "conflict quarantine", "Perspective AST"],
    links: [
      { label: "Offline verification guide (docs/VERIFY.md)", href: `${GITHUB_REPO_URL}/blob/main/docs/VERIFY.md` },
      { label: "PKARR on GitHub", href: PKARR_GITHUB_URL },
    ],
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
