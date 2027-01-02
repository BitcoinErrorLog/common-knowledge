// SPDX-License-Identifier: Apache-2.0

export const SITE_URL = "https://ck.tools";
export const GITHUB_REPO_URL = "https://github.com/BitcoinErrorLog/common-knowledge";
export const GITHUB_PROOFS_URL = `${GITHUB_REPO_URL}/tree/main/docs/proofs`;
export const GITHUB_VERIFY_URL = `${GITHUB_REPO_URL}/blob/main/docs/VERIFY.md`;
export const PUBKY_ORG_URL = "https://pubky.org";

export const ARCHITECTURE_NODES = [
  { label: "Open datasets", short: "Data", summary: "Curators check each source, attribution record and permissive license." },
  { label: "Adapters & training", short: "Build", summary: "Merge LoRA adapters on CPU today, alongside our experimental WAN pretraining research track." },
  { label: "Sealed evaluation", short: "Verify", summary: "Two-container benchmarks score candidates on held-out tasks before release." },
  { label: "Peer-to-peer distribution", short: "Share", summary: "Signed bundles travel over BitTorrent v2 and HTTPS web mirrors with identical integrity checks." },
  { label: "Local execution", short: "Run", summary: "Verify manifests offline with zero pickle and serve models on your own machine." },
];

export interface CliCommandSpec {
  id: "clone" | "verify" | "suite" | "purity" | "fit";
  label: string;
  title: string;
  command: string;
  summary: string;
  sourcePath: string;
  outputLines: { text: string; tone?: "muted" | "accent" | "success" }[];
}

export interface AdvancedWorkflowSpec {
  id: string;
  label: string;
  title: string;
  command: string;
  summary: string;
}

export const CLI_COMMANDS: CliCommandSpec[] = [
  {
    id: "clone",
    label: "Clone & setup",
    title: "Clone and install lightweight verification tools",
    command:
      'git clone https://github.com/BitcoinErrorLog/common-knowledge.git && cd common-knowledge && python3 -m venv .venv && . .venv/bin/activate && pip install pytest blake3 jsonschema "numpy>=1.26.0,<2.4"',
    summary:
      "Start on a fresh checkout with Python 3.12+. No GPU, PyTorch install, pre-existing weights, token, or cloud account is required for offline verification.",
    sourcePath: "README.md",
    outputLines: [
      { text: "Repository: BitcoinErrorLog/common-knowledge (Apache-2.0)" },
      { text: "Runtime:    Pure Python verification dependencies installed" },
      { text: "Downloads:  Zero external weights or datasets required" },
      { text: "Status:     Ready to verify signed releases offline", tone: "success" },
    ],
  },
  {
    id: "verify",
    label: "ck verify",
    title: "Verify a signed release manifest offline",
    command:
      "PYTHONPATH=python python3 -m ck_core.cli verify proofs/exp2-qwen3-coding-loop/release_record.json",
    summary:
      "Check any committed signed release or checkpoint manifest directly against its strict RFC 8032 Ed25519 signature, canonical storage path, and BLAKE3 digest with zero pickle and zero network access.",
    sourcePath: "python/ck_core/cli.py",
    outputLines: [
      { text: "Target:     Signed Qwen3 4B offline release record" },
      { text: "Signature:  Strict RFC 8032 Ed25519 verified" },
      { text: "Digest:     Canonical JCS BLAKE3 matched offline" },
      { text: "Result:     Exit 0 (tamper-evident authorship verified)", tone: "success" },
    ],
  },
  {
    id: "suite",
    label: "Proof suite",
    title: "Run the offline proof and disconnect-receipt test suite",
    command: "PYTHONPATH=python pytest -q tests/test_published_proof_manifests.py",
    summary:
      "Verify all 10 signed v1 records across Experiment 1 and Experiment 2, both CycloneDX 1.6 SBOMs, all 7/7 coordinator-disconnect receipts, all 24/24 verifier task receipts, and tamper checks.",
    sourcePath: "tests/test_published_proof_manifests.py",
    outputLines: [
      { text: "Manifests:  10 signed v1 records checked against 13 JSON Schemas" },
      { text: "Drill pack: 7/7 gate receipts + 24/24 signed verifier receipts" },
      { text: "Tamper:     Single-bit payload and signature flips fail closed" },
      { text: "Result:     All offline proof checks passed", tone: "success" },
    ],
  },
  {
    id: "purity",
    label: "License gate",
    title: "Audit permissive licenses, zero-pickle, and locator rules",
    command: "PYTHONPATH=python python3 ci/check_purity.py --repo-root . --static-only",
    summary:
      "Enforce the three-tier permissive open-source boundary, block executable pickle checkpoints, and reject RFC 2606 placeholder domains on newly created manifests.",
    sourcePath: "ci/check_purity.py",
    outputLines: [
      { text: "Policy:     Three-tier permissive open-source boundary" },
      { text: "Pickles:    0 banned binary or pickle artifacts" },
      { text: "Locators:   RFC 2606 placeholder domains rejected on new manifests" },
      { text: "Result:     0 violations", tone: "success" },
    ],
  },
  {
    id: "fit",
    label: "ck fit",
    title: "Inspect local hardware fit before downloading weights",
    command: "PYTHONPATH=python python3 -m ck_core.cli fit qwen3-4b-q4_0 --mode infer-gguf --ctx 4096",
    summary:
      "Probe local VRAM, RAM, disk headroom, and device backend before downloading any GGUF model or adapter bundle.",
    sourcePath: "python/ck_runtime/cli.py",
    outputLines: [
      { text: "Model:      Qwen3 4B / Q4_0 (4,096 context, GGUF inference)" },
      { text: "Preflight:  Calibrated VRAM and free-disk checks executed locally" },
      { text: "Format:     Pure declarative GGUF / safetensors (zero pickle)" },
      { text: "Result:     FIT verdict returned offline", tone: "success" },
    ],
  },
];

export const ADVANCED_WORKFLOWS: AdvancedWorkflowSpec[] = [
  {
    id: "ck-merge",
    label: "ck merge",
    title: "Merge LoRA adapters deterministically on CPU",
    command:
      "PYTHONPATH=python python3 -m ck_core.cli merge --adapters ./adapter-a.safetensors,./adapter-b.safetensors --out ./merged.safetensors --method dare_ties",
    summary:
      "Combine verified safetensors adapters in single-threaded float64 with energy-floor guardrails, or fuse weights into a standalone model without touching Python pickle.",
  },
  {
    id: "ck-serve",
    label: "ck serve",
    title: "Serve a verified GGUF model locally offline",
    command:
      "PYTHONPATH=python python3 -m ck_core.cli serve --model ./qwen3-4b-q4_0.gguf --ctx 4096",
    summary:
      "Start a loopback-only llama.cpp server for local clients like OpenCode. Prompts never leave your machine and no account, token, or remote API is required.",
  },
  {
    id: "pubky-publish",
    label: "Publish & mirror",
    title: "Pack BitTorrent v2 bundles with HTTPS web mirrors",
    command:
      "ck-p2p p2p pack ./release-dir --mirror https://<YOUR_HTTPS_MIRROR>/releases/ --out ./release.desc.json --torrent-out ./release.torrent",
    summary:
      "Build the Rust ck-p2p binary to pack verified BitTorrent v2 torrents paired with your real HTTPS web mirror, then publish signed manifests on your Pubky homeserver. Multi-flag GPU parity replay and experimental ck diloco worker commands live in docs/VERIFY.md.",
  },
];

export const PRODUCT_PILLARS = [
  {
    title: "Verify every release offline",
    description: "Models, merged adapters, datasets and retrieval packs carry signed manifests and content digests. Check authorship, permissive licenses and zero-pickle integrity on your own machine with no account or token.",
  },
  {
    title: "Prove scores in sealed sandboxes",
    description: "A score is only useful if someone else can reproduce it. Two-container benchmarks keep candidate code separate from held-out reference answers and fail closed when accuracy or latency gates miss.",
  },
  {
    title: "Survive any host going dark",
    description: "Distribute the same verified bundle across BitTorrent v2 peers and HTTPS web mirrors. If the original publisher or coordinator disappears, anyone can verify surviving files offline and fork under a new key.",
  },
  {
    title: "Own the last mile and open the research",
    description: "Merge adapters deterministically on CPU and serve models locally offline today. Meanwhile, our active experimental ck diloco research track pushes collaborative WAN pretraining forward with open checkpoints and honest ablations.",
  },
];

export const SUBSTRATE_PRIMITIVES = [
  ["Identity & records", "Pubky / Ed25519", "Authors sign release, dataset, evaluation and fork manifests on Pubky homeservers. PKARR locates those homeservers over the Mainline DHT."],
  ["File distribution", "BitTorrent v2 / HTTPS", "BitTorrent v2 Merkle trees verify file integrity in 16 KiB blocks. HTTPS web mirrors serve the same verified ranges when peers are scarce."],
  ["Model formats", "safetensors / GGUF", "Models and adapters travel strictly as declarative data. Static and runtime checks ban executable Python pickle checkpoints."],
  ["Evaluation", "Two-container sandbox", "Candidate code runs in a rootless container isolated from the verifier that holds sealed reference answers."],
  ["Local serving", "llama.cpp / OpenCode", "ck merge fuses adapters deterministically on CPU and ck serve runs a loopback server so prompts never leave your machine."],
  ["WAN pretraining (research)", "ck diloco / SparseLoCo", "Active experimental research track for periodic sparse synchronization across consumer links, with controlled ablations and Byzantine-robust aggregation next on the roadmap."],
];

export const EXIT_SUBSYSTEMS = [
  ["Records", "Follow the coordinator’s signed manifests.", "Check signed copies from independent homeservers or caches."],
  ["Weights", "Mirror checkpoints and releases as work progresses.", "Retrieve the last clean bundle from a surviving peer or HTTPS mirror."],
  ["Forking", "Save weights, optimizer state, data cursor and random state.", "Pause, verify a fork and resume under a new signing key."],
  ["Inference", "Serve the downloaded model over loopback.", "Keep running the local copy, even without a network."],
];

export const THREE_RINGS = [
  ["Core & weights", "First-party code, specifications and trained weights use Apache-2.0. You can study, modify, redistribute and use them commercially under its terms."],
  ["Dependencies & data", "Third-party libraries and datasets retain their permissive licenses. SPDX checks, lockfiles and attribution records keep the inputs auditable."],
  ["Optional acceleration", "Hardware-specific vendor bridges stay outside the core. Default builds and recovery bundles don’t require proprietary GPU plugins."],
];

export interface VerifiedProofCard {
  id: string;
  category: string;
  metric: string;
  metricLabel: string;
  title: string;
  summary: string;
  facts: string[];
  linkLabel: string;
  href: string;
}

export const VERIFIED_PROOFS: VerifiedProofCard[] = [
  {
    id: "wan-pretraining",
    category: "Experimental research: WAN pretraining",
    metric: "32.1%",
    metricLabel: "Lower cumulative update traffic (27.46x per sparse round)",
    title: "150M WAN pretraining research across four 24 GB GPUs",
    summary:
      "On the active experimental ck diloco research track, sparse outer sync across four 24 GB GPUs cut cumulative 6-round update traffic by 32.1% (27.46x per sparse round after the 500-step dense warmup) while reaching 32.0 vs 22.6 single-GPU AdamW control perplexity, with controlled ablations and Byzantine-robust aggregation next on the roadmap.",
    facts: [
      "32.1% lower total traffic (1.21 vs 1.79 GB)",
      "27.46x per sparse round after 500-step warmup",
      "32.0 vs 22.6 ppl (5.58 GiB on 12 GiB GPU)",
    ],
    linkLabel: "Read Experiment 1 report",
    href: `${GITHUB_REPO_URL}/blob/main/docs/proofs/experiment-1-150m-wan.md`,
  },
  {
    id: "churn-and-parity",
    category: "Experimental research: churn & parity",
    metric: "0.0",
    metricLabel: "Step-1 replay delta (8.35 GB checkpoint)",
    title: "Mid-round kill -9 recovery and 20-step checkpoint parity",
    summary:
      "Killing a bandwidth-shaped worker mid-round with kill -9 recovered automatically at exact token counts with a step-625 rejoin, while the follow-up 8.35 GB checkpoint passed 10/11 automated 20-step replay checks (0.0 step-1 delta, with hard_fail recorded solely on a real-corpus step-765 EMA spike cap).",
    facts: [
      "10/11 parity gates (EMA cap at 765)",
      "5.40e-6 20-step mean delta",
      "Step-560 kill -9 recovery & step-625 rejoin",
    ],
    linkLabel: "Inspect signed manifests",
    href: `${GITHUB_REPO_URL}/tree/main/proofs/exp1-150m-wan`,
  },
  {
    id: "fail-closed-eval",
    category: "Sealed two-container benchmark",
    metric: "320",
    metricLabel: "Evaluation tasks (260 sealed)",
    title: "Release gate that blocks slow or overfitted adapters",
    summary:
      "The two-container release gate blocked every candidate LoRA after fresh unseen holdouts failed to replicate, and shipped the signed 1,182-chunk offline BM25 documentation bundle instead (+4.0 to +8.5 pp across 2k to 8k context with zero forgetting).",
    facts: [
      "Unmerged LoRA v1: blocked for 21.64% throughput drop (+27.62% time/token); Q4_0 fusion: 0.00% decode latency overhead",
      "Fused v2: +5.5 pp (p = 0.13, below promotion bar); v3: -6.0 pp unseen holdout, -20.0 pp general coding",
      "Fused cffba0c4... replication: -1.5 pp unseen holdout, -25.0 pp general coding (did not replicate)",
      "Shipped: signed 1,182-chunk offline BM25 pack (+4.0 to +8.5 pp, zero forgetting)",
    ],
    linkLabel: "Read Experiment 2 report",
    href: `${GITHUB_REPO_URL}/blob/main/docs/proofs/experiment-2-qwen3-coding-loop.md`,
  },
  {
    id: "credible-exit-bundles",
    category: "Four-node coordinator-disconnect drill",
    metric: "7/7",
    metricLabel: "Disconnect checks passed",
    title: "Offline fork and recovery across four severed hosts",
    summary:
      "After kernel nftables severed the coordinator with zero upstream bytes, four independent hosts passed 7/7 disconnect checks by recovering 10.05 GB over BitTorrent v2 and HTTPS mirrors, forking under a new key, and reproducing air-gapped Qwen3 4B evaluation with 7/7 signed gate receipts committed in git.",
    facts: [
      "7.75 GB 150M P2P recovery + forward pass",
      "834 KB drill checkpoint for CPU fork (separate GPU harness for 150M)",
      "7/7 gate receipts offline in git",
    ],
    linkLabel: "Read disconnect drill report",
    href: `${GITHUB_REPO_URL}/blob/main/docs/proofs/track-c-credible-exit.md`,
  },
];
