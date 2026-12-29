// SPDX-License-Identifier: Apache-2.0

export const SITE_URL = "https://ck.tools";
export const GITHUB_REPO_URL = "https://github.com/BitcoinErrorLog/common-knowledge";
export const GITHUB_PROOFS_URL = `${GITHUB_REPO_URL}/tree/main/docs/proofs`;
export const GITHUB_VERIFY_URL = `${GITHUB_REPO_URL}/blob/main/docs/VERIFY.md`;
export const PUBKY_ORG_URL = "https://pubky.org";

export const ARCHITECTURE_NODES = [
  { label: "Open datasets", short: "Data", summary: "Curators check each source and its license." },
  { label: "Distributed training", short: "Train", summary: "Workers train locally and exchange updates." },
  { label: "Independent evaluation", short: "Verify", summary: "Verifiers test adapters on held-out tasks." },
  { label: "Peer-to-peer distribution", short: "Share", summary: "Peers and mirrors share verifiable model files." },
  { label: "Local execution", short: "Run", summary: "Run the model offline on your own machine." },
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
      'git clone https://github.com/BitcoinErrorLog/common-knowledge.git && cd common-knowledge && python3 -m venv .venv && . .venv/bin/activate && pip install pytest blake3 cryptography jsonschema "numpy>=1.26.0,<2.4" ijson',
    summary:
      "Start on a fresh checkout with Python 3.12+. No GPU, PyTorch install, pre-existing weights, or cloud account is required for offline verification.",
    sourcePath: "README.md",
    outputLines: [
      { text: "Repository: BitcoinErrorLog/common-knowledge (Apache-2.0)" },
      { text: "Runtime:    Pure Python verification dependencies installed" },
      { text: "Downloads:  Zero external weights or datasets required" },
      { text: "Status:     Ready to verify signed proofs offline", tone: "success" },
    ],
  },
  {
    id: "verify",
    label: "ck verify",
    title: "Verify a signed proof manifest offline",
    command:
      "PYTHONPATH=python python3 -m ck_core.cli verify proofs/exp1-150m-wan/checkpoint_manifest.json",
    summary:
      "Check any committed signed manifest directly against its strict RFC 8032 Ed25519 signature, canonical storage path, and BLAKE3 digest with zero network access.",
    sourcePath: "python/ck_core/cli.py",
    outputLines: [
      { text: "Target:     Experiment 1 post-fix checkpoint manifest" },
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
      "Verify all 10 signed v1 records across Experiment 1 and Experiment 2, both CycloneDX 1.6 SBOMs, all 7/7 disconnect-drill receipts, all 24/24 verifier task receipts, and tamper checks.",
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
      "Enforce the three-ring permissive SPDX allowlist, block executable pickle checkpoints, and reject RFC 2606 placeholder domains on newly created manifests.",
    sourcePath: "ci/check_purity.py",
    outputLines: [
      { text: "Policy:     Three-ring permissive SPDX boundary" },
      { text: "Pickles:    0 banned binary or pickle artifacts" },
      { text: "Locators:   RFC 2606 placeholder domains rejected on new manifests" },
      { text: "Result:     0 violations", tone: "success" },
    ],
  },
  {
    id: "fit",
    label: "ck fit",
    title: "Inspect hardware fit and 150M SparseLoCo wire geometry",
    command: "PYTHONPATH=python python3 -m ck_core.cli fit qwen3-4b-q4_0 --mode infer-gguf --ctx 4096",
    summary:
      "Probe local memory, disk headroom, and device backend before downloading any weights. Pair with python3 -m ck_core.cli diloco arch-info to inspect the 150M SparseLoCo wire layout.",
    sourcePath: "python/ck_runtime/cli.py",
    outputLines: [
      { text: "Model:      Qwen3 4B / Q4_0 (4,096 context, GGUF inference)" },
      { text: "Preflight:  Calibrated VRAM and free-disk checks executed locally" },
      { text: "Wire info:  Run ck_core.cli diloco arch-info for 150M tensor specs" },
      { text: "Result:     FIT verdict returned offline", tone: "success" },
    ],
  },
];

export const ADVANCED_WORKFLOWS: AdvancedWorkflowSpec[] = [
  {
    id: "gpu-parity",
    label: "GPU parity replay",
    title: "Verify a checkpoint bundle and sign a ReproductionAttestation",
    command:
      "PYTHONPATH=python python3 -m ck_core.cli parity verify --checkpoint-dir ./step-750-checkpoint --manifest proofs/exp1-150m-wan/checkpoint_manifest.json --reference-trace proofs/exp1-150m-wan/parity_reference_trace_751_770.json --shard ./pool1.tok16 --probe-shard ./pool2.tok16 --bt-peer <BT_SEEDER_HOST:51413> --https-mirror-url <HTTPS_MIRROR_URL> --min-transfer-mbps 10.0 --steps 20",
    summary:
      "Requires downloaded checkpoint weights, .tok16 shards, and live BEP 52 + HTTPS Range locators. Uses a size-aware residential transfer deadline (~6,694 s at 10 Mbps for 8.35 GB, configurable via --min-transfer-mbps or --transfer-timeout-sec).",
  },
  {
    id: "diloco-worker",
    label: "Multi-GPU training",
    title: "Join an open ck diloco worker slot",
    command:
      "PYTHONPATH=python python3 -m ck_core.cli diloco worker --slot-index 0 --worker-seed-file ./worker.seed --coordinator-url <COORDINATOR_HTTPS_URL> --coordinator-pubkey <COORDINATOR_Z32_PUBKEY> --pinned-cert-sha256 <TLS_CERT_SHA256> --shard ./pool1.tok16 --use-torch --rounds 6",
    summary:
      "Requires PyTorch with CUDA or Apple Silicon, .tok16 shards, and a coordinator endpoint with pinned TLS certificate hash. Workers verify every outer model and canary reveal before applying updates.",
  },
  {
    id: "pubky-publish",
    label: "P2P & Pubky publishing",
    title: "Pack verified bundles and publish signed records on a Pubky homeserver",
    command:
      "ck-p2p p2p pack ./bundle-dir --mirror https://<YOUR_HTTPS_MIRROR>/bundles/ --out ./bundle.desc.json --torrent-out ./bundle.torrent",
    summary:
      "Build the Rust ck-p2p binary to pack BEP 52 torrents with your real HTTPS mirror (RFC 2606 placeholders rejected by default), then publish signed manifests and attestations to your Pubky homeserver.",
  },
];

export const PRODUCT_PILLARS = [
  {
    title: "Share the training",
    description: "A contributor with a single GPU can work on part of a larger run. Workers train locally between updates, so they don’t need a data center interconnect.",
  },
  {
    title: "Make results repeatable",
    description: "A score is only useful if someone else can check it. Publish the inputs, merge settings and evaluation method alongside the result.",
  },
  {
    title: "Keep the work portable",
    description: "Copy a model from a peer or a mirror. The same integrity checks apply to both, so moving the files doesn’t mean trusting a new host.",
  },
  {
    title: "Own the last mile",
    description: "Run a model without an account, a token or a subscription. Keep your prompts on your machine and adapt the weights to your own work.",
  },
];

export const SUBSTRATE_PRIMITIVES = [
  ["Identity & records", "Pubky / Ed25519", "Authors sign records and store them on Pubky homeservers. PKARR locates those homeservers over the Mainline DHT."],
  ["File distribution", "BitTorrent v2 / HTTPS", "BEP 52 defines file integrity. BEP 19 web seeds provide an alternate source when peers are scarce."],
  ["Model formats", "safetensors / GGUF", "Models travel as data. The format rules exclude executable Python pickle checkpoints."],
  ["Training", "DiLoCo / SparseLoCo", "Workers synchronize periodically. Sparse updates reduce how much crosses each contributor’s connection."],
  ["Evaluation", "Two-container sandbox", "Candidate code runs separately from the verifier that holds the reference answers."],
  ["Inference", "llama.cpp / OpenCode", "A loopback server makes the model available to local clients without sending prompts to a remote API."],
];

export const EXIT_SUBSYSTEMS = [
  ["Records", "Follow the coordinator’s signed manifests.", "Check signed copies from independent homeservers or caches."],
  ["Weights", "Mirror checkpoints as training progresses.", "Retrieve the last clean bundle from a surviving peer or mirror."],
  ["Training", "Save the optimizer, data position and random state.", "Pause, verify a fork and resume under a new coordinator."],
  ["Inference", "Serve the downloaded model over loopback.", "Keep running the local copy, even without a network."],
];

export const THREE_RINGS = [
  ["Core & weights", "First-party code, specifications and trained weights use Apache-2.0. You can study, modify, redistribute and use them commercially under its terms."],
  ["Dependencies & data", "Third-party libraries and datasets retain their licenses. SPDX checks, lockfiles and attribution records keep the inputs auditable."],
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
    category: "Distributed pretraining",
    metric: "27.46x",
    metricLabel: "Per sparse round (32.1% total over 6 rounds)",
    title: "Cross-continent run on four 24 GB cloud GPUs",
    summary:
      "In the post-fix 750-step 150M-parameter rerun across four 24 GB traffic-shaped cloud GPUs (2 unthrottled + 2 Linux tc-shaped at 17.8 to 19.1 Mbps, no forced mid-run worker departure), SparseLoCo compressed updates from 298.1 MB to 10.86 MB per slot per sparse round (rounds 5 and 6 after 4 dense warmup rounds), cutting cumulative 6-round update payload from 1.79 GB to 1.21 GB (32.1% less total update payload). Restoring dense-warmup outer Nesterov momentum and coordinate-wise non-zero sparse averaging lowered sealed perplexity to 32.0 vs 22.6 single-GPU AdamW control (down from 55.3 in the earlier Stage 2 run, which separately verified 5.58 GiB peak VRAM on a 12 GiB consumer GPU).",
    facts: ["32.0 vs 22.6 ppl (post-fix 24 GB rerun)", "1.21 GB vs 1.79 GB (32.1% less over 6 rounds)", "Stage 2 separate: 5.58 GiB on 12 GiB GPU"],
    linkLabel: "Read Experiment 1 report",
    href: `${GITHUB_REPO_URL}/blob/main/docs/proofs/experiment-1-150m-wan.md`,
  },
  {
    id: "churn-and-parity",
    category: "Fault tolerance & parity",
    metric: "0.0",
    metricLabel: "Step-1 replay delta (8.35 GB post-fix rerun)",
    title: "Stage 2 mid-round churn and post-fix replay parity",
    summary:
      "Live mid-round worker departure was verified in the earlier Stage 2 run (7.75 GB checkpoint): when a shaped worker was killed at step 560, surviving peers reassigned the remaining 65 steps at exact 524,288 tokens/step and accepted a cold-cache rejoin at step 625. In the separate post-fix 24 GB cloud rerun (no forced mid-run worker departure, 8.35 GB checkpoint), 10/11 automated 20-step parity checks passed (0.0 step-1 replay delta, 8.35 GB BitTorrent v2 and HTTPS Range mirror verification, and 3/3 tampered negative controls rejected), while reproduction_attestation.json records hard_fail solely on the 0.05 running-EMA spike cap (+0.0727 at step 765 on real Common Pile shards while overall loss fell from 3.4585 to 3.4379).",
    facts: ["10/11 parity gates (EMA cap at 765)", "5.40e-6 20-step mean delta", "Stage 2 separate: step-560 kill & rejoin"],
    linkLabel: "Inspect signed manifests",
    href: `${GITHUB_REPO_URL}/tree/main/proofs/exp1-150m-wan`,
  },
  {
    id: "fail-closed-eval",
    category: "Fail-closed benchmarks",
    metric: "320",
    metricLabel: "Evaluation tasks (260 sealed)",
    title: "Release gate that ships retrieval when adapters miss latency",
    summary:
      "Across 320 paired coding tasks (60 dev, 260 sealed holdouts) in a two-container isolated verifier suite, the Qwen3 4B adapter cleared accuracy (+20.5 pp) and non-regression floors but reduced unmerged decode throughput by 21.64% (125.29 down to 98.18 tok/s), a +27.62% increase in time per token (above the 15% cap), so the fail-closed gate shipped a signed offline BM25 docs bundle instead.",
    facts: ["+20.5 pp accuracy lift", "21.64% throughput drop (+27.62% time/tok)", "1,182-chunk BM25 pack"],
    linkLabel: "Read Experiment 2 report",
    href: `${GITHUB_REPO_URL}/blob/main/docs/proofs/experiment-2-qwen3-coding-loop.md`,
  },
  {
    id: "credible-exit-bundles",
    category: "Credible Exit drill",
    metric: "7/7",
    metricLabel: "Disconnect checks passed",
    title: "Offline fork and recovery across four severed hosts",
    summary:
      "Under kernel nftables severance with zero upstream bytes, independent hosts recovered 10.05 GB over BitTorrent v2 and HTTPS mirrors (including the full 7.75 GB 150M checkpoint, which ran an offline CPU forward pass), ran automated 20-step offline CPU parity and training fork on a separate 834 KB drill checkpoint (the full 150M 20-step continuation ran in a separate GPU harness), crawled the fork and reproduced air-gapped Qwen3 4B evaluation (10/20 vs 9/20 published).",
    facts: ["7.75 GB 150M P2P recovery + forward pass", "834 KB drill checkpoint for CPU fork", "7/7 gate receipts offline in git"],
    linkLabel: "Read Track C report",
    href: `${GITHUB_REPO_URL}/blob/main/docs/proofs/track-c-credible-exit.md`,
  },
];
