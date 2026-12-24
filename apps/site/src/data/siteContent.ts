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
  id: "fit" | "p2p" | "lora" | "merge" | "serve";
  label: string;
  title: string;
  command: string;
  summary: string;
  outputLines: { text: string; tone?: "muted" | "accent" | "success" }[];
}

export const CLI_COMMANDS: CliCommandSpec[] = [
  {
    id: "fit",
    label: "ck fit",
    title: "Check your hardware",
    command: "ck fit qwen3-4b-q4_0 --mode infer-gguf --ctx 4096",
    summary: "Start with a model profile. Check memory and disk requirements before downloading weights. A calibrated device profile gives the most reliable estimate.",
    outputLines: [
      { text: "Model:      Qwen3 4B / Q4_0" },
      { text: "Mode:       GGUF inference" },
      { text: "Context:    4,096 tokens" },
      { text: "Memory:     16 GiB available" },
      { text: "Result:     Fits this device", tone: "success" },
    ],
  },
  {
    id: "p2p",
    label: "ck-p2p",
    title: "Fetch a verified bundle",
    command: "ck-p2p p2p fetch bundle.json --store ./models",
    summary: "Use the Rust binary with a trusted local bundle descriptor. The fetcher checks the downloaded files against the descriptor. Seeding is a separate opt-in.",
    outputLines: [
      { text: "Descriptor: bundle.json" },
      { text: "Source:     HTTPS web seed" },
      { text: "Integrity:  SHA-256 Merkle tree" },
      { text: "Result:     Bundle verified", tone: "success" },
    ],
  },
  {
    id: "lora",
    label: "ck lora",
    title: "Plan an adapter",
    command: "ck lora train --engine gguf-native --base qwen3-4b-q4_0.gguf --ctx 4096 --rank 16 --plan-only",
    summary: "LoRA tunes a small set of parameters instead of retraining the entire model. Check the proposed configuration against your local GGUF base before allocating compute.",
    outputLines: [
      { text: "Engine:     gguf-native" },
      { text: "LoRA rank:  16" },
      { text: "Context:    4,096 tokens" },
      { text: "Result:     Plan only, no training started", tone: "success" },
    ],
  },
  {
    id: "merge",
    label: "ck merge",
    title: "Combine two adapters",
    command: "ck merge --adapters skills-a.safetensors,skills-b.safetensors --method dare_ties --output-kind adapter --min-energy 0.95 --out merged.safetensors",
    summary: "Merge adapters trained against the same base on CPU. The energy threshold rejects a result if compression discards too much of a layer’s update.",
    outputLines: [
      { text: "Inputs:     2 adapters" },
      { text: "Method:     dare_ties" },
      { text: "Minimum:    95% retained energy" },
      { text: "Output:     merged.safetensors", tone: "success" },
    ],
  },
  {
    id: "serve",
    label: "ck serve",
    title: "Run the model offline",
    command: "ck serve --model qwen3-4b-q4_0.gguf --ctx 8192",
    summary: "Use a verified local model and llama.cpp’s llama-server. Point a compatible client such as OpenCode at the loopback endpoint. You can work without a cloud account.",
    outputLines: [
      { text: "Runtime:    llama.cpp" },
      { text: "Context:    8,192 tokens" },
      { text: "Endpoint:   http://localhost:8787/v1/chat/completions", tone: "accent" },
      { text: "Access:     Local machine only", tone: "success" },
    ],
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
    metricLabel: "SparseLoCo wire compression",
    title: "Cross-continent run on traffic-shaped cloud GPUs",
    summary:
      "A 750-step 150M-parameter protocol run across traffic-shaped cloud GPUs (2 unthrottled + 2 shaped with Linux tc simulating asymmetrical home uplinks) compressed updates from 298.1 MB to 10.9 MB per slot. After restoring dense-warmup outer Nesterov momentum and coordinate-wise non-zero sparse averaging, sealed perplexity dropped from 55.3 to 32.0 vs 22.6 single-GPU AdamW control (+144.7% down to +41.6%); six outer rounds across four 131k-token replicas still trail 750 synchronous 524k-token AdamW steps.",
    facts: ["32.0 vs 22.6 ppl (down from 55.3)", "2 unthrottled + 2 shaped GPUs", "5.58 GiB consumer VRAM"],
    linkLabel: "Read Experiment 1 report",
    href: `${GITHUB_REPO_URL}/blob/main/docs/proofs/experiment-1-150m-wan.md`,
  },
  {
    id: "churn-and-parity",
    category: "Fault tolerance & parity",
    metric: "0.0",
    metricLabel: "Step-1 replay delta",
    title: "Mid-round node-kill survival and replay parity",
    summary:
      "When a traffic-shaped worker was killed mid-round at step 560, surviving peers reassigned the remaining 65 steps at exact 524,288 tokens/step and welcomed a cold-cache rejoin at step 625. In the post-fix 20-step 4-slot replay, 10/11 automated parity checks passed (0.0 step-1 replay delta, 8.35 GB BitTorrent v2 and HTTPS Range mirror verification, and 3/3 tampered negative controls rejected), while reproduction_attestation.json records hard_fail solely on the 0.05 running-EMA spike cap (+0.0727 at step 765 on real Common Pile shards while overall loss fell from 3.4585 to 3.4379).",
    facts: ["10/11 parity gates (EMA cap at 765)", "5.40e-6 20-step mean delta", "8.35 GB BEP 52 & BEP 19 checked"],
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
      "Across 320 paired coding tasks (60 dev, 260 sealed holdouts) in a two-container isolated verifier suite, the Qwen3 4B adapter cleared accuracy (+20.5 pp) and non-regression floors but incurred +21.64% decode overhead, so the gate shipped a signed offline BM25 docs bundle instead.",
    facts: ["+20.5 pp accuracy lift", "15% latency cap enforced", "1,182-chunk BM25 pack"],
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
      "Under kernel nftables severance with zero upstream bytes, independent hosts recovered 10.05 GB over BitTorrent v2 and HTTPS mirrors, checked 20-step checkpoint parity, crawled a fork and reproduced air-gapped Qwen3 4B evaluation (10/20 vs 9/20 published).",
    facts: ["7/7 gate receipts offline in git", "19/20 task-level match", "24/24 signed verifier receipts"],
    linkLabel: "Read Track C report",
    href: `${GITHUB_REPO_URL}/blob/main/docs/proofs/track-c-credible-exit.md`,
  },
];
