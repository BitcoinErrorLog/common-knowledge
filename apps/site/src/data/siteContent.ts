// SPDX-License-Identifier: Apache-2.0

export const SITE_URL = "https://ck.tools";
export const GITHUB_REPO_URL = "https://github.com/BitcoinErrorLog/common-knowledge";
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
      { text: "Endpoint:   http://127.0.0.1:8787/v1/chat/completions", tone: "accent" },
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
