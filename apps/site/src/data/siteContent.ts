// SPDX-License-Identifier: Apache-2.0

export const GITHUB_REPO_URL = "https://github.com/BitcoinErrorLog/common-knowledge";
export const PUBKY_ORG_URL = "https://pubky.org";

export interface ArchitectureNode {
  id: "homeservers" | "dht" | "gpus" | "swarm" | "local";
  label: string;
  shortLabel: string;
  network: string;
  summary: string;
  x: number;
  y: number;
}

export const ARCHITECTURE_NODES: ArchitectureNode[] = [
  { id: "homeservers", label: "Open Pubky Homeservers", shortLabel: "Pubky Homeservers", network: "Identity and Discovery", summary: "Authors sign project records, dataset manifests, independent evaluations, and releases directly on open homeservers.", x: 260, y: 66 },
  { id: "dht", label: "Shared Mainline DHT", shortLabel: "Mainline DHT", network: "Identity and Discovery", summary: "Public-key naming and peer discovery share one decentralized Mainline DHT, removing reliance on any single registry.", x: 102, y: 176 },
  { id: "gpus", label: "Consumer GPU Contributors", shortLabel: "Consumer GPUs", network: "Collaborative Training", summary: "Everyday desktop GPUs and Apple Silicon run low-bandwidth distributed training and publish resumable checkpoints.", x: 418, y: 176 },
  { id: "swarm", label: "BitTorrent v2 + HTTPS Mirrors", shortLabel: "BitTorrent v2 Swarm", network: "Bulk Distribution", summary: "Weights, adapters, and token shards verify piece by piece across peer swarms and interchangeable HTTPS web seeds.", x: 146, y: 300 },
  { id: "local", label: "Local ck serve Runtime", shortLabel: "Local ck serve", network: "Private Local Inference", summary: "Runs open models privately on loopback with bundled offline documentation search and zero cloud dependency.", x: 374, y: 300 },
];

export interface CliCommandSpec {
  id: "fit" | "p2p" | "lora" | "merge" | "serve";
  label: string;
  title: string;
  command: string;
  summary: string;
  highlights: string[];
  outputLines: { text: string; tone?: "muted" | "accent" | "success" }[];
}

export const CLI_COMMANDS: CliCommandSpec[] = [
  {
    id: "fit",
    label: "ck fit",
    title: "Preflight hardware before downloading gigabytes",
    command: "ck fit qwen3-4b-q4_0.gguf --mode train-lora-gguf --ctx 4096",
    summary: "Inspects only the model header and compares calibrated memory, disk headroom, and backend support against your local machine before starting a job.",
    highlights: ["Header-only model inspection", "Calibrated per-backend memory budgets", "Fails cleanly before out-of-memory crashes"],
    outputLines: [
      { text: "Probing local compute backend and model header...", tone: "muted" },
      { text: "Hardware: Apple M3 Max (36 GiB unified memory, 218 GiB free disk)" },
      { text: "Target:   Qwen3 4B Q4_0 | mode: train-lora-gguf | context: 4096" },
      { text: "Budget:   11.4 GiB peak memory | 14.2 GiB staging headroom" },
      { text: "Verdict:  FITS (calibrated profile, zero-pickle safetensors and GGUF ready)", tone: "success" },
    ],
  },
  {
    id: "p2p",
    label: "ck p2p",
    title: "Fetch verified weights over BitTorrent v2 and HTTPS",
    command: "ck p2p fetch https://commonknowledge.pubky/releases/qwen3-4b-pubky.json --transport auto --seed",
    summary: "Resolves the author-signed Pubky release, pulls verified pieces across Mainline DHT peers and HTTPS web seeds, and seeds cleanly in place without duplicating files.",
    highlights: ["Per-piece Merkle verification on the wire", "Interchangeable HTTPS web-seed mirrors", "1.0x in-place storage footprint while seeding"],
    outputLines: [
      { text: "Resolving signed Pubky release over Mainline DHT...", tone: "muted" },
      { text: "Signature: verified author release (Apache-2.0 core and weights)" },
      { text: "Transport: 9 BitTorrent v2 peers + 2 HTTPS web-seed mirrors active" },
      { text: "Integrity: 100% piece proofs matched | zero pickle artifacts detected" },
      { text: "Ready:     ~/.ck/bundles/qwen3-4b-pubky (2.48 GiB, opt-in seeding active)", tone: "success" },
    ],
  },
  {
    id: "lora",
    label: "ck lora",
    title: "Fine-tune adapters on consumer GPUs with safe resume",
    command: "ck lora train --base qwen3-4b-q4_0.gguf --data pubky-skills.jsonl --ctx 4096 --rank 16 --engine auto",
    summary: "Runs native GGUF or QLoRA adapter training with strict preflight invariants, full optimizer state persistence, and clean zero-pickle checkpoint exports.",
    highlights: ["Dual-engine support for everyday GPUs and Apple Silicon", "Full optimizer and scheduler resume across interruptions", "Exports clean safetensors and GGUF adapters"],
    outputLines: [
      { text: "Running preflight gates (pure Q4_0 check, context alignment, dataset scan)...", tone: "muted" },
      { text: "Engine:     gguf-native | flash attention: enabled | rank: 16" },
      { text: "Step 250/500  train_loss=0.842  grad_norm=0.41  checkpoint=saved" },
      { text: "Step 500/500  train_loss=0.619  val_loss=0.664  optimizer_state=persisted" },
      { text: "Exported:   pubky-skills-r16.safetensors + pubky-skills-r16.gguf", tone: "success" },
    ],
  },
  {
    id: "merge",
    label: "ck merge",
    title: "Combine community adapters deterministically on CPU",
    command: "ck merge --adapters skills-a.safetensors,skills-b.safetensors --method dare_ties --output-kind adapter --min-energy 0.95",
    summary: "Computes reproducible full-delta adapter merges on CPU so independent contributors reproduce identical merged weights across architectures with strict energy retention.",
    highlights: ["Bit-reproducible CPU merge math across machines", "Strict minimum retained energy guardrail", "Emits a complete merge provenance manifest"],
    outputLines: [
      { text: "Validating shared base model compatibility across 2 adapters...", tone: "muted" },
      { text: "Method:     dare_ties | precision: deterministic CPU float64" },
      { text: "Layers:     36 transformer blocks merged | min layer energy: 97.4%" },
      { text: "Manifest:   merge_manifest.json written (Apache-2.0)" },
      { text: "Output:     pubky-merged.safetensors + pubky-merged.gguf", tone: "success" },
    ],
  },
  {
    id: "serve",
    label: "ck serve",
    title: "Serve open models privately on local loopback",
    command: "ck serve --model qwen3-4b-q4_0.gguf --lora pubky-merged.gguf --ctx 8192",
    summary: "Launches an offline local /v1/chat/completions HTTP server bound strictly to your machine, paired with a pinned chat template and bundled offline documentation search.",
    highlights: ["Private loopback serving with zero outbound calls", "Pinned verified chat template protection", "Bundled offline documentation retrieval included"],
    outputLines: [
      { text: "Loading Qwen3 4B Q4_0 and verified LoRA adapter locally...", tone: "muted" },
      { text: "Template:   pinned Qwen3 verified template (untrusted templates blocked)" },
      { text: "Retrieval:  bundled offline Pubky documentation index loaded (pubky-agent-skills pack)" },
      { text: "Endpoint:   http://127.0.0.1:8787/v1/chat/completions (loopback only)", tone: "accent" },
      { text: "Status:     serving offline with zero account sign-in and zero telemetry", tone: "success" },
    ],
  },
];

export interface PillarItem {
  number: string;
  id: "provenance" | "distribution" | "training" | "serving";
  title: string;
  description: string;
  detail: string;
}

export const PRODUCT_PILLARS: PillarItem[] = [
  { number: "01", id: "provenance", title: "Signed Pubky Provenance", description: "Author-signed records on open Pubky homeservers give every dataset, training contribution, independent evaluation, and model release a verifiable lineage.", detail: "Subjective Web-of-Trust discovery replaces centralized model rankings." },
  { number: "02", id: "distribution", title: "BitTorrent v2 + HTTPS Mirrors", description: "Peer-to-peer artifact swarms over the Mainline DHT pair with interchangeable HTTPS web seeds so large checkpoints stay fast, mirrored, and verifiable.", detail: "Strict zero-pickle validation across safetensors, GGUF, and token shards." },
  { number: "03", id: "training", title: "Collaborative Consumer-GPU Training", description: "Low-bandwidth distributed training and deterministic adapter merging pool everyday desktop GPUs and Apple Silicon across ordinary residential connections.", detail: "Every checkpoint bundles optimizer state, configs, and source files for clean resume." },
  { number: "04", id: "serving", title: "Local-First Private Serving", description: "Run verified open models on local loopback paired with bundled offline documentation retrieval. Keep prompts, code, and weights strictly on hardware you control.", detail: "Zero cloud lock-in, zero sign-in walls, and zero outbound network calls." },
];

export type ExitMode = "normal" | "credible-exit";

export interface ExitSubsystemStatus {
  id: string;
  name: string;
  normalState: string;
  normalDetail: string;
  exitState: string;
  exitDetail: string;
}

export const EXIT_SUBSYSTEMS: ExitSubsystemStatus[] = [
  { id: "discovery", name: "Discovery and Lineage", normalState: "Synced via Open Homeservers", normalDetail: "Clients follow author-signed project records, evaluations, and release manifests across open Pubky homeservers and optional community indexers.", exitState: "Resolved via Direct Peer Crawl", exitDetail: "With Synonym relays and indexers offline, clients resolve the latest signed manifests directly from community homeservers and cached Mainline DHT peers." },
  { id: "weights", name: "Peer-to-Peer Weights", normalState: "BitTorrent v2 + HTTPS Seeds", normalDetail: "Releases download at full speed across volunteer seeders and mirrored HTTPS web seeds with piece-level verification.", exitState: "Swarm and Independent Mirrors Active", exitDetail: "Community seeders and independent HTTPS mirrors continue serving verified checkpoints, token shards, and evaluation suites without interruption." },
  { id: "training", name: "Training Continuity", normalState: "Steady Checkpoint Cadence", normalDetail: "Contributors publish verified checkpoints containing weights, optimizer states, data cursors, and source trees on a predictable schedule.", exitState: "Auto-Pause and Sovereign Fork", exitDetail: "Volunteer clients detect the missing coordinator, pause automatic spend, switch to a community fork, and resume training cleanly from the last verified anchor." },
  { id: "inference", name: "Local Inference", normalState: "Private Loopback Runtime", normalDetail: "Local machines serve models and bundled documentation over private loopback with zero telemetry.", exitState: "100% Unchanged Offline Operation", exitDetail: "Standalone open runtimes keep answering prompts and searching local documentation with zero external network traffic and zero sign-in." },
];

export interface LicenseRing {
  ring: string;
  title: string;
  badge: string;
  summary: string;
  guarantees: string[];
}

export const THREE_RINGS: LicenseRing[] = [
  {
    ring: "Ring 1",
    title: "Common Knowledge Core and Weights",
    badge: "100% Apache-2.0",
    summary: "Every line of first-party Common Knowledge code, specification, schema, ck CLI command, trained model weight, and LoRA adapter ships under Apache-2.0.",
    guarantees: ["Clean-room Apache-2.0 source across the entire core repository", "Zero vendored non-Apache code inside core packages", "Permissive commercial and research use without royalty traps"],
  },
  {
    ring: "Ring 2",
    title: "Permissive Dependencies and Open Datasets",
    badge: "100% Permissive Open",
    summary: "Every direct and transitive dependency and training dataset passes an automated permissive SPDX gate backed by lockfiles and software bills of materials.",
    guarantees: ["Zero copyleft, weak-copyleft, or Business Source dependencies", "Zero non-commercial or share-alike dataset traps", "Zero native tokens, mining loops, or token-gated participation"],
  },
  {
    ring: "Ring 3",
    title: "Optional Hardware Acceleration Plugins",
    badge: "Isolated Out-of-Tree",
    summary: "Default installs and Credible-Exit bundles stay purely open across CPU, Apple Metal, Vulkan, and open runtimes, keeping optional vendor GPU drivers strictly out-of-tree.",
    guarantees: ["Zero proprietary GPU wheels inside default lockfiles or containers", "Optional host vendor bridges load cleanly as separate runtime plugins", "Full Credible-Exit reproduction on standard open hardware stacks"],
  },
];
