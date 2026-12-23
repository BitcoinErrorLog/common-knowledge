// SPDX-License-Identifier: Apache-2.0

export const SITE_DOMAIN = "ck.tools";
export const SITE_URL = "https://ck.tools";
export const GITHUB_REPO_URL = "https://github.com/BitcoinErrorLog/common-knowledge";
export const PUBKY_ORG_URL = "https://pubky.org";

export interface ArchitectureNode {
  id: "datasets" | "training" | "evals" | "swarm" | "local";
  label: string;
  shortLabel: string;
  stage: string;
  summary: string;
  x: number;
  y: number;
}

export const ARCHITECTURE_NODES: ArchitectureNode[] = [
  { id: "datasets", label: "Open Datasets and Curation", shortLabel: "Open Datasets", stage: "Curation and Audits", summary: "Dataset curators assemble and license-audit permissive corpora and reproducible benchmark suites that anyone can inspect, verify, and fork.", x: 260, y: 66 },
  { id: "training", label: "Distributed GPU Training", shortLabel: "Distributed GPUs", stage: "DiLoCo + SparseLoCo", summary: "Compute contributors pool everyday desktop GPUs and Apple Silicon over low-bandwidth links, publishing full resumable training checkpoints.", x: 102, y: 176 },
  { id: "evals", label: "Deterministic Merging and Evals", shortLabel: "Merging and Evals", stage: "Two-Container Eval", summary: "Researchers merge community adapters reproducibly on CPU and verify real capability gains inside isolated two-container evaluation sandboxes.", x: 418, y: 176 },
  { id: "swarm", label: "Peer-to-Peer Distribution", shortLabel: "BitTorrent v2 Swarm", stage: "BEP 52 + HTTPS", summary: "Weights, adapters, datasets, and source trees move across BitTorrent v2 swarms and HTTPS web seeds with piece-level Merkle integrity and zero pickle.", x: 146, y: 300 },
  { id: "local", label: "Private Local Runtime", shortLabel: "Local Execution", stage: "llama.cpp + OpenCode", summary: "Run Apache-2.0 models offline on hardware you own via llama.cpp, OpenCode, and bundled local documentation with zero sign-in or cloud lock-in.", x: 374, y: 300 },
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
    summary: "Inspects only the model header and checks calibrated memory, disk headroom, and backend support on your machine before committing compute.",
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
    title: "Fetch verified open weights over BitTorrent v2 and HTTPS",
    command: "ck p2p fetch https://mirrors.ck.tools/releases/qwen3-4b-open.json --transport auto --seed",
    summary: "Resolves the author-signed release manifest, pulls verified pieces across peer swarms and HTTPS web seeds, and seeds cleanly in place without duplicating files.",
    highlights: ["Per-piece Merkle verification on the wire", "Interchangeable HTTPS web-seed mirrors", "1.0x in-place storage footprint while seeding"],
    outputLines: [
      { text: "Resolving author-signed release manifest and peer swarm...", tone: "muted" },
      { text: "Signature: verified author release (Apache-2.0 core and weights)" },
      { text: "Transport: 9 BitTorrent v2 peers + 2 HTTPS web-seed mirrors active" },
      { text: "Integrity: 100% piece proofs matched | zero pickle artifacts detected" },
      { text: "Ready:     ~/.ck/bundles/qwen3-4b-open (2.48 GiB, opt-in seeding active)", tone: "success" },
    ],
  },
  {
    id: "lora",
    label: "ck lora",
    title: "Train community adapters on everyday GPUs with safe resume",
    command: "ck lora train --base qwen3-4b-q4_0.gguf --data open-knowledge-corpus.jsonl --ctx 4096 --rank 16 --engine auto",
    summary: "Runs native GGUF or QLoRA fine-tuning with strict preflight invariants, full optimizer state persistence, and clean zero-pickle checkpoint exports.",
    highlights: ["Dual-engine support for desktop GPUs and Apple Silicon", "Full optimizer and scheduler resume across interruptions", "Exports verified safetensors and GGUF adapters"],
    outputLines: [
      { text: "Running preflight gates (pure Q4_0 check, context alignment, license scan)...", tone: "muted" },
      { text: "Engine:     gguf-native | flash attention: enabled | rank: 16" },
      { text: "Step 250/500  train_loss=0.842  grad_norm=0.41  checkpoint=saved" },
      { text: "Step 500/500  train_loss=0.619  val_loss=0.664  optimizer_state=persisted" },
      { text: "Exported:   open-knowledge-r16.safetensors + open-knowledge-r16.gguf", tone: "success" },
    ],
  },
  {
    id: "merge",
    label: "ck merge",
    title: "Combine collaborative adapters deterministically on CPU",
    command: "ck merge --adapters skills-a.safetensors,skills-b.safetensors --method dare_ties --output-kind adapter --min-energy 0.95",
    summary: "Computes bit-reproducible full-delta adapter merges on CPU so independent researchers verify identical merged weights across machines with strict energy retention.",
    highlights: ["Deterministic CPU merge math across architectures", "Strict minimum retained energy guardrail", "Emits a complete merge provenance manifest"],
    outputLines: [
      { text: "Validating shared base model compatibility across 2 adapters...", tone: "muted" },
      { text: "Method:     dare_ties | precision: deterministic CPU float64" },
      { text: "Layers:     36 transformer blocks merged | min layer energy: 97.4%" },
      { text: "Manifest:   merge_manifest.json written (Apache-2.0)" },
      { text: "Output:     open-knowledge-merged.safetensors + open-knowledge-merged.gguf", tone: "success" },
    ],
  },
  {
    id: "serve",
    label: "ck serve",
    title: "Run open models privately on your own hardware",
    command: "ck serve --model qwen3-4b-q4_0.gguf --lora open-knowledge-merged.gguf --ctx 8192",
    summary: "Launches an offline local /v1/chat/completions HTTP server backed by llama.cpp and compatible with OpenCode, paired with a pinned chat template and bundled offline docs.",
    highlights: ["Private loopback serving with zero outbound calls", "Pinned verified chat template protection", "Bundled offline documentation retrieval included"],
    outputLines: [
      { text: "Loading Qwen3 4B Q4_0 and verified LoRA adapter locally...", tone: "muted" },
      { text: "Runtime:    llama.cpp standalone | pinned Qwen3 verified chat template" },
      { text: "Retrieval:  bundled offline documentation index loaded (open-skills pack)" },
      { text: "Endpoint:   http://127.0.0.1:8787/v1/chat/completions (loopback only)", tone: "accent" },
      { text: "Status:     serving offline with zero account sign-in and zero telemetry", tone: "success" },
    ],
  },
];

export interface PillarItem {
  number: string;
  id: "training" | "provenance" | "distribution" | "serving";
  title: string;
  description: string;
  detail: string;
}

export const PRODUCT_PILLARS: PillarItem[] = [
  { number: "01", id: "training", title: "Collaborative Distributed Training", description: "Pool everyday desktop GPUs and Apple Silicon across ordinary home connections using low-bandwidth DiLoCo and SparseLoCo training. Every checkpoint saves full optimizer state so progress belongs to the commons.", detail: "Resume any run cleanly across independent contributors and hardware." },
  { number: "02", id: "provenance", title: "Reproducible Merging and Benchmarks", description: "Combine community LoRA adapters deterministically on CPU and prove capability gains inside isolated two-container evaluation sandboxes. Real improvements win on verifiable benchmarks instead of closed hype.", detail: "Every dataset, merge, and benchmark result is inspectable and forkable." },
  { number: "03", id: "distribution", title: "Unstoppable Peer-to-Peer Distribution", description: "Move open weights, adapters, token shards, and training source trees across BitTorrent v2 swarms paired with interchangeable HTTPS web seeds. Strict zero-pickle validation protects every machine.", detail: "16 KiB Merkle verification across safetensors, GGUF, and open datasets." },
  { number: "04", id: "serving", title: "Local-First Sovereign Execution", description: "Run Apache-2.0 models offline on hardware you control via llama.cpp, OpenCode, and bundled local documentation retrieval over private loopback. Keep prompts, code, and weights strictly yours.", detail: "Zero closed APIs, zero rent-seeking tokens, and zero cloud lock-in." },
];

export interface SubstratePrimitive {
  layer: string;
  tech: string;
  summary: string;
}

export const SUBSTRATE_PRIMITIVES: SubstratePrimitive[] = [
  { layer: "Signed Provenance", tech: "Pubky + Ed25519 + Mainline DHT", summary: "Self-sovereign Ed25519 keys publish author-signed dataset, checkpoint, evaluation, and release manifests on open Pubky homeservers, discovered over the shared BitTorrent Mainline DHT." },
  { layer: "Bulk Artifact Swarms", tech: "BEP 52 BitTorrent v2 + HTTPS", summary: "Multi-file content-addressed peer swarms with per-file Merkle proofs paired with interchangeable HTTPS web-seed mirrors and 1.0x in-place seeding." },
  { layer: "Safe Tensor Formats", tech: "Zero-Pickle safetensors + GGUF", summary: "Strict structural validation across safetensors, GGUF, and token shards eliminates Python pickle code execution across untrusted peer artifacts." },
  { layer: "Distributed Optimization", tech: "DiLoCo + SparseLoCo", summary: "Low-bandwidth gradient synchronization and deterministic CPU full-delta merging let everyday consumer GPUs contribute without data-center interconnects." },
  { layer: "Deterministic Benchmarks", tech: "Two-Container Eval Sandbox", summary: "Rootless two-container evaluation isolates untrusted candidate code from deterministic verification oracles with zero external network egress." },
  { layer: "Offline Local Runtime", tech: "llama.cpp + OpenCode", summary: "Standalone open runtimes serve verified weights and bundled offline documentation over private loopback with zero account sign-in." },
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
  { id: "discovery", name: "Manifest Discovery", normalState: "Signed Homeservers + DHT", normalDetail: "Clients follow author-signed project records, evaluations, and release manifests across open Pubky homeservers and the shared Mainline DHT.", exitState: "Direct Peer and Mirror Crawl", exitDetail: "With the original coordinator and default relays offline, outside machines resolve signed manifests directly from independent homeservers and cached peers." },
  { id: "weights", name: "Weights and Datasets", normalState: "BEP 52 Swarm + HTTPS Seeds", normalDetail: "Open weights, adapters, and token shards download across volunteer seeders and HTTPS mirrors with piece-level Merkle verification.", exitState: "Community Swarm Active", exitDetail: "Independent BitTorrent v2 seeders and community HTTPS mirrors keep serving verified checkpoints, datasets, and source trees with zero interruption." },
  { id: "training", name: "Collaborative Training", normalState: "Resumable Checkpoint Cadence", normalDetail: "Contributors publish full checkpoints bundling weights, optimizer states, data cursors, and unpacked source trees on a predictable schedule.", exitState: "Auto-Pause and Permissionless Fork", exitDetail: "Volunteer nodes auto-pause when deadlines lapse, switch to a community-verified fork, and resume distributed training cleanly from the last clean checkpoint." },
  { id: "inference", name: "Local Execution", normalState: "Offline llama.cpp + OpenCode", normalDetail: "Local machines serve Apache-2.0 weights and bundled documentation over private loopback with zero telemetry.", exitState: "100% Unchanged Offline Operation", exitDetail: "Standalone local runtimes keep answering prompts and running coding workflows completely offline with zero external network traffic." },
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
    guarantees: ["Clean-room Apache-2.0 source across the entire core repository", "Zero vendored non-Apache code inside core packages", "Permissive commercial, personal, and research freedom with zero royalties"],
  },
  {
    ring: "Ring 2",
    title: "Permissive Dependencies and Open Datasets",
    badge: "100% Permissive Open",
    summary: "Every direct and transitive dependency and training dataset passes an automated permissive SPDX gate backed by lockfiles and CycloneDX software bills of materials.",
    guarantees: ["Zero copyleft, weak-copyleft, or Business Source dependencies", "Zero non-commercial or share-alike dataset traps", "Zero native tokens, token-gating, or proof-of-compute mining loops"],
  },
  {
    ring: "Ring 3",
    title: "Optional Hardware Acceleration Plugins",
    badge: "Isolated Out-of-Tree",
    summary: "Default installs and Credible-Exit bundles stay purely open across CPU, Apple Metal, Vulkan, and open runtimes, keeping optional vendor GPU drivers strictly out-of-tree.",
    guarantees: ["Zero proprietary GPU wheels inside default lockfiles or containers", "Optional host vendor bridges load cleanly as separate runtime plugins", "Full Credible-Exit reproduction on standard open hardware stacks"],
  },
];
