// SPDX-License-Identifier: Apache-2.0
import { StrictMode } from "react";
import { renderToString } from "react-dom/server";
import { App } from "./App";
import { buildFaqJsonLd, FAQ_ITEMS, FAQ_PAGE_META } from "./data/faqContent";
import { ADVANCED_WORKFLOWS, CLI_COMMANDS, GITHUB_PROOFS_URL, GITHUB_REPO_URL, GITHUB_VERIFY_URL, SITE_URL, SUBSTRATE_PRIMITIVES, THREE_RINGS, VERIFIED_PROOFS } from "./data/siteContent";

export function fullReference(): string {
  return [
    "# Common Knowledge (ck.tools): Full Reference",
    `Site: ${SITE_URL}/\nTechnical FAQ: ${SITE_URL}/faq\nSigned Benchmarks: ${GITHUB_PROOFS_URL}\nOffline Verification: ${GITHUB_VERIFY_URL}\nSource: ${GITHUB_REPO_URL}`,
    "Common Knowledge is a distributed network for building, verifying, evaluating and sharing open-source AI models, merged adapters, datasets and sealed benchmarks without a token. First-party code and trained weights use Apache-2.0. Distributed WAN pretraining (ck diloco) is maintained as an active experimental research track.",
    "## Fresh-clone quickstart",
    ...CLI_COMMANDS.map(({ title, command, summary }) => `### ${title}\n\n\`${command}\`\n\n${summary}`),
    "## Local release workflows (merge, serve, and publish mirrors)",
    ...ADVANCED_WORKFLOWS.map(({ title, command, summary }) => `### ${title}\n\n\`${command}\`\n\n${summary}`),
    "## Network architecture",
    ...SUBSTRATE_PRIMITIVES.map(([title, tech, summary]) => `### ${title} (${tech})\n\n${summary}`),
    "## Three-tier permissive open-source boundary",
    ...THREE_RINGS.map(([title, summary], i) => `### ${i + 1}. ${title}\n\n${summary}`),
    "## Signed benchmarks",
    "Ed25519 signatures and BLAKE3 digests prove tamper-evident authorship and artifact integrity, not independent third-party validation. Independent verification comes from re-checking manifests offline or reproducing a run on your own hardware using docs/VERIFY.md. These signed runs benchmark our verifiable release, sealed two-container evaluation and coordinator-disconnect tools today, alongside our active experimental ck diloco WAN pretraining research track at 150M-parameter scale.",
    ...VERIFIED_PROOFS.map(({ category, metric, metricLabel, title, summary, facts, linkLabel, href }) =>
      `### ${title} (${category}: ${metric} ${metricLabel})\n\n${summary}\n\nKey figures: ${facts.join(", ")}.\n\n[${linkLabel}](${href})`
    ),
    "## Technical FAQ",
    ...FAQ_ITEMS.map(({ id, question, paragraphs, links }) => [
      `### [${question}](${SITE_URL}/faq#${id})`,
      ...paragraphs,
      ...(links ?? []).map(({ label, href }) => `[${label}](${href})`),
    ].join("\n\n")),
  ].join("\n\n") + "\n";
}

export function render(pathname = "/"): string {
  return renderToString(
    <StrictMode>
      <App initialPath={pathname} />
    </StrictMode>
  );
}

export function getFaqHeadMetadata() {
  return {
    title: FAQ_PAGE_META.title,
    description: FAQ_PAGE_META.description,
    ogDescription: FAQ_PAGE_META.ogDescription,
    canonicalUrl: FAQ_PAGE_META.canonicalUrl,
    questionCount: FAQ_ITEMS.length,
    jsonLd: buildFaqJsonLd(),
  };
}
