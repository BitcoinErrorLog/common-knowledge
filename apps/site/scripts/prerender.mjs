// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const SITE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DIST_DIR = path.join(SITE_ROOT, "dist");
const DIST_INDEX = path.join(DIST_DIR, "index.html");
const DIST_FAQ_DIR = path.join(DIST_DIR, "faq");
const DIST_FAQ_INDEX = path.join(DIST_FAQ_DIR, "index.html");
const SSR_DIR = path.join(SITE_ROOT, ".ssr-tmp");

function escapeHtmlAttr(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function replaceExactlyOnce(html, pattern, replacement, label) {
  const matches = html.match(new RegExp(pattern.source, pattern.flags.includes("g") ? pattern.flags : `${pattern.flags}g`));
  if (!matches || matches.length !== 1) {
    throw new Error(`Expected exactly 1 match for ${label}, found ${matches ? matches.length : 0}`);
  }
  return html.replace(pattern, () => replacement);
}

function assertCleanRenderedText(content, label, isHtml = false) {
  const checked = isHtml
    ? content.replace(/<!--[\s\S]*?-->/g, "").replace(/<[^>]+>/g, " ")
    : content;
  if (/[\u2014\u2013\u2192]/.test(checked) || checked.includes("->") || checked.includes("=>")) {
    throw new Error(`Disallowed dash or arrow sequence detected in ${label}`);
  }
}

function buildFaqHtml(template, renderedFaq, meta) {
  const titleEsc = escapeHtmlAttr(meta.title);
  const descEsc = escapeHtmlAttr(meta.description);
  const ogDescEsc = escapeHtmlAttr(meta.ogDescription);
  const canonicalEsc = escapeHtmlAttr(meta.canonicalUrl);
  const jsonLdString = JSON.stringify(meta.jsonLd, null, 2).replaceAll("</script", "<\\/script");

  assertCleanRenderedText(jsonLdString, "FAQ JSON-LD", false);
  assertCleanRenderedText(renderedFaq, "prerendered FAQ body", true);

  let html = template;
  html = replaceExactlyOnce(html, /<title>[\s\S]*?<\/title>/, `<title>${titleEsc}</title>`, "title");
  html = replaceExactlyOnce(
    html,
    /<meta\s+name="description"\s+content="[\s\S]*?"\s*\/>/,
    `<meta name="description" content="${descEsc}" />`,
    "meta description"
  );
  html = replaceExactlyOnce(
    html,
    /<link\s+rel="canonical"\s+href="[^"]*"\s*\/>/,
    `<link rel="canonical" href="${canonicalEsc}" />`,
    "canonical link"
  );
  html = replaceExactlyOnce(
    html,
    /<meta\s+property="og:url"\s+content="[^"]*"\s*\/>/,
    `<meta property="og:url" content="${canonicalEsc}" />`,
    "og:url"
  );
  html = replaceExactlyOnce(
    html,
    /<meta\s+property="og:title"\s+content="[^"]*"\s*\/>/,
    `<meta property="og:title" content="${titleEsc}" />`,
    "og:title"
  );
  html = replaceExactlyOnce(
    html,
    /<meta\s+property="og:description"\s+content="[\s\S]*?"\s*\/>/,
    `<meta property="og:description" content="${ogDescEsc}" />`,
    "og:description"
  );
  html = replaceExactlyOnce(
    html,
    /<meta\s+name="twitter:title"\s+content="[^"]*"\s*\/>/,
    `<meta name="twitter:title" content="${titleEsc}" />`,
    "twitter:title"
  );
  html = replaceExactlyOnce(
    html,
    /<meta\s+name="twitter:description"\s+content="[\s\S]*?"\s*\/>/,
    `<meta name="twitter:description" content="${descEsc}" />`,
    "twitter:description"
  );
  html = replaceExactlyOnce(
    html,
    /<script type="application\/ld\+json">[\s\S]*?<\/script>/,
    `<script type="application/ld+json">\n${jsonLdString}\n    </script>`,
    "JSON-LD script"
  );

  const placeholder = '<div id="root"></div>';
  if (!html.includes(placeholder)) {
    throw new Error(`Expected ${placeholder} placeholder in FAQ HTML template`);
  }
  return html.replace(placeholder, () => `<div id="root">${renderedFaq}</div>`);
}

async function main() {
  try {
    if (!fs.existsSync(DIST_INDEX)) {
      throw new Error(`Missing built index.html at ${DIST_INDEX}`);
    }
    const candidates = ["entry-server.js", "entry-server.mjs", "entry-server.cjs"].map((f) => path.join(SSR_DIR, f));
    const entryPath = candidates.find((p) => fs.existsSync(p));
    if (!entryPath) {
      throw new Error(`Missing SSR bundle in ${SSR_DIR}`);
    }

    const mod = await import(pathToFileURL(entryPath).href);
    if (typeof mod.render !== "function" || typeof mod.getFaqHeadMetadata !== "function") {
      throw new Error("SSR entry must export render(pathname) and getFaqHeadMetadata()");
    }

    const template = fs.readFileSync(DIST_INDEX, "utf8");
    const placeholder = '<div id="root"></div>';
    if (!template.includes(placeholder)) {
      throw new Error(`Expected ${placeholder} placeholder in dist/index.html`);
    }

    const renderedHome = mod.render("/");
    for (const marker of ["<header", "<main", "<h1", "<footer", "Open-source AI,", "Knowledge should be free."]) {
      if (!renderedHome.includes(marker)) {
        throw new Error(`Prerendered home HTML missing expected semantic landmark ${marker}`);
      }
    }
    assertCleanRenderedText(renderedHome, "prerendered home body", true);
    const homeOutput = template.replace(placeholder, () => `<div id="root">${renderedHome}</div>`);
    fs.writeFileSync(DIST_INDEX, homeOutput, "utf8");
    console.log(`Prerendered dist/index.html (${Buffer.byteLength(homeOutput, "utf8")} bytes).`);

    const renderedFaq = mod.render("/faq");
    for (const marker of [
      "<header",
      "<main",
      "<h1",
      "<footer",
      "<details",
      "How do I discover peers",
      "How do peers discover projects",
    ]) {
      if (!renderedFaq.includes(marker)) {
        throw new Error(`Prerendered FAQ HTML missing expected landmark ${marker}`);
      }
    }
    const faqMeta = mod.getFaqHeadMetadata();
    const faqOutput = buildFaqHtml(template, renderedFaq, faqMeta);
    if (!faqOutput.includes('"@type": "FAQPage"') || !faqOutput.includes("https://ck.tools/faq")) {
      throw new Error("Prerendered dist/faq/index.html missing FAQPage JSON-LD or canonical URL");
    }

    fs.mkdirSync(DIST_FAQ_DIR, { recursive: true });
    fs.writeFileSync(DIST_FAQ_INDEX, faqOutput, "utf8");
    const reference = mod.fullReference();
    assertCleanRenderedText(reference, "full reference");
    const source = path.join(SITE_ROOT, "public", "llms-full.txt");
    if (process.env.CK_SYNC_REFERENCE === "1") {
      fs.writeFileSync(source, reference, "utf8");
      fs.writeFileSync(path.join(DIST_DIR, "llms-full.txt"), reference, "utf8");
    } else if (fs.readFileSync(source, "utf8") !== reference) {
      throw new Error("Reference is out of date. Regenerate with CK_SYNC_REFERENCE=1 pnpm run build.");
    }
    console.log(
      `Prerendered dist/faq/index.html (${Buffer.byteLength(faqOutput, "utf8")} bytes, ${faqMeta.questionCount} questions).`
    );
  } finally {
    fs.rmSync(SSR_DIR, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
