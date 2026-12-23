// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";
import { createServer } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
const asset = (file) => path.join(root, "public", file);
const mark = fs.readFileSync(asset("favicon.svg"), "utf8");
const tokens = fs.readFileSync(path.join(root, "src/styles/tokens.css"), "utf8");

// Render the actual network plate so the share image never needs a second illustration.
const vite = await createServer({
  root,
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
let plate;
try {
  const { render } = await vite.ssrLoadModule("/src/entry-server.tsx");
  plate = render("/").match(/<svg class="arch-svg"[\s\S]*?<\/svg>/)?.[0];
  if (!plate) throw new Error("Missing hero illustration");
} finally {
  await vite.close();
}

const executablePath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
const browser = await chromium.launch({
  executablePath,
  channel: !executablePath && !fs.existsSync(chromium.executablePath()) && process.platform === "darwin" ? "chrome" : undefined,
});
try {
  const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
  await page.setContent(`<!doctype html><style>
    ${tokens}
    body { margin: 0; padding: 56px 60px; background: var(--paper); color: var(--ink); font-family: var(--sans); }
    header { display: flex; gap: 14px; align-items: center; font-size: 27px; font-weight: 600; letter-spacing: -.035em; }
    header svg { width: 46px; height: 46px; }
    h1 { font-size: 72px; font-weight: 500; letter-spacing: -.044em; line-height: 1.03; margin: 113px 0; }
    em { font-family: var(--serif); font-weight: 400; }
    footer { font: 23px var(--mono); color: var(--copper); }
    .arch-svg { position: absolute; width: 580px; top: 66px; right: 26px; }
    .arch-node { color: var(--body); font: 16px var(--mono); }
    .arch-node[aria-pressed=true] { color: var(--copper); }
  </style>
  <header>${mark}Common Knowledge</header>
  <h1>Open-source AI,<br>built <em>together.</em></h1>
  <footer>ck.tools</footer>${plate}`);
  await page.screenshot({ path: asset("og-image.png") });
  for (const [file, size] of [["apple-touch-icon", 180], ["favicon-32x32", 32], ["icon-192", 192], ["icon-512", 512]]) {
    await page.setViewportSize({ width: size, height: size });
    await page.setContent(`<!doctype html><style>
      ${tokens}
      body { margin: 0; background: var(--paper); }
      svg { display: block; width: ${size === 32 ? 100 : 76}%; height: ${size === 32 ? 100 : 76}%; margin: auto; }
      body { display: grid; height: 100vh; }
    </style>${mark}`);
    await page.screenshot({ path: asset(`${file}.png`) });
  }
} finally {
  await browser.close();
}
