// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const SITE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PUBLIC_DIR = path.join(SITE_ROOT, "public");

function resolveChromiumExecutable() {
  const explicit = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
  if (explicit && fs.existsSync(explicit)) return explicit;
  const cacheRoot = path.join(process.env.HOME ?? "", "Library/Caches/ms-playwright");
  if (fs.existsSync(cacheRoot)) {
    const dirs = fs.readdirSync(cacheRoot).filter((d) => d.startsWith("chromium-")).sort().reverse();
    for (const d of dirs) {
      for (const rel of [
        "chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
        "chrome-mac/Chromium.app/Contents/MacOS/Chromium",
      ]) {
        const candidate = path.join(cacheRoot, d, rel);
        if (fs.existsSync(candidate)) return candidate;
      }
    }
  }
  const systemCandidates = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/local/bin/google-chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ];
  return systemCandidates.find((c) => fs.existsSync(c));
}

const OG_HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1200px;
    height: 630px;
    overflow: hidden;
    background: #07090d;
    color: #f1f5f9;
    font-family: "SF Pro Display", "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .canvas {
    position: relative;
    width: 1200px;
    height: 630px;
    padding: 56px 64px 48px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background:
      radial-gradient(ellipse 68% 58% at 84% 24%, rgba(45, 212, 191, 0.18), transparent 68%),
      radial-gradient(ellipse 52% 46% at 14% 88%, rgba(56, 189, 248, 0.10), transparent 70%),
      #07090d;
  }
  .grid-overlay {
    position: absolute;
    inset: 0;
    background-image: radial-gradient(rgba(148, 163, 184, 0.14) 1px, transparent 1px);
    background-size: 28px 28px;
    opacity: 0.45;
  }
  .border-frame {
    position: absolute;
    inset: 20px;
    border-radius: 22px;
    border: 1px solid rgba(148, 163, 184, 0.18);
    pointer-events: none;
  }
  .top-row {
    position: relative;
    z-index: 2;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 16px;
  }
  .brand-name {
    font-size: 26px;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #f8fafc;
  }
  .domain-pill {
    font-family: "SFMono-Regular", ui-monospace, Menlo, Consolas, monospace;
    font-size: 20px;
    font-weight: 700;
    color: #5eead4;
    padding: 8px 18px;
    border-radius: 999px;
    border: 1px solid rgba(45, 212, 191, 0.48);
    background: rgba(45, 212, 191, 0.12);
    letter-spacing: 0.01em;
  }
  .main-grid {
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: 1.24fr 0.76fr;
    gap: 36px;
    align-items: center;
  }
  .kicker {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-family: "SFMono-Regular", ui-monospace, Menlo, Consolas, monospace;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #2dd4bf;
    margin-bottom: 18px;
  }
  h1 {
    font-size: 52px;
    line-height: 1.07;
    letter-spacing: -0.036em;
    font-weight: 780;
    color: #f8fafc;
    margin-bottom: 20px;
  }
  .accent {
    color: #2dd4bf;
  }
  .subtitle {
    font-size: 21px;
    line-height: 1.48;
    color: #b0bccf;
    max-width: 620px;
  }
  .diagram-card {
    border-radius: 20px;
    border: 1px solid rgba(45, 212, 191, 0.28);
    background: linear-gradient(180deg, rgba(18, 25, 38, 0.92), rgba(9, 13, 20, 0.96));
    padding: 18px;
    box-shadow: 0 24px 48px -20px rgba(0, 0, 0, 0.75);
  }
  .bottom-row {
    position: relative;
    z-index: 2;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-top: 20px;
    border-top: 1px solid rgba(148, 163, 184, 0.16);
  }
  .metrics {
    display: flex;
    align-items: center;
    gap: 28px;
  }
  .metric {
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: "SFMono-Regular", ui-monospace, Menlo, Consolas, monospace;
    font-size: 16px;
    font-weight: 600;
    color: #e2e8f0;
  }
  .dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #2dd4bf;
  }
  .cli-tag {
    font-family: "SFMono-Regular", ui-monospace, Menlo, Consolas, monospace;
    font-size: 16px;
    font-weight: 600;
    color: #94a3b8;
  }
  .cli-tag strong {
    color: #5eead4;
  }
</style>
</head>
<body>
  <div class="canvas">
    <div class="grid-overlay"></div>
    <div class="border-frame"></div>

    <div class="top-row">
      <div class="brand">
        <svg viewBox="0 0 36 36" width="44" height="44" fill="none">
          <rect width="36" height="36" rx="9" fill="#0d1520" stroke="#2dd4bf" stroke-opacity="0.55" stroke-width="1.2" />
          <path d="M18 6.5L28 12.25V23.75L18 29.5L8 23.75V12.25L18 6.5Z" stroke="#2dd4bf" stroke-width="1.8" />
          <path d="M18 12.2L12.6 21.8H23.4L18 12.2Z" stroke="#94a3b8" stroke-width="1.4" />
          <circle cx="18" cy="12.2" r="2.7" fill="#2dd4bf" />
          <circle cx="12.6" cy="21.8" r="2.4" fill="#f1f5f9" />
          <circle cx="23.4" cy="21.8" r="2.4" fill="#f1f5f9" />
        </svg>
        <span class="brand-name">Common Knowledge</span>
      </div>
      <span class="domain-pill">ck.tools</span>
    </div>

    <div class="main-grid">
      <div>
        <div class="kicker">Open-Source AI Commons</div>
        <h1>Free Knowledge<br />Through <span class="accent">Distributed<br />Open-Source AI</span></h1>
        <p class="subtitle">Collaboratively train, merge, benchmark, verify, fork, and locally run Apache-2.0 models with zero gatekeepers and credible exit.</p>
      </div>

      <div class="diagram-card">
        <svg viewBox="0 0 340 280" width="100%" height="265" fill="none">
          <defs>
            <radialGradient id="og-glow" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stop-color="rgba(45, 212, 191, 0.34)" />
              <stop offset="100%" stop-color="rgba(45, 212, 191, 0)" />
            </radialGradient>
          </defs>
          <circle cx="170" cy="140" r="110" fill="url(#og-glow)" />
          <path d="M170 46 Q92 64 78 134" stroke="#2dd4bf" stroke-width="2.2" stroke-opacity="0.85" />
          <path d="M170 46 Q248 64 262 134" stroke="#2dd4bf" stroke-width="2.2" stroke-opacity="0.85" />
          <path d="M78 134 Q82 204 104 232" stroke="#5eead4" stroke-width="2" stroke-opacity="0.7" />
          <path d="M262 134 Q258 204 236 232" stroke="#5eead4" stroke-width="2" stroke-opacity="0.7" />
          <path d="M104 232 Q170 250 236 232" stroke="#2dd4bf" stroke-width="2.2" stroke-opacity="0.85" />
          <path d="M78 134 L170 140 L262 134 M170 46 L170 140 M104 232 L170 140 L236 232" stroke="rgba(148, 163, 184, 0.35)" stroke-width="1.3" />
          <polygon points="170,114 192,127 192,153 170,166 148,153 148,127" fill="#0d1b26" stroke="#2dd4bf" stroke-width="1.8" />
          <text x="170" y="144" text-anchor="middle" fill="#5eead4" font-size="13" font-weight="700" font-family="SFMono-Regular, ui-monospace, monospace">ck</text>

          <g>
            <rect x="96" y="24" width="148" height="38" rx="10" fill="#132936" stroke="#2dd4bf" stroke-width="1.8" />
            <circle cx="114" cy="43" r="4" fill="#2dd4bf" />
            <text x="126" y="47" fill="#f8fafc" font-size="13" font-weight="650">Open Datasets</text>
          </g>
          <g>
            <rect x="10" y="114" width="132" height="38" rx="10" fill="#121c2c" stroke="rgba(148,163,184,0.55)" stroke-width="1.4" />
            <circle cx="26" cy="133" r="3.8" fill="#5eead4" />
            <text x="38" y="137" fill="#e2e8f0" font-size="12.5" font-weight="600">SparseLoCo</text>
          </g>
          <g>
            <rect x="198" y="114" width="132" height="38" rx="10" fill="#121c2c" stroke="rgba(148,163,184,0.55)" stroke-width="1.4" />
            <circle cx="214" cy="133" r="3.8" fill="#5eead4" />
            <text x="226" y="137" fill="#e2e8f0" font-size="12.5" font-weight="600">CPU Merges</text>
          </g>
          <g>
            <rect x="20" y="212" width="138" height="38" rx="10" fill="#121c2c" stroke="rgba(148,163,184,0.55)" stroke-width="1.4" />
            <circle cx="36" cy="231" r="3.8" fill="#34d399" />
            <text x="48" y="235" fill="#e2e8f0" font-size="12.5" font-weight="600">BEP 52 Swarm</text>
          </g>
          <g>
            <rect x="182" y="212" width="138" height="38" rx="10" fill="#121c2c" stroke="rgba(148,163,184,0.55)" stroke-width="1.4" />
            <circle cx="198" cy="231" r="3.8" fill="#34d399" />
            <text x="210" y="235" fill="#e2e8f0" font-size="12.5" font-weight="600">Local Runtime</text>
          </g>
        </svg>
      </div>
    </div>

    <div class="bottom-row">
      <div class="metrics">
        <span class="metric"><span class="dot"></span>100% Apache-2.0</span>
        <span class="metric"><span class="dot"></span>Zero Tokens</span>
        <span class="metric"><span class="dot"></span>Zero Lock-In</span>
        <span class="metric"><span class="dot"></span>Credible Exit</span>
      </div>
      <span class="cli-tag"><strong>$</strong> ck fit | p2p | lora | merge | serve</span>
    </div>
  </div>
</body>
</html>`;

function buildIconHtml(size, rounded) {
  const rx = rounded ? 8 : 0;
  return `<!doctype html>
<html lang="en">
<head><meta charset="UTF-8" /><style>*{margin:0;padding:0}html,body{width:${size}px;height:${size}px;background:#07090d;overflow:hidden}</style></head>
<body>
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" width="${size}" height="${size}" fill="none">
    <rect width="36" height="36" rx="${rx}" fill="#07090d" />
    <rect x="2" y="2" width="32" height="32" rx="8" fill="#0d1520" stroke="#2dd4bf" stroke-opacity="0.45" stroke-width="1.1" />
    <path d="M18 7L27.5 12.5V23.5L18 29L8.5 23.5V12.5L18 7Z" stroke="#2dd4bf" stroke-width="1.9" />
    <path d="M18 12.4L12.8 21.6H23.2L18 12.4Z" stroke="#94a3b8" stroke-width="1.4" />
    <circle cx="18" cy="12.4" r="2.6" fill="#2dd4bf" />
    <circle cx="12.8" cy="21.6" r="2.3" fill="#f1f5f9" />
    <circle cx="23.2" cy="21.6" r="2.3" fill="#f1f5f9" />
  </svg>
</body>
</html>`;
}

async function main() {
  fs.mkdirSync(PUBLIC_DIR, { recursive: true });
  const executablePath = resolveChromiumExecutable();
  const browser = await chromium.launch({ headless: true, executablePath });
  try {
    const ogPage = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
    await ogPage.setContent(OG_HTML, { waitUntil: "load" });
    await ogPage.screenshot({ path: path.join(PUBLIC_DIR, "og-image.png"), type: "png" });
    await ogPage.close();

    const icons = [
      { file: "apple-touch-icon.png", size: 180, rounded: false },
      { file: "favicon-32x32.png", size: 32, rounded: true },
      { file: "icon-192.png", size: 192, rounded: false },
      { file: "icon-512.png", size: 512, rounded: false },
    ];
    for (const icon of icons) {
      const p = await browser.newPage({ viewport: { width: icon.size, height: icon.size }, deviceScaleFactor: 1 });
      await p.setContent(buildIconHtml(icon.size, icon.rounded), { waitUntil: "load" });
      await p.screenshot({ path: path.join(PUBLIC_DIR, icon.file), type: "png" });
      await p.close();
    }
    console.log("Generated brand assets in", PUBLIC_DIR);
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
