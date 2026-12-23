// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const SITE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DIST_INDEX = path.join(SITE_ROOT, "dist", "index.html");
const SSR_DIR = path.join(SITE_ROOT, ".ssr-tmp");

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
    if (typeof mod.render !== "function") {
      throw new Error("SSR entry did not export render()");
    }
    const rendered = mod.render();
    for (const marker of ["<header", "<main", "<h1", "<footer"]) {
      if (!rendered.includes(marker)) {
        throw new Error(`Prerendered HTML missing expected semantic landmark ${marker}`);
      }
    }

    const template = fs.readFileSync(DIST_INDEX, "utf8");
    const placeholder = '<div id="root"></div>';
    if (!template.includes(placeholder)) {
      throw new Error(`Expected ${placeholder} placeholder in dist/index.html`);
    }

    const output = template.replace(placeholder, `<div id="root">${rendered}</div>`);
    fs.writeFileSync(DIST_INDEX, output, "utf8");
    console.log(`Prerendered dist/index.html (${Buffer.byteLength(output, "utf8")} bytes).`);
  } finally {
    fs.rmSync(SSR_DIR, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
