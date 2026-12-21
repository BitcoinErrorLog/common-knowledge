// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs";
import path from "node:path";
import { expect, test, type Page } from "@playwright/test";

const MEDIA_DIR = process.env.CK_SITE_MEDIA_DIR ?? "";
const MEDIA_PREFIX = process.env.CK_SITE_MEDIA_PREFIX ?? "common-knowledge-site";

function attachRuntimeMonitors(page: Page) {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  const externalRequests: string[] = [];

  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });
  page.on("pageerror", (err) => pageErrors.push(err.message));
  page.on("request", (req) => {
    const url = req.url();
    if (url.startsWith("data:") || url.startsWith("blob:")) return;
    const parsed = new URL(url);
    const isLocal = parsed.hostname === "127.0.0.1" || parsed.hostname === "localhost" || parsed.hostname === "[::1]";
    if (!isLocal) externalRequests.push(url);
  });

  return { consoleErrors, pageErrors, externalRequests };
}

async function assertCleanCopyAndLayout(page: Page) {
  const overflow = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
  }));
  expect(overflow.scrollWidth).toBeLessThanOrEqual(overflow.innerWidth);

  const renderedText = await page.evaluate(() => document.body.innerText);
  expect(renderedText).not.toMatch(/[\u2014\u2013\u2192]/);
  expect(renderedText).not.toContain("->");
  expect(renderedText).not.toContain("=>");
  expect(renderedText).not.toMatch(/\p{Extended_Pictographic}/u);

  const lower = renderedText.toLowerCase();
  for (const banned of ["prototype", "pre-production", "experimental", "not audited", "early preview"]) {
    expect(lower).not.toContain(banned);
  }

  expect(renderedText).not.toContain("/pub/");
  expect(renderedText).not.toContain("/priv/");
  expect(renderedText).not.toContain(":rw");
  expect(renderedText).not.toMatch(/\b[0-9a-f]{64}\b/i);
  expect(renderedText).not.toMatch(/\bkid\b/i);
  expect(renderedText).not.toMatch(/common-knowledge\.[a-z-]+\.v1/);
  expect(lower).not.toContain("mixup");
  expect(lower).not.toContain("open" + "ai");

  const danglingAriaControls = await page.evaluate(() => {
    const bad: string[] = [];
    for (const el of Array.from(document.querySelectorAll("[aria-controls]"))) {
      const targetId = el.getAttribute("aria-controls");
      if (!targetId || !document.getElementById(targetId)) bad.push(targetId ?? "");
    }
    return bad;
  });
  expect(danglingAriaControls).toEqual([]);
}

test("desktop 1440x900 anchors on free knowledge and open-source AI with zero external requests", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const monitors = attachRuntimeMonitors(page);

  await page.goto("/", { waitUntil: "networkidle" });

  // Verify strict CSP, open-AI title/meta, and zero Pubky framing in metadata, header, or hero.
  await expect(page.locator('meta[http-equiv="Content-Security-Policy"]')).toHaveAttribute("content", /connect-src 'none'/);
  const title = await page.title();
  expect(title.toLowerCase()).toContain("open-source ai");
  expect(title.toLowerCase()).not.toContain("pubky");

  const metaDesc = (await page.locator('meta[name="description"]').getAttribute("content")) ?? "";
  expect(metaDesc.toLowerCase()).toContain("open-source ai");
  expect(metaDesc.toLowerCase()).not.toContain("pubky");

  const ogTitle = (await page.locator('meta[property="og:title"]').getAttribute("content")) ?? "";
  expect(ogTitle.toLowerCase()).toContain("free knowledge");
  expect(ogTitle.toLowerCase()).not.toContain("pubky");

  await expect(page.getByRole("heading", { level: 1 })).toContainText("Free Knowledge Through Distributed Open-Source AI");
  const headerAndHeroText = await page.evaluate(() => {
    const h = document.querySelector("header")?.textContent ?? "";
    const hero = document.querySelector(".hero-section")?.textContent ?? "";
    return `${h}\n${hero}`.toLowerCase();
  });
  expect(headerAndHeroText).toContain("distributed");
  expect(headerAndHeroText).toContain("collaboratively");
  expect(headerAndHeroText).not.toContain("pubky");

  // Verify Pubky and companion open primitives live cleanly in the lower architecture substrate.
  const archText = (await page.locator("#architecture").innerText()).toLowerCase();
  for (const primitive of ["ed25519", "pubky", "mainline dht", "bep 52", "safetensors", "diloco", "two-container", "llama.cpp", "opencode"]) {
    expect(archText).toContain(primitive);
  }

  await expect(page.locator('a[href="https://github.com/BitcoinErrorLog/common-knowledge"]').first()).toBeVisible();
  await expect(page.locator('a[href="https://pubky.org"]')).toBeVisible();
  await assertCleanCopyAndLayout(page);

  // Verify hero architecture SVG exposes interactive buttons with visible keyboard focus (WCAG 2.4.7).
  const archSvg = page.getByTestId("hero-arch-svg");
  await expect(archSvg).toHaveAttribute("role", "group");
  await expect(archSvg.getByRole("button")).toHaveCount(5);

  const swarmNode = archSvg.getByRole("button", { name: "Inspect Peer-to-Peer Distribution" });
  await swarmNode.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator(".arch-caption-name")).toHaveText("Peer-to-Peer Distribution");
  const focusIndicator = await swarmNode.evaluate((el) => {
    const cs = window.getComputedStyle(el);
    return { outlineStyle: cs.outlineStyle, filter: cs.filter };
  });
  expect(focusIndicator.outlineStyle !== "none" || focusIndicator.filter !== "none").toBe(true);

  // Verify interactive ck CLI quickstart tabs, keyboard nav, and copy button.
  const commandCode = page.getByTestId("cli-command-code");
  await expect(commandCode).toContainText("ck fit");
  for (const [tabLabel, expectedSnippet] of [
    ["ck p2p", "ck p2p fetch https://mirrors.common-knowledge.org/releases/qwen3-4b-open.json"],
    ["ck lora", "ck lora train"],
    ["ck merge", "ck merge --adapters skills-a.safetensors,skills-b.safetensors --method dare_ties --output-kind adapter --min-energy 0.95"],
    ["ck serve", "ck serve --model"],
    ["ck fit", "ck fit qwen3-4b"],
  ] as const) {
    await page.getByRole("tab", { name: tabLabel }).click();
    await expect(commandCode).toContainText(expectedSnippet);
    await assertCleanCopyAndLayout(page);
  }

  const fitTab = page.getByRole("tab", { name: "ck fit" });
  await fitTab.focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: "ck p2p" })).toHaveAttribute("aria-selected", "true");
  await page.keyboard.press("End");
  await expect(page.getByRole("tab", { name: "ck serve" })).toHaveAttribute("aria-selected", "true");
  await page.keyboard.press("Home");
  await expect(fitTab).toHaveAttribute("aria-selected", "true");

  await page.getByRole("button", { name: "Copy command" }).click();
  await expect(page.getByRole("button", { name: "Copied" })).toBeVisible();

  // Verify interactive Credible Exit mode toggle updates diagram and status copy.
  const exitDiagram = page.getByTestId("credible-exit-diagram");
  const exitStatus = page.getByTestId("credible-exit-status");
  await expect(exitDiagram).toHaveAttribute("data-mode", "normal");
  await expect(exitStatus).toContainText("Coordinator Online");

  await page.getByRole("button", { name: "Coordinator Offline (Credible Exit)" }).click();
  await expect(exitDiagram).toHaveAttribute("data-mode", "credible-exit");
  await expect(exitStatus).toContainText("Coordinator Offline | Sovereign Fork Active");
  await expect(page.getByTestId("credible-exit-note")).toContainText("fresh fork");
  await assertCleanCopyAndLayout(page);

  await page.getByRole("button", { name: "Normal Operation" }).click();
  await page.getByRole("button", { name: "Inspect Open Datasets and Curation" }).click();
  await page.evaluate(() => window.scrollTo(0, 0));

  if (MEDIA_DIR) {
    fs.mkdirSync(MEDIA_DIR, { recursive: true });
    await page.screenshot({ path: path.join(MEDIA_DIR, `${MEDIA_PREFIX}-desktop.png`), fullPage: true });
  }

  expect(monitors.consoleErrors).toEqual([]);
  expect(monitors.pageErrors).toEqual([]);
  expect(monitors.externalRequests).toEqual([]);
});

test("mobile 390x844 renders with zero horizontal overflow, zero external requests, and working interactions", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const monitors = attachRuntimeMonitors(page);

  await page.goto("/", { waitUntil: "networkidle" });
  await assertCleanCopyAndLayout(page);

  await page.getByRole("button", { name: "Open navigation menu" }).click();
  await expect(page.locator("#mobile-nav-drawer")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.locator("#mobile-nav-drawer")).toBeHidden();

  await page.getByRole("button", { name: "Open navigation menu" }).click();
  await expect(page.locator("#mobile-nav-drawer")).toBeVisible();
  await page.getByRole("button", { name: "Close navigation menu" }).click();
  await expect(page.locator("#mobile-nav-drawer")).toBeHidden();

  await page.getByRole("tab", { name: "ck serve" }).click();
  await expect(page.getByTestId("cli-command-code")).toContainText("ck serve --model");
  await expect(page.getByTestId("cli-terminal-output")).toContainText("open-skills pack");
  await page.getByRole("button", { name: "Copy command" }).click();
  await expect(page.getByRole("button", { name: "Copied" })).toBeVisible();

  await page.getByRole("button", { name: "Coordinator Offline (Credible Exit)" }).click();
  await expect(page.getByTestId("credible-exit-diagram")).toHaveAttribute("data-mode", "credible-exit");
  await expect(page.getByTestId("credible-exit-status")).toContainText("Sovereign Fork Active");
  await assertCleanCopyAndLayout(page);

  await page.evaluate(() => window.scrollTo(0, 0));

  if (MEDIA_DIR) {
    fs.mkdirSync(MEDIA_DIR, { recursive: true });
    await page.screenshot({ path: path.join(MEDIA_DIR, `${MEDIA_PREFIX}-mobile.png`), fullPage: true });
  }

  expect(monitors.consoleErrors).toEqual([]);
  expect(monitors.pageErrors).toEqual([]);
  expect(monitors.externalRequests).toEqual([]);
});

test("honors prefers-reduced-motion cleanly", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 1440, height: 900 });
  const monitors = attachRuntimeMonitors(page);

  await page.goto("/", { waitUntil: "networkidle" });
  await assertCleanCopyAndLayout(page);

  const animationName = await page.locator(".arch-flow-line").first().evaluate((el) => window.getComputedStyle(el).animationName);
  expect(animationName).toBe("none");

  expect(monitors.consoleErrors).toEqual([]);
  expect(monitors.pageErrors).toEqual([]);
  expect(monitors.externalRequests).toEqual([]);
});
