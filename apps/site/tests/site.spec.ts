// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs";
import path from "node:path";
import { expect, test, type Page } from "@playwright/test";

const MEDIA_DIR = process.env.CK_SITE_MEDIA_DIR ?? "";

function attachRuntimeMonitors(page: Page) {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  const externalRequests: string[] = [];

  page.on("console", (msg) => {
    if (msg.type() === "error") {
      consoleErrors.push(msg.text());
    }
  });

  page.on("pageerror", (err) => {
    pageErrors.push(err.message);
  });

  page.on("request", (req) => {
    const url = req.url();
    if (url.startsWith("data:") || url.startsWith("blob:")) {
      return;
    }
    const parsed = new URL(url);
    const isLocal =
      parsed.hostname === "127.0.0.1" ||
      parsed.hostname === "localhost" ||
      parsed.hostname === "[::1]";
    if (!isLocal) {
      externalRequests.push(url);
    }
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
  // Zero em dashes, zero en dashes, zero arrow chains, zero emojis.
  expect(renderedText).not.toMatch(/[\u2014\u2013\u2192]/);
  expect(renderedText).not.toContain("->");
  expect(renderedText).not.toContain("=>");
  expect(renderedText).not.toMatch(/\p{Extended_Pictographic}/u);

  // Zero self-inserted prototype/pre-production disclaimer copy.
  const lower = renderedText.toLowerCase();
  for (const banned of ["prototype", "pre-production", "experimental", "not audited", "early preview"]) {
    expect(lower).not.toContain(banned);
  }

  // Zero raw capability paths, hashes, key IDs, internal schema IDs, vendor branding, or legacy codenames.
  expect(renderedText).not.toContain("/pub/");
  expect(renderedText).not.toContain("/priv/");
  expect(renderedText).not.toContain(":rw");
  expect(renderedText).not.toMatch(/\b[0-9a-f]{64}\b/i);
  expect(renderedText).not.toMatch(/\bkid\b/i);
  expect(renderedText).not.toMatch(/common-knowledge\.[a-z-]+\.v1/);
  expect(lower).not.toContain("mixup");
  expect(lower).not.toContain("open" + "ai");

  // Every rendered aria-controls attribute must target an existing DOM element ID.
  const danglingAriaControls = await page.evaluate(() => {
    const bad: string[] = [];
    for (const el of Array.from(document.querySelectorAll("[aria-controls]"))) {
      const targetId = el.getAttribute("aria-controls");
      if (!targetId || !document.getElementById(targetId)) {
        bad.push(targetId ?? "");
      }
    }
    return bad;
  });
  expect(danglingAriaControls).toEqual([]);
}

test("desktop 1440x900 renders cleanly with zero external requests and interactive flows", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const monitors = attachRuntimeMonitors(page);

  await page.goto("/", { waitUntil: "networkidle" });

  await expect(page.locator('meta[http-equiv="Content-Security-Policy"]')).toHaveAttribute(
    "content",
    /connect-src 'none'/
  );
  await expect(page.getByRole("heading", { level: 1 })).toContainText(
    "Independent Intelligence, Verifiable on Pubky"
  );
  await expect(page.locator('a[href="https://github.com/BitcoinErrorLog/common-knowledge"]').first()).toBeVisible();
  await expect(page.locator('a[href="https://pubky.org"]')).toBeVisible();

  await assertCleanCopyAndLayout(page);

  // Verify hero architecture SVG exposes interactive buttons with visible keyboard focus (WCAG 2.4.7).
  const archSvg = page.getByTestId("hero-arch-svg");
  await expect(archSvg).toHaveAttribute("role", "group");
  await expect(archSvg.getByRole("button")).toHaveCount(5);

  const swarmNode = archSvg.getByRole("button", { name: "Inspect BitTorrent v2 + HTTPS Mirrors" });
  await swarmNode.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator(".arch-caption-name")).toHaveText("BitTorrent v2 + HTTPS Mirrors");
  const focusIndicator = await swarmNode.evaluate((el) => {
    const cs = window.getComputedStyle(el);
    return { outlineStyle: cs.outlineStyle, outlineWidth: cs.outlineWidth, filter: cs.filter };
  });
  expect(focusIndicator.outlineStyle !== "none" || focusIndicator.filter !== "none").toBe(true);

  // Verify interactive ck CLI quickstart tabs and copy button.
  const commandCode = page.getByTestId("cli-command-code");
  await expect(commandCode).toContainText("ck fit");

  for (const [tabLabel, expectedSnippet] of [
    ["ck p2p", "ck p2p fetch https://commonknowledge.pubky/releases/qwen3-4b-pubky.json"],
    ["ck lora", "ck lora train"],
    ["ck merge", "ck merge --adapters skills-a.safetensors,skills-b.safetensors --method dare_ties --output-kind adapter --min-energy 0.95"],
    ["ck serve", "ck serve --model"],
    ["ck fit", "ck fit qwen3-4b"],
  ] as const) {
    await page.getByRole("tab", { name: tabLabel }).click();
    await expect(commandCode).toContainText(expectedSnippet);
    await assertCleanCopyAndLayout(page);
  }

  // Verify keyboard arrow navigation across CLI tabs.
  const fitTab = page.getByRole("tab", { name: "ck fit" });
  await fitTab.focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: "ck p2p" })).toHaveAttribute("aria-selected", "true");
  await page.keyboard.press("End");
  await expect(page.getByRole("tab", { name: "ck serve" })).toHaveAttribute("aria-selected", "true");
  await page.keyboard.press("Home");
  await expect(fitTab).toHaveAttribute("aria-selected", "true");

  const copyBtn = page.getByRole("button", { name: "Copy command" });
  await copyBtn.click();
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

  // Return to top so the sticky header rests at the top edge of the full-page screenshot.
  await page.getByRole("button", { name: "Normal Operation" }).click();
  await expect(exitDiagram).toHaveAttribute("data-mode", "normal");
  await page.getByRole("button", { name: "Inspect Open Pubky Homeservers" }).click();
  await page.evaluate(() => window.scrollTo(0, 0));

  if (MEDIA_DIR) {
    fs.mkdirSync(MEDIA_DIR, { recursive: true });
    await page.screenshot({
      path: path.join(MEDIA_DIR, "common-knowledge-site-desktop.png"),
      fullPage: true,
    });
  }

  expect(monitors.consoleErrors).toEqual([]);
  expect(monitors.pageErrors).toEqual([]);
  expect(monitors.externalRequests).toEqual([]);
});

test("mobile 390x844 renders with zero horizontal overflow, zero external requests, and working interactions", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const monitors = attachRuntimeMonitors(page);

  await page.goto("/", { waitUntil: "networkidle" });
  await assertCleanCopyAndLayout(page);

  // Mobile navigation drawer opens via toggle and closes cleanly via Escape and toggle button.
  await page.getByRole("button", { name: "Open navigation menu" }).click();
  await expect(page.locator("#mobile-nav-drawer")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.locator("#mobile-nav-drawer")).toBeHidden();

  await page.getByRole("button", { name: "Open navigation menu" }).click();
  await expect(page.locator("#mobile-nav-drawer")).toBeVisible();
  await page.getByRole("button", { name: "Close navigation menu" }).click();
  await expect(page.locator("#mobile-nav-drawer")).toBeHidden();

  // CLI tabs and Copy command work on mobile viewport.
  await page.getByRole("tab", { name: "ck serve" }).click();
  await expect(page.getByTestId("cli-command-code")).toContainText("ck serve --model");
  await expect(page.getByTestId("cli-terminal-output")).toContainText("pubky-agent-skills pack");
  await page.getByRole("button", { name: "Copy command" }).click();
  await expect(page.getByRole("button", { name: "Copied" })).toBeVisible();

  // Credible Exit toggle works on mobile viewport.
  await page.getByRole("button", { name: "Coordinator Offline (Credible Exit)" }).click();
  await expect(page.getByTestId("credible-exit-diagram")).toHaveAttribute("data-mode", "credible-exit");
  await expect(page.getByTestId("credible-exit-status")).toContainText("Sovereign Fork Active");
  await assertCleanCopyAndLayout(page);

  // Return to top so the sticky header sits cleanly at the top of the full-page mobile capture.
  await page.evaluate(() => window.scrollTo(0, 0));

  if (MEDIA_DIR) {
    fs.mkdirSync(MEDIA_DIR, { recursive: true });
    await page.screenshot({
      path: path.join(MEDIA_DIR, "common-knowledge-site-mobile.png"),
      fullPage: true,
    });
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

  const animationName = await page.locator(".arch-flow-line").first().evaluate((el) => {
    return window.getComputedStyle(el).animationName;
  });
  expect(animationName).toBe("none");

  expect(monitors.consoleErrors).toEqual([]);
  expect(monitors.pageErrors).toEqual([]);
  expect(monitors.externalRequests).toEqual([]);
});
