// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs";
import path from "node:path";
import { expect, test, type Page } from "@playwright/test";

const MEDIA_DIR = process.env.CK_SITE_MEDIA_DIR ?? "";
const MEDIA_PREFIX = process.env.CK_SITE_MEDIA_PREFIX ?? "common-knowledge-site";

function attachRuntimeMonitors(page: Page, baseURL?: string) {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  const externalRequests: string[] = [];
  const allowedOrigin = baseURL ? new URL(baseURL).origin : undefined;

  page.on("console", (msg) => {
    if (msg.type() === "error" || msg.type() === "warning") consoleErrors.push(msg.text());
  });
  page.on("pageerror", (err) => pageErrors.push(err.message));
  page.on("request", (req) => {
    const url = req.url();
    if (url.startsWith("data:") || url.startsWith("blob:")) return;
    const parsed = new URL(url);
    const isLocal = parsed.hostname === "localhost" || (allowedOrigin !== undefined && parsed.origin === allowedOrigin);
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
  for (const banned of ["prototype", "pre-production", "not audited", "early preview"]) {
    expect(lower).not.toContain(banned);
  }

  expect(renderedText).not.toContain("/pub/");
  expect(renderedText).not.toContain("/priv/");
  expect(renderedText).not.toContain(":rw");
  expect(renderedText).not.toMatch(/\b[0-9a-f]{64}\b/i);
  expect(renderedText).not.toMatch(/\bkid\b/i);
  expect(renderedText).not.toMatch(/common-knowledge\.[a-z-]+\.v1/);
  expect(renderedText).not.toMatch(/\b(?:Phase 0|Stage 2|Track C|Wave [1-3]|Ring [1-3]|OL\d+|BEP 52|BEP 19|Case [AC]|SCRUB-0\d|A-V4-NEG|C-0[1-7])\b/);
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

test("desktop 1440x900 anchors on free knowledge and open-source AI with zero external requests", async ({ page, baseURL }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const monitors = attachRuntimeMonitors(page, baseURL);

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

  await expect(page.getByRole("heading", { level: 1 })).toContainText("Open-source AI, built together.");
  const headerAndHeroText = await page.evaluate(() => {
    const h = document.querySelector("header")?.textContent ?? "";
    const hero = document.querySelector(".hero-section")?.textContent ?? "";
    return `${h}\n${hero}`.toLowerCase();
  });
  expect(headerAndHeroText).toContain("distributed");
  expect(headerAndHeroText).toContain("knowledge should be free");
  expect(headerAndHeroText).toContain("built together");
  expect(headerAndHeroText).toContain("verifiable, forkable open models");
  expect(headerAndHeroText).toContain("merged adapters");
  expect(headerAndHeroText).toContain("sealed evaluations");
  expect(headerAndHeroText).not.toContain("pubky");

  // Verify Pubky and companion open primitives live cleanly in the lower architecture substrate.
  const archText = (await page.locator("#architecture").innerText()).toLowerCase();
  for (const primitive of ["ed25519", "pubky", "mainline dht", "bittorrent v2", "safetensors", "diloco", "two-container", "llama.cpp", "opencode", "experimental research track"]) {
    expect(archText).toContain(primitive);
  }

  await expect(page.locator('a[href="https://github.com/BitcoinErrorLog/common-knowledge"]').first()).toBeVisible();
  await expect(page.locator('a[href="https://github.com/BitcoinErrorLog/common-knowledge/tree/main/docs/proofs"]').first()).toBeVisible();
  await expect(page.locator('a[href="https://github.com/BitcoinErrorLog/common-knowledge/blob/main/docs/VERIFY.md"]').first()).toBeVisible();
  await expect(page.locator("#proofs")).toContainText("Signed benchmarks");
  await expect(page.locator("#proofs")).toContainText("Measured runs and open manifests.");
  await expect(page.locator("#proofs")).toContainText("experimental ck diloco WAN pretraining research track");
  await expect(page.locator("#proofs .proof-card")).toHaveCount(4);

  const exp1Card = page.getByTestId("proof-card-wan-pretraining");
  await expect(exp1Card.locator(".proof-metric")).toHaveText("32.1%");
  await expect(exp1Card.locator(".proof-metric-label")).toContainText("Lower cumulative update traffic");
  await expect(exp1Card.locator(".proof-metric-label")).toContainText("27.46x per sparse round");
  const exp1Text = await exp1Card.innerText();
  expect(exp1Text.indexOf("32.1%")).toBeGreaterThan(-1);
  expect(exp1Text.indexOf("27.46x")).toBeGreaterThan(exp1Text.indexOf("32.1%"));
  await expect(exp1Card).toContainText("500-step dense warmup");
  await expect(exp1Card).toContainText("four 24 GB");
  await expect(exp1Card).toContainText("32.0 vs 22.6");
  await expect(exp1Card).toContainText("5.58 GiB");
  await expect(exp1Card).toContainText("Byzantine-robust");

  await expect(page.getByTestId("proof-card-churn-and-parity")).toContainText("0.0");
  await expect(page.getByTestId("proof-card-churn-and-parity")).toContainText("10/11");
  await expect(page.getByTestId("proof-card-churn-and-parity")).toContainText("hard_fail");
  await expect(page.getByTestId("proof-card-churn-and-parity")).toContainText("kill -9");
  await expect(page.getByTestId("proof-card-churn-and-parity")).toContainText("step-625 rejoin");
  const exp2Card = page.getByTestId("proof-card-fail-closed-eval");
  await expect(exp2Card).toContainText("320");
  await expect(exp2Card).toContainText("blocked every candidate LoRA");
  await expect(exp2Card).toContainText("21.64%");
  await expect(exp2Card).toContainText("+27.62%");
  await expect(exp2Card).toContainText("0.00%");
  await expect(exp2Card).toContainText("v2");
  await expect(exp2Card).toContainText("+5.5 pp");
  await expect(exp2Card).toContainText("p = 0.13");
  await expect(exp2Card).toContainText("v3");
  await expect(exp2Card).toContainText("-6.0 pp");
  await expect(exp2Card).toContainText("-20.0 pp");
  await expect(exp2Card).toContainText("cffba0c4...");
  await expect(exp2Card).toContainText("-1.5 pp");
  await expect(exp2Card).toContainText("-25.0 pp");
  await expect(exp2Card).toContainText("did not replicate");
  await expect(exp2Card).toContainText("1,182-chunk");
  await expect(exp2Card).toContainText("+4.0 to +8.5 pp");
  await expect(exp2Card).toContainText("zero forgetting");
  await expect(exp2Card).toContainText("offline BM25");
  await expect(page.getByTestId("proof-card-credible-exit-bundles")).toContainText("7/7");
  await expect(page.getByTestId("proof-card-credible-exit-bundles")).toContainText("7.75 GB 150M");
  await expect(page.getByTestId("proof-card-credible-exit-bundles")).toContainText("834 KB drill checkpoint");
  await expect(page.getByTestId("proof-card-credible-exit-bundles")).toContainText("separate GPU harness");
  await expect(page.getByTestId("proof-card-credible-exit-bundles")).toContainText("7/7 gate receipts offline in git");
  await expect(page.locator('a[href="https://pubky.org"]')).toBeVisible();
  await assertCleanCopyAndLayout(page);

  // Verify hero architecture SVG exposes interactive buttons with visible keyboard focus (WCAG 2.4.7).
  const archSvg = page.getByTestId("hero-arch-svg");
  await expect(archSvg).toHaveAttribute("role", "group");
  await expect(archSvg.getByRole("button")).toHaveCount(5);

  const swarmNode = archSvg.getByRole("button", { name: "Inspect Peer-to-peer distribution" });
  await swarmNode.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator(".arch-caption-name")).toHaveText("Peer-to-peer distribution");
  const focusIndicator = await swarmNode.evaluate((el) => {
    const cs = window.getComputedStyle(el);
    return { outlineStyle: cs.outlineStyle, filter: cs.filter };
  });
  expect(focusIndicator.outlineStyle !== "none" || focusIndicator.filter !== "none").toBe(true);

  // Verify interactive runnable fresh-clone Quickstart tabs, keyboard nav, copy button, and local release workflow cards.
  const commandCode = page.getByTestId("cli-command-code");
  await expect(commandCode).toContainText("git clone https://github.com/BitcoinErrorLog/common-knowledge.git");
  await expect(commandCode).toContainText('"numpy>=1.26.0,<2.4"');
  for (const [tabLabel, expectedSnippet] of [
    ["ck verify", "python3 -m ck_core.cli verify proofs/exp2-qwen3-coding-loop/release_record.json"],
    ["Proof suite", "pytest -q tests/test_published_proof_manifests.py"],
    ["License gate", "ci/check_purity.py --repo-root . --static-only"],
    ["ck fit", "python3 -m ck_core.cli fit qwen3-4b-q4_0 --mode infer-gguf --ctx 4096"],
    ["Clone & setup", "git clone https://github.com/BitcoinErrorLog/common-knowledge.git"],
  ] as const) {
    await page.getByRole("tab", { name: tabLabel }).click();
    await expect(commandCode).toContainText(expectedSnippet);
    await assertCleanCopyAndLayout(page);
  }

  const cloneTab = page.getByRole("tab", { name: "Clone & setup" });
  await cloneTab.focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: "ck verify" })).toHaveAttribute("aria-selected", "true");
  await page.keyboard.press("End");
  await expect(page.getByRole("tab", { name: "ck fit" })).toHaveAttribute("aria-selected", "true");
  await page.keyboard.press("Home");
  await expect(cloneTab).toHaveAttribute("aria-selected", "true");

  await page.getByRole("button", { name: "Copy command" }).click();
  await expect(page.getByRole("button", { name: "Copied" })).toBeVisible();

  const quickstartText = await page.locator("#quickstart").innerText();
  expect(quickstartText).not.toContain("ck_core.cli parity verify");
  expect(quickstartText).not.toContain("--min-transfer-mbps");

  const advancedBlock = page.getByTestId("quickstart-advanced");
  await expect(advancedBlock).toContainText("Merge adapters, serve offline, and publish mirrors");
  await expect(advancedBlock).toContainText("python3 -m ck_core.cli merge");
  await expect(advancedBlock).toContainText("python3 -m ck_core.cli serve");
  await expect(advancedBlock).toContainText("ck-p2p p2p pack");
  await expect(advancedBlock.locator('a[href="https://github.com/BitcoinErrorLog/common-knowledge/blob/main/docs/VERIFY.md"]')).toBeVisible();

  // Verify interactive Credible Exit mode toggle updates diagram and status copy.
  const exitDiagram = page.getByTestId("credible-exit-diagram");
  const exitStatus = page.getByTestId("credible-exit-status");
  await expect(exitDiagram).toHaveAttribute("data-mode", "normal");
  await expect(exitStatus).toContainText("Coordinator online");

  await page.getByRole("button", { name: "Offline", exact: true }).click();
  await expect(exitDiagram).toHaveAttribute("data-mode", "credible-exit");
  await expect(exitStatus).toContainText("Coordinator offline");
  await expect(page.getByTestId("credible-exit-note")).toContainText("fresh fork");
  await assertCleanCopyAndLayout(page);

  await page.getByRole("button", { name: "Online", exact: true }).click();
  await page.getByRole("button", { name: "Inspect Open datasets" }).click();
  await page.evaluate(() => window.scrollTo(0, 0));

  if (MEDIA_DIR) {
    fs.mkdirSync(MEDIA_DIR, { recursive: true });
    await page.screenshot({ path: path.join(MEDIA_DIR, `${MEDIA_PREFIX}-desktop.png`), fullPage: true });
  }

  expect(monitors.consoleErrors).toEqual([]);
  expect(monitors.pageErrors).toEqual([]);
  expect(monitors.externalRequests).toEqual([]);
});

test("mobile 390x844 renders with zero horizontal overflow, zero external requests, and working interactions", async ({ page, baseURL }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const monitors = attachRuntimeMonitors(page, baseURL);

  await page.goto("/", { waitUntil: "networkidle" });
  await assertCleanCopyAndLayout(page);

  const mobileHeader = await page.evaluate(() => {
    const brand = document.querySelector<HTMLElement>(".brand-link")!.getBoundingClientRect();
    const actions = document.querySelector<HTMLElement>(".header-actions")!.getBoundingClientRect();
    const menuBtn = document.querySelector<HTMLElement>(".mobile-menu-btn")!.getBoundingClientRect();
    return {
      brandRight: brand.right,
      actionsLeft: actions.left,
      menuWidth: menuBtn.width,
      menuHeight: menuBtn.height,
    };
  });
  expect(mobileHeader.brandRight).toBeLessThanOrEqual(mobileHeader.actionsLeft - 8);
  expect(mobileHeader.menuWidth).toBeGreaterThanOrEqual(44);
  expect(mobileHeader.menuHeight).toBeGreaterThanOrEqual(44);

  await page.getByRole("button", { name: "Open navigation menu" }).click();
  await expect(page.locator("#mobile-nav-drawer")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.locator("#mobile-nav-drawer")).toBeHidden();

  await page.getByRole("button", { name: "Open navigation menu" }).click();
  await expect(page.locator("#mobile-nav-drawer")).toBeVisible();
  await page.getByRole("button", { name: "Close navigation menu" }).click();
  await expect(page.locator("#mobile-nav-drawer")).toBeHidden();

  await page.getByRole("tab", { name: "ck fit" }).click();
  await expect(page.getByTestId("cli-command-code")).toContainText("ck_core.cli fit qwen3-4b-q4_0 --mode infer-gguf --ctx 4096");
  await expect(page.getByTestId("cli-terminal-output")).toContainText("FIT verdict returned offline");
  await page.getByRole("button", { name: "Copy command" }).click();
  await expect(page.getByRole("button", { name: "Copied" })).toBeVisible();

  await page.getByRole("button", { name: "Offline", exact: true }).click();
  await expect(page.getByTestId("credible-exit-diagram")).toHaveAttribute("data-mode", "credible-exit");
  await expect(page.getByTestId("credible-exit-status")).toContainText("Coordinator offline");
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

test("honors prefers-reduced-motion cleanly", async ({ page, baseURL }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 1440, height: 900 });
  const monitors = attachRuntimeMonitors(page, baseURL);

  await page.goto("/", { waitUntil: "networkidle" });
  await assertCleanCopyAndLayout(page);

  const animationName = await page.locator(".arch-flow-line").first().evaluate((el) => window.getComputedStyle(el).animationName);
  expect(animationName).toBe("none");

  expect(monitors.consoleErrors).toEqual([]);
  expect(monitors.pageErrors).toEqual([]);
  expect(monitors.externalRequests).toEqual([]);
});

test("sticky header maintains invariant height and zero bounding-rect jitter after scrolling", async ({ page, baseURL }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const monitors = attachRuntimeMonitors(page, baseURL);

  await page.goto("/", { waitUntil: "networkidle" });

  const initial = await page.evaluate(() => {
    const header = document.querySelector<HTMLElement>(".site-header");
    if (!header) throw new Error("Missing .site-header");
    const rect = header.getBoundingClientRect();
    const cs = window.getComputedStyle(header);
    const activeAnimations = document
      .getAnimations()
      .filter((anim) => anim.playState === "running")
      .map((anim) => (anim instanceof CSSAnimation ? anim.animationName : anim.id || "unnamed"));
    return {
      top: rect.top,
      height: rect.height,
      transform: cs.transform,
      backfaceVisibility: cs.backfaceVisibility,
      isolation: cs.isolation,
      backdropFilter: cs.backdropFilter,
      activeAnimations,
    };
  });

  expect(initial.top).toBe(0);
  expect(initial.height).toBeCloseTo(69, 1);
  expect(initial.transform).not.toBe("none");
  expect(initial.backfaceVisibility).toBe("hidden");
  expect(initial.isolation).toBe("isolate");
  expect(initial.backdropFilter).toContain("blur(");
  expect(initial.activeAnimations).toEqual([]);

  for (const selector of ["#pillars", "#architecture"]) {
    const samples = await page.evaluate(async (targetSelector) => {
      const target = document.querySelector<HTMLElement>(targetSelector);
      const header = document.querySelector<HTMLElement>(".site-header");
      if (!target || !header) throw new Error(`Missing ${targetSelector} or .site-header`);
      window.scrollTo({ top: Math.max(0, target.offsetTop - 24), behavior: "instant" });
      const rects: { top: number; height: number; left: number; width: number }[] = [];
      for (let i = 0; i < 36; i++) {
        await new Promise<void>((resolve) => window.requestAnimationFrame(() => resolve()));
        const r = header.getBoundingClientRect();
        rects.push({ top: r.top, height: r.height, left: r.left, width: r.width });
      }
      const runningAnims = document.getAnimations().filter((a) => a.playState === "running").length;
      return { rects, scrollY: window.scrollY, runningAnims };
    }, selector);

    expect(samples.scrollY).toBeGreaterThan(200);
    expect(samples.runningAnims).toBe(0);
    expect(samples.rects).toHaveLength(36);

    const tops = samples.rects.map((r) => r.top);
    const heights = samples.rects.map((r) => r.height);
    const lefts = samples.rects.map((r) => r.left);
    expect(Math.max(...tops) - Math.min(...tops)).toBeLessThanOrEqual(0.01);
    expect(Math.max(...heights) - Math.min(...heights)).toBeLessThanOrEqual(0.01);
    expect(Math.max(...lefts) - Math.min(...lefts)).toBeLessThanOrEqual(0.01);
    expect(tops[0]).toBeCloseTo(0, 2);
    expect(heights[0]).toBeCloseTo(initial.height, 2);
  }

  expect(monitors.consoleErrors).toEqual([]);
  expect(monitors.pageErrors).toEqual([]);
  expect(monitors.externalRequests).toEqual([]);
});

test("tablet 768x1024 and intermediate widths render header cleanly with zero overlap and zero horizontal overflow", async ({ page, baseURL }) => {
  const monitors = attachRuntimeMonitors(page, baseURL);

  await page.setViewportSize({ width: 768, height: 1024 });
  await page.goto("/", { waitUntil: "networkidle" });
  await assertCleanCopyAndLayout(page);

  await expect(page.locator(".brand-group")).toHaveText("Common Knowledge");
  await expect(page.locator(".desktop-nav")).toBeHidden();
  await expect(page.locator(".mobile-menu-btn")).toBeVisible();

  const tabletMetrics = await page.evaluate(() => {
    const header = document.querySelector<HTMLElement>(".site-header")!;
    const brand = document.querySelector<HTMLElement>(".brand-link")!;
    const actions = document.querySelector<HTMLElement>(".header-actions")!;
    const menuBtn = document.querySelector<HTMLElement>(".mobile-menu-btn")!;
    return {
      headerHeight: header.getBoundingClientRect().height,
      brandRight: brand.getBoundingClientRect().right,
      actionsLeft: actions.getBoundingClientRect().left,
      menuWidth: menuBtn.getBoundingClientRect().width,
      menuHeight: menuBtn.getBoundingClientRect().height,
    };
  });
  expect(tabletMetrics.brandRight).toBeLessThanOrEqual(tabletMetrics.actionsLeft - 8);
  expect(tabletMetrics.menuWidth).toBeGreaterThanOrEqual(44);
  expect(tabletMetrics.menuHeight).toBeGreaterThanOrEqual(44);

  await page.getByRole("button", { name: "Open navigation menu" }).click();
  await expect(page.locator("#mobile-nav-drawer")).toBeVisible();
  const heightWithDrawer = await page.locator(".site-header").evaluate((el) => el.getBoundingClientRect().height);
  expect(heightWithDrawer).toBeCloseTo(tabletMetrics.headerHeight, 1);
  await page.keyboard.press("Escape");
  await expect(page.locator("#mobile-nav-drawer")).toBeHidden();

  for (const width of [901, 1024, 1140]) {
    await page.setViewportSize({ width, height: 900 });
    await assertCleanCopyAndLayout(page);
    await expect(page.locator(".desktop-nav")).toBeVisible();

    const layout = await page.evaluate(() => {
      const brand = document.querySelector<HTMLElement>(".brand-group")!.getBoundingClientRect();
      const nav = document.querySelector<HTMLElement>(".desktop-nav")!.getBoundingClientRect();
      const actions = document.querySelector<HTMLElement>(".header-actions")!.getBoundingClientRect();
      const navLinkHeights = Array.from(document.querySelectorAll<HTMLElement>(".nav-link")).map(
        (el) => el.getBoundingClientRect().height
      );
      return { brand, nav, actions, maxNavLinkHeight: Math.max(...navLinkHeights) };
    });
    expect(layout.brand.right).toBeLessThanOrEqual(layout.nav.left - 8);
    expect(layout.nav.right).toBeLessThanOrEqual(layout.actions.left - 8);
    expect(layout.maxNavLinkHeight).toBeLessThanOrEqual(32);
  }

  expect(monitors.consoleErrors).toEqual([]);
  expect(monitors.pageErrors).toEqual([]);
  expect(monitors.externalRequests).toEqual([]);
});

test("prerendered HTML, AIO endpoints, SEO metadata, JSON-LD, and strict style-src CSP pass with zero violations", async ({ page, baseURL }) => {
  const rawRes = await page.request.get("/");
  expect(rawRes.status()).toBe(200);
  const rawHtml = await rawRes.text();
  for (const marker of ["<header", "<main", "<h1", "<footer", "Knowledge should be free.", "ck fit", "Credible Exit", "Apache-2.0"]) {
    expect(rawHtml).toContain(marker);
  }
  expect(rawHtml).not.toContain('<div id="root"></div>');

  for (const assetPath of [
    "/llms.txt",
    "/llms-full.txt",
    "/robots.txt",
    "/sitemap.xml",
    "/manifest.json",
    "/og-image.png",
    "/apple-touch-icon.png",
    "/favicon-32x32.png",
    "/favicon.svg",
  ]) {
    const res = await page.request.get(assetPath);
    expect(res.status(), `Expected 200 for ${assetPath}`).toBe(200);
  }

  const llmsText = await (await page.request.get("/llms.txt")).text();
  expect(llmsText).toContain("https://ck.tools/");
  expect(llmsText).toContain("Apache-2.0");
  expect(llmsText).toContain("active experimental research track");
  expect(llmsText).toContain("0.00%");
  expect(llmsText).toContain("-1.5 pp");
  expect(llmsText).toContain("-25.0 pp");
  expect(llmsText).toContain("did not replicate");
  expect(llmsText.indexOf("32.1%")).toBeGreaterThan(-1);
  expect(llmsText.indexOf("27.46x")).toBeGreaterThan(llmsText.indexOf("32.1%"));
  expect(llmsText).not.toMatch(/\b(?:Phase 0|Stage 2|Track C|Wave [1-3]|Ring [1-3]|OL\d+|BEP 52|BEP 19)\b/);
  expect(llmsText).not.toContain("pkarr" + ".org");
  expect(llmsText).not.toMatch(/[\u2014\u2013\u2192]/);

  await page.setViewportSize({ width: 1440, height: 900 });
  const monitors = attachRuntimeMonitors(page, baseURL);
  await page.addInitScript(() => {
    window.addEventListener("securitypolicyviolation", (event) => {
      (window as unknown as { __cspViolations?: string[] }).__cspViolations = [
        ...((window as unknown as { __cspViolations?: string[] }).__cspViolations ?? []),
        `${event.violatedDirective}:${event.blockedURI}`,
      ];
    });
  });

  await page.goto("/", { waitUntil: "networkidle" });

  await expect(page.locator('meta[http-equiv="Content-Security-Policy"]')).toHaveAttribute("content", /style-src 'self'(?! 'unsafe-inline')/);
  await expect(page.locator('link[rel="canonical"]')).toHaveAttribute("href", "https://ck.tools/");
  await expect(page.locator('link[rel="alternate"][title="LLMs.txt"]')).toHaveAttribute("href", "https://ck.tools/llms.txt");
  await expect(page.locator('meta[property="og:url"]')).toHaveAttribute("content", "https://ck.tools/");
  await expect(page.locator('meta[property="og:image"]')).toHaveAttribute("content", "https://ck.tools/og-image.png");
  await expect(page.locator('meta[name="twitter:card"]')).toHaveAttribute("content", "summary_large_image");
  await expect(page.locator('link[rel="apple-touch-icon"]')).toHaveAttribute("href", "/apple-touch-icon.png");
  await expect(page.locator('link[rel="manifest"]')).toHaveAttribute("href", "/manifest.json");

  const jsonLd = await page.evaluate(() => {
    const node = document.querySelector('script[type="application/ld+json"]');
    return node ? JSON.parse(node.textContent ?? "{}") : null;
  });
  expect(jsonLd?.["@context"]).toBe("https://schema.org");
  const types = (jsonLd?.["@graph"] ?? []).map((entry: { "@type"?: string }) => entry["@type"]);
  expect(types).toEqual(expect.arrayContaining(["WebSite", "Organization", "SoftwareApplication"]));

  await page.getByRole("button", { name: "Copy command" }).click();
  const capturedViolations = await page.evaluate(
    () => (window as unknown as { __cspViolations?: string[] }).__cspViolations ?? []
  );
  expect(capturedViolations).toEqual([]);

  await expect(page.locator(".hero-section .btn-primary")).toHaveCSS("background-color", "rgb(245, 244, 240)");
  await expect(page.locator(".hero-section .btn-primary")).toHaveCSS("color", "rgb(9, 9, 11)");
  await expect(page.locator("html")).toHaveCSS("background-color", "rgb(9, 9, 11)");
  await expect(page.locator(".arch-node[aria-pressed=true]")).toHaveCSS("color", "rgb(240, 125, 73)");
  const styles = await page.evaluate(() => Array.from(document.styleSheets)
    .flatMap((sheet) => Array.from(sheet.cssRules, (rule) => rule.cssText)).join("\n"));
  const favicon = await (await page.request.get("/favicon.svg")).text();
  expect(favicon).toContain('<rect width="32" height="32" rx="6" fill="#09090b"/>');
  expect(favicon).toContain('d="M2 14V10A8 8 0 0 1 10 2H14A12 12 0 0 1 2 14Z"');
  expect(favicon).toContain('fill="#d97745" d="M16 10l6 6-6 6-6-6Z"');

  for (const selector of [".site-header .brand-link svg", ".site-footer .brand-link svg"]) {
    const mark = page.locator(selector);
    await expect(mark).toHaveAttribute("viewBox", "0 0 32 32");
    await expect(mark.locator("path")).toHaveCount(5);
    await expect(mark.locator('path[fill="#d97745"]')).toHaveAttribute("d", "M16 10l6 6-6 6-6-6Z");
  }

  const faq = await (await page.request.get("/faq")).text();
  const manifest = await (await page.request.get("/manifest.json")).text();
  expect([rawHtml, faq, styles, favicon, manifest].join("\n")).not.toMatch(
    /#(?:2dd4bf|4f8cff|ffb020)|(?:45,\s*212,\s*191|79,\s*140,\s*255|255,\s*176,\s*32)/i
  );

  expect(monitors.consoleErrors).toEqual([]);
  expect(monitors.pageErrors).toEqual([]);
  expect(monitors.externalRequests).toEqual([]);
});

async function assertCleanFaqCopyAndLayout(page: Page) {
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
  expect(renderedText).not.toContain("pkarr" + ".org");
  expect(renderedText).not.toMatch(/\b(?:Phase 0|Stage 2|Track C|Wave [1-3]|Ring [1-3]|OL\d+|BEP 52|BEP 19|Case [AC]|SCRUB-0\d|A-V4-NEG|C-0[1-7])\b/);

  const lower = renderedText.toLowerCase();
  for (const banned of ["prototype", "pre-production", "not audited", "early preview", "mixup", "open" + "ai"]) {
    expect(lower).not.toContain(banned);
  }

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

test("prerendered /faq page serves HTTP 200 with FAQPage JSON-LD, search, category filters, and zero CSP violations", async ({ page, baseURL }) => {
  for (const faqPath of ["/faq", "/faq/"]) {
    const res = await page.request.get(faqPath);
    expect(res.status(), `Expected 200 for ${faqPath}`).toBe(200);
    const html = await res.text();
    for (const marker of [
      "<header",
      "<main",
      "<h1",
      "<footer",
      "<details",
      "FAQ | Common Knowledge (ck)",
      "https://ck.tools/faq",
      '"@type": "FAQPage"',
      "How do I discover peers for model weights, datasets, and checkpoints?",
      "How do peers discover projects, experiments, and forks without a central registry?",
    ]) {
      expect(html).toContain(marker);
    }
    expect(html).not.toContain('<div id="root"></div>');
    expect(html).not.toContain("pkarr" + ".org");
  }

  const sitemap = await (await page.request.get("/sitemap.xml")).text();
  expect(sitemap).toContain("https://ck.tools/faq");

  const llms = await (await page.request.get("/llms.txt")).text();
  expect(llms).toContain("https://ck.tools/faq");

  const llmsFull = await (await page.request.get("/llms-full.txt")).text();
  expect(llmsFull).toContain("https://ck.tools/faq");
  expect(llmsFull).toContain("active experimental research track");
  expect(llmsFull).toContain("0.00%");
  expect(llmsFull).toContain("-1.5 pp");
  expect(llmsFull).toContain("-25.0 pp");
  expect(llmsFull).toContain("did not replicate");
  expect(llmsFull.indexOf("32.1%")).toBeGreaterThan(-1);
  expect(llmsFull.indexOf("27.46x")).toBeGreaterThan(llmsFull.indexOf("32.1%"));
  expect(llmsFull).not.toMatch(/\b(?:Phase 0|Stage 2|Track C|Wave [1-3]|Ring [1-3]|OL\d+|BEP 52|BEP 19)\b/);
  expect(llmsFull).not.toContain("ck_core.cli parity verify");
  expect(llmsFull).not.toContain("pkarr" + ".org");
  expect(llmsFull).not.toMatch(/[\u2014\u2013\u2192]/);

  await page.setViewportSize({ width: 1440, height: 900 });
  const monitors = attachRuntimeMonitors(page, baseURL);
  await page.addInitScript(() => {
    window.addEventListener("securitypolicyviolation", (event) => {
      (window as unknown as { __cspViolations?: string[] }).__cspViolations = [
        ...((window as unknown as { __cspViolations?: string[] }).__cspViolations ?? []),
        `${event.violatedDirective}:${event.blockedURI}`,
      ];
    });
  });

  await page.goto("/faq", { waitUntil: "networkidle" });
  await assertCleanFaqCopyAndLayout(page);

  await expect(page).toHaveTitle("FAQ | Common Knowledge (ck)");
  await expect(page.locator('link[rel="canonical"]')).toHaveAttribute("href", "https://ck.tools/faq");
  await expect(page.locator('meta[property="og:url"]')).toHaveAttribute("content", "https://ck.tools/faq");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Questions & answers.");

  const faqJsonLd = await page.evaluate(() => {
    const node = document.querySelector('script[type="application/ld+json"]');
    return node ? JSON.parse(node.textContent ?? "{}") : null;
  });
  expect(faqJsonLd?.["@context"]).toBe("https://schema.org");
  const faqNode = (faqJsonLd?.["@graph"] ?? []).find(
    (entry: { "@type"?: string }) => entry["@type"] === "FAQPage"
  );
  expect(faqNode).toBeTruthy();
  expect(faqNode.mainEntity).toHaveLength(20);
  for (const q of faqNode.mainEntity) {
    expect(q["@type"]).toBe("Question");
    expect(q.acceptedAnswer?.["@type"]).toBe("Answer");
    expect(typeof q.acceptedAnswer?.text).toBe("string");
    expect(q.acceptedAnswer.text.length).toBeGreaterThan(40);
    expect(llmsFull).toContain(q.name);
    expect(llmsFull).toContain(q["@id"]);
  }

  await expect(page.getByTestId("faq-results-count")).toHaveText("Showing 20 of 20 questions");

  // Category filtering
  await page.getByTestId("faq-filter-discovery-p2p").click();
  await expect(page.getByTestId("faq-results-count")).toHaveText("Showing 5 of 20 questions");
  await expect(page.getByTestId("faq-item-how-do-i-discover-peers")).toBeVisible();
  await expect(page.getByTestId("faq-item-how-do-peers-discover-projects")).toBeVisible();

  await page.getByTestId("faq-filter-pubky-sovereignty").click();
  await expect(page.getByTestId("faq-results-count")).toHaveText("Showing 4 of 20 questions");
  await expect(page.getByTestId("faq-item-how-does-ck-use-pubky-and-pkarr")).toBeVisible();

  await page.getByTestId("faq-filter-all").click();
  await expect(page.getByTestId("faq-results-count")).toHaveText("Showing 20 of 20 questions");

  // Search filtering and empty state reset
  const searchInput = page.getByTestId("faq-search-input");
  await searchInput.fill("Paykit");
  await expect(page.getByTestId("faq-results-count")).toHaveText("Showing 1 of 20 questions");
  await expect(page.getByTestId("faq-item-why-no-native-token-or-blockchain")).toBeVisible();

  await searchInput.fill("xyznonexistentterm");
  await expect(page.getByTestId("faq-empty-state")).toBeVisible();
  await page.getByRole("button", { name: "Clear search and filters" }).click();
  await expect(page.getByTestId("faq-results-count")).toHaveText("Showing 20 of 20 questions");

  // Collapse all / Expand all and anchor link copy
  const toggleAllBtn = page.getByTestId("faq-toggle-all");
  await expect(page.locator("details[open]")).toHaveCount(1);
  await expect(toggleAllBtn).toHaveText("Expand all");
  await toggleAllBtn.click();
  await expect(page.locator("details[open]")).toHaveCount(20);
  await expect(toggleAllBtn).toHaveText("Collapse all");
  await toggleAllBtn.click();
  await expect(toggleAllBtn).toHaveText("Expand all");
  await expect(page.getByTestId("faq-item-how-do-i-discover-peers")).not.toHaveAttribute("open", "");
  await toggleAllBtn.click();
  await expect(toggleAllBtn).toHaveText("Collapse all");
  await expect(page.getByTestId("faq-item-how-do-i-discover-peers")).toHaveAttribute("open", "");

  await page.getByTestId("faq-copy-how-do-i-discover-peers").click();
  await expect(page.getByTestId("faq-copy-how-do-i-discover-peers")).toContainText("Link copied");

  const faqExp1 = page.getByTestId("faq-item-consumer-gpus-over-residential-internet");
  const faqExp1Text = await faqExp1.innerText();
  expect(faqExp1Text.indexOf("32.1%")).toBeGreaterThan(-1);
  expect(faqExp1Text.indexOf("27.46x")).toBeGreaterThan(faqExp1Text.indexOf("32.1%"));
  await expect(faqExp1).toContainText("experimental research track");
  await expect(faqExp1).toContainText("four 24 GB");
  await expect(faqExp1).toContainText("Byzantine-robust");
  const faqExp2 = page.getByTestId("faq-item-can-i-train-adapters-rag-post-training");
  await expect(faqExp2).toContainText("21.64%");
  await expect(faqExp2).toContainText("+27.62%");
  await expect(faqExp2).toContainText("0.00%");
  await expect(faqExp2).toContainText("v2");
  await expect(faqExp2).toContainText("+5.5 pp");
  await expect(faqExp2).toContainText("v3");
  await expect(faqExp2).toContainText("-6.0 pp");
  await expect(faqExp2).toContainText("-20.0 pp");
  await expect(faqExp2).toContainText("cffba0c4...");
  await expect(faqExp2).toContainText("-1.5 pp");
  await expect(faqExp2).toContainText("-25.0 pp");
  await expect(faqExp2).toContainText("did not replicate");
  await expect(faqExp2).toContainText("1,182-chunk");
  await expect(page.getByTestId("faq-item-what-happens-if-coordinator-disappears")).toContainText("834 KB");
  await expect(page.getByTestId("faq-item-what-happens-if-coordinator-disappears")).toContainText("separate GPU harness");
  await expect(page.getByTestId("faq-item-how-do-i-discover-peers")).toContainText("mirror.example.org");

  const capturedViolations = await page.evaluate(
    () => (window as unknown as { __cspViolations?: string[] }).__cspViolations ?? []
  );
  expect(capturedViolations).toEqual([]);

  // Verify 0.00px sticky-header scroll stability on /faq
  const headerSamples = await page.evaluate(async () => {
    const header = document.querySelector<HTMLElement>(".site-header")!;
    const target = document.getElementById("what-is-three-tier-permissive-licensing")!;
    window.scrollTo({ top: Math.max(0, target.offsetTop - 24), behavior: "instant" });
    const rects: { top: number; height: number; left: number }[] = [];
    for (let i = 0; i < 36; i++) {
      await new Promise<void>((resolve) => window.requestAnimationFrame(() => resolve()));
      const r = header.getBoundingClientRect();
      rects.push({ top: r.top, height: r.height, left: r.left });
    }
    return { rects, scrollY: window.scrollY };
  });
  expect(headerSamples.scrollY).toBeGreaterThan(200);
  const tops = headerSamples.rects.map((r) => r.top);
  const heights = headerSamples.rects.map((r) => r.height);
  const lefts = headerSamples.rects.map((r) => r.left);
  expect(Math.max(...tops) - Math.min(...tops)).toBeLessThanOrEqual(0.01);
  expect(Math.max(...heights) - Math.min(...heights)).toBeLessThanOrEqual(0.01);
  expect(Math.max(...lefts) - Math.min(...lefts)).toBeLessThanOrEqual(0.01);
  expect(tops[0]).toBeCloseTo(0, 2);
  expect(heights[0]).toBeCloseTo(69, 1);

  if (MEDIA_DIR) {
    fs.mkdirSync(MEDIA_DIR, { recursive: true });
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({ path: path.join(MEDIA_DIR, `${MEDIA_PREFIX}-faq-desktop.png`), fullPage: true });
  }

  expect(monitors.consoleErrors).toEqual([]);
  expect(monitors.pageErrors).toEqual([]);
  expect(monitors.externalRequests).toEqual([]);
});

test("shared FAQ links reveal the requested answer, even after a search hides it", async ({ page, context, baseURL }) => {
  const monitors = attachRuntimeMonitors(page, baseURL);
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.setViewportSize({ width: 390, height: 844 });
  for (const [id, expected] of [
    ["how-do-ai-agents-participate", "documentation_bundle"],
    ["what-network-metadata-is-visible", "--ack-ip-exposure"],
    ["what-if-a-signing-key-is-compromised", "PublisherDelegation"],
    ["can-i-trust-search-results", "Conflict quarantine"],
  ]) {
    await page.goto(`/faq#${id}`);
    const answer = page.getByTestId(`faq-item-${id}`);
    await expect(answer).toHaveAttribute("open", "");
    await expect(answer.locator("summary")).toBeInViewport();
    await expect(answer).toContainText(expected);
    await page.getByTestId(`faq-copy-${id}`).click();
    await expect(page.getByTestId(`faq-copy-${id}`)).toContainText("Link copied");
    expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(`https://ck.tools/faq#${id}`);
    await page.getByTestId("faq-search-input").fill("Paykit");
    await expect(answer).toHaveCount(0);
  }
  await assertCleanFaqCopyAndLayout(page);
  expect(monitors).toEqual({ consoleErrors: [], pageErrors: [], externalRequests: [] });
});

test("client navigation transitions cleanly between / and /faq on desktop and 390x844 mobile", async ({ page, baseURL }) => {
  const monitors = attachRuntimeMonitors(page, baseURL);

  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/", { waitUntil: "networkidle" });

  // Navigate Home to FAQ via bottom CTA
  await page.getByTestId("home-faq-cta").click();
  await expect(page).toHaveURL(/\/faq$/);
  await expect(page).toHaveTitle("FAQ | Common Knowledge (ck)");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Questions & answers.");
  await assertCleanFaqCopyAndLayout(page);

  // Navigate FAQ back to Home via brand link
  await page.locator(".site-header .brand-link").click();
  await expect(page).toHaveURL(/\/$/);
  await expect(page).toHaveTitle("Common Knowledge | Free Knowledge with Open-Source AI");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Open-source AI, built together.");
  await assertCleanCopyAndLayout(page);

  // Navigate Home to FAQ via header nav, test browser history popstate, then back to /#pillars
  await page.locator('.desktop-nav a[href="/faq"]').click();
  await expect(page).toHaveURL(/\/faq$/);
  await page.goBack();
  await expect(page).toHaveURL(/\/$/);
  await expect(page).toHaveTitle("Common Knowledge | Free Knowledge with Open-Source AI");
  await page.goForward();
  await expect(page).toHaveURL(/\/faq$/);
  await expect(page).toHaveTitle("FAQ | Common Knowledge (ck)");
  await page.locator('.desktop-nav a[href="/#pillars"]').click();
  await expect(page).toHaveURL(/\/#pillars$/);
  await expect(page.locator("#pillars-heading")).toBeVisible();

  // Verify mobile 390x844 header clearance and zero overflow on /faq
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/faq", { waitUntil: "networkidle" });
  await assertCleanFaqCopyAndLayout(page);

  if (MEDIA_DIR) {
    fs.mkdirSync(MEDIA_DIR, { recursive: true });
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({ path: path.join(MEDIA_DIR, `${MEDIA_PREFIX}-faq-mobile.png`), fullPage: true });
  }

  const mobileHeader = await page.evaluate(() => {
    const brand = document.querySelector<HTMLElement>(".brand-link")!.getBoundingClientRect();
    const actions = document.querySelector<HTMLElement>(".header-actions")!.getBoundingClientRect();
    const menuBtn = document.querySelector<HTMLElement>(".mobile-menu-btn")!.getBoundingClientRect();
    return {
      brandRight: brand.right,
      actionsLeft: actions.left,
      menuWidth: menuBtn.width,
      menuHeight: menuBtn.height,
    };
  });
  expect(mobileHeader.brandRight).toBeLessThanOrEqual(mobileHeader.actionsLeft - 8);
  expect(mobileHeader.menuWidth).toBeGreaterThanOrEqual(44);
  expect(mobileHeader.menuHeight).toBeGreaterThanOrEqual(44);

  // Mobile drawer navigation from /faq back to /
  await page.getByRole("button", { name: "Open navigation menu" }).click();
  await expect(page.locator("#mobile-nav-drawer")).toBeVisible();
  await page.locator('#mobile-nav-drawer a[href="/#quickstart"]').click();
  await expect(page.locator("#mobile-nav-drawer")).toBeHidden();
  await expect(page).toHaveURL(/\/#quickstart$/);
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Open-source AI, built together.");

  expect(monitors.consoleErrors).toEqual([]);
  expect(monitors.pageErrors).toEqual([]);
  expect(monitors.externalRequests).toEqual([]);
});

