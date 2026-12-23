// SPDX-License-Identifier: Apache-2.0
import { useCallback, useEffect, useState, type MouseEvent } from "react";
import { CliStudio } from "./components/CliStudio";
import { CredibleExitExplorer } from "./components/CredibleExitExplorer";
import { FaqPage } from "./components/FaqPage";
import { Header } from "./components/Header";
import { HeroArchitecture } from "./components/HeroArchitecture";
import { BrandMark, GitHubIcon, PillarIcon } from "./components/Icons";
import { ThreeRingsSection } from "./components/ThreeRingsSection";
import { FAQ_PAGE_META } from "./data/faqContent";
import {
  GITHUB_REPO_URL,
  PRODUCT_PILLARS,
  PUBKY_ORG_URL,
  SITE_DOMAIN,
  SITE_URL,
} from "./data/siteContent";
import {
  normalizeRoute,
  parseInternalHref,
  scrollToTarget,
  type RouteId,
} from "./lib/router";

const HOME_TITLE = "Common Knowledge | Free Knowledge with Open-Source AI";
const HOME_DESCRIPTION =
  "Collaboratively train, merge, benchmark, verify, fork, and locally run Apache-2.0 open-source AI models with zero gatekeepers, zero tokens, and credible exit.";

export interface AppProps {
  initialPath?: string;
}

function resolveInitialRoute(initialPath?: string): RouteId {
  if (typeof initialPath === "string") {
    return normalizeRoute(initialPath);
  }
  if (typeof window !== "undefined") {
    return normalizeRoute(window.location.pathname);
  }
  return "home";
}

function syncDocumentHead(route: RouteId): void {
  if (typeof document === "undefined") return;
  const isFaq = route === "faq";
  document.title = isFaq ? FAQ_PAGE_META.title : HOME_TITLE;
  const desc = document.querySelector<HTMLMetaElement>('meta[name="description"]');
  if (desc) {
    desc.content = isFaq ? FAQ_PAGE_META.description : HOME_DESCRIPTION;
  }
  const canonical = document.querySelector<HTMLLinkElement>('link[rel="canonical"]');
  if (canonical) {
    canonical.href = isFaq ? FAQ_PAGE_META.canonicalUrl : `${SITE_URL}/`;
  }
}

export function App({ initialPath }: AppProps) {
  const [route, setRoute] = useState<RouteId>(() => resolveInitialRoute(initialPath));

  useEffect(() => {
    syncDocumentHead(route);
  }, [route]);

  useEffect(() => {
    function handlePopState() {
      const nextRoute = normalizeRoute(window.location.pathname);
      const nextHash = window.location.hash.replace(/^#/, "");
      setRoute(nextRoute);
      window.requestAnimationFrame(() => {
        if (nextHash) {
          scrollToTarget(nextHash);
        } else {
          window.scrollTo({ top: 0, behavior: "instant" });
        }
      });
    }
    window.addEventListener("popstate", handlePopState);
    return () => window.removeEventListener("popstate", handlePopState);
  }, []);

  const handleNavigate = useCallback(
    (href: string, event: MouseEvent<HTMLAnchorElement>) => {
      if (
        event.defaultPrevented ||
        event.button !== 0 ||
        event.metaKey ||
        event.ctrlKey ||
        event.shiftKey ||
        event.altKey
      ) {
        return;
      }
      const parsed = parseInternalHref(href);
      if (!parsed) return;

      event.preventDefault();
      const targetUrl = parsed.hash ? `${parsed.pathname}#${parsed.hash}` : parsed.pathname;

      if (parsed.route !== route) {
        window.history.pushState({}, "", targetUrl);
        setRoute(parsed.route);
        window.requestAnimationFrame(() => {
          if (parsed.hash) {
            scrollToTarget(parsed.hash);
          } else {
            window.scrollTo({ top: 0, behavior: "instant" });
          }
        });
        return;
      }

      if (window.location.pathname + window.location.hash !== targetUrl) {
        window.history.pushState({}, "", targetUrl);
      }
      scrollToTarget(parsed.hash);
    },
    [route]
  );

  return (
    <div id="top" className="page-shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <Header currentRoute={route} onNavigate={handleNavigate} />

      <main id="main-content">
        {route === "faq" ? (
          <FaqPage onNavigate={handleNavigate} />
        ) : (
          <>
            <section className="hero-section" aria-labelledby="hero-heading">
              <div className="container hero-grid">
                <div>
                  <div className="kicker">
                    <span>Free Knowledge</span>
                    <span aria-hidden="true">|</span>
                    <span>Distributed Open-Source AI</span>
                  </div>

                  <h1 id="hero-heading" className="hero-title">
                    Free Knowledge Through{" "}
                    <span className="hero-title-accent">Distributed Open-Source AI</span>
                  </h1>

                  <p className="hero-thesis">
                    An unstoppable open-source AI commons where contributors collaboratively train, merge, benchmark, verify, fork, and locally run Apache-2.0 models with zero gatekeepers, zero tokens, and zero platform lock-in.
                  </p>

                  <div className="hero-ctas">
                    <a
                      href="/#quickstart"
                      className="btn btn-primary"
                      onClick={(event) => handleNavigate("/#quickstart", event)}
                    >
                      Quickstart with ck
                    </a>
                    <a
                      href="/#credible-exit"
                      className="btn btn-secondary"
                      onClick={(event) => handleNavigate("/#credible-exit", event)}
                    >
                      How Credible Exit Works
                    </a>
                    <a
                      href={GITHUB_REPO_URL}
                      className="btn btn-ghost"
                      target="_blank"
                      rel="noopener noreferrer"
                    >
                      <GitHubIcon />
                      <span>GitHub Repository</span>
                    </a>
                  </div>

                  <div className="hero-proof-strip" aria-label="Core guarantees">
                    <div className="proof-metric">
                      <span className="proof-value">100% Apache-2.0</span>
                      <span className="proof-label">Open code, datasets, and weights</span>
                    </div>
                    <div className="proof-metric">
                      <span className="proof-value">Collaborative Work</span>
                      <span className="proof-label">Train, merge, verify, and fork</span>
                    </div>
                    <div className="proof-metric">
                      <span className="proof-value">Zero Gatekeepers</span>
                      <span className="proof-label">Zero tokens, zero cloud lock-in</span>
                    </div>
                  </div>
                </div>

                <HeroArchitecture />
              </div>
            </section>

            <CliStudio />

            <section id="pillars" className="section" aria-labelledby="pillars-heading">
              <div className="container">
                <div className="section-header">
                  <p className="section-eyebrow">The Open-AI Commons</p>
                  <h2 id="pillars-heading" className="section-title">
                    Freeing knowledge through collaborative distributed work
                  </h2>
                  <p className="section-subtitle">
                    Humanity&apos;s shared intelligence belongs in an open commons, not behind proprietary APIs or token tolls. Common Knowledge turns every stage of model creation into verifiable, forkable public work.
                  </p>
                </div>

                <div className="pillars-grid">
                  {PRODUCT_PILLARS.map((pillar) => (
                    <article key={pillar.id} className="pillar-card">
                      <div className="pillar-top">
                        <span className="pillar-icon-wrap">
                          <PillarIcon id={pillar.id} />
                        </span>
                        <span className="pillar-index">{pillar.number}</span>
                      </div>
                      <h3 className="pillar-title">{pillar.title}</h3>
                      <p className="pillar-desc">{pillar.description}</p>
                      <p className="pillar-detail">{pillar.detail}</p>
                    </article>
                  ))}
                </div>
              </div>
            </section>

            <CredibleExitExplorer />

            <ThreeRingsSection />

            <section
              id="faq-callout"
              className="section section-faq-callout"
              aria-labelledby="faq-callout-heading"
            >
              <div className="container">
                <div className="faq-callout-card">
                  <div>
                    <p className="section-eyebrow section-eyebrow-amber">Technical FAQ</p>
                    <h2 id="faq-callout-heading" className="faq-callout-title">
                      Deep dive into peer discovery, training trade-offs, and architecture choices
                    </h2>
                    <p className="faq-callout-copy">
                      Read first-principles answers on how peers discover weights and projects without central registries, why Common Knowledge uses BitTorrent v2 and zero-pickle formats, how consumer GPUs handle disconnects, and how Credible Exit works end to end.
                    </p>
                  </div>
                  <div className="faq-callout-actions">
                    <a
                      href="/faq"
                      className="btn btn-primary"
                      data-testid="home-faq-cta"
                      onClick={(event) => handleNavigate("/faq", event)}
                    >
                      Explore full technical FAQ
                    </a>
                  </div>
                </div>
              </div>
            </section>
          </>
        )}
      </main>

      <footer className="site-footer">
        <div className="container">
          <div className="footer-grid">
            <div className="footer-brand">
              <div className="footer-brand-row">
                <a
                  href="/"
                  className="brand-link"
                  onClick={(event) => handleNavigate("/", event)}
                >
                  <BrandMark />
                  <span>Common Knowledge</span>
                </a>
                <span className="domain-tag">{SITE_DOMAIN}</span>
              </div>
              <p className="footer-tagline">
                An open-source AI commons under Apache-2.0. Freeing knowledge through distributed training, collaborative evaluation, peer-to-peer distribution, and local execution.
              </p>
            </div>

            <nav className="footer-links" aria-label="Footer navigation">
              <a
                href="/#quickstart"
                className="footer-link"
                onClick={(event) => handleNavigate("/#quickstart", event)}
              >
                Quickstart
              </a>
              <a
                href="/#pillars"
                className="footer-link"
                onClick={(event) => handleNavigate("/#pillars", event)}
              >
                Why Open AI
              </a>
              <a
                href="/#architecture"
                className="footer-link"
                onClick={(event) => handleNavigate("/#architecture", event)}
              >
                How It Works
              </a>
              <a
                href="/#credible-exit"
                className="footer-link"
                onClick={(event) => handleNavigate("/#credible-exit", event)}
              >
                Credible Exit
              </a>
              <a
                href="/#open-source"
                className="footer-link"
                onClick={(event) => handleNavigate("/#open-source", event)}
              >
                Apache-2.0
              </a>
              <a
                href="/faq"
                className="footer-link"
                aria-current={route === "faq" ? "page" : undefined}
                onClick={(event) => handleNavigate("/faq", event)}
              >
                FAQ
              </a>
              <a
                href={GITHUB_REPO_URL}
                className="footer-link"
                target="_blank"
                rel="noopener noreferrer"
              >
                GitHub
              </a>
              <a
                href={PUBKY_ORG_URL}
                className="footer-link"
                target="_blank"
                rel="noopener noreferrer"
              >
                Pubky
              </a>
            </nav>
          </div>

          <div className="footer-meta">
            <span>{`${SITE_DOMAIN} | Licensed under Apache-2.0 | BitcoinErrorLog/common-knowledge`}</span>
            <span>Self-contained static build. Zero external fonts, zero trackers, zero cookies.</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
