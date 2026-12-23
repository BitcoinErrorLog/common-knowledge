// SPDX-License-Identifier: Apache-2.0
import { CliStudio } from "./components/CliStudio";
import { CredibleExitExplorer } from "./components/CredibleExitExplorer";
import { Header } from "./components/Header";
import { HeroArchitecture } from "./components/HeroArchitecture";
import { BrandMark, GitHubIcon, PillarIcon } from "./components/Icons";
import { ThreeRingsSection } from "./components/ThreeRingsSection";
import { GITHUB_REPO_URL, PRODUCT_PILLARS, PUBKY_ORG_URL, SITE_DOMAIN } from "./data/siteContent";

export function App() {
  return (
    <div id="top" className="page-shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <Header />

      <main id="main-content">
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
                <a href="#quickstart" className="btn btn-primary">
                  Quickstart with ck
                </a>
                <a href="#credible-exit" className="btn btn-secondary">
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
      </main>

      <footer className="site-footer">
        <div className="container">
          <div className="footer-grid">
            <div className="footer-brand">
              <div className="footer-brand-row">
                <a href="#top" className="brand-link">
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
              <a href="#quickstart" className="footer-link">
                Quickstart
              </a>
              <a href="#pillars" className="footer-link">
                Why Open AI
              </a>
              <a href="#architecture" className="footer-link">
                How It Works
              </a>
              <a href="#credible-exit" className="footer-link">
                Credible Exit
              </a>
              <a href="#open-source" className="footer-link">
                Apache-2.0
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
