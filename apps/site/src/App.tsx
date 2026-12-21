// SPDX-License-Identifier: Apache-2.0
import { CliStudio } from "./components/CliStudio";
import { CredibleExitExplorer } from "./components/CredibleExitExplorer";
import { Header } from "./components/Header";
import { HeroArchitecture } from "./components/HeroArchitecture";
import { BrandMark, GitHubIcon, PillarIcon } from "./components/Icons";
import { ThreeRingsSection } from "./components/ThreeRingsSection";
import { GITHUB_REPO_URL, PRODUCT_PILLARS, PUBKY_ORG_URL } from "./data/siteContent";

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
                <span>Synonym Independent Intelligence</span>
                <span aria-hidden="true">|</span>
                <span>Pubky Native</span>
              </div>

              <h1 id="hero-heading" className="hero-title">
                Independent Intelligence,{" "}
                <span className="hero-title-accent">Verifiable on Pubky</span>
              </h1>

              <p className="hero-thesis">
                Open models, open datasets, and peer-to-peer AI artifacts that belong to everyone and survive any single operator disappearing. Signed by their authors on open Pubky homeservers, distributed over BitTorrent v2 and HTTPS mirrors, and served privately on hardware you own.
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
                  <span className="proof-label">Ring 1 core and weights</span>
                </div>
                <div className="proof-metric">
                  <span className="proof-value">BitTorrent v2 + HTTPS</span>
                  <span className="proof-label">Mainline DHT peer swarms</span>
                </div>
                <div className="proof-metric">
                  <span className="proof-value">Zero Cloud Lock-In</span>
                  <span className="proof-label">Offline loopback serving</span>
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
              <p className="section-eyebrow">Four Product Pillars</p>
              <h2 id="pillars-heading" className="section-title">
                Verifiable from dataset curation to offline inference
              </h2>
              <p className="section-subtitle">
                Common Knowledge decouples identity and provenance, collaborative compute, and bulk artifact delivery so every model remains auditable, resumable, and yours to run.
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
              <a href="#top" className="brand-link">
                <BrandMark />
                <span>Common Knowledge</span>
              </a>
              <p className="footer-tagline">
                Synonym&apos;s Independent Intelligence product. Open models, open datasets, and verifiable peer-to-peer AI built to outlast any single operator.
              </p>
            </div>

            <nav className="footer-links" aria-label="Footer navigation">
              <a href="#quickstart" className="footer-link">
                Quickstart
              </a>
              <a href="#pillars" className="footer-link">
                Architecture
              </a>
              <a href="#credible-exit" className="footer-link">
                Credible Exit
              </a>
              <a href="#open-source" className="footer-link">
                Open Source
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
            <span>Licensed under Apache-2.0 | BitcoinErrorLog/common-knowledge</span>
            <span>Self-contained static build. Zero external fonts, zero trackers, zero cookies.</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
