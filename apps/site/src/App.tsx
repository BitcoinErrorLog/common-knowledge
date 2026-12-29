// SPDX-License-Identifier: Apache-2.0
import { useEffect, useState, type MouseEvent } from "react";
import { flushSync } from "react-dom";
import { CliStudio } from "./components/CliStudio";
import { CredibleExitExplorer } from "./components/CredibleExitExplorer";
import { FaqPage } from "./components/FaqPage";
import { Header } from "./components/Header";
import { HeroArchitecture } from "./components/HeroArchitecture";
import { ArrowIcon, BrandMark } from "./components/Icons";
import { ThreeRingsSection } from "./components/ThreeRingsSection";
import { VerifiedProofsSection } from "./components/VerifiedProofsSection";
import { FAQ_PAGE_META } from "./data/faqContent";
import { GITHUB_REPO_URL, PRODUCT_PILLARS, PUBKY_ORG_URL, SITE_URL } from "./data/siteContent";
import { normalizeRoute, parseInternalHref, scrollToTarget } from "./lib/router";

const HOME_META = {
  title: "Common Knowledge | Free Knowledge with Open-Source AI",
  description: "Build open-source AI together. Verify, merge, evaluate and share open models, adapters and datasets across a distributed network, then run or fork them on hardware you own.",
  canonicalUrl: `${SITE_URL}/`,
};

export interface AppProps {
  initialPath?: string;
}

export function App({ initialPath }: AppProps) {
  const [route, setRoute] = useState(() => normalizeRoute(initialPath ?? window.location.pathname));

  useEffect(() => {
    const meta = route === "faq" ? FAQ_PAGE_META : HOME_META;
    document.title = meta.title;
    const canonical = document.querySelector<HTMLLinkElement>('link[rel="canonical"]');
    if (canonical) canonical.href = meta.canonicalUrl;
    const description = document.querySelector<HTMLMetaElement>('meta[name="description"]');
    if (description) description.content = meta.description;
  }, [route]);

  useEffect(() => {
    function handlePopState() {
      flushSync(() => setRoute(normalizeRoute(window.location.pathname)));
      scrollToTarget(window.location.hash.slice(1));
    }
    window.addEventListener("popstate", handlePopState);
    return () => window.removeEventListener("popstate", handlePopState);
  }, []);

  function navigate(href: string, event: MouseEvent<HTMLAnchorElement>) {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const target = parseInternalHref(href);
    if (!target) return;
    event.preventDefault();
    if (window.location.pathname + window.location.hash !== href) window.history.pushState({}, "", href);
    if (route !== target.route) {
      flushSync(() => setRoute(target.route));
      document.getElementById("main-content")?.focus({ preventScroll: true });
      window.scrollTo({ top: 0, behavior: "instant" });
    }
    scrollToTarget(target.hash);
  }

  return (
    <div id="top">
      <a href="#main-content" className="skip-link">Skip to main content</a>
      <Header currentRoute={route} onNavigate={navigate} />
      <main id="main-content" tabIndex={-1}>
        {route === "faq" ? <FaqPage onNavigate={navigate} /> : (
          <>
            <section className="hero-section" aria-labelledby="hero-heading">
              <div className="container hero-grid">
                <div className="hero-copy">
                  <p className="eyebrow">Distributed open AI network</p>
                  <h1 id="hero-heading">Open-source AI,<br /> built <em>together.</em></h1>
                  <p className="hero-thesis">
                    Knowledge should be free. Common Knowledge is a distributed network for verifiable, forkable open models, merged adapters, datasets and sealed evaluations you can verify offline and run on hardware you own.
                  </p>
                  <div className="actions">
                    <a href="/#quickstart" className="btn btn-primary" onClick={(event) => navigate("/#quickstart", event)}>
                      Get started <ArrowIcon />
                    </a>
                    <a href="/#architecture" className="text-link" onClick={(event) => navigate("/#architecture", event)}>
                      How it works
                    </a>
                  </div>
                </div>
                <HeroArchitecture />
              </div>
            </section>

            <CliStudio />

            <section id="pillars" className="section" aria-labelledby="pillars-heading">
              <div className="container split">
                <div>
                  <p className="eyebrow">Principles</p>
                  <h2 id="pillars-heading">Open weights are <em>only the start.</em></h2>
                  <p className="intro">To build on someone else’s work, you need to know where the data came from, how the model learned and what changed between releases.</p>
                </div>
                <div className="rail">
                  {PRODUCT_PILLARS.map(({ title, description }, i) => (
                    <article key={title}>
                      <span className="index">0{i + 1}</span>
                      <div><h3>{title}</h3><p>{description}</p></div>
                    </article>
                  ))}
                </div>
              </div>
            </section>
            <CredibleExitExplorer />
            <ThreeRingsSection />
            <VerifiedProofsSection />
            <section className="section" aria-labelledby="faq-callout-heading">
              <div className="container callout">
                <h2 id="faq-callout-heading">How does it <em>all fit together?</em></h2>
                <a href="/faq" className="btn btn-primary" data-testid="home-faq-cta" onClick={(event) => navigate("/faq", event)}>
                  Read the FAQ <ArrowIcon />
                </a>
              </div>
            </section>
          </>
        )}
      </main>
      <footer className="site-footer">
        <div className="container footer-row">
          <a href="/" className="brand-link" onClick={(event) => navigate("/", event)}>
            <BrandMark /> Common Knowledge
          </a>
          <nav aria-label="Footer navigation">
            <a href="/#proofs" onClick={(event) => navigate("/#proofs", event)}>Proofs</a>
            <a href="/#open-source" onClick={(event) => navigate("/#open-source", event)}>Apache-2.0</a>
            <a href="/faq" onClick={(event) => navigate("/faq", event)}>FAQ</a>
            <a href={PUBKY_ORG_URL}>Pubky</a>
            <a href={GITHUB_REPO_URL}>GitHub</a>
          </nav>
        </div>
      </footer>
    </div>
  );
}
