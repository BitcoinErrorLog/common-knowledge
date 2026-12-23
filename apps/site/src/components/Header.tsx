// SPDX-License-Identifier: Apache-2.0
import { useEffect, useRef, useState } from "react";
import { GITHUB_REPO_URL, SITE_DOMAIN } from "../data/siteContent";
import { BrandMark, GitHubIcon, MenuIcon } from "./Icons";

const NAV_ITEMS = [
  { href: "#quickstart", label: "Quickstart" },
  { href: "#pillars", label: "Why Open AI" },
  { href: "#architecture", label: "How It Works" },
  { href: "#open-source", label: "Apache-2.0" },
];

export function Header() {
  const [menuOpen, setMenuOpen] = useState(false);
  const toggleRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!menuOpen) return;
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setMenuOpen(false);
        toggleRef.current?.focus();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [menuOpen]);

  return (
    <header className="site-header">
      <div className="container header-inner">
        <div className="brand-group">
          <a href="#top" className="brand-link" aria-label="Common Knowledge home">
            <BrandMark />
            <span>Common Knowledge</span>
          </a>
          <span className="header-domain-pill">{SITE_DOMAIN}</span>
          <span className="ecosystem-badge">
            <span className="ecosystem-dot" aria-hidden="true" />
            Open-Source AI Commons
          </span>
        </div>

        <nav className="desktop-nav" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => (
            <a key={item.href} href={item.href} className="nav-link">
              {item.label}
            </a>
          ))}
        </nav>

        <div className="header-actions">
          <a
            href={GITHUB_REPO_URL}
            className="header-github"
            aria-label="GitHub repository"
            target="_blank"
            rel="noopener noreferrer"
          >
            <GitHubIcon />
            <span>GitHub</span>
          </a>
          <button
            ref={toggleRef}
            type="button"
            className="mobile-menu-btn"
            aria-label={menuOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={menuOpen}
            aria-controls={menuOpen ? "mobile-nav-drawer" : undefined}
            onClick={() => setMenuOpen((prev) => !prev)}
          >
            <MenuIcon open={menuOpen} />
          </button>
        </div>
      </div>

      {menuOpen && (
        <nav id="mobile-nav-drawer" className="mobile-drawer" aria-label="Mobile navigation">
          <div className="container mobile-drawer-links">
            {NAV_ITEMS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                className="mobile-drawer-link"
                onClick={() => setMenuOpen(false)}
              >
                {item.label}
              </a>
            ))}
          </div>
        </nav>
      )}
    </header>
  );
}
