// SPDX-License-Identifier: Apache-2.0
import { useEffect, useRef, useState, type MouseEvent } from "react";
import { GITHUB_REPO_URL, SITE_DOMAIN } from "../data/siteContent";
import type { RouteId } from "../lib/router";
import { BrandMark, GitHubIcon, MenuIcon } from "./Icons";

interface HeaderProps {
  currentRoute: RouteId;
  onNavigate: (href: string, event: MouseEvent<HTMLAnchorElement>) => void;
}

const NAV_ITEMS = [
  { href: "/#quickstart", label: "Quickstart", route: "home" as const },
  { href: "/#pillars", label: "Why Open AI", route: "home" as const },
  { href: "/#architecture", label: "How It Works", route: "home" as const },
  { href: "/#open-source", label: "Apache-2.0", route: "home" as const },
  { href: "/faq", label: "FAQ", route: "faq" as const },
];

export function Header({ currentRoute, onNavigate }: HeaderProps) {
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

  function handleNavClick(href: string, event: MouseEvent<HTMLAnchorElement>) {
    setMenuOpen(false);
    onNavigate(href, event);
  }

  return (
    <header className="site-header">
      <div className="container header-inner">
        <div className="brand-group">
          <a
            href="/"
            className="brand-link"
            aria-label="Common Knowledge home"
            onClick={(event) => handleNavClick("/", event)}
          >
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
          {NAV_ITEMS.map((item) => {
            const isActiveFaq = item.route === "faq" && currentRoute === "faq";
            return (
              <a
                key={item.href}
                href={item.href}
                className={`nav-link ${isActiveFaq ? "nav-link-active" : ""}`}
                aria-current={isActiveFaq ? "page" : undefined}
                onClick={(event) => handleNavClick(item.href, event)}
              >
                {item.label}
              </a>
            );
          })}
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
            {NAV_ITEMS.map((item) => {
              const isActiveFaq = item.route === "faq" && currentRoute === "faq";
              return (
                <a
                  key={item.href}
                  href={item.href}
                  className={`mobile-drawer-link ${isActiveFaq ? "mobile-drawer-link-active" : ""}`}
                  aria-current={isActiveFaq ? "page" : undefined}
                  onClick={(event) => handleNavClick(item.href, event)}
                >
                  {item.label}
                </a>
              );
            })}
          </div>
        </nav>
      )}
    </header>
  );
}
