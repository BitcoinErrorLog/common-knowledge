// SPDX-License-Identifier: Apache-2.0
import { Fragment, useEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import {
  FAQ_CATEGORIES,
  FAQ_ITEMS,
  stripInlineCodeTicks,
  type FaqCategoryId,
  type FaqItem,
} from "../data/faqContent";
import { GITHUB_REPO_URL, SITE_DOMAIN, SITE_URL } from "../data/siteContent";
import { copyTextToClipboard } from "../lib/clipboard";
import {
  ArrowLeftIcon,
  CheckIcon,
  ChevronIcon,
  CloseIcon,
  GitHubIcon,
  LinkIcon,
  SearchIcon,
} from "./Icons";

interface FaqPageProps {
  onNavigate: (href: string, event: MouseEvent<HTMLAnchorElement>) => void;
}

const CATEGORY_MAP = new Map(FAQ_CATEGORIES.map((cat) => [cat.id, cat]));

function renderRichParagraph(text: string) {
  const parts = text.split(/(`[^`]+`)/g);
  return parts.map((segment, index) => {
    if (segment.startsWith("`") && segment.endsWith("`") && segment.length > 2) {
      return (
        <code key={`code-${index}`} className="faq-inline-code">
          {segment.slice(1, -1)}
        </code>
      );
    }
    return <Fragment key={`text-${index}`}>{segment}</Fragment>;
  });
}

function getAllOpenMap(): Record<string, boolean> {
  const map: Record<string, boolean> = {};
  for (const item of FAQ_ITEMS) {
    map[item.id] = true;
  }
  return map;
}

function getAllClosedMap(): Record<string, boolean> {
  const map: Record<string, boolean> = {};
  for (const item of FAQ_ITEMS) {
    map[item.id] = false;
  }
  return map;
}

export function FaqPage({ onNavigate }: FaqPageProps) {
  const [selectedCategory, setSelectedCategory] = useState<FaqCategoryId>("all");
  const [query, setQuery] = useState("");
  const [openMap, setOpenMap] = useState<Record<string, boolean>>(getAllOpenMap);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const rawHash = window.location.hash.replace(/^#/, "");
    if (!rawHash) return;
    const matched = FAQ_ITEMS.find((item) => item.id === rawHash);
    if (!matched) return;
    setOpenMap((prev) => (prev[matched.id] ? prev : { ...prev, [matched.id]: true }));
    const target = document.getElementById(matched.id);
    if (target) {
      const reducedMotion =
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      target.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "start" });
    }
  }, []);

  const categoryCounts = useMemo(() => {
    const counts: Record<FaqCategoryId, number> = {
      all: FAQ_ITEMS.length,
      "discovery-p2p": 0,
      "pubky-sovereignty": 0,
      "distributed-training": 0,
      "incentives-governance": 0,
      "licensing-security": 0,
      "local-runtime": 0,
    };
    for (const item of FAQ_ITEMS) {
      counts[item.category] += 1;
    }
    return counts;
  }, []);

  const filteredItems = useMemo(() => {
    const normalizedQuery = query.trim().toLowerCase();
    return FAQ_ITEMS.filter((item) => {
      if (selectedCategory !== "all" && item.category !== selectedCategory) {
        return false;
      }
      if (!normalizedQuery) return true;
      const categoryLabel = CATEGORY_MAP.get(item.category)?.label ?? "";
      const searchable = [
        item.question,
        categoryLabel,
        ...item.tags,
        ...item.paragraphs.map(stripInlineCodeTicks),
      ]
        .join(" ")
        .toLowerCase();
      return searchable.includes(normalizedQuery);
    });
  }, [query, selectedCategory]);

  const allVisibleOpen =
    filteredItems.length > 0 && filteredItems.every((item) => openMap[item.id] !== false);

  function handleToggleAll() {
    if (filteredItems.length === 0) return;
    if (selectedCategory === "all" && !query.trim()) {
      setOpenMap(allVisibleOpen ? getAllClosedMap() : getAllOpenMap());
      return;
    }
    setOpenMap((prev) => {
      const next = { ...prev };
      const targetState = !allVisibleOpen;
      for (const item of filteredItems) {
        next[item.id] = targetState;
      }
      return next;
    });
  }

  function handleToggleItem(id: string) {
    setOpenMap((prev) => ({ ...prev, [id]: !prev[id] }));
  }

  async function handleCopyAnchor(item: FaqItem) {
    const canonicalAnchor = `${SITE_URL}/faq#${item.id}`;
    if (typeof window !== "undefined") {
      window.history.replaceState({}, "", `/faq#${item.id}`);
    }
    await copyTextToClipboard(canonicalAnchor);
    setCopiedId(item.id);
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = window.setTimeout(() => {
      setCopiedId(null);
      copyTimerRef.current = null;
    }, 2200);
  }

  function handleResetFilters() {
    setSelectedCategory("all");
    setQuery("");
    setOpenMap(getAllOpenMap());
  }

  return (
    <>
      <section className="faq-hero" aria-labelledby="faq-heading">
        <div className="container">
          <div className="faq-hero-top">
            <a
              href="/"
              className="faq-back-link"
              onClick={(event) => onNavigate("/", event)}
            >
              <ArrowLeftIcon />
              <span>{`Back to ${SITE_DOMAIN}`}</span>
            </a>
            <span className="faq-count-pill">
              {`${FAQ_ITEMS.length} Technical Answers | Apache-2.0`}
            </span>
          </div>

          <div className="faq-hero-content">
            <div className="kicker">
              <span>Technical FAQ</span>
              <span aria-hidden="true">|</span>
              <span>First-Principles Design</span>
            </div>

            <h1 id="faq-heading" className="hero-title faq-title">
              How Common Knowledge Works{" "}
              <span className="hero-title-accent">Under the Hood</span>
            </h1>

            <p className="hero-thesis faq-thesis">
              Design answers for open-source AI builders and freedom-tech advocates: how peers discover weights, datasets, projects, and forks without central registries, why we standardize on BitTorrent v2 and zero-pickle formats, how consumer GPUs collaborate over home links, and how Pubky and PKARR power sovereign provenance underneath.
            </p>

            <div className="hero-proof-strip faq-proof-strip" aria-label="FAQ architecture summary">
              <div className="proof-metric">
                <span className="proof-value">Zero Central Registry</span>
                <span className="proof-label">Shared Mainline DHT and client-side crawling</span>
              </div>
              <div className="proof-metric">
                <span className="proof-value">100% Apache-2.0</span>
                <span className="proof-label">Three-Ring OL9 verified core, deps, and weights</span>
              </div>
              <div className="proof-metric">
                <span className="proof-value">Credible Exit</span>
                <span className="proof-label">4-slot checkpoints with 1e-5 parity</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="section faq-section" aria-label="Frequently asked questions">
        <div className="container">
          <div className="faq-controls">
            <div className="faq-search-row">
              <label htmlFor="faq-search-input" className="faq-sr-only">
                Search technical FAQ
              </label>
              <div className="faq-search-wrap">
                <SearchIcon className="faq-search-icon" />
                <input
                  id="faq-search-input"
                  data-testid="faq-search-input"
                  type="search"
                  className="faq-search-input"
                  placeholder="Search peer discovery, PKARR, BEP 52, DiLoCo, OL9, pickle, llama.cpp..."
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                />
                {query.length > 0 && (
                  <button
                    type="button"
                    className="faq-search-clear"
                    aria-label="Clear search query"
                    onClick={() => setQuery("")}
                  >
                    <CloseIcon />
                  </button>
                )}
              </div>

              <button
                type="button"
                className="faq-toggle-all-btn"
                data-testid="faq-toggle-all"
                onClick={handleToggleAll}
                disabled={filteredItems.length === 0}
              >
                {allVisibleOpen ? "Collapse all" : "Expand all"}
              </button>
            </div>

            <div className="faq-filter-pills" role="group" aria-label="Filter FAQ by category">
              {FAQ_CATEGORIES.map((category) => {
                const isSelected = selectedCategory === category.id;
                const activeClass =
                  isSelected && category.accent === "amber"
                    ? "faq-pill-active-amber"
                    : isSelected
                    ? "faq-pill-active-cobalt"
                    : "";
                return (
                  <button
                    key={category.id}
                    type="button"
                    className={`faq-pill ${activeClass}`}
                    aria-pressed={isSelected}
                    data-testid={`faq-filter-${category.id}`}
                    onClick={() => setSelectedCategory(category.id)}
                  >
                    <span>{category.label}</span>
                    <span className="faq-pill-count">{categoryCounts[category.id]}</span>
                  </button>
                );
              })}
            </div>

            <div className="faq-results-meta" aria-live="polite" data-testid="faq-results-count">
              {`Showing ${filteredItems.length} of ${FAQ_ITEMS.length} questions`}
            </div>
          </div>

          {filteredItems.length === 0 ? (
            <div className="faq-empty-state" data-testid="faq-empty-state">
              <h2 className="faq-empty-title">No matching FAQ entries</h2>
              <p className="faq-empty-copy">
                Try searching for a protocol term like BEP 52, PKARR, DiLoCo, OL9, Paykit, or reset your filters to view all {FAQ_ITEMS.length} technical answers.
              </p>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={handleResetFilters}
              >
                Clear search and filters
              </button>
            </div>
          ) : (
            <div className="faq-list" data-testid="faq-list">
              {filteredItems.map((item) => {
                const globalIndex = FAQ_ITEMS.findIndex((entry) => entry.id === item.id);
                const categoryMeta = CATEGORY_MAP.get(item.category);
                const isOpen = openMap[item.id] !== false;
                const isCopied = copiedId === item.id;
                const isAmber = categoryMeta?.accent === "amber";

                return (
                  <details
                    key={item.id}
                    id={item.id}
                    open={isOpen}
                    className={`faq-item ${isAmber ? "faq-item-amber" : "faq-item-cobalt"}`}
                    data-testid={`faq-item-${item.id}`}
                  >
                    <summary
                      className="faq-summary"
                      onClick={(event) => {
                        event.preventDefault();
                        handleToggleItem(item.id);
                      }}
                    >
                      <div className="faq-summary-main">
                        <div className="faq-summary-meta">
                          <span className="faq-index">
                            {String(globalIndex + 1).padStart(2, "0")}
                          </span>
                          <span
                            className={`faq-category-badge ${isAmber ? "pill-amber" : ""}`}
                          >
                            {categoryMeta?.label ?? item.category}
                          </span>
                        </div>
                        <h2 className="faq-question">{item.question}</h2>
                      </div>
                      <span className="faq-chevron-wrap" aria-hidden="true">
                        <ChevronIcon className="faq-chevron" />
                      </span>
                    </summary>

                    <div className="faq-body">
                      <div className="faq-paragraphs">
                        {item.paragraphs.map((paragraph, pIdx) => (
                          <p key={`${item.id}-p-${pIdx}`} className="faq-paragraph">
                            {renderRichParagraph(paragraph)}
                          </p>
                        ))}
                      </div>

                      {item.links && item.links.length > 0 && (
                        <div className="faq-external-links">
                          {item.links.map((link) => (
                            <a
                              key={link.href}
                              href={link.href}
                              className="faq-ext-link"
                              target="_blank"
                              rel="noopener noreferrer"
                            >
                              {link.label}
                            </a>
                          ))}
                        </div>
                      )}

                      <div className="faq-footer-row">
                        <div className="faq-tags" aria-label="Related primitives">
                          {item.tags.map((tag) => (
                            <span key={tag} className="faq-tag">
                              {tag}
                            </span>
                          ))}
                        </div>

                        <button
                          type="button"
                          className={`faq-anchor-btn ${isCopied ? "faq-anchor-btn-copied" : ""}`}
                          data-testid={`faq-copy-${item.id}`}
                          aria-label={`Copy link to ${item.question}`}
                          onClick={() => void handleCopyAnchor(item)}
                        >
                          {isCopied ? <CheckIcon /> : <LinkIcon />}
                          <span>{isCopied ? "Link copied" : `#${item.id}`}</span>
                        </button>
                      </div>
                    </div>
                  </details>
                );
              })}
            </div>
          )}

          <div className="faq-bottom-cta">
            <div>
              <p className="section-eyebrow section-eyebrow-amber">Ready to Build</p>
              <h2 className="faq-cta-title">
                Inspect the CLI workflow or audit the Apache-2.0 source directly
              </h2>
              <p className="faq-cta-copy">
                Every design claim on this page maps directly to open Rust, Python, and TypeScript code in the Common Knowledge workspace.
              </p>
            </div>
            <div className="faq-cta-actions">
              <a
                href="/#quickstart"
                className="btn btn-primary"
                onClick={(event) => onNavigate("/#quickstart", event)}
              >
                Quickstart with ck
              </a>
              <a
                href="/#credible-exit"
                className="btn btn-secondary"
                onClick={(event) => onNavigate("/#credible-exit", event)}
              >
                Explore Credible Exit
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
          </div>
        </div>
      </section>
    </>
  );
}
