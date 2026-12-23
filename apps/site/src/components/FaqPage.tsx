// SPDX-License-Identifier: Apache-2.0
import { useEffect, useRef, useState, type MouseEvent } from "react";
import { FAQ_CATEGORIES, FAQ_ITEMS, stripInlineCodeTicks, type FaqCategoryId } from "../data/faqContent";
import { SITE_URL } from "../data/siteContent";
import { copyTextToClipboard } from "../lib/clipboard";
import { ArrowIcon, CheckIcon, LinkIcon, SearchIcon } from "./Icons";

interface FaqPageProps {
  onNavigate: (href: string, event: MouseEvent<HTMLAnchorElement>) => void;
}

const topics = FAQ_CATEGORIES.map((topic) => ({
  ...topic,
  count: FAQ_ITEMS.filter((item) => topic.id === "all" || item.category === topic.id).length,
}));
const questions = FAQ_ITEMS.map((item, index) => {
  const category = topics.find((topic) => item.category === topic.id)?.label;
  const text = [item.question, category, ...item.tags, ...item.paragraphs].join(" ");
  return { ...item, number: String(index + 1).padStart(2, "0"), search: stripInlineCodeTicks(text).toLowerCase() };
});

function CopyLink({ id, question }: { id: string; question: string }) {
  const [status, setStatus] = useState<"idle" | "copied" | "manual">("idle");
  const fallback = useRef<HTMLInputElement>(null);
  const href = `${SITE_URL}/faq#${id}`;
  useEffect(() => {
    if (status === "manual") fallback.current?.select();
    if (status !== "copied") return;
    const timer = window.setTimeout(() => setStatus("idle"), 2200);
    return () => window.clearTimeout(timer);
  }, [status]);

  return (
    <>
      <button className="copy-btn" data-testid={`faq-copy-${id}`} aria-label={`Copy link to ${question}`}
        onClick={async () => setStatus(await copyTextToClipboard(href) ? "copied" : "manual")}>
        {status === "copied" ? <CheckIcon /> : <LinkIcon />}
        <span aria-live="polite">{status === "copied" ? "Link copied" : "Copy link"}</span>
      </button>
      {status === "manual" && <input ref={fallback} readOnly aria-label="Copy this link" value={href} onFocus={(e) => e.target.select()} />}
    </>
  );
}

export function FaqPage({ onNavigate }: FaqPageProps) {
  const [category, setCategory] = useState<FaqCategoryId>("all");
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(() => new Set([questions[0].id]));
  const section = useRef<HTMLElement>(null);
  const terms = query.toLowerCase().trim().split(/\s+/);
  const matches = questions.filter((item) => (category === "all" || item.category === category)
    && terms.every((term) => item.search.includes(term)));
  const allOpen = matches.length > 0 && matches.every((item) => open.has(item.id));

  useEffect(() => {
    let frame = 0;
    function reveal() {
      const id = window.location.hash.slice(1);
      if (!questions.some((question) => question.id === id)) return;
      setCategory("all");
      setQuery("");
      setOpen(new Set([id]));
      window.cancelAnimationFrame(frame);
      frame = window.requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ block: "start" }));
    }
    reveal();
    window.addEventListener("hashchange", reveal);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("hashchange", reveal);
    };
  }, []);

  function filter(next: FaqCategoryId, search: string) {
    setCategory(next);
    setQuery(search);
    if (window.location.hash) window.history.replaceState({}, "", window.location.pathname);
    if (section.current && section.current.getBoundingClientRect().top < 69) section.current.scrollIntoView();
  }

  function toggle(ids: string[], expand: boolean) {
    setOpen((current) => {
      const next = new Set(current);
      for (const id of ids) {
        if (expand) next.add(id);
        else next.delete(id);
      }
      return next;
    });
  }

  return (
    <>
      <section className="container faq-hero" aria-labelledby="faq-heading">
        <a className="back-link" href="/" onClick={(event) => onNavigate("/", event)}><ArrowIcon /> Home</a>
        <h1 id="faq-heading">Questions <em>&amp; answers.</em></h1>
        <p className="intro">A field guide to training, sharing and running open models.</p>
      </section>
      <section ref={section} className="container faq-layout" aria-label="Technical FAQ">
        <aside className="faq-controls">
          <label className="search">
            <SearchIcon />
            <input type="search" aria-label="Search questions and answers" data-testid="faq-search-input"
              placeholder="Search the FAQ" value={query} onChange={(event) => filter(category, event.target.value)} />
          </label>
          <div className="topics" role="group" aria-label="Filter FAQ by category">
            {topics.map((topic) => (
              <button key={topic.id} aria-pressed={category === topic.id} data-testid={`faq-filter-${topic.id}`}
                onClick={() => filter(topic.id, query)}>
                {topic.label}<span>{topic.count}</span>
              </button>
            ))}
          </div>
        </aside>
        <div>
          <div className="faq-toolbar">
            <span aria-live="polite" data-testid="faq-results-count">Showing {matches.length} of {questions.length} questions</span>
            <button data-testid="faq-toggle-all" disabled={!matches.length}
              onClick={() => toggle(matches.map(({ id }) => id), !allOpen)}>{allOpen ? "Collapse all" : "Expand all"}</button>
          </div>
          {matches.length === 0 ? (
            <div className="empty" data-testid="faq-empty-state">
              <h2>No matching questions.</h2>
              <button className="text-link" onClick={() => filter("all", "")}>Clear search and filters</button>
            </div>
          ) : (
            <div data-testid="faq-list">
              {matches.map(({ id, number, question, paragraphs, links }) => (
                <details key={id} id={id} open={open.has(id)} data-testid={`faq-item-${id}`}>
                  <summary onClick={(event) => { event.preventDefault(); toggle([id], !open.has(id)); }}>
                    <span className="index">{number}</span>
                    <h2>{question}</h2>
                    <span className="toggle-icon" aria-hidden="true" />
                  </summary>
                  <div className="answer">
                    {paragraphs.map((paragraph) => (
                      <p key={paragraph}>
                        {paragraph.split(/`([^`]+)`/g).map((segment, i) => i % 2 ? <code key={i}>{segment}</code> : segment)}
                      </p>
                    ))}
                    <div className="answer-links">
                      <CopyLink id={id} question={question} />
                      {links?.map((link) => <a className="text-link" href={link.href} key={link.href}>{link.label}</a>)}
                    </div>
                  </div>
                </details>
              ))}
            </div>
          )}
        </div>
      </section>
      <section className="section">
        <div className="container callout">
          <h2>Try the <em>tools.</em></h2>
          <a href="/#quickstart" className="btn btn-primary" onClick={(event) => onNavigate("/#quickstart", event)}>
            Quickstart <ArrowIcon />
          </a>
        </div>
      </section>
    </>
  );
}
