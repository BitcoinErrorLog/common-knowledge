// SPDX-License-Identifier: Apache-2.0
import { Fragment, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { CLI_COMMANDS, SITE_DOMAIN, type CliCommandSpec } from "../data/siteContent";
import { CheckIcon, CopyIcon } from "./Icons";

async function copyText(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall back to DOM selection copy when clipboard API permission is unavailable.
    }
  }
  try {
    const helper = document.createElement("textarea");
    helper.value = text;
    helper.setAttribute("readonly", "");
    helper.className = "copy-helper";
    document.body.appendChild(helper);
    helper.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(helper);
    return ok;
  } catch {
    return false;
  }
}

function renderCommandTokens(command: string) {
  const parts = command.split(" ");
  return parts.map((tok, index) => {
    const cls =
      index === 0 || index === 1 ? "cli-tok-verb"
      : tok.startsWith("--") ? "cli-tok-flag"
      : tok.startsWith("https://") ? "cli-tok-url"
      : "cli-tok-val";
    return (
      <Fragment key={`${tok}-${index}`}>
        {index > 0 ? " " : ""}
        <span className={cls}>{tok}</span>
      </Fragment>
    );
  });
}

function renderOutputLine(text: string, tone?: "muted" | "accent" | "success") {
  const match = /^([A-Za-z]+:)(\s+)(.*)$/.exec(text);
  if (!match) {
    return text;
  }
  const [, label, spacing, value] = match;
  const valCls =
    tone === "success" ? "cli-out-success"
    : tone === "accent" ? "cli-out-accent"
    : "cli-out-value";
  return (
    <>
      <span className="cli-out-key">{label}</span>
      {spacing}
      <span className={valCls}>{value}</span>
    </>
  );
}

export function CliStudio() {
  const [activeId, setActiveId] = useState<CliCommandSpec["id"]>("fit");
  const [copyState, setCopyState] = useState<"idle" | "copied" | "fallback">("idle");
  const timerRef = useRef<number | null>(null);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const codeRef = useRef<HTMLElement | null>(null);
  const activeIndex = Math.max(0, CLI_COMMANDS.findIndex((item) => item.id === activeId));
  const activeSpec = CLI_COMMANDS[activeIndex] ?? CLI_COMMANDS[0];

  useEffect(() => () => { if (timerRef.current !== null) window.clearTimeout(timerRef.current); }, []);

  function selectTab(nextId: CliCommandSpec["id"]) {
    setActiveId(nextId);
    setCopyState("idle");
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }

  function handleTabKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const total = CLI_COMMANDS.length;
    const nextIndex =
      event.key === "ArrowRight" ? (index + 1) % total
      : event.key === "ArrowLeft" ? (index - 1 + total) % total
      : event.key === "Home" ? 0
      : event.key === "End" ? total - 1
      : -1;
    if (nextIndex >= 0) {
      event.preventDefault();
      selectTab(CLI_COMMANDS[nextIndex].id);
      tabRefs.current[nextIndex]?.focus();
    }
  }

  function selectCommandCode() {
    if (!codeRef.current || typeof window === "undefined") return;
    const selection = window.getSelection();
    if (!selection) return;
    const range = document.createRange();
    range.selectNodeContents(codeRef.current);
    selection.removeAllRanges();
    selection.addRange(range);
  }

  async function handleCopy() {
    const ok = await copyText(activeSpec.command);
    if (!ok) {
      selectCommandCode();
      setCopyState("fallback");
    } else {
      setCopyState("copied");
    }
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => { setCopyState("idle"); timerRef.current = null; }, 2400);
  }

  const copyLabel =
    copyState === "copied" ? "Copied"
    : copyState === "fallback" ? "Press Ctrl/Cmd+C"
    : "Copy command";

  return (
    <section id="quickstart" className="section section-cli" aria-labelledby="quickstart-heading">
      <div className="container">
        <div className="section-header">
          <p className="section-eyebrow">Collaborative Developer Quickstart</p>
          <h2 id="quickstart-heading" className="section-title">
            One open <span className="hero-title-accent">ck</span> CLI to train, merge, verify, and serve locally
          </h2>
          <p className="section-subtitle">
            Check hardware fit, pull peer-to-peer weights over BitTorrent v2 and HTTPS, train LoRA adapters on everyday GPUs, merge community work deterministically, and run models offline on hardware you own.
          </p>
        </div>

        <div className="cli-studio">
          <div className="cli-tablist" role="tablist" aria-label="ck CLI commands">
            {CLI_COMMANDS.map((item, idx) => {
              const selected = item.id === activeSpec.id;
              return (
                <button
                  key={item.id}
                  ref={(el) => { tabRefs.current[idx] = el; }}
                  type="button"
                  role="tab"
                  id={`cli-tab-${item.id}`}
                  aria-selected={selected}
                  aria-controls={selected ? `cli-panel-${item.id}` : undefined}
                  tabIndex={selected ? 0 : -1}
                  className="cli-tab"
                  onClick={() => selectTab(item.id)}
                  onKeyDown={(event) => handleTabKeyDown(event, idx)}
                >
                  <span className="cli-tab-step" aria-hidden="true">{`0${idx + 1}`}</span>
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>

          <div
            role="tabpanel"
            id={`cli-panel-${activeSpec.id}`}
            aria-labelledby={`cli-tab-${activeSpec.id}`}
            className="cli-panel-grid"
          >
            <div className="terminal-pane">
              <div className="terminal-chrome">
                <div className="terminal-dots" aria-hidden="true">
                  <span className="terminal-dot terminal-dot-cobalt" />
                  <span className="terminal-dot terminal-dot-amber" />
                  <span className="terminal-dot" />
                </div>
                <span className="terminal-session-label">
                  {`${SITE_DOMAIN} | step ${activeIndex + 1} of ${CLI_COMMANDS.length}`}
                </span>
                <button
                  type="button"
                  className={`copy-btn ${copyState === "copied" ? "copy-btn-copied" : ""}`}
                  onClick={() => void handleCopy()}
                  aria-live="polite"
                >
                  {copyState === "copied" ? <CheckIcon /> : <CopyIcon />}
                  <span>{copyLabel}</span>
                </button>
              </div>

              <div className="terminal-body">
                <div className="terminal-command-line">
                  <span className="terminal-prompt" aria-hidden="true">$</span>
                  <code
                    ref={codeRef}
                    data-testid="cli-command-code"
                    className="terminal-command-code"
                    onClick={selectCommandCode}
                    title="Click to select command"
                  >
                    {renderCommandTokens(activeSpec.command)}
                  </code>
                </div>
                <div className="terminal-output" data-testid="cli-terminal-output">
                  {activeSpec.outputLines.map((line, index) => (
                    <p key={`${activeSpec.id}-${index}`} className={`terminal-line ${line.tone ? `terminal-line-${line.tone}` : ""}`}>
                      {renderOutputLine(line.text, line.tone)}
                    </p>
                  ))}
                </div>
              </div>
            </div>

            <div className="cli-explainer">
              <div>
                <span className="cli-step-pill">{`Step ${activeIndex + 1} of ${CLI_COMMANDS.length}`}</span>
                <h3 className="cli-explainer-title">{activeSpec.title}</h3>
                <p className="cli-explainer-summary">{activeSpec.summary}</p>
              </div>
              <ul className="cli-highlights">
                {activeSpec.highlights.map((highlight) => (
                  <li key={highlight}>
                    <CheckIcon className="cli-check" />
                    <span>{highlight}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
