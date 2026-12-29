// SPDX-License-Identifier: Apache-2.0
import { Fragment, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { ADVANCED_WORKFLOWS, CLI_COMMANDS, GITHUB_REPO_URL, GITHUB_VERIFY_URL, type CliCommandSpec } from "../data/siteContent";
import { copyTextToClipboard } from "../lib/clipboard";
import { CheckIcon, CopyIcon } from "./Icons";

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
  const match = /^([A-Za-z ]+:)(\s+)(.*)$/.exec(text);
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
  const [activeId, setActiveId] = useState<CliCommandSpec["id"]>("clone");
  const [copyState, setCopyState] = useState<"idle" | "copied" | "fallback">("idle");
  const timerRef = useRef<number | null>(null);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const codeRef = useRef<HTMLElement | null>(null);
  const activeSpec = CLI_COMMANDS.find((item) => item.id === activeId) ?? CLI_COMMANDS[0];
  const copyAttempt = useRef(0);

  useEffect(() => () => { if (timerRef.current !== null) window.clearTimeout(timerRef.current); }, []);

  function selectTab(nextId: CliCommandSpec["id"]) {
    copyAttempt.current++;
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
    const attempt = ++copyAttempt.current;
    const ok = await copyTextToClipboard(activeSpec.command);
    if (attempt !== copyAttempt.current) return;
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
          <div>
            <p className="eyebrow">Quickstart</p>
            <h2 id="quickstart-heading">Start on your machine.</h2>
          </div>
          <a className="text-link" href={`${GITHUB_REPO_URL}#readme`}>Repository guide</a>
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
                  aria-label={item.label}
                  id={`cli-tab-${item.id}`}
                  aria-selected={selected}
                  aria-controls={selected ? `cli-panel-${item.id}` : undefined}
                  tabIndex={selected ? 0 : -1}
                  className="cli-tab"
                  onClick={() => selectTab(item.id)}
                  onKeyDown={(event) => handleTabKeyDown(event, idx)}
                >
                  <span className="cli-tab-step" aria-hidden="true">{`0${idx + 1}`}</span>
                  <span className="cli-full-label">{item.label}</span>
                  <span className="cli-short-label">{item.id}</span>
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
                <span>Terminal</span>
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
                  <span className="terminal-label">Verified local output</span>
                  {activeSpec.outputLines.map((line, index) => (
                    <p key={`${activeSpec.id}-${index}`} className={`terminal-line ${line.tone ? `terminal-line-${line.tone}` : ""}`}>
                      {renderOutputLine(line.text, line.tone)}
                    </p>
                  ))}
                </div>
              </div>
            </div>

            <div className="cli-explainer">
              <h3>{activeSpec.title}</h3>
              <p>{activeSpec.summary}</p>
              <a href={`${GITHUB_REPO_URL}/blob/main/${activeSpec.sourcePath}`}
                className="text-link">View source</a>
            </div>
          </div>
        </div>

        <div className="cli-advanced" data-testid="quickstart-advanced">
          <div className="cli-advanced-head">
            <div>
              <p className="eyebrow">Local release workflows</p>
              <h3>Merge adapters, serve offline, and publish mirrors</h3>
            </div>
            <a className="text-link" href={GITHUB_VERIFY_URL}>GPU parity replay &amp; research guide in docs/VERIFY.md</a>
          </div>
          <div className="cli-advanced-grid">
            {ADVANCED_WORKFLOWS.map((item) => (
              <article key={item.id} className="cli-advanced-card">
                <p className="eyebrow">{item.label}</p>
                <h4>{item.title}</h4>
                <pre className="cli-advanced-code"><code>{item.command}</code></pre>
                <p>{item.summary}</p>
              </article>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
