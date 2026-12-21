// SPDX-License-Identifier: Apache-2.0
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { CLI_COMMANDS, type CliCommandSpec } from "../data/siteContent";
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
    helper.style.position = "fixed";
    helper.style.opacity = "0";
    document.body.appendChild(helper);
    helper.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(helper);
    return ok;
  } catch {
    return false;
  }
}

export function CliStudio() {
  const [activeId, setActiveId] = useState<CliCommandSpec["id"]>("fit");
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const activeSpec = CLI_COMMANDS.find((item) => item.id === activeId) ?? CLI_COMMANDS[0];

  useEffect(() => () => { if (timerRef.current !== null) window.clearTimeout(timerRef.current); }, []);

  function selectTab(nextId: CliCommandSpec["id"]) {
    setActiveId(nextId);
    setCopied(false);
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

  async function handleCopy() {
    const ok = await copyText(activeSpec.command);
    if (!ok) return;
    setCopied(true);
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => { setCopied(false); timerRef.current = null; }, 2200);
  }

  return (
    <section id="quickstart" className="section" aria-labelledby="quickstart-heading">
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
                  {item.label}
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
                  <span className="terminal-dot terminal-dot-live" />
                  <span className="terminal-dot" />
                  <span className="terminal-dot" />
                </div>
                <button
                  type="button"
                  className={`copy-btn ${copied ? "copy-btn-copied" : ""}`}
                  onClick={() => void handleCopy()}
                  aria-live="polite"
                >
                  {copied ? <CheckIcon /> : <CopyIcon />}
                  <span>{copied ? "Copied" : "Copy command"}</span>
                </button>
              </div>

              <div className="terminal-body">
                <div className="terminal-command-line">
                  <span className="terminal-prompt" aria-hidden="true">$</span>
                  <code data-testid="cli-command-code">{activeSpec.command}</code>
                </div>
                <div className="terminal-output" data-testid="cli-terminal-output">
                  {activeSpec.outputLines.map((line, index) => (
                    <p key={`${activeSpec.id}-${index}`} className={`terminal-line ${line.tone ? `terminal-line-${line.tone}` : ""}`}>
                      {line.text}
                    </p>
                  ))}
                </div>
              </div>
            </div>

            <div className="cli-explainer">
              <div>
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
