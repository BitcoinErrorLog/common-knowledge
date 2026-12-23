// SPDX-License-Identifier: Apache-2.0
import { useState } from "react";
import { EXIT_SUBSYSTEMS, SUBSTRATE_PRIMITIVES } from "../data/siteContent";

function ForkDiagram({ offline }: { offline: boolean }) {
  return (
    <svg className="exit-svg" viewBox="0 0 510 298" role="img" data-testid="credible-exit-diagram"
      data-mode={offline ? "credible-exit" : "normal"}
      aria-label={offline
        ? "A community fork branches from a verified checkpoint. The original coordinator is offline."
        : "Contributors share checkpoints through the original coordinator. A fork is possible at the last verified checkpoint."}>
      <defs>
        <pattern id="guides" width="24" height="24" patternUnits="userSpaceOnUse">
          <path d="M0 0H24V24" fill="none" stroke="#28282d" />
        </pattern>
      </defs>
      <rect width="510" height="298" fill="url(#guides)" />
      <g fill="none" stroke="currentColor">
        {[-2, -1, 0, 1, 2].map((n) => (
          <g key={n}>
            <path d={`M32 ${120 + 21 * n}h40l${Math.abs(n) * 21} ${-21 * n}H144`} />
            <circle cx="32" cy={120 + 21 * n} r="4" fill="var(--paper)" />
          </g>
        ))}
        <path d="M144 120H240" stroke="var(--copper)" strokeWidth="2" />
        {[144, 192, 240].map((x) => <rect key={x} x={x - 5} y="115" width="10" height="10" fill="var(--paper)" stroke="var(--copper)" />)}
        <path d="M240 120h216" stroke={offline ? "currentColor" : "var(--copper)"}
          strokeWidth="2" strokeDasharray={offline ? "4 7" : undefined} />
        <path d="m240 120 96 96h120" stroke={offline ? "var(--copper)" : "currentColor"}
          strokeWidth="2" strokeDasharray={offline ? undefined : "4 7"} />
        <circle cx="240" cy="120" r="14" stroke="var(--copper)" />
        {[120, 216].map((y, i) => (
          <g key={y} transform={`translate(456 ${y})`}
            stroke={i === 0 && offline ? "#f87171" : offline === (i === 1) ? "var(--copper)" : "currentColor"}>
            <circle r="18" fill="var(--surface)" />
            {i === 0 && offline ? <path d="M-6 -6 6 6M-6 6 6-6" strokeWidth="2"/> : <circle r="8" fill="none" strokeWidth="5" />}
          </g>
        ))}
        <path d="M240 96V60M32 182v30" strokeDasharray="2 4" />
      </g>
      <g fill="var(--ink)" fontSize="16">
        <text x="23" y="236">Workers</text>
        <text x="240" y="45" textAnchor="middle">Checkpoint</text>
        <text x="474" y="84" textAnchor="end">Coordinator</text>
        <text x="474" y="258" textAnchor="end">{offline ? "Community fork" : "Possible fork"}</text>
      </g>
    </svg>
  );
}

export function CredibleExitExplorer() {
  const [offline, setOffline] = useState(false);
  return (
    <section id="architecture" className="section section-architecture" aria-labelledby="architecture-heading">
      <div className="container">
        <div className="section-header">
          <div>
            <p className="eyebrow">Network architecture</p>
            <h2 id="architecture-heading">How the network works.</h2>
          </div>
          <a className="text-link" href="https://github.com/pubky/pkarr">Explore PKARR</a>
        </div>
        <div className="spec-grid">
          {SUBSTRATE_PRIMITIVES.map(([title, tech, summary]) => (
            <article key={title}>
              <span className="spec-label">{tech}</span>
              <h3>{title}</h3>
              <p>{summary}</p>
            </article>
          ))}
        </div>
        <section id="credible-exit" aria-labelledby="credible-exit-heading">
          <div className="section-header">
            <div>
              <p className="eyebrow">Credible Exit</p>
              <h2 id="credible-exit-heading">If the coordinator <em>goes dark.</em></h2>
            </div>
            <div className="switch" role="group" aria-label="Simulate coordinator status">
              <button aria-pressed={!offline} onClick={() => setOffline(false)}>Online</button>
              <button aria-pressed={offline} onClick={() => setOffline(true)}>Offline</button>
            </div>
          </div>
          <div className="exit-layout">
            <figure>
              <ForkDiagram offline={offline} />
              <figcaption data-testid="credible-exit-note">{offline
                ? "If a verified checkpoint survives, contributors can resume on a fresh fork without the original operator’s permission."
                : "A checkpoint captures more than the model. It also records what workers need to pick up where they left off."}</figcaption>
            </figure>
            <div className="exit-detail" aria-live="polite">
              <h3 data-testid="credible-exit-status">{offline ? "Coordinator offline" : "Coordinator online"}</h3>
              <dl>
                {EXIT_SUBSYSTEMS.map(([title, normal, exit]) => (
                  <div key={title}><dt>{title}</dt><dd>{offline ? exit : normal}</dd></div>
                ))}
              </dl>
            </div>
          </div>
        </section>
      </div>
    </section>
  );
}
