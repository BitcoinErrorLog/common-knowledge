// SPDX-License-Identifier: Apache-2.0
import { useState } from "react";
import { EXIT_SUBSYSTEMS, SUBSTRATE_PRIMITIVES, type ExitMode } from "../data/siteContent";

interface DiagramNode {
  x: number;
  y: number;
  width: number;
  title: string;
  normalSub: string;
  exitSub: string;
  tier: "mid" | "bottom";
}

const COMMUNITY_NODES: DiagramNode[] = [
  { x: 30, y: 148, width: 204, title: "Open Pubky Homeservers", normalSub: "ED25519 SIGNED MANIFESTS", exitSub: "FORK MANIFESTS ACTIVE", tier: "mid" },
  { x: 306, y: 148, width: 204, title: "BitTorrent v2 + Mirrors", normalSub: "BEP 52 PIECE SWARM", exitSub: "MAINLINE DHT SEEDING", tier: "mid" },
  { x: 56, y: 248, width: 196, title: "Contributor GPUs", normalSub: "DILOCO + SPARSELOCO", exitSub: "RESUMING CLEAN FORK", tier: "bottom" },
  { x: 288, y: 248, width: 196, title: "Local llama.cpp + ck", normalSub: "OFFLINE LOOPBACK READY", exitSub: "OFFLINE LOOPBACK READY", tier: "bottom" },
];

export function CredibleExitExplorer() {
  const [mode, setMode] = useState<ExitMode>("normal");
  const isExit = mode === "credible-exit";

  return (
    <section id="architecture" className="section" aria-labelledby="architecture-heading">
      <div className="container">
        <div className="section-header">
          <p className="section-eyebrow">How the Network Works</p>
          <h2 id="architecture-heading" className="section-title">
            Open cryptographic and distributed primitives under the hood
          </h2>
          <p className="section-subtitle">
            Common Knowledge combines six independent open-source primitives so datasets, training runs, evaluations, and weights stay verifiable and unstoppable without any central platform.
          </p>
        </div>

        <div className="substrate-grid">
          {SUBSTRATE_PRIMITIVES.map((item) => (
            <article key={item.layer} className="substrate-card">
              <div className="substrate-top">
                <span className="substrate-layer">{item.layer}</span>
                <span className="exit-subsystem-pill">{item.tech}</span>
              </div>
              <p className="exit-subsystem-detail">{item.summary}</p>
            </article>
          ))}
        </div>

        <div id="credible-exit" className="credible-exit-block">
          <div className="section-header">
            <p className="section-eyebrow">Credible Exit Guarantee</p>
            <h2 id="credible-exit-heading" className="section-title">
              An AI commons that survives any single operator disappearing
            </h2>
            <p className="section-subtitle">
              Every release publishes full resumable state across open homeservers, BitTorrent v2 swarms, and independent HTTPS mirrors. Toggle below to see how distributed training, verification, and local serving continue uninterrupted when the original coordinator goes offline.
            </p>
          </div>

          <div className="exit-controls-row">
            <div className="mode-toggle-group" role="group" aria-label="Network operating state">
              <button type="button" className="mode-toggle-btn" aria-pressed={!isExit} onClick={() => setMode("normal")}>
                Normal Operation
              </button>
              <button
                type="button"
                className="mode-toggle-btn mode-toggle-exit"
                aria-pressed={isExit}
                onClick={() => setMode("credible-exit")}
              >
                Coordinator Offline (Credible Exit)
              </button>
            </div>

            <div
              className={`exit-live-status ${isExit ? "exit-live-status-offline" : ""}`}
              data-testid="credible-exit-status"
              aria-live="polite"
            >
              <span className="exit-status-dot" aria-hidden="true" />
              <span>
                {isExit
                  ? "Coordinator Offline | Sovereign Fork Active"
                  : "Coordinator Online | Steady Checkpoint Cadence"}
              </span>
            </div>
          </div>

          <div className="exit-layout">
            <div className={`exit-diagram-panel ${isExit ? "exit-diagram-panel-offline" : ""}`}>
              <svg
                className="exit-svg"
                viewBox="0 0 540 330"
                role="img"
                data-testid="credible-exit-diagram"
                data-mode={mode}
                aria-label={
                  isExit
                    ? "Credible Exit topology showing original coordinator offline while open homeservers, Mainline DHT, BitTorrent v2 mirrors, contributor GPUs, and local llama.cpp remain active"
                    : "Normal Operation topology showing original coordinator online alongside open homeservers, Mainline DHT, BitTorrent v2 mirrors, contributor GPUs, and local llama.cpp"
                }
              >
                <rect x="6" y="6" width="528" height="318" rx="14" fill="#090d14" stroke="rgba(148,163,184,0.16)" />

                <line x1="270" y1="78" x2="132" y2="164" stroke={isExit ? "rgba(251, 113, 133, 0.35)" : "rgba(45, 212, 191, 0.5)"} strokeWidth="1.6" strokeDasharray={isExit ? "4 6" : "0"} />
                <line x1="270" y1="78" x2="408" y2="164" stroke={isExit ? "rgba(251, 113, 133, 0.35)" : "rgba(45, 212, 191, 0.5)"} strokeWidth="1.6" strokeDasharray={isExit ? "4 6" : "0"} />

                {isExit && (
                  <g stroke="#fb7185" strokeWidth="2.2" strokeLinecap="round">
                    <path d="M194 114l14 14M208 114l-14 14" />
                    <path d="M332 114l14 14M346 114l-14 14" />
                  </g>
                )}

                <line x1="132" y1="176" x2="408" y2="176" stroke={isExit ? "#f59e0b" : "#2dd4bf"} strokeWidth={isExit ? 2.5 : 1.7} className="arch-flow-line" />
                <line x1="132" y1="196" x2="168" y2="258" stroke={isExit ? "#2dd4bf" : "rgba(45, 212, 191, 0.65)"} strokeWidth={isExit ? 2.3 : 1.6} />
                <line x1="408" y1="196" x2="372" y2="258" stroke={isExit ? "#2dd4bf" : "rgba(45, 212, 191, 0.65)"} strokeWidth={isExit ? 2.3 : 1.6} />
                <line x1="168" y1="274" x2="372" y2="274" stroke={isExit ? "#f59e0b" : "#2dd4bf"} strokeWidth={isExit ? 2.5 : 1.8} className="arch-flow-line" />

                <g>
                  <rect
                    x="155"
                    y="26"
                    width="230"
                    height="52"
                    rx="11"
                    fill={isExit ? "rgba(251, 113, 133, 0.1)" : "#111b2a"}
                    stroke={isExit ? "#fb7185" : "#2dd4bf"}
                    strokeWidth="1.6"
                    strokeDasharray={isExit ? "5 4" : "0"}
                  />
                  <circle cx="177" cy="52" r="5" fill={isExit ? "#fb7185" : "#2dd4bf"} />
                  <text x="192" y="48" fill={isExit ? "#fda4af" : "#f1f5f9"} fontSize="12.5" fontWeight="700" fontFamily="var(--font-sans)">
                    Original Coordinator
                  </text>
                  <text x="192" y="65" fill={isExit ? "#fb7185" : "#8b99b0"} fontSize="10.5" fontFamily="var(--font-mono)">
                    {isExit ? "DISCONNECTED / SEVERED" : "ONLINE (NON-EXCLUSIVE)"}
                  </text>
                </g>

                {COMMUNITY_NODES.map((node) => {
                  const accent = node.tier === "mid" ? (isExit ? "#f59e0b" : "#2dd4bf") : "#34d399";
                  const stroke = node.tier === "mid" ? accent : "#2dd4bf";
                  return (
                    <g key={node.title}>
                      <rect
                        x={node.x}
                        y={node.y}
                        width={node.width}
                        height="50"
                        rx="11"
                        fill={node.tier === "mid" ? "#0f1b24" : "#101826"}
                        stroke={stroke}
                        strokeWidth="1.7"
                      />
                      <circle cx={node.x + 20} cy={node.y + 25} r="4.5" fill={accent} />
                      <text x={node.x + 34} y={node.y + 21} fill="#f1f5f9" fontSize="12" fontWeight="650" fontFamily="var(--font-sans)">
                        {node.title}
                      </text>
                      <text x={node.x + 34} y={node.y + 38} fill="#94a3b8" fontSize="10.5" fontFamily="var(--font-mono)">
                        {isExit ? node.exitSub : node.normalSub}
                      </text>
                    </g>
                  );
                })}
              </svg>

              <p className="exit-diagram-note" data-testid="credible-exit-note">
                {isExit
                  ? "Even if the original coordinator, relays, and catalogs vanish completely, an outside machine holding only the project key resolves signed checkpoints, pulls verified weights from peers, resumes training on a fresh fork, and serves locally offline."
                  : "During steady-state operation, every checkpoint already publishes full weights, optimizer buffers, configs, and source files across independent peers so credible exit requires zero special permission."}
              </p>
            </div>

            <div className="exit-cards">
              {EXIT_SUBSYSTEMS.map((subsystem) => (
                <article key={subsystem.id} className={`exit-subsystem-card ${isExit ? "exit-subsystem-card-active" : ""}`}>
                  <div className="exit-subsystem-top">
                    <h3 className="exit-subsystem-name">{subsystem.name}</h3>
                    <span className={`exit-subsystem-pill ${isExit ? "exit-subsystem-pill-exit" : ""}`}>
                      {isExit ? subsystem.exitState : subsystem.normalState}
                    </span>
                  </div>
                  <p className="exit-subsystem-detail">{isExit ? subsystem.exitDetail : subsystem.normalDetail}</p>
                </article>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
