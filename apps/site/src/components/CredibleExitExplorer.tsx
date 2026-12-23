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
    <section id="architecture" className="section section-architecture" aria-labelledby="architecture-heading">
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
          {SUBSTRATE_PRIMITIVES.map((item, idx) => (
            <article key={item.layer} className={`substrate-card ${idx % 2 === 1 ? "substrate-card-amber" : "substrate-card-cobalt"}`}>
              <div className="substrate-top">
                <span className="substrate-layer">{item.layer}</span>
                <span className={`exit-subsystem-pill ${idx % 2 === 1 ? "pill-amber" : ""}`}>{item.tech}</span>
              </div>
              <p className="exit-subsystem-detail">{item.summary}</p>
            </article>
          ))}
        </div>

        <div id="credible-exit" className="credible-exit-block">
          <div className="section-header">
            <p className="section-eyebrow section-eyebrow-amber">Credible Exit Guarantee</p>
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
                    ? "Credible Exit topology showing original coordinator offline while open homeservers, Mainline DHT, BitTorrent v2 mirrors, contributor GPUs, and local llama.cpp remain active in warm amber survivor mode"
                    : "Normal Operation topology showing original coordinator online alongside open homeservers, Mainline DHT, BitTorrent v2 mirrors, contributor GPUs, and local llama.cpp"
                }
              >
                <defs>
                  <radialGradient id="exit-glow-cobalt" cx="50%" cy="55%" r="55%">
                    <stop offset="0%" stopColor="rgba(79, 140, 255, 0.22)" />
                    <stop offset="100%" stopColor="rgba(79, 140, 255, 0)" />
                  </radialGradient>
                  <radialGradient id="exit-glow-amber" cx="50%" cy="62%" r="55%">
                    <stop offset="0%" stopColor="rgba(255, 176, 32, 0.26)" />
                    <stop offset="100%" stopColor="rgba(255, 176, 32, 0)" />
                  </radialGradient>
                </defs>
                <rect x="6" y="6" width="528" height="318" rx="14" fill="#080d18" stroke="rgba(148,163,184,0.18)" />
                <circle cx="270" cy="200" r="185" fill={isExit ? "url(#exit-glow-amber)" : "url(#exit-glow-cobalt)"} />

                <path
                  d="M270 78 Q196 108 132 148"
                  fill="none"
                  stroke={isExit ? "rgba(251, 113, 133, 0.42)" : "rgba(79, 140, 255, 0.65)"}
                  strokeWidth="1.7"
                  strokeDasharray={isExit ? "4 6" : "0"}
                />
                <path
                  d="M270 78 Q344 108 408 148"
                  fill="none"
                  stroke={isExit ? "rgba(251, 113, 133, 0.42)" : "rgba(79, 140, 255, 0.65)"}
                  strokeWidth="1.7"
                  strokeDasharray={isExit ? "4 6" : "0"}
                />

                {isExit && (
                  <g stroke="#fb7185" strokeWidth="2.3" strokeLinecap="round">
                    <path d="M192 106l14 14M206 106l-14 14" />
                    <path d="M334 106l14 14M348 106l-14 14" />
                  </g>
                )}

                <line x1="234" y1="173" x2="306" y2="173" stroke={isExit ? "#ffb020" : "#4f8cff"} strokeWidth={isExit ? 2.5 : 1.9} className="arch-flow-line" />
                <path d="M132 198 Q144 226 154 248" fill="none" stroke={isExit ? "#ffb020" : "#6ba3ff"} strokeWidth={isExit ? 2.4 : 1.7} />
                <path d="M408 198 Q396 226 386 248" fill="none" stroke={isExit ? "#ffb020" : "#6ba3ff"} strokeWidth={isExit ? 2.4 : 1.7} />
                <line x1="252" y1="273" x2="288" y2="273" stroke={isExit ? "#fbbf24" : "#4f8cff"} strokeWidth={isExit ? 2.5 : 1.9} className="arch-flow-line" />

                <g>
                  <rect
                    x="155"
                    y="26"
                    width="230"
                    height="52"
                    rx="11"
                    fill={isExit ? "rgba(251, 113, 133, 0.12)" : "#101b33"}
                    stroke={isExit ? "#fb7185" : "#4f8cff"}
                    strokeWidth="1.7"
                    strokeDasharray={isExit ? "5 4" : "0"}
                  />
                  <circle cx="177" cy="52" r="5" fill={isExit ? "#fb7185" : "#4f8cff"} />
                  <text x="192" y="48" fill={isExit ? "#fda4af" : "#f4f7fb"} fontSize="12.5" fontWeight="700" fontFamily="var(--font-sans)">
                    Original Coordinator
                  </text>
                  <text x="192" y="65" fill={isExit ? "#fb7185" : "#93c5fd"} fontSize="10.5" fontFamily="var(--font-mono)">
                    {isExit ? "DISCONNECTED / SEVERED" : "ONLINE (NON-EXCLUSIVE)"}
                  </text>
                </g>

                {COMMUNITY_NODES.map((node) => {
                  const accent = isExit ? "#ffb020" : node.tier === "mid" ? "#4f8cff" : "#7cb0ff";
                  const stroke = isExit ? "#ffb020" : node.tier === "mid" ? "#4f8cff" : "rgba(124, 176, 255, 0.65)";
                  const fill = isExit ? "#1a1714" : node.tier === "mid" ? "#0f1c34" : "#0e172a";
                  const subFill = isExit ? "#fcd34d" : "#9db2d1";
                  return (
                    <g key={node.title}>
                      <rect
                        x={node.x}
                        y={node.y}
                        width={node.width}
                        height="50"
                        rx="11"
                        fill={fill}
                        stroke={stroke}
                        strokeWidth={isExit ? "1.9" : "1.6"}
                      />
                      <circle cx={node.x + 20} cy={node.y + 25} r="4.5" fill={accent} />
                      <text x={node.x + 34} y={node.y + 21} fill="#f4f7fb" fontSize="12" fontWeight="650" fontFamily="var(--font-sans)">
                        {node.title}
                      </text>
                      <text x={node.x + 34} y={node.y + 38} fill={subFill} fontSize="10.5" fontFamily="var(--font-mono)">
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
