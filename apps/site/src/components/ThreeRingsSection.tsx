// SPDX-License-Identifier: Apache-2.0
import { THREE_RINGS } from "../data/siteContent";
import { CheckIcon } from "./Icons";

const RING_VARIANT: Record<string, string> = {
  "Ring 1": "ring-card-amber",
  "Ring 2": "ring-card-cobalt",
  "Ring 3": "ring-card-violet",
};

export function ThreeRingsSection() {
  return (
    <section id="open-source" className="section" aria-labelledby="open-source-heading">
      <div className="container">
        <div className="section-header">
          <p className="section-eyebrow">Three-Ring Open-Source Guarantee</p>
          <h2 id="open-source-heading" className="section-title">
            Permissive from core weights down to the lockfile
          </h2>
          <p className="section-subtitle">
            Common Knowledge separates first-party Apache-2.0 core code and weights, verified permissive dependencies and open datasets, and isolated out-of-tree hardware acceleration plugins so nothing restrictive ever slips into the stack.
          </p>
        </div>

        <div className="rings-layout">
          <div className="rings-visual-card">
            <svg
              className="rings-svg"
              viewBox="0 0 320 348"
              role="img"
              aria-label="Concentric diagram of Ring 1 Apache-2.0 core in warm amber, Ring 2 permissive dependencies and datasets in electric cobalt, and Ring 3 optional hardware plugins in slate-violet"
            >
              <defs>
                <radialGradient id="ck-ring1-glow" cx="50%" cy="50%" r="50%">
                  <stop offset="0%" stopColor="rgba(255, 176, 32, 0.30)" />
                  <stop offset="100%" stopColor="rgba(255, 176, 32, 0.06)" />
                </radialGradient>
              </defs>
              <circle
                cx="160"
                cy="154"
                r="142"
                fill="rgba(167, 139, 250, 0.05)"
                stroke="rgba(167, 139, 250, 0.45)"
                strokeWidth="1.6"
                strokeDasharray="6 5"
              />
              <circle
                cx="160"
                cy="154"
                r="99"
                fill="rgba(79, 140, 255, 0.09)"
                stroke="#4f8cff"
                strokeWidth="1.8"
              />
              <circle
                cx="160"
                cy="154"
                r="56"
                fill="url(#ck-ring1-glow)"
                stroke="#ffb020"
                strokeWidth="2.2"
              />

              <text x="160" y="39" textAnchor="middle" fill="#c4b5fd" fontSize="10.5" fontWeight="600" fontFamily="var(--font-mono)">
                RING 3 | PLUGINS
              </text>
              <text x="160" y="80" textAnchor="middle" fill="#93c5fd" fontSize="10.5" fontWeight="600" fontFamily="var(--font-mono)">
                RING 2 | PERMISSIVE
              </text>
              <text x="160" y="147" textAnchor="middle" fill="#fcd34d" fontSize="12" fontWeight="700" fontFamily="var(--font-mono)">
                RING 1
              </text>
              <text x="160" y="167" textAnchor="middle" fill="#f8fafc" fontSize="13" fontWeight="700" fontFamily="var(--font-sans)">
                Apache-2.0
              </text>
              <text x="160" y="330" textAnchor="middle" fill="#b7c4da" fontSize="10.5" fontWeight="600" fontFamily="var(--font-mono)">
                ZERO TOKENS | ZERO LOCK-IN
              </text>
            </svg>
            <p className="rings-visual-caption">
              Machine-enforced SPDX checks audit every release from source files through lockfiles and software bills of materials.
            </p>
          </div>

          <div className="rings-cards">
            {THREE_RINGS.map((item) => (
              <article key={item.ring} className={`ring-card ${RING_VARIANT[item.ring] ?? ""}`}>
                <div className="ring-card-header">
                  <div className="ring-label-group">
                    <span className="ring-number">{item.ring}</span>
                    <h3 className="ring-title">{item.title}</h3>
                  </div>
                  <span className="ring-badge">{item.badge}</span>
                </div>
                <p className="ring-summary">{item.summary}</p>
                <ul className="ring-list">
                  {item.guarantees.map((guarantee) => (
                    <li key={guarantee}>
                      <CheckIcon className="cli-check" />
                      <span>{guarantee}</span>
                    </li>
                  ))}
                </ul>
              </article>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
