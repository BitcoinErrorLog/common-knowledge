// SPDX-License-Identifier: Apache-2.0
import { THREE_RINGS } from "../data/siteContent";
import { CheckIcon } from "./Icons";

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
              aria-label="Concentric diagram of Ring 1 Apache-2.0 core, Ring 2 permissive dependencies and datasets, and Ring 3 optional hardware plugins"
            >
              <circle
                cx="160"
                cy="154"
                r="142"
                fill="rgba(148, 163, 184, 0.04)"
                stroke="rgba(148, 163, 184, 0.36)"
                strokeWidth="1.5"
                strokeDasharray="6 5"
              />
              <circle
                cx="160"
                cy="154"
                r="99"
                fill="rgba(45, 212, 191, 0.06)"
                stroke="rgba(45, 212, 191, 0.52)"
                strokeWidth="1.7"
              />
              <circle
                cx="160"
                cy="154"
                r="56"
                fill="rgba(45, 212, 191, 0.16)"
                stroke="#2dd4bf"
                strokeWidth="2.1"
              />

              <text x="160" y="39" textAnchor="middle" fill="#b0bccf" fontSize="10.5" fontWeight="600" fontFamily="var(--font-mono)">
                RING 3 | PLUGINS
              </text>
              <text x="160" y="80" textAnchor="middle" fill="#e2e8f0" fontSize="10.5" fontWeight="600" fontFamily="var(--font-mono)">
                RING 2 | PERMISSIVE
              </text>
              <text x="160" y="147" textAnchor="middle" fill="#5eead4" fontSize="12" fontWeight="700" fontFamily="var(--font-mono)">
                RING 1
              </text>
              <text x="160" y="167" textAnchor="middle" fill="#f8fafc" fontSize="13" fontWeight="700" fontFamily="var(--font-sans)">
                Apache-2.0
              </text>
              <text x="160" y="330" textAnchor="middle" fill="#94a3b8" fontSize="10.5" fontWeight="600" fontFamily="var(--font-mono)">
                ZERO TOKENS | ZERO LOCK-IN
              </text>
            </svg>
            <p className="rings-visual-caption">
              Machine-enforced SPDX checks audit every release from source files through lockfiles and software bills of materials.
            </p>
          </div>

          <div className="rings-cards">
            {THREE_RINGS.map((item) => (
              <article key={item.ring} className="ring-card">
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
