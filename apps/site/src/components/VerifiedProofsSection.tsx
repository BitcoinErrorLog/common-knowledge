// SPDX-License-Identifier: Apache-2.0
import { GITHUB_PROOFS_URL, VERIFIED_PROOFS } from "../data/siteContent";

export function VerifiedProofsSection() {
  return (
    <section id="proofs" className="section section-proofs" aria-labelledby="proofs-heading">
      <div className="container">
        <div className="section-header">
          <div>
            <p className="eyebrow">Verified proofs</p>
            <h2 id="proofs-heading">Measured on <em>real hardware.</em></h2>
            <p className="intro">
              Every claim below links to signed manifests, CycloneDX software bills of materials and offline verification tests you can run on a fresh clone.
            </p>
          </div>
          <a
            className="text-link"
            href={GITHUB_PROOFS_URL}
            target="_blank"
            rel="noopener noreferrer"
          >
            Inspect signed manifests
          </a>
        </div>
        <div className="proofs-grid">
          {VERIFIED_PROOFS.map((proof, index) => (
            <article key={proof.id} className="proof-card" data-testid={`proof-card-${proof.id}`}>
              <div className="proof-head">
                <span className="spec-label">{proof.category}</span>
                <span className="index">0{index + 1}</span>
              </div>
              <div className="proof-stat">
                <span className="proof-metric">{proof.metric}</span>
                <span className="proof-metric-label">{proof.metricLabel}</span>
              </div>
              <h3>{proof.title}</h3>
              <p>{proof.summary}</p>
              <ul className="proof-facts" aria-label={`${proof.title} verified measurements`}>
                {proof.facts.map((fact) => (
                  <li key={fact}>{fact}</li>
                ))}
              </ul>
              <div className="proof-footer">
                <a
                  className="text-link"
                  href={proof.href}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  {proof.linkLabel}
                </a>
              </div>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
