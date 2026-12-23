// SPDX-License-Identifier: Apache-2.0
import { GITHUB_REPO_URL, THREE_RINGS } from "../data/siteContent";
import { OpenAperturePaths } from "./Icons";

export function ThreeRingsSection() {
  return (
    <section id="open-source" className="section" aria-labelledby="open-source-heading">
      <div className="container">
        <div className="section-header">
          <div>
            <p className="eyebrow">Licensing</p>
            <h2 id="open-source-heading">Three rings of <em>open source.</em></h2>
          </div>
          <a className="text-link" href={`${GITHUB_REPO_URL}/blob/main/ci/check_purity.py`}>Inspect the license checks</a>
        </div>
        <div className="split rings">
          <svg viewBox="0 0 480 400" className="rings-svg" role="img"
            aria-label="Apache-2.0 core, permissive dependencies and data, then optional out-of-tree plugins">
            <defs>
              <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse">
                <path d="M0 6 6 0" stroke="#626266" strokeWidth=".8" />
              </pattern>
            </defs>
            <g transform="translate(196 200)" fill="none">
              <circle r="181" stroke="#8a8a8f" strokeWidth="5" strokeDasharray="1 5.32" />
              <circle r="166" stroke="#86868a" strokeDasharray="5 5" />
              <circle r="124" stroke="#deddd9" fill="url(#hatch)" />
              <circle r="96" fill="var(--paper)" stroke="#9f9fa6" />
              <path d="M-190 0H190M0-190V190" stroke="#414147" strokeDasharray="3 6" />
              <circle r="74" fill="var(--raised)" stroke="var(--copper)" />
              <circle r="66" stroke="var(--copper)" strokeOpacity=".38" />
              <svg x="-21" y="-35" width="42" height="42" viewBox="0 0 32 32" fill="#f5f4f0" aria-hidden="true">
                <OpenAperturePaths />
              </svg>
              <text y="31" textAnchor="middle" fill="var(--ink)" fontSize="14">Apache-2.0</text>
              {[[53, -52], [110, 0], [144, 83]].map(([x, y], i) => (
                <g key={i} stroke={i === 0 ? "var(--copper)" : "var(--ink)"}>
                  <path d={`M${x} ${y}h28L205 ${100 * (i - 1)}h24`} />
                  <circle cx={x} cy={y} r="4" fill="var(--paper)" strokeWidth="2" />
                  <text x="242" y={100 * (i - 1) + 5} stroke="none" fill="var(--ink)" fontSize="16">0{i + 1}</text>
                </g>
              ))}
            </g>
          </svg>
          <div className="rail">
            {THREE_RINGS.map(([title, summary], i) => (
              <article key={title}>
                <span className="index">0{i + 1}</span>
                <div><h3>{title}</h3><p>{summary}</p></div>
              </article>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
