// SPDX-License-Identifier: Apache-2.0
import { useState } from "react";
import { ARCHITECTURE_NODES } from "../data/siteContent";
import { ArrowIcon } from "./Icons";

// Project an evenly sampled surface into the same axonometric frame as the plates.
// Integer coordinates keep server output and browser hydration identical.
function project(u: number, v: number) {
  const hill = (x: number, y: number, spread: number) =>
    Math.exp(-spread * ((u - x) ** 2 + (v - y) ** 2));
  const relief = 140 * hill(0.53, 0.39, 22) + 66 * hill(0.24, 0.69, 42)
    + 46 * hill(0.84, 0.58, 54) + 12 * Math.sin(u * 13 + v * 10);
  const rim = Math.sin(Math.PI * u) * Math.sin(Math.PI * v);
  return `${Math.round(260 + 216 * (u - v))},${Math.round(84 + 88 * (u + v) - rim * relief)}`;
}

const samples = Array.from({ length: 41 }, (_, i) => i / 40);
const mesh = samples.map((u) => samples.map((v) => project(u, v)));
// Each ribbon covers the lines behind it on the far side of a peak.
const ribbons = mesh.slice(1).map((row, i) => {
  const previous = mesh[i];
  return {
    face: `M${previous.join(" ")}L${[...row].reverse().join(" ")}Z`,
    ribs: row.map((point, j) => `M${point}L${previous[j]}`).join(""),
  };
});

function Plates({ active }: { active: number }) {
  return (
    <g aria-hidden="true" fill="none" strokeLinejoin="round">
      <defs>
        <pattern id="lattice" width="24" height="10" patternUnits="userSpaceOnUse">
          <path d="M0 5 12 0l12 5-12 5Z" stroke="#77777c" strokeWidth=".55" />
        </pattern>
        <pattern id="pins" width="18" height="8" patternUnits="userSpaceOnUse">
          <circle cx="4" cy="4" r="1.1" fill="#a4a3a1" />
          <circle cx="13" r="1.1" fill="#a4a3a1" />
        </pattern>
        <pattern id="bus" width="12" height="5" patternUnits="userSpaceOnUse">
          <path d="M0 5 12 0" stroke="#858483" strokeWidth=".75" />
        </pattern>
      </defs>
      <path d="M20 172H500M260 24V474M44 140V390M476 140V390M20 380H500"
        stroke="#55555b" strokeDasharray="2 5" />
      {[4, 3, 2, 1].map((i) => (
        <g key={i} transform={`translate(0 ${52 * i})`}>
          <path d="M44 172v6l216 88 216-88v-6" fill="#1b1b21" stroke="#5c5c60" />
          <path d="M44 172 260 84l216 88-216 88Z" fill="#111113" />
          <path d="M44 172 260 84l216 88-216 88Z" fill={`url(#${i === 2 ? "pins" : i === 3 ? "bus" : "lattice"})`}
            stroke={active === i ? "var(--copper)" : "#b3b1ad"} strokeWidth={active === i ? 2 : 1} />
          <path d="m76 172 184 75 184-75M260 196v64" stroke="#ceccc7" strokeOpacity=".55" />
        </g>
      ))}
      <path d="M44 172 260 84l216 88-216 88Z" fill="#111113" stroke="#f5f4f0" />
      {ribbons.map(({ face, ribs }, i) => (
        <g key={i}>
          <path d={face} fill="#111113" stroke="#eae9e2" strokeWidth=".9" />
          <path d={ribs} stroke="#afaea9" strokeWidth=".65" />
        </g>
      ))}
      <path d="M44 172 260 260l216-88" stroke={active === 0 ? "var(--copper)" : "#eae9e2"} strokeWidth="1.8" />
      {[8, 14, 18, 23, 29, 34].map((i) => (
        <circle key={i} cx={mesh[i][40 - i].split(",")[0]} cy={mesh[i][40 - i].split(",")[1]}
          r="3.7" fill="var(--copper)" stroke="#09090b" strokeWidth="1.5" />
      ))}
      <path d="M44 172V380M260 260V468M476 172V380" stroke="#adadae" strokeDasharray="2 5" />
    </g>
  );
}

export function HeroArchitecture() {
  const [active, setActive] = useState(0);
  const stage = ARCHITECTURE_NODES[active];
  const count = ARCHITECTURE_NODES.length;
  return (
    <figure className="architecture">
      <svg className="arch-svg" viewBox="0 0 620 490" role="group" data-testid="hero-arch-svg"
        aria-label="Explore the five stages of building an open model">
        <Plates active={active} />
        {ARCHITECTURE_NODES.map((node, i) => (
          <g key={node.short} transform={`translate(476 ${172 + i * 52})`} className="arch-node"
            role="button" tabIndex={0} aria-pressed={active === i} aria-label={`Inspect ${node.label}`}
            onClick={() => setActive(i)}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                setActive(i);
              }
            }}>
            <rect x="-14" y="-25" width="156" height="50" fill="transparent" />
            <path className="arch-flow-line" d="M0 0H47" stroke="currentColor" />
            <circle r={active === i ? 6 : 4} fill="currentColor" stroke="var(--paper)" strokeWidth="1.6" />
            <text x="59" y="5" fill="currentColor">{node.short}</text>
          </g>
        ))}
      </svg>
      <figcaption className="arch-caption">
        <div aria-live="polite">
          <span className="index">0{active + 1} / 0{count}</span>
          <strong className="arch-caption-name">{stage.label}</strong>
          <p>{stage.summary}</p>
        </div>
        <div className="steps">
          <button aria-label="Previous stage" onClick={() => setActive((active + count - 1) % count)}><ArrowIcon /></button>
          <button aria-label="Next stage" onClick={() => setActive((active + 1) % count)}><ArrowIcon /></button>
        </div>
      </figcaption>
    </figure>
  );
}
