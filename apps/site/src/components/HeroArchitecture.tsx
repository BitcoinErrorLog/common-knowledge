// SPDX-License-Identifier: Apache-2.0
import { useState, type KeyboardEvent } from "react";
import { ARCHITECTURE_NODES, type ArchitectureNode } from "../data/siteContent";
import { StageGlyph } from "./Icons";

interface CurvedEdge {
  from: ArchitectureNode["id"];
  to: ArchitectureNode["id"];
  cx: number;
  cy: number;
  accent: "cobalt" | "amber";
}

const EDGES: CurvedEdge[] = [
  { from: "datasets", to: "training", cx: 146, cy: 90, accent: "cobalt" },
  { from: "datasets", to: "evals", cx: 374, cy: 90, accent: "amber" },
  { from: "training", to: "swarm", cx: 94, cy: 252, accent: "cobalt" },
  { from: "evals", to: "local", cx: 426, cy: 252, accent: "amber" },
  { from: "swarm", to: "local", cx: 260, cy: 334, accent: "amber" },
  { from: "evals", to: "swarm", cx: 266, cy: 234, accent: "cobalt" },
];

const HUB_X = 260;
const HUB_Y = 186;

export function HeroArchitecture() {
  const [selectedId, setSelectedId] = useState<ArchitectureNode["id"]>("datasets");

  const nodeMap = new Map(ARCHITECTURE_NODES.map((node) => [node.id, node]));
  const activeIndex = Math.max(0, ARCHITECTURE_NODES.findIndex((n) => n.id === selectedId));
  const activeNode = ARCHITECTURE_NODES[activeIndex] ?? ARCHITECTURE_NODES[0];

  function handleNodeKeyDown(event: KeyboardEvent<SVGGElement>, id: ArchitectureNode["id"]) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      setSelectedId(id);
    }
  }

  return (
    <div className="arch-card" aria-label="Common Knowledge collaborative open-source AI network diagram">
      <div className="arch-card-header">
        <span className="arch-card-title">COLLABORATIVE OPEN-AI NETWORK</span>
        <span className="arch-stage-count">{`0${activeIndex + 1} / 0${ARCHITECTURE_NODES.length}`}</span>
      </div>

      <div className="arch-svg-wrap">
        <svg
          className="arch-svg"
          viewBox="0 0 520 364"
          role="group"
          data-testid="hero-arch-svg"
          aria-label="Interactive diagram connecting Open Datasets, Distributed GPUs, Merging and Evals, BitTorrent v2 Swarm, and Local Execution"
        >
          <defs>
            <pattern id="ck-grid" width="24" height="24" patternUnits="userSpaceOnUse">
              <circle cx="1.5" cy="1.5" r="1" fill="rgba(148, 163, 184, 0.18)" />
            </pattern>
            <radialGradient id="ck-core-cobalt" cx="62%" cy="38%" r="54%">
              <stop offset="0%" stopColor="rgba(79, 140, 255, 0.30)" />
              <stop offset="100%" stopColor="rgba(79, 140, 255, 0)" />
            </radialGradient>
            <radialGradient id="ck-core-amber" cx="38%" cy="68%" r="50%">
              <stop offset="0%" stopColor="rgba(255, 176, 32, 0.22)" />
              <stop offset="100%" stopColor="rgba(255, 176, 32, 0)" />
            </radialGradient>
            <linearGradient id="ck-hub-grad" x1="234" y1="158" x2="286" y2="214" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#4f8cff" />
              <stop offset="100%" stopColor="#ffb020" />
            </linearGradient>
          </defs>

          <rect x="8" y="8" width="504" height="348" rx="14" fill="url(#ck-grid)" />
          <circle cx="260" cy="186" r="150" fill="url(#ck-core-cobalt)" />
          <circle cx="260" cy="186" r="134" fill="url(#ck-core-amber)" />

          <g aria-hidden="true">
            {ARCHITECTURE_NODES.map((node) => {
              const isSelected = node.id === selectedId;
              return (
                <line
                  key={`spoke-${node.id}`}
                  x1={HUB_X}
                  y1={HUB_Y}
                  x2={node.x}
                  y2={node.y}
                  stroke={isSelected ? "rgba(255, 176, 32, 0.55)" : "rgba(148, 163, 184, 0.16)"}
                  strokeWidth={isSelected ? 1.6 : 1}
                  strokeDasharray="3 4"
                />
              );
            })}
          </g>

          <g>
            {EDGES.map((edge) => {
              const from = nodeMap.get(edge.from);
              const to = nodeMap.get(edge.to);
              if (!from || !to) return null;
              const isActive = edge.from === selectedId || edge.to === selectedId;
              const d = `M ${from.x} ${from.y} Q ${edge.cx} ${edge.cy} ${to.x} ${to.y}`;
              const activeStroke = edge.accent === "amber" ? "#ffb020" : "#4f8cff";
              const flowStroke = edge.accent === "amber" ? "#fcd34d" : "#93c5fd";
              const midX = 0.25 * from.x + 0.5 * edge.cx + 0.25 * to.x;
              const midY = 0.25 * from.y + 0.5 * edge.cy + 0.25 * to.y;
              return (
                <g key={`${edge.from}-${edge.to}`}>
                  <path
                    d={d}
                    fill="none"
                    stroke={isActive ? activeStroke : "rgba(148, 163, 184, 0.26)"}
                    strokeWidth={isActive ? 2.2 : 1.3}
                  />
                  {isActive && (
                    <>
                      <path
                        d={d}
                        fill="none"
                        stroke={flowStroke}
                        strokeWidth="2.4"
                        className="arch-flow-line"
                      />
                      <circle cx={midX} cy={midY} r="3.4" fill={flowStroke} className="arch-flow-dot" />
                    </>
                  )}
                </g>
              );
            })}
          </g>

          <g aria-hidden="true">
            <polygon
              points="260,158 285,172 285,200 260,214 235,200 235,172"
              fill="#0c1528"
              stroke="url(#ck-hub-grad)"
              strokeWidth="2"
            />
            <text
              x={HUB_X}
              y={HUB_Y - 2}
              textAnchor="middle"
              fill="#fcd34d"
              fontSize="11.5"
              fontWeight="700"
              fontFamily="var(--font-mono)"
            >
              ck
            </text>
            <text
              x={HUB_X}
              y={HUB_Y + 12}
              textAnchor="middle"
              fill="#93c5fd"
              fontSize="8.5"
              fontWeight="600"
              fontFamily="var(--font-mono)"
            >
              MERKLE
            </text>
          </g>

          <g>
            {ARCHITECTURE_NODES.map((node) => {
              const isSelected = node.id === selectedId;
              const pillWidth = 172;
              const pillHeight = 46;
              const leftX = node.x - pillWidth / 2;
              const topY = node.y - pillHeight / 2;
              const isAmberNode = node.id === "datasets" || node.id === "evals" || node.id === "local";
              const idleStroke = isAmberNode ? "rgba(255, 176, 32, 0.42)" : "rgba(79, 140, 255, 0.45)";
              const glyphColor = isSelected ? "#ffb020" : isAmberNode ? "#fcd34d" : "#7cb0ff";
              return (
                <g
                  key={node.id}
                  className={`arch-node-btn ${isSelected ? "arch-node-btn-active" : ""}`}
                  role="button"
                  tabIndex={0}
                  aria-pressed={isSelected}
                  aria-label={`Inspect ${node.label}`}
                  onClick={() => setSelectedId(node.id)}
                  onMouseEnter={() => setSelectedId(node.id)}
                  onKeyDown={(event) => handleNodeKeyDown(event, node.id)}
                >
                  {isSelected && (
                    <rect
                      x={leftX - 4}
                      y={topY - 4}
                      width={pillWidth + 8}
                      height={pillHeight + 8}
                      rx="14"
                      fill="none"
                      stroke="rgba(255, 176, 32, 0.55)"
                      strokeWidth="1.6"
                    />
                  )}
                  <rect
                    x={leftX}
                    y={topY}
                    width={pillWidth}
                    height={pillHeight}
                    rx="11"
                    fill={isSelected ? "#162646" : "#0e172a"}
                    stroke={isSelected ? "#4f8cff" : idleStroke}
                    strokeWidth={isSelected ? 1.9 : 1.35}
                  />
                  <StageGlyph id={node.id} x={leftX + 12} y={node.y - 7} color={glyphColor} />
                  <text
                    x={leftX + 33}
                    y={node.y + 4}
                    fill={isSelected ? "#ffffff" : "#e2e8f0"}
                    fontSize="12"
                    fontWeight="600"
                    fontFamily="var(--font-sans)"
                  >
                    {node.shortLabel}
                  </text>
                </g>
              );
            })}
          </g>
        </svg>
      </div>

      <div className="arch-mobile-pills" role="group" aria-label="Select network stage">
        {ARCHITECTURE_NODES.map((node, index) => {
          const isSelected = node.id === selectedId;
          return (
            <button
              key={`pill-${node.id}`}
              type="button"
              className={`arch-mobile-pill ${isSelected ? "arch-mobile-pill-active" : ""}`}
              aria-pressed={isSelected}
              onClick={() => setSelectedId(node.id)}
            >
              <span className="arch-pill-index" aria-hidden="true">{`0${index + 1}`}</span>
              <span>{node.shortLabel}</span>
            </button>
          );
        })}
      </div>

      <div className="arch-caption" aria-live="polite">
        <div className="arch-caption-meta">
          <span className="arch-caption-name">{activeNode.label}</span>
          <span className="arch-caption-tag">{activeNode.stage}</span>
        </div>
        <p className="arch-caption-text">{activeNode.summary}</p>
      </div>
    </div>
  );
}
