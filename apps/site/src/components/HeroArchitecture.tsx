// SPDX-License-Identifier: Apache-2.0
import { useState, type KeyboardEvent } from "react";
import { ARCHITECTURE_NODES, type ArchitectureNode } from "../data/siteContent";

const EDGES: [ArchitectureNode["id"], ArchitectureNode["id"]][] = [
  ["homeservers", "dht"],
  ["homeservers", "gpus"],
  ["dht", "swarm"],
  ["gpus", "swarm"],
  ["swarm", "local"],
  ["homeservers", "local"],
];

export function HeroArchitecture() {
  const [selectedId, setSelectedId] = useState<ArchitectureNode["id"]>("homeservers");

  const nodeMap = new Map(ARCHITECTURE_NODES.map((node) => [node.id, node]));
  const activeNode = nodeMap.get(selectedId) ?? ARCHITECTURE_NODES[0];

  function handleNodeKeyDown(event: KeyboardEvent<SVGGElement>, id: ArchitectureNode["id"]) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      setSelectedId(id);
    }
  }

  return (
    <div className="arch-card" aria-label="Common Knowledge three-network architecture diagram">
      <div className="arch-card-header">
        <span className="arch-card-title">THREE INDEPENDENT NETWORKS</span>
        <span>Select any node to inspect</span>
      </div>

      <div className="arch-svg-wrap">
        <svg
          className="arch-svg"
          viewBox="0 0 520 364"
          role="group"
          data-testid="hero-arch-svg"
          aria-label="Interactive diagram connecting Pubky Homeservers, Mainline DHT, Consumer GPUs, BitTorrent v2 Swarm, and Local ck serve"
        >
          <defs>
            <pattern id="ck-grid" width="24" height="24" patternUnits="userSpaceOnUse">
              <circle cx="1.5" cy="1.5" r="1" fill="rgba(148, 163, 184, 0.16)" />
            </pattern>
            <radialGradient id="ck-core-glow" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="rgba(45, 212, 191, 0.24)" />
              <stop offset="100%" stopColor="rgba(45, 212, 191, 0)" />
            </radialGradient>
          </defs>

          <rect x="8" y="8" width="504" height="348" rx="14" fill="url(#ck-grid)" />
          <circle cx="260" cy="182" r="142" fill="url(#ck-core-glow)" />

          <g>
            {EDGES.map(([fromId, toId]) => {
              const from = nodeMap.get(fromId);
              const to = nodeMap.get(toId);
              if (!from || !to) {
                return null;
              }
              const isActive = fromId === selectedId || toId === selectedId;
              return (
                <g key={`${fromId}-${toId}`}>
                  <line
                    x1={from.x}
                    y1={from.y}
                    x2={to.x}
                    y2={to.y}
                    stroke={isActive ? "#2dd4bf" : "rgba(148, 163, 184, 0.24)"}
                    strokeWidth={isActive ? 2.2 : 1.3}
                  />
                  {isActive && (
                    <line
                      x1={from.x}
                      y1={from.y}
                      x2={to.x}
                      y2={to.y}
                      stroke="#5eead4"
                      strokeWidth="2.4"
                      className="arch-flow-line"
                    />
                  )}
                </g>
              );
            })}
          </g>

          <g>
            {ARCHITECTURE_NODES.map((node) => {
              const isSelected = node.id === selectedId;
              const pillWidth = 166;
              const pillHeight = 46;
              return (
                <g
                  key={node.id}
                  className="arch-node-btn"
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
                      x={node.x - pillWidth / 2 - 4}
                      y={node.y - pillHeight / 2 - 4}
                      width={pillWidth + 8}
                      height={pillHeight + 8}
                      rx="14"
                      fill="none"
                      stroke="rgba(45, 212, 191, 0.5)"
                      strokeWidth="1.6"
                    />
                  )}
                  <rect
                    x={node.x - pillWidth / 2}
                    y={node.y - pillHeight / 2}
                    width={pillWidth}
                    height={pillHeight}
                    rx="11"
                    fill={isSelected ? "#132936" : "#131d2d"}
                    stroke={isSelected ? "#2dd4bf" : "rgba(148, 163, 184, 0.48)"}
                    strokeWidth={isSelected ? 1.9 : 1.3}
                  />
                  <circle
                    cx={node.x - pillWidth / 2 + 16}
                    cy={node.y}
                    r="4.2"
                    fill={isSelected ? "#2dd4bf" : "#94a3b8"}
                  />
                  <text
                    x={node.x - pillWidth / 2 + 28}
                    y={node.y + 4}
                    fill={isSelected ? "#f8fafc" : "#e2e8f0"}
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

      <div className="arch-caption" aria-live="polite">
        <div className="arch-caption-meta">
          <span className="arch-caption-name">{activeNode.label}</span>
          <span className="arch-caption-tag">{activeNode.network}</span>
        </div>
        <p className="arch-caption-text">{activeNode.summary}</p>
      </div>
    </div>
  );
}
