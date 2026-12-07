import { useMemo } from "react";
import type { Network } from "../types";

interface Props {
  network: Network;
  probs: number[]; // [12] current pipe probabilities
  trueLeakPipe: number; // index or -1
  pipeIds: string[];
}

const W = 760;
const H = 300;
const PAD = 70;

function probColor(p: number, pmax: number): string {
  const t = pmax > 0 ? p / pmax : 0;
  // dim steel -> hot magenta/red as probability rises
  const hue = 200 - 160 * t; // 200 (cyan) -> 40 (amber/red)
  const light = 42 + 22 * t;
  const sat = 70 + 30 * t;
  return `hsl(${hue} ${sat}% ${light}%)`;
}

export default function NetworkMap({ network, probs, trueLeakPipe, pipeIds }: Props) {
  const pos = useMemo(() => {
    const all = [...network.nodes, network.reservoir];
    const xs = all.map((n) => n.x);
    const ys = all.map((n) => n.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const sx = (W - 2 * PAD) / (maxX - minX || 1);
    const sy = (H - 2 * PAD) / (maxY - minY || 1);
    const project = (x: number, y: number): [number, number] => [
      PAD + (x - minX) * sx,
      // flip y so larger y is up
      H - PAD - (y - minY) * sy,
    ];
    const p: Record<string, [number, number]> = {};
    for (const n of network.nodes) p[n.id] = project(n.x, n.y);
    p[network.reservoir.id] = project(network.reservoir.x, network.reservoir.y);
    return p;
  }, [network]);

  const pmax = Math.max(0.0001, ...probs);

  return (
    <div className="mapwrap">
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
        <defs>
          <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="3.2" result="b" />
            <feMerge>
              <feMergeNode in="b" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
          <radialGradient id="resg">
            <stop offset="0%" stopColor="#22d3ee" />
            <stop offset="100%" stopColor="#0ea5b7" />
          </radialGradient>
        </defs>

        {/* pipes */}
        {network.pipes.map((p) => {
          const a = pos[p.from];
          const b = pos[p.to];
          if (!a || !b) return null;
          const prob = probs[p.index] ?? 0;
          const t = prob / pmax;
          const isTrue = p.index === trueLeakPipe;
          const col = probColor(prob, pmax);
          const mx = (a[0] + b[0]) / 2;
          const my = (a[1] + b[1]) / 2;
          return (
            <g key={p.id}>
              <line
                x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]}
                stroke={col}
                strokeWidth={2 + 7 * t}
                strokeLinecap="round"
                opacity={0.35 + 0.65 * t}
                filter={t > 0.25 ? "url(#glow)" : undefined}
              />
              {/* animated flow dashes */}
              <line
                x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]}
                stroke="rgba(255,255,255,0.5)" strokeWidth={1.2}
                strokeDasharray="2 14" strokeLinecap="round"
              >
                <animate attributeName="stroke-dashoffset" from="16" to="0"
                  dur="0.9s" repeatCount="indefinite" />
              </line>
              {t > 0.12 && (
                <text x={mx} y={my - 6} fill={col} fontSize="11"
                  fontFamily="JetBrains Mono" textAnchor="middle">
                  {pipeIds[p.index]}
                </text>
              )}
              {isTrue && (
                <circle className="pulse-dot" cx={mx} cy={my} r="6" fill="#ff4d6d">
                  <animate attributeName="r" values="5;11;5" dur="1.1s"
                    repeatCount="indefinite" />
                  <animate attributeName="opacity" values="1;0.3;1" dur="1.1s"
                    repeatCount="indefinite" />
                </circle>
              )}
            </g>
          );
        })}

        {/* reservoir */}
        <g>
          <rect
            x={pos[network.reservoir.id][0] - 16}
            y={pos[network.reservoir.id][1] - 12}
            width="32" height="24" rx="5" fill="url(#resg)" filter="url(#glow)" />
          <text x={pos[network.reservoir.id][0]} y={pos[network.reservoir.id][1] + 30}
            fill="#8ea2c6" fontSize="10" textAnchor="middle">R1</text>
        </g>

        {/* junctions */}
        {network.nodes.map((n) => {
          const [x, y] = pos[n.id];
          return (
            <g key={n.id}>
              <circle cx={x} cy={y} r="11" fill="#0b1220"
                stroke="rgba(120,170,255,0.5)" strokeWidth="1.5" />
              <text x={x} y={y + 3.5} fill="#cfe0ff" fontSize="9.5"
                textAnchor="middle" fontFamily="JetBrains Mono">{n.id}</text>
            </g>
          );
        })}
      </svg>
      <div className="legend">
        <span><i className="dotb" style={{ background: "hsl(200 75% 45%)" }} /> low prob</span>
        <span><i className="dotb" style={{ background: "hsl(40 95% 55%)" }} /> high prob</span>
        <span><i className="dotb" style={{ background: "#ff4d6d" }} /> true leak (answer key)</span>
      </div>
    </div>
  );
}
