interface Props {
  probs: number[];
  pipeIds: string[];
  trueLeakPipe: number;
}

export default function PipeRanking({ probs, pipeIds, trueLeakPipe }: Props) {
  const order = probs
    .map((p, i) => ({ i, p }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 5);
  const max = Math.max(0.0001, ...probs);

  return (
    <div>
      {order.map((o, rank) => (
        <div
          key={o.i}
          className={`rank-row${o.i === trueLeakPipe ? " truth" : ""}`}
        >
          <span className="name mono">
            {o.i === trueLeakPipe ? "★ " : `${rank + 1} `}
            {pipeIds[o.i]}
          </span>
          <div className="bar-track">
            <div
              className="bar-fill"
              style={{ width: `${(o.p / max) * 100}%` }}
            />
          </div>
          <span className="pct mono">{(o.p * 100).toFixed(0)}%</span>
        </div>
      ))}
    </div>
  );
}
