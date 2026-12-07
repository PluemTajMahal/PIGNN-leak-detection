import { useMemo } from "react";
import type { ResultRow } from "../types";

const SENSOR_ORDER = ["full", "flow_only", "half", "minimal", "pressure_only"];
const MODEL_ORDER = ["fingerprint", "mlp", "gnn", "pignn"];

export default function ResultsTable({ results }: { results: ResultRow[] }) {
  const { rows, bestPerConfig } = useMemo(() => {
    const rows = [...results].sort(
      (a, b) =>
        SENSOR_ORDER.indexOf(a.sensor_config) - SENSOR_ORDER.indexOf(b.sensor_config) ||
        MODEL_ORDER.indexOf(a.model) - MODEL_ORDER.indexOf(b.model)
    );
    const bestPerConfig: Record<string, number> = {};
    for (const r of results) {
      bestPerConfig[r.sensor_config] = Math.max(
        bestPerConfig[r.sensor_config] ?? 0,
        r.top1
      );
    }
    return { rows, bestPerConfig };
  }, [results]);

  return (
    <table>
      <thead>
        <tr>
          <th>Sensor config</th>
          <th>Model</th>
          <th>Channels</th>
          <th>Top-1</th>
          <th>Top-3</th>
          <th>Unseen pipe</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => {
          const best = r.top1 === bestPerConfig[r.sensor_config];
          return (
            <tr key={`${r.sensor_config}-${r.model}`}>
              <td>{r.sensor_config}</td>
              <td className="mono">{r.model}</td>
              <td className="mono">{r.channels}</td>
              <td className={`mono ${best ? "best" : ""}`}>
                {(r.top1 * 100).toFixed(1)}%
              </td>
              <td className="mono">{(r.top3 * 100).toFixed(1)}%</td>
              <td className="mono">{(r.unseen_top1 * 100).toFixed(1)}%</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
