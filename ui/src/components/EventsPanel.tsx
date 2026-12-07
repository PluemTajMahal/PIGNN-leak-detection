import type { EventInfo } from "../types";

export default function EventsPanel({ events }: { events: EventInfo[] }) {
  return (
    <table>
      <thead>
        <tr>
          <th>Pipe</th>
          <th>Start</th>
          <th>Dur</th>
          <th>Detected</th>
          <th>Delay</th>
          <th>Water lost</th>
          <th>Loc top-1</th>
        </tr>
      </thead>
      <tbody>
        {events.map((e) => (
          <tr key={e.pipe}>
            <td className="mono">{e.pipe}</td>
            <td className="mono">{e.start.slice(5, 16)}</td>
            <td className="mono">{e.duration_h}h</td>
            <td>
              <span className={`tag ${e.detected ? "yes" : "no"}`}>
                {e.detected ? "YES" : "NO"}
              </span>
            </td>
            <td className="mono">{e.delay_h == null ? "—" : `${e.delay_h}h`}</td>
            <td className="mono">{e.water_lost_m3} m³</td>
            <td>
              <span className={`tag ${e.loc_top1 ? "yes" : "no"}`}>
                {e.loc_top1 ? "✓" : "✗"}
              </span>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
