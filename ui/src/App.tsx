import { useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { useDemoData, usePlayback } from "./useDemo";
import KpiCards from "./components/KpiCards";
import NetworkMap from "./components/NetworkMap";
import TimeSeries from "./components/TimeSeries";
import PipeRanking from "./components/PipeRanking";
import EventsPanel from "./components/EventsPanel";
import ResultsTable from "./components/ResultsTable";

type Mode = "replay" | "results";

export default function App() {
  const { demo, error } = useDemoData();
  const [mode, setMode] = useState<Mode>("replay");

  if (error)
    return (
      <div className="loading">
        Failed to load demo_data.json — run <code>&nbsp;python -m pignn.export_demo</code>
      </div>
    );
  if (!demo) return <div className="loading">Loading leak intelligence…</div>;

  return (
    <div className="app">
      <div className="topbar">
        <div className="brand">
          <div className="logo">≈</div>
          <div>
            <h1>PIGNN · Leak Intelligence</h1>
            <p>Physics-informed graph localization · 10-node network</p>
          </div>
        </div>
        <div className="spacer" />
        <div className="modeswitch">
          <button
            className={mode === "replay" ? "active" : ""}
            onClick={() => setMode("replay")}
          >
            ▶ Replay
          </button>
          <button
            className={mode === "results" ? "active" : ""}
            onClick={() => setMode("results")}
          >
            ◆ Benchmarks
          </button>
        </div>
      </div>
      <div className="banner">
        ⚠ Simulation only (EPANET/WNTR). Not validated on a real network.
      </div>

      <AnimatePresence mode="wait">
        {mode === "replay" ? (
          <motion.div
            key="replay"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
          >
            <Replay demo={demo} />
          </motion.div>
        ) : (
          <motion.div
            key="results"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
          >
            <Results demo={demo} />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

function Replay({ demo }: { demo: NonNullable<ReturnType<typeof useDemoData>["demo"]> }) {
  const s = demo.series;
  const pb = usePlayback(demo.meta.n_steps);
  const { t } = pb;

  const trueLeak = s.leak_pipe[t];
  const alarm = !!s.alarm[t];

  const kpis = useMemo(() => {
    const detected = demo.events.filter((e) => e.detected).length;
    const locOk = demo.events.filter((e) => e.loc_top1).length;
    return [
      { label: "Water leaked", value: demo.water_budget.leaked_m3, suffix: "m³", decimals: 0 },
      { label: "Share of supply", value: demo.water_budget.leaked_pct, suffix: "%", decimals: 2 },
      { label: "Events detected", value: detected, suffix: `/ ${demo.events.length}` },
      { label: "Localized top-1", value: locOk, suffix: `/ ${demo.events.length}` },
    ];
  }, [demo]);

  return (
    <>
      <KpiCards kpis={kpis} />

      <div className="panel" style={{ marginBottom: 16 }}>
        <div className="clock">
          <span className="time mono">{demo.time[t]}</span>
          <span className={`chip ${alarm ? "alarm" : "ok"}`}>
            {alarm ? "● ALARM" : "● NOMINAL"}
          </span>
          <span className="mono" style={{ color: "var(--muted)", fontSize: 12 }}>
            detector {s.stat[t].toFixed(2)} / thr {s.threshold.toFixed(2)}
          </span>
          <div className="spacer" />
          <div className="controls">
            <button className="btn" onClick={() => pb.jump(-96)}>⏮ 1d</button>
            <button className="btn primary" onClick={pb.toggle}>
              {pb.playing ? "❚❚ Pause" : "▶ Play"}
            </button>
            <button className="btn" onClick={() => pb.jump(96)}>1d ⏭</button>
            <button className="btn" onClick={pb.cycleSpeed}>{pb.speed}×</button>
          </div>
        </div>
        <input
          className="scrub"
          type="range"
          min={0}
          max={demo.meta.n_steps - 1}
          value={t}
          onChange={(e) => pb.setT(+e.target.value)}
        />
      </div>

      <div className="grid layout">
        <div className="grid" style={{ gap: 16 }}>
          <div className="panel">
            <h3>Live pipe-probability map</h3>
            <NetworkMap
              network={demo.network}
              probs={s.pipe_probs[t]}
              trueLeakPipe={trueLeak}
              pipeIds={demo.pipe_ids}
            />
          </div>
          <div className="panel">
            <h3>Hydraulics & detector — click to seek</h3>
            <TimeSeries series={s} t={t} onSeek={pb.setT} />
          </div>
        </div>

        <div className="grid" style={{ gap: 16 }}>
          <div className="panel">
            <h3>Localizer ranking</h3>
            <PipeRanking
              probs={s.pipe_probs[t]}
              pipeIds={demo.pipe_ids}
              trueLeakPipe={trueLeak}
            />
            {trueLeak >= 0 ? (
              <div className="answer leak">
                Answer key: leaking <b>{demo.pipe_ids[trueLeak]}</b> ·{" "}
                {s.leak_flow[t].toFixed(2)} m³/h
              </div>
            ) : (
              <div className="answer none">Answer key: no active leak</div>
            )}
          </div>
          <div className="panel">
            <h3>The 3 events (answer key vs system)</h3>
            <EventsPanel events={demo.events} />
          </div>
        </div>
      </div>
    </>
  );
}

function Results({ demo }: { demo: NonNullable<ReturnType<typeof useDemoData>["demo"]> }) {
  const flow = demo.results.find((r) => r.sensor_config === "flow_only" && r.model === "pignn");
  const press = demo.results.find((r) => r.sensor_config === "pressure_only" && r.model === "fingerprint");
  const full = demo.results.find((r) => r.sensor_config === "full" && r.model === "pignn");

  const kpis = [
    { label: "Best top-1 (full)", value: (full?.top1 ?? 0) * 100, suffix: "%", decimals: 1 },
    { label: "Flow-only top-1", value: (flow?.top1 ?? 0) * 100, suffix: "%", decimals: 1 },
    { label: "Pressure-only top-1", value: (press?.top1 ?? 0) * 100, suffix: "%", decimals: 1 },
    { label: "Random baseline", value: 8.3, suffix: "%", decimals: 1 },
  ];

  return (
    <>
      <KpiCards kpis={kpis} />
      <div className="panel" style={{ marginBottom: 16 }}>
        <h3>Benchmarks — model × sensor configuration (mean of 3 seeds)</h3>
        <ResultsTable results={demo.results} />
      </div>
      <div className="panel">
        <h3>What the numbers say</h3>
        <ul style={{ color: "var(--muted)", lineHeight: 1.8, fontSize: 14 }}>
          <li>
            <b style={{ color: "var(--txt)" }}>Flow sensors pay off.</b> Flow-only
            (~81%) beats pressure-only (~47%); pressure barely adds on top of flow.
          </li>
          <li>
            <b style={{ color: "var(--txt)" }}>GNN generalizes to unseen pipes</b>{" "}
            (~42% top-1) while MLP and the fingerprint baseline score 0% there.
          </li>
          <li>
            <b style={{ color: "var(--txt)" }}>Physics-informed ≈ GNN</b> on top-1; the
            fingerprint prior lifts top-3 slightly.
          </li>
        </ul>
      </div>
    </>
  );
}
