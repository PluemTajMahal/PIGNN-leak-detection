import { useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import MapScene from "./MapScene";
import { getNetwork, postLeak, postPredict } from "./api";
import type { LeakResp, NetworkT, PredictResp } from "./types";

type Page = "overview" | "network" | "alerts" | "analytics" | "settings";
type Focus = { kind: "pipe" | "node"; id: string } | null;
type Assessment = { leak: LeakResp; prediction: PredictResp; createdAt: Date };
type AlertItem = {
  id: string;
  title: string;
  description: string;
  severity: "critical" | "warning";
  entity: Exclude<Focus, null>;
  value: string;
  time: string;
};

const NAV: { id: Page; title: string; icon: IconName }[] = [
  { id: "overview", title: "Home", icon: "grid" },
  { id: "alerts", title: "Alerts & Feed", icon: "bell" },
  { id: "network", title: "Network", icon: "network" },
  { id: "analytics", title: "Analytics", icon: "chart" },
  { id: "settings", title: "Setting", icon: "settings" },
];

const TITLES: Record<Page, { title: string; subtitle: string }> = {
  overview: { title: "Select Network Zone", subtitle: "เลือกพื้นที่เครือข่ายที่ต้องการตรวจสอบ" },
  network: { title: "Pipe network", subtitle: "Inspect pipe segments, junctions and sensor locations." },
  alerts: { title: "Alert center", subtitle: "Review model-flagged locations and inspect the related assets." },
  analytics: { title: "Analytics", subtitle: "Model evaluation and scenario-bank performance." },
  settings: { title: "System settings", subtitle: "Model, map and data source configuration." },
};

export default function App() {
  const [network, setNetwork] = useState<NetworkT | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [page, setPage] = useState<Page>("overview");
  const [focus, setFocus] = useState<Focus>(null);
  const [assessment, setAssessment] = useState<Assessment | null>(null);
  const [layers, setLayers] = useState({ pipes: true, sensors: true });
  const [search, setSearch] = useState("");
  const [modalOpen, setModalOpen] = useState(false);
  const [targetPipe, setTargetPipe] = useState("");
  const [holeMm, setHoleMm] = useState(8);
  const [leakMode, setLeakMode] = useState<"burst" | "gradual">("burst");
  const [timeOfDay, setTimeOfDay] = useState(72);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = useState(new Date());

  useEffect(() => {
    getNetwork()
      .then((data) => {
        setNetwork(data);
        setTargetPipe(data.pipes[0]?.id ?? "");
      })
      .catch((error: unknown) => setLoadError(error instanceof Error ? error.message : "Network API unavailable"));
  }, []);

  const alerts = useMemo<AlertItem[]>(() => {
    if (!assessment) return [];
    const { prediction, createdAt } = assessment;
    const time = createdAt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const candidate = prediction.topk[0];
    const out: AlertItem[] = [];
    if (candidate) {
      out.push({
        id: `pipe-${candidate.pipe}`,
        title: "Leak location candidate",
        description: "Highest-scoring pipe from model assessment",
        severity: candidate.prob >= 0.5 ? "critical" : "warning",
        entity: { kind: "pipe", id: candidate.pipe },
        value: `${(candidate.prob * 100).toFixed(1)}% confidence`,
        time,
      });
    }
    for (const sensor of prediction.sensors_fired) {
      out.push({
        id: `sensor-${sensor.id}`,
        title: "Sensor deviation",
        description: "Reading differs from the hydraulic baseline",
        severity: sensor.z >= 0.65 ? "critical" : "warning",
        entity: { kind: "node", id: sensor.id },
        value: `Response index ${sensor.z.toFixed(2)}`,
        time,
      });
    }
    return out;
  }, [assessment]);

  const openAssessment = () => {
    if (!network) return;
    const preferred = focus?.kind === "pipe" ? focus.id : network.pipes[0]?.id;
    setTargetPipe(preferred ?? "");
    setActionError(null);
    setModalOpen(true);
  };

  const runAssessment = async () => {
    if (!network || !targetPipe) return;
    setBusy(true);
    setActionError(null);
    try {
      const leak = await postLeak(targetPipe, holeMm, leakMode, timeOfDay);
      const prediction = await postPredict(leak.pressure, leak.flow, timeOfDay, leak.true_pipe);
      const result = { leak, prediction, createdAt: new Date() };
      setAssessment(result);
      setLastUpdated(new Date());
      setFocus({ kind: "pipe", id: prediction.topk[0]?.pipe ?? targetPipe });
      setPage("overview");
      setModalOpen(false);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : "Assessment failed");
    } finally {
      setBusy(false);
    }
  };

  const focusAlert = (alert: AlertItem) => setFocus(alert.entity);

  if (!network) {
    return <div className="ops-loading">{loadError ? `Cannot connect to network service · ${loadError}` : "Connecting to network service…"}</div>;
  }

  const pageInfo = TITLES[page];
  return (
    <div className="ops-shell">
      <aside className="ops-sidebar">
        <div className="ops-brand">
          <div className="ops-brand-mark"><Icon name="water" size={22} /></div>
          <div><strong>ALERTS &amp; REMEDIATION</strong><small>WATER NETWORK</small></div>
        </div>

        <nav className="ops-nav" aria-label="Main navigation">
          {NAV.map((item) => (
            <button key={item.id} className={`ops-nav-item ${page === item.id ? "active" : ""}`} onClick={() => setPage(item.id)}>
              <Icon name={item.icon} size={18} />
              <span>{item.title}</span>
              {item.id === "alerts" && alerts.length > 0 && <b className="ops-nav-count">{alerts.length}</b>}
            </button>
          ))}
        </nav>

        <div className="ops-sidebar-bottom">
          <div className="ops-connection"><span className="ops-connection-dot" /><span>Model service connected</span></div>
          <div className="ops-data-note">Hydraulic model data<br /><b>{network.meta.scenario_source}</b></div>
          <div className="ops-user"><div className="ops-avatar">CM</div><div><strong>Operations</strong><small>Local workspace</small></div><Icon name="more" size={18} /></div>
        </div>
      </aside>

      <section className="ops-main">
        <header className="ops-topbar">
          <div className="ops-topbar-spacer" />
          <button className="ops-icon-button ops-notification-button" aria-label="Open alerts" onClick={() => setPage("alerts")}><Icon name="bell" size={18} />{alerts.length > 0 && <i>{alerts.length}</i>}</button>
          <button className="ops-top-user"><div className="ops-avatar">AD</div><span>Admin user</span><Icon name="chevron" size={14} /></button>
        </header>

        <main className="ops-content">
          <div className="ops-page-head">
            <div>
              <div className="ops-eyebrow">OPERATIONS / CHIANG MAI</div>
              <h1>{pageInfo.title}</h1>
              <p>{pageInfo.subtitle}</p>
            </div>
            <div className="ops-page-actions">
              <div className="ops-updated"><Icon name="clock" size={15} /> Updated {lastUpdated.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</div>
              <button className="ops-button primary" onClick={openAssessment} disabled={busy}><Icon name="scan" size={17} /> Run assessment</button>
            </div>
          </div>

          {actionError && <div className="ops-error" role="alert"><Icon name="alert" size={17} />{actionError}<button onClick={() => setActionError(null)} aria-label="Dismiss"><Icon name="close" size={15} /></button></div>}

          {page === "analytics" ? (
            <AnalyticsPage network={network} assessment={assessment} />
          ) : page === "settings" ? (
            <SettingsPage network={network} />
          ) : (
            <>
              {page === "overview" && (
                <div className="ops-stat-grid">
                  <StatCard icon="pipe" label="Pipe segments" value={network.pipes.length.toLocaleString()} detail={`${network.nodes.length} junctions in network`} tone="blue" />
                  <StatCard icon="bell" label="Alert points" value={alerts.length.toLocaleString()} detail={assessment ? "From latest model assessment" : "Awaiting sensor signal"} tone={alerts.length ? "amber" : "green"} />
                  <StatCard icon="clock" label="In progress" value={busy ? "1" : "0"} detail={busy ? "Model assessment running" : "No active investigation"} tone="amber" />
                  <StatCard icon="sensor" label="Sensor channels" value={(network.sensors.pressure.length + network.sensors.flow.length).toLocaleString()} detail={`${network.sensors.pressure.length} pressure · ${network.sensors.flow.length} flow`} tone="green" />
                </div>
              )}

              <div className={`ops-dashboard-grid ${page === "network" ? "network-page" : ""}`}>
                <section className="ops-card ops-map-card">
                  <div className="ops-card-head">
                      <div><h2>{page === "alerts" ? "Alert locations" : "Site overview · pipe network"}</h2><p>{network.nodes.length} junctions <i /> {network.pipes.length} pipe segments <i /> {network.meta.area}</p></div>
                    <div className="ops-map-actions">
                      <label className="ops-map-search"><Icon name="search" size={14} /><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search point" />{search && <button onClick={() => setSearch("")} aria-label="Clear search"><Icon name="close" size={12} /></button>}</label>
                      <button className={`ops-layer-button ${layers.pipes ? "selected" : ""}`} onClick={() => setLayers((current) => ({ ...current, pipes: !current.pipes }))}><Icon name="pipe" size={15} /> Pipes</button>
                      <button className={`ops-layer-button ${layers.sensors ? "selected" : ""}`} onClick={() => setLayers((current) => ({ ...current, sensors: !current.sensors }))}><Icon name="sensor" size={15} /> Sensors</button>
                    </div>
                  </div>
                  <div className="ops-map-frame">
                    <MapScene
                      network={network}
                      prediction={assessment?.prediction ?? null}
                      alerts={alerts}
                      selected={focus}
                      showPipes={layers.pipes}
                      showSensors={layers.sensors}
                      search={search}
                      onSelect={setFocus}
                    />
                    <div className="ops-map-maplabel"><span className="ops-live-dot" /> {network.meta.area}</div>
                    <div className="ops-map-source">OSM street geometry · Esri World Imagery</div>
                    <div className="ops-map-legend">
                      <span><i className="legend-pipe" /> Pipe</span>
                      <span><i className="legend-node" /> Junction</span>
                      <span><i className="legend-sensor" /> Sensor</span>
                      <span><i className="legend-alert" /> Model alert</span>
                    </div>
                  </div>
                  <div className="ops-map-foot"><span><Icon name="info" size={15} /> Pipe layout is illustrative; it is not a utility asset map.</span><button onClick={() => setPage("network")}>Open network view <Icon name="arrow" size={14} /></button></div>
                </section>

                <aside className="ops-right-column">
                  <section className="ops-card ops-inspector">
                    <div className="ops-card-head compact"><div><h2>Site detail</h2><p>{focus ? "Selected network point" : "Chiang Mai Old City"}</p></div>{focus && <button className="ops-close-button" onClick={() => setFocus(null)} aria-label="Clear selection"><Icon name="close" size={16} /></button>}</div>
                    <AssetDetails network={network} focus={focus} assessment={assessment} onRun={(pipe) => { setTargetPipe(pipe); setModalOpen(true); }} />
                  </section>

                  <section className="ops-card ops-alert-card">
                    <div className="ops-card-head compact">
                      <div><h2>Recent activity</h2><p>{alerts.length ? `${alerts.length} signals from latest assessment` : "Latest network events"}</p></div>
                      <button className="ops-text-button" onClick={() => setPage("alerts")}>View all <Icon name="arrow" size={13} /></button>
                    </div>
                    {alerts.length ? (
                      <div className="ops-alert-list">
                        {alerts.slice(0, 5).map((alert) => <AlertRow key={alert.id} alert={alert} active={focus?.id === alert.entity.id} onClick={() => focusAlert(alert)} />)}
                      </div>
                    ) : (
                      <div className="ops-empty-alerts"><div className="ops-empty-icon"><Icon name="bell" size={20} /></div><strong>No recent alerts</strong><span>Model-flagged pipes and sensor points will appear here.</span></div>
                    )}
                    {!assessment && <div className="ops-sim-note">Telemetry source: hydraulic simulation · no field feed connected</div>}
                  </section>
                </aside>
              </div>
            </>
          )}

          <footer className="ops-footer"><span>{network.meta.attribution}</span><span>Model configuration: {network.meta.model_config.layers} layers · hidden {network.meta.model_config.hidden} · deep supervision {network.meta.model_config.deep_supervision ? "on" : "off"}</span></footer>
        </main>
      </section>

      {modalOpen && <AssessmentModal network={network} pipeId={targetPipe} setPipeId={setTargetPipe} holeMm={holeMm} setHoleMm={setHoleMm} mode={leakMode} setMode={setLeakMode} timeOfDay={timeOfDay} setTimeOfDay={setTimeOfDay} busy={busy} onClose={() => setModalOpen(false)} onRun={runAssessment} />}
    </div>
  );
}

function StatCard({ icon, label, value, detail, tone }: { icon: IconName; label: string; value: string; detail: string; tone: string }) {
  return <div className="ops-stat-card"><div className={`ops-stat-icon ${tone}`}><Icon name={icon} size={19} /></div><div className="ops-stat-main"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div><Icon name="more" size={17} className="ops-stat-more" /></div>;
}

function AlertRow({ alert, active, onClick }: { alert: AlertItem; active: boolean; onClick: () => void }) {
  return (
    <button className={`ops-alert-row ${active ? "active" : ""}`} onClick={onClick}>
      <span className={`ops-alert-symbol ${alert.severity}`}><Icon name={alert.entity.kind === "pipe" ? "pipe" : "sensor"} size={15} /></span>
      <span className="ops-alert-copy"><strong>{alert.title}</strong><small>{alert.entity.id} · {alert.description}</small><em>{alert.time}</em></span>
      <span className={`ops-severity ${alert.severity}`}>{alert.severity}</span>
    </button>
  );
}

function AssetDetails({ network, focus, assessment, onRun }: { network: NetworkT; focus: Focus; assessment: Assessment | null; onRun: (pipeId: string) => void }) {
  if (!focus) {
    const center = network.nodes[Math.floor(network.nodes.length / 2)];
    const tile = center ? esriTileUrl(center.lat, center.lng, 15) : "";
    return (
      <div className="ops-site-summary">
        <div className="ops-site-thumb" style={{ backgroundImage: `linear-gradient(180deg, transparent 42%, rgba(11,30,44,.74)), url(${tile})` }}>
          <span><i /> Chiang Mai, Thailand</span>
        </div>
        <div className="ops-site-name"><span className="ops-status-dot" /><strong>Chiang Mai Old City</strong><span className="ops-site-status">Model ready</span></div>
        <div className="ops-site-facts">
          <Detail label="Network type" value="Illustrative distribution model" />
          <Detail label="Pipe segments" value={network.pipes.length.toLocaleString()} />
          <Detail label="Junctions" value={network.nodes.length.toLocaleString()} />
          <Detail label="Sensor channels" value={(network.sensors.pressure.length + network.sensors.flow.length).toLocaleString()} />
        </div>
        <div className="ops-site-model"><span>Localization model</span><strong>{(network.meta.test_report.top1 * 100).toFixed(1)}% top-1 · {(network.meta.test_report.top3 * 100).toFixed(1)}% top-3</strong></div>
        <button className="ops-button primary full" onClick={() => onRun(network.pipes[0]?.id ?? "")}><Icon name="scan" size={16} /> Run network assessment</button>
      </div>
    );
  }

  if (focus.kind === "pipe") {
    const pipe = network.pipes.find((item) => item.id === focus.id);
    if (!pipe) return null;
    const rank = assessment?.prediction.topk.findIndex((item) => item.pipe === pipe.id) ?? -1;
    const probability = assessment?.prediction.pipe_probs[network.pipes.findIndex((item) => item.id === pipe.id)];
    return (
      <div className="ops-asset-details">
        <div className="ops-asset-title"><span className="ops-asset-icon pipe"><Icon name="pipe" size={18} /></span><div><small>PIPE SEGMENT</small><h3>{pipe.id}</h3></div><span className={`ops-asset-state ${rank === 0 ? "flagged" : "normal"}`}>{rank === 0 ? "Flagged" : "Mapped"}</span></div>
        <div className="ops-detail-grid">
          <Detail label="From junction" value={pipe.from} />
          <Detail label="To junction" value={pipe.to} />
          <Detail label="Length" value={`${pipe.length_m.toLocaleString()} m`} />
          <Detail label="Diameter" value={`${pipe.diameter_mm} mm`} />
        </div>
        {probability != null && <div className="ops-confidence"><div><span>Model score</span><strong>{(probability * 100).toFixed(1)}%</strong></div><div className="ops-score-track"><i style={{ width: `${probability * 100}%` }} /></div><small>{rank >= 0 ? `Rank ${rank + 1} in latest assessment` : "No high-priority flag in latest assessment"}</small></div>}
        <button className="ops-button secondary full" onClick={() => onRun(pipe.id)}><Icon name="scan" size={16} /> Run assessment on this pipe</button>
      </div>
    );
  }

  const node = network.nodes.find((item) => item.id === focus.id);
  if (!node) return null;
  const hasPressure = network.sensors.pressure.includes(node.id);
  const hasFlow = network.sensors.flow.includes(node.id);
  const nodeIndex = assessment?.leak.node_order.indexOf(node.id) ?? -1;
  const fired = assessment?.prediction.sensors_fired.find((item) => item.id === node.id);
  const adjacentPipe = network.pipes.find((pipe) => pipe.from === node.id || pipe.to === node.id);
  return (
    <div className="ops-asset-details">
      <div className="ops-asset-title"><span className="ops-asset-icon junction"><Icon name="network" size={18} /></span><div><small>JUNCTION</small><h3>{node.id}</h3></div><span className={`ops-asset-state ${fired ? "flagged" : "normal"}`}>{fired ? "Alert" : "Connected"}</span></div>
      <div className="ops-sensor-badges">{hasPressure && <span><i className="pressure-dot" />Pressure sensor</span>}{hasFlow && <span><i className="flow-dot" />Flow sensor</span>}</div>
      <div className="ops-detail-grid">
        <Detail label="Base demand" value={`${node.base_demand.toFixed(2)} m³/h`} />
        <Detail label="Coordinates" value={`${node.lat.toFixed(5)}, ${node.lng.toFixed(5)}`} />
      </div>
      <div className="ops-reading-grid">
        <Reading label="Pressure" value={nodeIndex >= 0 && hasPressure ? `${assessment!.leak.pressure[nodeIndex].toFixed(2)} m` : "No current reading"} />
        <Reading label="Flow" value={nodeIndex >= 0 && hasFlow ? `${assessment!.leak.flow[nodeIndex].toFixed(2)} m³/h` : "No current reading"} />
      </div>
      {fired && <div className="ops-node-alert"><Icon name="alert" size={16} /><span>Sensor response index</span><strong>{fired.z.toFixed(2)}</strong></div>}
      {adjacentPipe && <button className="ops-button secondary full" onClick={() => onRun(adjacentPipe.id)}><Icon name="scan" size={16} /> Assess adjacent pipe {adjacentPipe.id}</button>}
      {!assessment && <small className="ops-reading-note">Readings are not available until a model assessment is run.</small>}
    </div>
  );
}

function Detail({ label, value }: { label: string; value: string }) {
  return <div className="ops-detail"><span>{label}</span><strong>{value}</strong></div>;
}

function Reading({ label, value }: { label: string; value: string }) {
  return <div className="ops-reading"><span>{label}</span><strong>{value}</strong></div>;
}

function AnalyticsPage({ network, assessment }: { network: NetworkT; assessment: Assessment | null }) {
  const report = network.meta.test_report;
  const splits = network.meta.scenario_splits;
  const splitTotal = Math.max(network.meta.scenario_count, 1);
  const bars = [
    { label: "Top-1 exact pipe", value: report.top1, color: "#168F94" },
    { label: "Top-3 candidate set", value: report.top3, color: "#4E75CB" },
    { label: "Random pipe baseline", value: network.meta.random_baseline, color: "#A7B0C0" },
  ];
  return (
    <div className="ops-analytics-grid">
      <section className="ops-card ops-analytics-card">
        <div className="ops-card-head"><div><h2>Leak localization performance</h2><p>Held-out model evaluation served from the loaded checkpoint.</p></div><span className="ops-report-tag">TEST SPLIT</span></div>
        <div className="ops-accuracy-summary"><strong>{(report.top1 * 100).toFixed(1)}%</strong><span>top-1 exact-pipe accuracy</span><small>Top-3 accuracy {(report.top3 * 100).toFixed(1)}% · median distance error {report.localization_m.median} m</small></div>
        <div className="ops-chart-bars">{bars.map((bar) => <div className="ops-chart-row" key={bar.label}><div><span>{bar.label}</span><strong>{(bar.value * 100).toFixed(1)}%</strong></div><div className="ops-chart-track"><i style={{ width: `${bar.value * 100}%`, background: bar.color }} /></div></div>)}</div>
        {assessment && <div className="ops-current-result"><Icon name="scan" size={17} /><span>Latest assessment</span><strong>{(assessment.prediction.topk[0].prob * 100).toFixed(1)}% · {assessment.prediction.topk[0].pipe}</strong></div>}
      </section>
      <section className="ops-card ops-analytics-card">
        <div className="ops-card-head"><div><h2>Scenario coverage</h2><p>{network.meta.scenario_source} simulation bank</p></div><Icon name="chart" size={19} /></div>
        <div className="ops-scenario-total"><strong>{network.meta.scenario_count.toLocaleString()}</strong><span>total scenarios</span></div>
        <div className="ops-split-list">
          {[{ label: "Training", count: splits.train, color: "#168F94" }, { label: "Validation", count: splits.validation, color: "#6484D3" }, { label: "Test", count: splits.test, color: "#E9A342" }].map((split) => (
            <div className="ops-split-row" key={split.label}><div><span>{split.label}</span><strong>{split.count.toLocaleString()}</strong></div><div className="ops-chart-track"><i style={{ width: `${split.count / splitTotal * 100}%`, background: split.color }} /></div></div>
          ))}
        </div>
        <div className="ops-model-note"><span>Model</span><strong>{network.meta.model_config.layers} layers · hidden {network.meta.model_config.hidden}</strong><small>Dropout {network.meta.model_config.dropout} · BatchNorm {network.meta.model_config.batch_norm ? "enabled" : "disabled"} · deep supervision {network.meta.model_config.deep_supervision ? "enabled" : "disabled"}</small></div>
      </section>
    </div>
  );
}

function SettingsPage({ network }: { network: NetworkT }) {
  return (
    <div className="ops-settings-grid">
      <section className="ops-card ops-settings-card"><div className="ops-card-head"><div><h2>Data connections</h2><p>Sources currently configured for this workspace.</p></div></div>
        <SettingRow title="Model API" detail="FastAPI · local service" status="Connected" />
        <SettingRow title="Leak localization model" detail={`${network.meta.model_config.layers}-layer edge classifier · ${network.meta.model_config.hidden} hidden units`} status="Loaded" />
        <SettingRow title="Hydraulic scenarios" detail={`${network.meta.scenario_count.toLocaleString()} ${network.meta.scenario_source} scenarios`} status="Available" />
        <SettingRow title="Street map" detail="OpenStreetMap geometry · Esri satellite tiles" status="Connected" />
        <div className="ops-settings-notice"><Icon name="info" size={17} /><span>Field telemetry is not configured. Current sensor readings and alert signals are generated by the hydraulic simulation service.</span></div>
      </section>
      <section className="ops-card ops-settings-card"><div className="ops-card-head"><div><h2>Network configuration</h2><p>Current map and sensor topology.</p></div></div>
        <SettingRow title="Area" detail={network.meta.area} />
        <SettingRow title="Pipe segments" detail={`${network.pipes.length.toLocaleString()} illustrative links`} />
        <SettingRow title="Junctions" detail={network.nodes.length.toLocaleString()} />
        <SettingRow title="Pressure sensors" detail={network.sensors.pressure.length.toLocaleString()} />
        <SettingRow title="Flow sensors" detail={network.sensors.flow.length.toLocaleString()} />
      </section>
    </div>
  );
}

function SettingRow({ title, detail, status }: { title: string; detail: string; status?: string }) {
  return <div className="ops-setting-row"><div><strong>{title}</strong><span>{detail}</span></div>{status && <span className="ops-setting-status"><i />{status}</span>}</div>;
}

function esriTileUrl(lat: number, lng: number, zoom: number) {
  const scale = 2 ** zoom;
  const x = Math.floor((lng + 180) / 360 * scale);
  const latRad = lat * Math.PI / 180;
  const y = Math.floor((1 - Math.asinh(Math.tan(latRad)) / Math.PI) / 2 * scale);
  return `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${zoom}/${y}/${x}`;
}

function AssessmentModal({ network, pipeId, setPipeId, holeMm, setHoleMm, mode, setMode, timeOfDay, setTimeOfDay, busy, onClose, onRun }: {
  network: NetworkT; pipeId: string; setPipeId: (value: string) => void;
  holeMm: number; setHoleMm: (value: number) => void;
  mode: "burst" | "gradual"; setMode: (value: "burst" | "gradual") => void;
  timeOfDay: number; setTimeOfDay: (value: number) => void;
  busy: boolean; onClose: () => void; onRun: () => void;
}) {
  const clock = `${String(Math.floor(timeOfDay / 4)).padStart(2, "0")}:${String((timeOfDay % 4) * 15).padStart(2, "0")}`;
  return (
    <div className="ops-modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget && !busy) onClose(); }}>
      <section className="ops-modal" role="dialog" aria-modal="true" aria-labelledby="assessment-title">
        <div className="ops-modal-head"><div className="ops-modal-icon"><Icon name="scan" size={20} /></div><button className="ops-close-button" onClick={onClose} disabled={busy} aria-label="Close"><Icon name="close" size={17} /></button></div>
        <div className="ops-eyebrow">MODEL WORKSPACE</div><h2 id="assessment-title">Run network assessment</h2>
        <p className="ops-modal-copy">Create a controlled hydraulic scenario and score its sensor response with the loaded pipe-localization model.</p>
        <label className="ops-form-field"><span>Pipe segment</span><select value={pipeId} onChange={(event) => setPipeId(event.target.value)}>{network.pipes.map((pipe) => <option value={pipe.id} key={pipe.id}>{pipe.id} · {pipe.from} → {pipe.to}</option>)}</select></label>
        <div className="ops-form-columns">
          <label className="ops-form-field"><span>Event type</span><select value={mode} onChange={(event) => setMode(event.target.value as "burst" | "gradual")}><option value="burst">Burst</option><option value="gradual">Gradual leak</option></select></label>
          <label className="ops-form-field"><span>Opening diameter</span><div className="ops-input-suffix"><input type="number" min={3} max={12} step={0.5} value={holeMm} onChange={(event) => setHoleMm(+event.target.value)} /><i>mm</i></div></label>
        </div>
        <label className="ops-form-field"><span>Time of day <b>{clock}</b></span><input type="range" min={0} max={95} value={timeOfDay} onChange={(event) => setTimeOfDay(+event.target.value)} /></label>
        <div className="ops-modal-source"><Icon name="info" size={16} /><span>Assessment input is produced by the WNTR/EPANET hydraulic model. It is not a live field sensor event.</span></div>
        <div className="ops-modal-actions"><button className="ops-button secondary" onClick={onClose} disabled={busy}>Cancel</button><button className="ops-button primary" onClick={onRun} disabled={busy || !pipeId}><Icon name="scan" size={16} />{busy ? "Analyzing…" : "Run assessment"}</button></div>
      </section>
    </div>
  );
}

type IconName = "grid" | "network" | "bell" | "chart" | "settings" | "search" | "help" | "water" | "chevron" | "more" | "clock" | "scan" | "pipe" | "sensor" | "target" | "info" | "arrow" | "close" | "alert";

function Icon({ name, size = 18, className }: { name: IconName; size?: number; className?: string }) {
  const common = { fill: "none", stroke: "currentColor", strokeWidth: 1.8, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
  const shapes: Record<IconName, ReactNode> = {
    grid: <><rect x="3.5" y="3.5" width="7" height="7" rx="1.5" /><rect x="13.5" y="3.5" width="7" height="7" rx="1.5" /><rect x="3.5" y="13.5" width="7" height="7" rx="1.5" /><rect x="13.5" y="13.5" width="7" height="7" rx="1.5" /></>,
    network: <><circle cx="5" cy="6" r="2" /><circle cx="19" cy="6" r="2" /><circle cx="12" cy="18" r="2" /><path d="m6.8 7.2 4 8.1m6.4-8.1-4 8.1M7 6h10" /></>,
    bell: <><path d="M18 9a6 6 0 0 0-12 0c0 7-3 7-3 9h18c0-2-3-2-3-9" /><path d="M10 21h4" /></>,
    chart: <><path d="M4 19V5m0 14h17" /><path d="m7 15 4-4 3 2 5-6" /><path d="M16 7h3v3" /></>,
    settings: <><circle cx="12" cy="12" r="3" /><path d="m19.4 15 .1.1 1.3 1-1.4 2.4-1.6-.6a8 8 0 0 1-1.7 1l-.3 1.7h-2.8l-.3-1.7a8 8 0 0 1-1.7-1l-1.6.6L6 16.1l1.3-1a8 8 0 0 1 0-2l-1.3-1L7.4 9.7l1.6.6a8 8 0 0 1 1.7-1l.3-1.7h2.8l.3 1.7a8 8 0 0 1 1.7 1l1.6-.6 1.4 2.4-1.3 1a8 8 0 0 1-.1 1.9Z" /></>,
    search: <><circle cx="10.8" cy="10.8" r="6.8" /><path d="m16 16 4.5 4.5" /></>,
    help: <><circle cx="12" cy="12" r="9" /><path d="M9.6 9a2.5 2.5 0 1 1 4.3 1.8c-1.1 1-1.9 1.3-1.9 2.7m0 3h.01" /></>,
    water: <><path d="M12 3.2C9 7.5 5.7 10.5 5.7 14a6.3 6.3 0 0 0 12.6 0c0-3.5-3.3-6.5-6.3-10.8Z" /><path d="M9 15.4a3.2 3.2 0 0 0 3.1 2.3" /></>,
    chevron: <path d="m9 18 6-6-6-6" />,
    more: <><circle cx="5" cy="12" r="1" /><circle cx="12" cy="12" r="1" /><circle cx="19" cy="12" r="1" /></>,
    clock: <><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3.5 2" /></>,
    scan: <><path d="M4 8V5a1 1 0 0 1 1-1h3m8 0h3a1 1 0 0 1 1 1v3m0 8v3a1 1 0 0 1-1 1h-3m-8 0H5a1 1 0 0 1-1-1v-3" /><path d="M7 12h10m-5-5v10" /></>,
    pipe: <><path d="M4 7h5v5h6V7h5" /><path d="M4 4v6m16-6v6M9 12v5a3 3 0 0 0 6 0v-5" /></>,
    sensor: <><circle cx="12" cy="12" r="2" /><path d="M7.8 7.8a6 6 0 0 0 0 8.4m8.4 0a6 6 0 0 0 0-8.4M4.9 4.9a10 10 0 0 0 0 14.2m14.2 0a10 10 0 0 0 0-14.2" /></>,
    target: <><circle cx="12" cy="12" r="8.5" /><circle cx="12" cy="12" r="4.5" /><path d="M12 1.5v3m0 15v3m10.5-10.5h-3m-15 0h-3" /></>,
    info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5m0-8h.01" /></>,
    arrow: <><path d="M5 12h14m-6-6 6 6-6 6" /></>,
    close: <path d="m6 6 12 12M18 6 6 18" />,
    alert: <><path d="m12 3 9 16H3L12 3Z" /><path d="M12 9v4m0 3h.01" /></>,
  };
  return <svg className={className} width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" {...common}>{shapes[name]}</svg>;
}
