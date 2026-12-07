import { useEffect, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import type { NetworkT, PredictResp } from "./types";

type Focus = { kind: "pipe" | "node"; id: string } | null;
type MapAlert = { entity: Exclude<Focus, null>; severity: "critical" | "warning" };

interface Props {
  network: NetworkT;
  prediction: PredictResp | null;
  alerts: MapAlert[];
  selected: Focus;
  showPipes: boolean;
  showSensors: boolean;
  search: string;
  onSelect: (focus: Exclude<Focus, null>) => void;
}

export default function MapScene(props: Props) {
  const { network } = props;
  const element = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const lines = useRef<Record<string, L.Polyline>>({});
  const nodes = useRef<Record<string, L.CircleMarker>>({});
  const dynamicLayer = useRef<L.LayerGroup | null>(null);
  const propsRef = useRef(props);
  const selectRef = useRef(props.onSelect);
  propsRef.current = props;
  selectRef.current = props.onSelect;

  const coordinates = (id: string): [number, number] => {
    if (id === network.reservoir.id) return [network.reservoir.lat, network.reservoir.lng];
    const node = network.nodes.find((item) => item.id === id);
    return node ? [node.lat, node.lng] : [network.reservoir.lat, network.reservoir.lng];
  };

  useEffect(() => {
    if (!element.current) return;
    const map = L.map(element.current, { zoomControl: true, attributionControl: true, preferCanvas: true, zoomAnimation: true });
    mapRef.current = map;
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
      maxZoom: 19,
      attribution: "Tiles © Esri, Maxar, Earthstar Geographics",
    }).addTo(map);
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}", {
      maxZoom: 19,
      opacity: 0.85,
      attribution: "",
    }).addTo(map);

    for (const street of network.streets ?? []) {
      const points = street.map(([lng, lat]) => [lat, lng] as L.LatLngTuple);
      L.polyline(points, { color: "#E7EDF2", weight: 1.2, opacity: 0.58, interactive: false }).addTo(map);
    }

    for (const pipe of network.pipes) {
      const path = pipe.path?.length > 1
        ? pipe.path.map(([lng, lat]) => [lat, lng] as L.LatLngTuple)
        : [coordinates(pipe.from), coordinates(pipe.to)];
      const line = L.polyline(path, { color: "#1D9BA7", weight: 4, opacity: 0.94, lineCap: "round" }).addTo(map);
      line.on("click", () => selectRef.current({ kind: "pipe", id: pipe.id }));
      line.on("mouseover", () => line.setStyle({ weight: 7, opacity: 1 }));
      line.on("mouseout", () => refreshPipe(line, pipe.id, propsRef.current, false));
      line.bindTooltip(`${pipe.id} · ${pipe.diameter_mm} mm`, { sticky: true, className: "ops-leaflet-tooltip" });
      lines.current[pipe.id] = line;
    }

    for (const node of network.nodes) {
      const pressure = network.sensors.pressure.includes(node.id);
      const flow = network.sensors.flow.includes(node.id);
      const marker = L.circleMarker([node.lat, node.lng], {
        radius: pressure || flow ? 5.5 : 4,
        color: "#F8FFFF",
        weight: 2,
        fillColor: pressure || flow ? "#067F89" : "#60738A",
        fillOpacity: 1,
      }).addTo(map);
      marker.on("click", () => selectRef.current({ kind: "node", id: node.id }));
      marker.bindTooltip(`${node.id}${pressure || flow ? ` · ${[pressure && "pressure", flow && "flow"].filter(Boolean).join(" + ")}` : ""}`, { sticky: true, className: "ops-leaflet-tooltip" });
      nodes.current[node.id] = marker;
    }

    L.circleMarker([network.reservoir.lat, network.reservoir.lng], {
      radius: 8, color: "#FFFFFF", weight: 2, fillColor: "#2471C8", fillOpacity: 1,
    }).addTo(map).bindTooltip("Reservoir", { className: "ops-leaflet-tooltip" });

    dynamicLayer.current = L.layerGroup().addTo(map);
    const bounds = L.latLngBounds([
      ...network.nodes.map((node) => [node.lat, node.lng] as L.LatLngTuple),
      [network.reservoir.lat, network.reservoir.lng],
    ]);
    map.fitBounds(bounds, { padding: [42, 42] });
    const timer = window.setTimeout(() => map.invalidateSize(), 100);
    return () => {
      window.clearTimeout(timer);
      map.remove();
      mapRef.current = null;
      dynamicLayer.current = null;
      lines.current = {};
      nodes.current = {};
    };
  }, [network]);

  useEffect(() => {
    const query = props.search.trim().toLowerCase();
    for (const pipe of network.pipes) {
      const line = lines.current[pipe.id];
      if (line) refreshPipe(line, pipe.id, props, query.length > 0 && !`${pipe.id} ${pipe.from} ${pipe.to}`.toLowerCase().includes(query));
    }
    for (const node of network.nodes) {
      const marker = nodes.current[node.id];
      if (!marker) continue;
      const hidden = !props.showSensors || (query.length > 0 && !node.id.toLowerCase().includes(query));
      marker.setStyle({ opacity: hidden ? 0.08 : 1, fillOpacity: hidden ? 0.04 : 1 });
    }
  }, [props.search, props.showPipes, props.showSensors, props.prediction, props.selected, network]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !props.selected) return;
    const point = props.selected.kind === "node"
      ? coordinates(props.selected.id)
      : pipeMidpoint(network, props.selected.id, coordinates);
    map.flyTo(point, Math.max(map.getZoom(), 16), { animate: true, duration: 0.65 });
  }, [props.selected, network]);

  useEffect(() => {
    const layer = dynamicLayer.current;
    if (!layer) return;
    layer.clearLayers();
    for (const alert of props.alerts) {
      if (alert.entity.kind !== "node") continue;
      const point = coordinates(alert.entity.id);
      const critical = alert.severity === "critical";
      L.circleMarker(point, {
        radius: 14,
        color: critical ? "#E45F54" : "#E5A33E",
        weight: 2,
        fillColor: critical ? "#F16E63" : "#F3B64F",
        fillOpacity: 0.2,
        interactive: false,
      }).addTo(layer);
      const marker = L.marker(point, {
        icon: labeledPin(alert.entity.id, critical ? "critical" : "warning"),
        zIndexOffset: 900,
      }).addTo(layer);
      marker.on("click", () => selectRef.current(alert.entity));
      marker.bindTooltip(`${alert.entity.id} · model alert`, { className: "ops-leaflet-tooltip" });
    }
    const candidate = props.prediction?.topk[0];
    if (candidate) {
      const point = pipeMidpoint(network, candidate.pipe, coordinates);
      const pin = L.marker(point, {
        icon: labeledPin(candidate.pipe, "critical"),
        zIndexOffset: 800,
      }).addTo(layer);
      pin.on("click", () => selectRef.current({ kind: "pipe", id: candidate.pipe }));
      pin.bindTooltip(`${candidate.pipe} · ${(candidate.prob * 100).toFixed(1)}% model score`, { className: "ops-leaflet-tooltip" });
    }
    if (props.selected) {
      const alreadyMarked = props.selected.kind === "pipe"
        ? candidate?.pipe === props.selected.id
        : props.alerts.some((alert) => alert.entity.kind === "node" && alert.entity.id === props.selected!.id);
      if (!alreadyMarked) {
        const point = props.selected.kind === "node"
          ? coordinates(props.selected.id)
          : pipeMidpoint(network, props.selected.id, coordinates);
        L.marker(point, {
          icon: labeledPin(props.selected.id, "selected"),
          zIndexOffset: 700,
          interactive: false,
        }).addTo(layer);
      }
    }
    for (const [pipeId, line] of Object.entries(lines.current)) refreshPipe(line, pipeId, props, false);
    for (const [nodeId, marker] of Object.entries(nodes.current)) {
      const selected = props.selected?.kind === "node" && props.selected.id === nodeId;
      const isAlert = props.alerts.some((alert) => alert.entity.kind === "node" && alert.entity.id === nodeId);
      marker.setStyle({
        radius: selected ? 8 : isAlert ? 7 : 5.5,
        color: selected ? "#FFFFFF" : isAlert ? "#FFF7E8" : "#F8FFFF",
        weight: selected ? 3 : 2,
        fillColor: isAlert ? "#E9A33F" : selected ? "#115DAD" : "#067F89",
      });
    }
  }, [props.alerts, props.prediction, props.selected, network]);

  return <div ref={element} className="ops-leaflet-map" />;
}

function pipeMidpoint(network: NetworkT, id: string, coordinates: (id: string) => [number, number]): [number, number] {
  const pipe = network.pipes.find((item) => item.id === id);
  if (!pipe) return coordinates(network.reservoir.id);
  if (pipe.path?.length) {
    const middle = pipe.path[Math.floor(pipe.path.length / 2)];
    return [middle[1], middle[0]];
  }
  const a = coordinates(pipe.from);
  const b = coordinates(pipe.to);
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
}

function refreshPipe(line: L.Polyline, pipeId: string, props: Props, filtered: boolean) {
  const selected = props.selected?.kind === "pipe" && props.selected.id === pipeId;
  const index = props.prediction?.pipe_ids.indexOf(pipeId) ?? -1;
  const score = index >= 0 ? props.prediction!.pipe_probs[index] ?? 0 : 0;
  const isCandidate = props.prediction?.topk[0]?.pipe === pipeId;
  const isAlert = props.alerts.some((alert) => alert.entity.kind === "pipe" && alert.entity.id === pipeId);
  const color = selected ? "#F1B34F" : isAlert || isCandidate ? "#E46659" : score > 0 ? scoreColor(score) : "#1D9BA7";
  line.setStyle({
    color,
    weight: !props.showPipes || filtered ? 0.8 : selected || isCandidate ? 7 : 4,
    opacity: !props.showPipes || filtered ? 0.035 : selected || isCandidate ? 1 : score > 0 ? Math.min(0.92, 0.25 + score * 5.5) : 0.94,
  });
}

function scoreColor(value: number): string {
  if (value >= 0.5) return "#E35D52";
  if (value >= 0.2) return "#E59A43";
  if (value >= 0.08) return "#E2C052";
  return "#35AEB7";
}

function labeledPin(label: string, tone: "critical" | "warning" | "selected") {
  return L.divIcon({
    className: "ops-map-pin-wrap",
    html: `<span class="ops-map-pin ${tone}"><i><em>${tone === "selected" ? "•" : "!"}</em></i><b>${label}</b></span>`,
    iconSize: [112, 30],
    iconAnchor: [12, 28],
  });
}
