import { useEffect, useRef } from "react";
import type { Series } from "../types";

interface Props {
  series: Series;
  t: number;
  onSeek: (i: number) => void;
}

const CSS = getComputedStyle(document.documentElement);
const col = (n: string) => CSS.getPropertyValue(n).trim() || "#fff";

export default function TimeSeries({ series, t, onSeek }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const canvas = ref.current, wrap = box.current;
    if (!canvas || !wrap) return;
    const dpr = window.devicePixelRatio || 1;
    const w = wrap.clientWidth;
    const h = 260;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const n = series.n1_inflow.length;
    const X = (i: number) => (i / (n - 1)) * w;

    // panels: inflow (top), pressure (mid), alarm strip (bottom)
    const pInflow = { y: 8, h: 110 };
    const pPress = { y: 128, h: 86 };
    const pAlarm = { y: 224, h: 28 };

    // leak shading across all panels
    ctx.fillStyle = "rgba(255,77,109,0.10)";
    for (let i = 0; i < n; i++) {
      if (series.leak_label[i]) ctx.fillRect(X(i), 0, Math.max(1, w / n), 216);
    }

    const drawLine = (
      data: number[], p: { y: number; h: number },
      color: string, fillRgb: string
    ) => {
      const lo = Math.min(...data), hi = Math.max(...data);
      const Y = (v: number) => p.y + p.h - ((v - lo) / (hi - lo || 1)) * p.h;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = X(i), y = Y(data[i]);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.lineTo(X(n - 1), p.y + p.h);
      ctx.lineTo(X(0), p.y + p.h);
      ctx.closePath();
      const g = ctx.createLinearGradient(0, p.y, 0, p.y + p.h);
      g.addColorStop(0, `rgba(${fillRgb},0.28)`);
      g.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = g;
      ctx.fill();
    };

    drawLine(series.n1_inflow, pInflow, col("--cyan"), "34,211,238");
    drawLine(series.mean_pressure, pPress, col("--teal"), "45,212,191");

    // alarm strip
    ctx.fillStyle = col("--alarm");
    for (let i = 0; i < n; i++) {
      if (series.alarm[i]) ctx.fillRect(X(i), pAlarm.y, Math.max(1, w / n), pAlarm.h);
    }

    // labels
    ctx.fillStyle = col("--muted");
    ctx.font = "11px 'JetBrains Mono'";
    ctx.fillText("N1 inflow (m³/h)", 6, pInflow.y + 12);
    ctx.fillText("mean pressure (m)", 6, pPress.y + 12);
    ctx.fillText("detector", 6, pAlarm.y + 18);

    // playhead
    const px = X(t);
    ctx.strokeStyle = "rgba(255,255,255,0.85)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, 252);
    ctx.stroke();
    ctx.fillStyle = "#fff";
    ctx.beginPath();
    ctx.arc(px, 6, 3.5, 0, Math.PI * 2);
    ctx.fill();
  }, [series, t]);

  const seek = (e: React.MouseEvent) => {
    const r = ref.current!.getBoundingClientRect();
    const frac = (e.clientX - r.left) / r.width;
    onSeek(Math.round(frac * (series.n1_inflow.length - 1)));
  };

  return (
    <div ref={box}>
      <canvas ref={ref} onClick={seek} style={{ cursor: "crosshair" }} />
    </div>
  );
}
