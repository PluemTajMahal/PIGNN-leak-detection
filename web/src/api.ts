import type { NetworkT, LeakResp, PredictResp, StressResp, StressProgress } from "./types";

const API = (import.meta as { env?: { VITE_API?: string } }).env?.VITE_API
  ?? "http://127.0.0.1:8000";

async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(API + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${path} ${r.status}`);
  return r.json();
}

export const getNetwork = (): Promise<NetworkT> =>
  fetch(API + "/network").then((r) => {
    if (!r.ok) throw new Error(`/network ${r.status}`);
    return r.json();
  });

export const postLeak = (
  pipe_id: string, hole_mm: number, mode: string, time_of_day: number
): Promise<LeakResp> => post("/leak", { pipe_id, hole_mm, mode, time_of_day });

export const postPredict = (
  pressure: number[], flow: number[], time_of_day: number,
  true_pipe?: string, sensor_mask?: string[]
): Promise<PredictResp> =>
  post("/predict", { pressure, flow, time_of_day, true_pipe, sensor_mask });

export async function streamStress(
  n: number,
  onProgress: (progress: StressProgress) => void,
  seed?: number,
): Promise<StressResp> {
  const r = await fetch(API + "/stress/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ n, ...(seed == null ? {} : { seed }) }),
  });
  if (!r.ok || !r.body) throw new Error(`/stress/stream ${r.status}`);

  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  let complete: StressResp | null = null;
  const consume = (line: string) => {
    if (!line.trim()) return;
    const message = JSON.parse(line);
    if (message.type === "progress") onProgress(message as StressProgress);
    if (message.type === "complete") {
      const { type: _type, ...result } = message;
      complete = result as StressResp;
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    pending += decoder.decode(value, { stream: !done });
    const lines = pending.split("\n");
    pending = lines.pop() ?? "";
    lines.forEach(consume);
    if (done) break;
  }
  consume(pending);
  if (!complete) throw new Error("Stress stream ended before a final summary arrived");
  return complete;
}
