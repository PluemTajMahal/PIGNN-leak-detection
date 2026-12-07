export interface Node {
  id: string;
  x: number;
  y: number;
  base_demand: number;
}
export interface Reservoir {
  id: string;
  x: number;
  y: number;
  head: number;
}
export interface Pipe {
  index: number;
  id: string;
  from: string;
  to: string;
}
export interface Network {
  nodes: Node[];
  reservoir: Reservoir;
  pipes: Pipe[];
}
export interface Series {
  n1_inflow: number[];
  mean_pressure: number[];
  leak_flow: number[];
  stat: number[];
  threshold: number;
  alarm: number[];
  leak_label: number[];
  leak_pipe: number[];
  pipe_probs: number[][];
}
export interface EventInfo {
  pipe: string;
  start: string;
  end: string;
  duration_h: number;
  detected: boolean;
  delay_h: number | null;
  water_lost_m3: number;
  max_leak_cmh: number;
  extra: Record<string, number>;
  loc_top1: boolean | null;
}
export interface ResultRow {
  sensor_config: string;
  model: string;
  channels: number;
  top1: number;
  top3: number;
  unseen_top1: number;
}
export interface Demo {
  meta: {
    n_steps: number;
    step_minutes: number;
    start: string;
    end: string;
    disclaimer: string;
  };
  network: Network;
  pipe_ids: string[];
  time: string[];
  series: Series;
  events: EventInfo[];
  water_budget: { supplied_m3: number; leaked_m3: number; leaked_pct: number };
  results: ResultRow[];
}
