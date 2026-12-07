export interface NodeT { id: string; lng: number; lat: number; base_demand: number; }
export interface PipeT {
  id: string; index: number; from: string; to: string;
  length_m: number; diameter_mm: number; path: [number, number][];
}
export interface NetworkT {
  meta: {
    area: string; label: string; attribution: string; model: string;
    test_report: { top1: number; top3: number; localization_m: { median: number } };
    model_config: { hidden: number; layers: number; dropout: number; batch_norm: boolean; deep_supervision: boolean };
    scenario_count: number;
    scenario_source: string;
    scenario_splits: { train: number; validation: number; test: number };
    random_baseline: number;
    stress_sample_count: number;
  };
  reservoir: { id: string; lng: number; lat: number };
  nodes: NodeT[];
  pipes: PipeT[];
  streets: [number, number][][];
  sensors: { pressure: string[]; flow: string[] };
}
export interface LeakResp {
  pressure: number[]; flow: number[]; node_order: string[];
  true_pipe: string; leak_flow_cmh: number; time_of_day: number; latency_ms: number;
}
export interface ThinkLayer {
  layer: number;
  title: string;
  caption: string;
  reach_nodes: string[];
  reach_count: number;
  pipe_probs: number[];
  top: { pipe: string; prob: number }[];
  confidence: number;
  uncertainty: number;
}
export interface PredictResp {
  pipe_probs: number[]; pipe_ids: string[];
  topk: { pipe: string; index: number; prob: number }[];
  noleak_prob: number;
  reach: { layer: number; nodes: string[] }[];
  thinking: ThinkLayer[];
  sensors_fired: { id: string; z: number }[];
  flow_imbalance: number;
  search_area: {
    inspection_width_m: number;
    total_m2: number; top3_m2: number;
    total_pipe_m: number; top3_pipe_m: number;
    reduction_x: number;
  };
  latency_ms: number;
  error_m?: number; correct_top1?: boolean; correct_top3?: boolean;
}
export interface StressResp {
  n: number; top1: number; top3: number; median_err_m: number; mean_err_m: number;
  within_100m: number; within_250m: number;
  trials: { lng: number; lat: number; hit1: boolean; hit3: boolean; err_m: number }[];
}
export interface StressProgress {
  type: "progress";
  completed: number; total: number;
  top1: number; top3: number; median_err_m: number; mean_err_m: number;
  within_100m: number; within_250m: number;
  trial: StressResp["trials"][number];
}
