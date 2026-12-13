// Shapes of the JSON the server sends (demo/server/app.py and worker.py).

export interface DatasetInfo {
  name: string;
  num_assets: number;
  start: string;
  end: string;
}

export interface FieldLimits {
  default: unknown;
  min?: number;
  max?: number;
}

export interface Config {
  datasets: DatasetInfo[];
  fields: Record<string, FieldLimits>;
  default_thresholds: Record<string, number>;
  cpu_solvers: { key: string; label: string }[];
  devices: { gpu: string | null; cpu: string | null; cpu_count: number | null };
  forecast_asset_warning: number;
  simulated: boolean;
}

export interface Preview {
  tickers: string[];
  start: string;
  end: string;
  prices: { dates: string[]; series: number[][] };
  returns: { dates: string[]; series: number[][] };
}

export type RunRequest = Record<string, unknown> & { dataset: string; strategy: string };

export interface RunSummary {
  id: string;
  request: RunRequest;
  done: boolean;
}

export type Weights = Record<string, number>;

export interface PeriodRow {
  date: string;
  metric: number | null;
  re_optimized: boolean;
  portfolio_value: number;
  max_drawdown: number;
  solve_time: number;
}

/** One event: `source` is "run", "gpu" or "cpu"; `status` says what happened. */
export interface RunEvent {
  seq: number;
  /** Server time, in seconds since the epoch. */
  t: number;
  source: "run" | "gpu" | "cpu";
  status: string;
  message?: string;
  error?: string;
  // ready
  bh_dates?: string[];
  bh_values?: number[];
  total_periods?: number;
  // period_data / completed
  period?: number;
  cumulative_dates?: string[];
  cumulative_values?: number[];
  rebal_dates?: string[];
  portfolio_weights?: Weights;
  reoptimized?: boolean;
  total_solve_time?: number;
  total_kde_time?: number;
  total_forecast_time?: number;
  total_elapsed_time?: number;
  rebal_count?: number;
  metric_name?: string;
  periods?: PeriodRow[];
  portfolio_snapshots?: Record<string, Weights>;
  // forecast_trained
  models?: number;
  seconds?: number;
}
