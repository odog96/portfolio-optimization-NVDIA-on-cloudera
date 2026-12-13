// The Live race tab: one panel per side, the summary and the results.
// Events from the server are folded into per-side state, then rendered once
// per batch, so replaying a finished run after a reload is quick.

import { BacktestChart, holdings, HoldingsMap, type Holding } from "./charts";
import { day, esc, money, pct, seconds, signedPct } from "./format";
import type { Config, PeriodRow, RunEvent, RunRequest, Weights } from "./types";

type SideKey = "gpu" | "cpu";
type SideStatus = "waiting" | "running" | "done" | "error" | "stopped";

interface SideState {
  status: SideStatus;
  message: string;
  error: string | null;
  totalPeriods: number;
  period: number;
  cumDates: string[];
  cumValues: number[];
  bhDates: string[];
  bhValues: number[];
  rebalDates: string[];
  weights: Weights | null;
  prevWeights: Weights | null;
  reoptSnapshot: Weights | null;
  solve: number;
  kde: number;
  forecast: number;
  rebalCount: number;
  periods: PeriodRow[];
  snapshots: Record<string, Weights>;
  metricName: string;
}

const newSide = (): SideState => ({
  status: "waiting",
  message: "Waiting to start",
  error: null,
  totalPeriods: 0,
  period: 0,
  cumDates: [],
  cumValues: [],
  bhDates: [],
  bhValues: [],
  rebalDates: [],
  weights: null,
  prevWeights: null,
  reoptSnapshot: null,
  solve: 0,
  kde: 0,
  forecast: 0,
  rebalCount: 0,
  periods: [],
  snapshots: {},
  metricName: "",
});

const STATUS_LABEL: Record<SideStatus, [string, string]> = {
  waiting: ["○", "Waiting"],
  running: ["◐", "Running"],
  done: ["✓", "Done"],
  error: ["✕", "Failed"],
  stopped: ["■", "Stopped"],
};

const METRIC_LABEL: Record<string, string> = {
  pct_change: "Period return",
  drift_from_optimal: "Drift",
  max_drawdown: "Drawdown",
  no_re_optimize: "Trigger",
};

interface SidePanel {
  root: HTMLElement;
  chart: BacktestChart;
  map: HoldingsMap;
}

export class RaceView {
  private sides: Record<SideKey, SideState> = { gpu: newSide(), cpu: newSide() };
  private panels: Record<SideKey, SidePanel>;
  private snapshotMap = new HoldingsMap(document.getElementById("snapshot-treemap")!);
  private names = new Map<string, string>();
  private request: RunRequest | null = null;
  private phase = "";
  private phaseKind: "info" | "good" | "critical" = "info";
  private forecastNote = "";
  /** Server times (s) of the run's first and last events. */
  private startedAt = 0;
  private finishedAt = 0;
  /** Browser clock minus server clock (s). */
  private skew = 0;
  private finished = false;
  private timer: number | undefined;
  private resultsSide: SideKey = "gpu";
  /** Called once when the run has finished, failed or been stopped. */
  onFinished: () => void = () => {};

  constructor(
    private config: Config,
    private mask: boolean,
    private notional: () => number,
  ) {
    this.panels = {
      gpu: this.buildPanel("gpu"),
      cpu: this.buildPanel("cpu"),
    };
    document.getElementById("snapshot-date")!.addEventListener("change", () => this.renderSnapshot());
  }

  private sideTitle(side: SideKey): [string, string] {
    if (side === "gpu") return ["GPU", "NVIDIA cuOpt"];
    const solver = String(this.request?.cpu_solver ?? "HIGHS");
    const i = this.config.cpu_solvers.findIndex((s) => s.key === solver);
    const label = this.mask ? `CPU solver ${i + 1}` : (this.config.cpu_solvers[i]?.label ?? solver);
    return ["CPU", label];
  }

  private buildPanel(side: SideKey): SidePanel {
    const root = document.querySelector<HTMLElement>(`.side[data-side="${side}"]`)!;
    const device = side === "gpu" ? this.config.devices.gpu : this.config.devices.cpu;
    root.innerHTML = `
      <header class="side-head">
        <div>
          <h3><span class="side-kind">${side.toUpperCase()}</span> <span class="side-solver"></span></h3>
          <p class="device">${esc(device ?? "")}</p>
        </div>
        <span class="pill" data-state="waiting"></span>
      </header>
      <div class="progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div class="bar"></div></div>
      <div class="progress-meta"><span class="period-label"></span><span class="timers"></span></div>
      <p class="side-msg" aria-live="polite"></p>
      <h4 class="chart-title">Portfolio value <span class="muted">(start = 1)</span></h4>
      <div class="chart backtest" role="img" aria-label="Portfolio value of the ${side.toUpperCase()} side over the backtest"></div>
      <div class="holdings-head">
        <h4 class="holdings-title">Holdings</h4>
        <ul class="legend-inline" aria-label="Holdings colors">
          <li><i class="sw long"></i>Long</li><li><i class="sw short"></i>Short (−)</li><li><i class="sw cash"></i>Cash</li>
        </ul>
      </div>
      <div class="treemap" role="img" aria-label="Current holdings of the ${side.toUpperCase()} side"></div>
      <p class="muted small">Each tile: dollar value, and change in weight since the previous rebalance.</p>`;
    return {
      root,
      chart: new BacktestChart(root.querySelector<HTMLElement>(".backtest")!),
      map: new HoldingsMap(root.querySelector<HTMLElement>(".treemap")!),
    };
  }

  /** Start showing a new run. */
  reset(request: RunRequest): void {
    this.request = request;
    this.sides = { gpu: newSide(), cpu: newSide() };
    this.names.clear();
    this.phase = "Starting…";
    this.phaseKind = "info";
    this.forecastNote = "";
    this.startedAt = 0;
    this.finishedAt = 0;
    this.finished = false;
    this.resultsSide = "gpu";
    document.getElementById("race-empty")!.hidden = true;
    document.getElementById("race")!.hidden = false;
    document.getElementById("summary-tiles")!.hidden = true;
    document.getElementById("summary-note")!.hidden = true;
    document.getElementById("results")!.hidden = true;
    document.getElementById("race-dot")!.hidden = false;
    for (const side of ["gpu", "cpu"] as SideKey[]) {
      this.panels[side].chart.clear();
      this.panels[side].map.clear();
      this.panels[side].root.querySelector(".side-solver")!.textContent = this.sideTitle(side)[1];
    }
    window.clearInterval(this.timer);
    this.timer = window.setInterval(() => this.renderPhase(), 1000);
    this.render();
  }

  handle(events: RunEvent[], serverNow: number): void {
    this.skew = Date.now() / 1000 - serverNow;
    for (const e of events) {
      if (!this.startedAt) this.startedAt = e.t;
      if (e.source === "run" && ["finished", "cancelled"].includes(e.status)) this.finishedAt = e.t;
      if (e.source === "run") this.handleRun(e);
      else this.handleSide(e.source, e);
    }
    this.render();
  }

  /** The connection to the server was lost for good. */
  lost(message: string): void {
    if (this.finished) return;
    this.phase = message;
    this.phaseKind = "critical";
    this.finish();
    this.render();
  }

  private handleRun(e: RunEvent): void {
    switch (e.status) {
      case "started":
        this.phase = "Starting…";
        break;
      case "forecast_training":
        this.phase = "Training the forecast models before the backtest start and every 3 months, each on earlier data only…";
        break;
      case "forecast_trained":
        this.forecastNote = `Forecast models trained ${e.models} times in ${seconds(e.seconds ?? 0)}, shared by both sides and not counted in their times.`;
        this.phase = "Racing";
        break;
      case "error":
        this.phase = e.message ?? "The run failed";
        this.phaseKind = "critical";
        for (const s of Object.values(this.sides)) if (s.status === "waiting") s.status = "stopped";
        break;
      case "cancelled":
        this.phase = "Stopped";
        for (const s of Object.values(this.sides)) if (s.status === "waiting" || s.status === "running") s.status = "stopped";
        this.finish();
        break;
      case "finished": {
        const ok = this.sides.gpu.status === "done" && this.sides.cpu.status === "done";
        if (this.phaseKind !== "critical") {
          this.phase = ok ? "Finished" : "Finished with errors";
          this.phaseKind = ok ? "good" : "critical";
        }
        this.finish();
        break;
      }
    }
  }

  private handleSide(side: SideKey, e: RunEvent): void {
    const s = this.sides[side];
    if (e.message) s.message = e.message.replace(/^[^:]+:\s*/, "");
    switch (e.status) {
      case "initializing":
        s.status = "running";
        if (this.phaseKind === "info") this.phase = "Racing";
        break;
      case "ready":
        s.bhDates = e.bh_dates ?? [];
        s.bhValues = e.bh_values ?? [];
        s.totalPeriods = e.total_periods ?? 0;
        break;
      case "kde_timing":
        s.kde = e.total_kde_time ?? s.kde;
        break;
      case "period_data": {
        s.period = e.period ?? s.period;
        s.totalPeriods = e.total_periods ?? s.totalPeriods;
        s.cumDates = e.cumulative_dates ?? s.cumDates;
        s.cumValues = e.cumulative_values ?? s.cumValues;
        s.rebalDates = e.rebal_dates ?? s.rebalDates;
        s.solve = e.total_solve_time ?? s.solve;
        s.kde = e.total_kde_time ?? s.kde;
        const w = e.portfolio_weights;
        if (w && Object.keys(w).length) {
          this.learnNames(w);
          if (e.reoptimized) {
            s.prevWeights = s.reoptSnapshot;
            s.reoptSnapshot = w;
          }
          s.weights = w;
        }
        break;
      }
      case "completed":
        s.status = "done";
        s.period = s.totalPeriods;
        s.cumDates = e.cumulative_dates ?? s.cumDates;
        s.cumValues = e.cumulative_values ?? s.cumValues;
        s.bhDates = e.bh_dates ?? s.bhDates;
        s.bhValues = e.bh_values ?? s.bhValues;
        s.rebalDates = e.rebal_dates ?? s.rebalDates;
        s.solve = e.total_solve_time ?? s.solve;
        s.kde = e.total_kde_time ?? s.kde;
        s.forecast = e.total_forecast_time ?? 0;
        s.rebalCount = e.rebal_count ?? s.rebalDates.length;
        s.periods = e.periods ?? [];
        s.snapshots = e.portfolio_snapshots ?? {};
        s.metricName = e.metric_name ?? "";
        s.message = `Completed ${s.totalPeriods} periods`;
        break;
      case "error":
        s.status = "error";
        s.error = e.error ?? null;
        break;
    }
  }

  private learnNames(w: Weights): void {
    if (this.names.size) return;
    const tickers = Object.keys(w).filter((k) => k !== "cash").sort();
    tickers.forEach((t, i) => this.names.set(t, this.mask ? `Asset ${i + 1}` : t));
  }

  private displayName = (ticker: string): string => this.names.get(ticker) ?? ticker;

  private finish(): void {
    if (this.finished) return;
    this.finished = true;
    if (!this.finishedAt) this.finishedAt = Date.now() / 1000 - this.skew;
    window.clearInterval(this.timer);
    document.getElementById("race-dot")!.hidden = true;
    this.onFinished();
  }

  // ------------------------------------------------------------- rendering

  private render(): void {
    this.renderPhase();
    const ranges = this.sharedRanges();
    for (const side of ["gpu", "cpu"] as SideKey[]) this.renderSide(side, ranges);
    if (this.finished) {
      this.renderSummary();
      this.renderResults();
    }
  }

  private renderPhase(): void {
    const el = document.getElementById("race-phase")!;
    const end = this.finishedAt || Date.now() / 1000 - this.skew;
    const elapsed = this.startedAt ? ` · ${seconds(Math.max(0, end - this.startedAt))} elapsed` : "";
    const icon = this.phaseKind === "good" ? "✓ " : this.phaseKind === "critical" ? "✕ " : "";
    el.dataset.kind = this.phaseKind;
    el.innerHTML = `<strong>${esc(icon + this.phase)}</strong><span class="muted">${esc(elapsed)}</span>${
      this.forecastNote ? `<span class="muted block">${esc(this.forecastNote)}</span>` : ""
    }`;
  }

  /** One x range and one y range for both sides, so the panels compare directly. */
  private sharedRanges(): { x?: [string, string]; y?: [number, number, number] } {
    const bh = this.sides.gpu.bhDates.length ? this.sides.gpu : this.sides.cpu;
    const x: [string, string] | undefined = bh.bhDates.length
      ? [bh.bhDates[0], bh.bhDates[bh.bhDates.length - 1]]
      : undefined;
    let lo = Infinity;
    let hi = -Infinity;
    for (const s of Object.values(this.sides)) {
      for (const v of s.cumValues) (lo = Math.min(lo, v)), (hi = Math.max(hi, v));
      for (const v of s.bhValues) (lo = Math.min(lo, v)), (hi = Math.max(hi, v));
    }
    if (!Number.isFinite(lo)) return { x };
    // Ends on multiples of a round tick step, about five ticks in all.
    const span = Math.max(hi - lo, 0.01);
    const step = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1].find((s) => span / s <= 6) ?? 1;
    const y0 = Math.floor(lo / step) * step;
    const y1 = Math.ceil(hi / step) * step;
    return { x, y: [y0, y1, step] };
  }

  private renderSide(side: SideKey, ranges: { x?: [string, string]; y?: [number, number, number] }): void {
    const s = this.sides[side];
    const p = this.panels[side];
    const pill = p.root.querySelector<HTMLElement>(".pill")!;
    const [icon, label] = STATUS_LABEL[s.status];
    pill.dataset.state = s.status;
    pill.textContent = `${icon} ${label}`;

    const frac = s.totalPeriods ? Math.min(1, s.period / s.totalPeriods) : 0;
    const bar = p.root.querySelector<HTMLElement>(".bar")!;
    bar.style.width = `${frac * 100}%`;
    bar.dataset.state = s.status;
    p.root.querySelector(".progress")!.setAttribute("aria-valuenow", String(Math.round(frac * 100)));
    p.root.querySelector(".period-label")!.textContent = s.totalPeriods
      ? `Period ${s.period} of ${s.totalPeriods}`
      : "Preparing";
    p.root.querySelector(".timers")!.textContent =
      `Solver ${seconds(s.solve)} · Scenarios ${seconds(s.kde)}`;
    const msg = p.root.querySelector<HTMLElement>(".side-msg")!;
    msg.textContent = s.status === "error" ? `✕ ${s.message}` : s.message;
    msg.dataset.state = s.status;
    if (s.status === "error" && s.error) msg.title = s.error;

    p.chart.update({
      cumDates: s.cumDates,
      cumValues: s.cumValues,
      bhDates: s.bhDates,
      bhValues: s.bhValues,
      rebalDates: s.rebalDates,
      xRange: ranges.x,
      yRange: ranges.y,
    });

    const title = p.root.querySelector(".holdings-title")!;
    if (s.weights) {
      title.textContent = `Holdings after period ${s.period}`;
      p.map.update(holdings(s.weights, s.prevWeights, this.displayName), this.notional());
    } else {
      title.textContent = "Holdings";
    }
  }

  /** Redraw the holdings maps, e.g. after the portfolio size changes. */
  rerenderHoldings(): void {
    for (const side of ["gpu", "cpu"] as SideKey[]) {
      const s = this.sides[side];
      if (s.weights) this.panels[side].map.update(holdings(s.weights, s.prevWeights, this.displayName), this.notional());
    }
    if (this.finished) this.renderSnapshot();
  }

  private renderSummary(): void {
    const g = this.sides.gpu;
    const c = this.sides.cpu;
    const tiles: string[] = [];
    const tile = (label: string, value: string, sub = "", hero = false) =>
      `<div class="tile${hero ? " hero" : ""}"><span>${esc(label)}</span><strong>${esc(value)}</strong>${
        sub ? `<small>${esc(sub)}</small>` : ""
      }</div>`;
    if (g.status === "done" && c.status === "done") {
      const speedup = Math.max(c.solve, 1e-9) / Math.max(g.solve, 1e-9);
      tiles.push(tile("Solver speedup", `${speedup.toFixed(1)}×`, "CPU solve time ÷ GPU solve time", true));
      tiles.push(tile("Rebalances", g.rebalCount === c.rebalCount ? String(g.rebalCount) : `${g.rebalCount} GPU · ${c.rebalCount} CPU`));
    }
    for (const [key, s] of [["GPU", g], ["CPU", c]] as const) {
      if (s.status !== "done") {
        tiles.push(tile(`${key} side`, STATUS_LABEL[s.status].join(" ")));
        continue;
      }
      const extra = s.forecast ? ` · forecasts ${seconds(s.forecast)}` : "";
      tiles.push(tile(`${key} solve time`, seconds(s.solve), `Scenarios ${seconds(s.kde)}${extra}`));
    }
    const el = document.getElementById("summary-tiles")!;
    el.innerHTML = tiles.join("");
    el.hidden = false;
    document.getElementById("summary-note")!.hidden = !(g.status === "done" && c.status === "done");
  }

  // --------------------------------------------------------------- results

  private renderResults(): void {
    const available = (["gpu", "cpu"] as SideKey[]).filter((k) => this.sides[k].periods.length);
    const results = document.getElementById("results")!;
    results.hidden = !available.length;
    if (!available.length) return;
    if (!available.includes(this.resultsSide)) this.resultsSide = available[0];

    const seg = document.getElementById("results-side")!;
    seg.innerHTML = available
      .map(
        (k) =>
          `<button type="button" role="radio" aria-checked="${k === this.resultsSide}" data-side="${k}">${k.toUpperCase()}</button>`,
      )
      .join("");
    seg.querySelectorAll<HTMLButtonElement>("button").forEach((b) =>
      b.addEventListener("click", () => {
        this.resultsSide = b.dataset.side as SideKey;
        this.renderResults();
      }),
    );

    const s = this.sides[this.resultsSide];
    const metric = METRIC_LABEL[s.metricName] ?? "Trigger";
    const fmtMetric = (v: number | null) =>
      v === null ? "—" : s.metricName === "drift_from_optimal" ? v.toFixed(4) : pct(v);
    const rows = s.periods
      .map(
        (r) => `<tr>
          <td>${day(r.date)}</td>
          <td class="num">${fmtMetric(r.metric)}</td>
          <td>${r.re_optimized ? "↻ Re-optimized" : "Held"}</td>
          <td class="num">${r.portfolio_value.toFixed(4)}</td>
          <td class="num">${pct(r.max_drawdown)}</td>
          <td class="num">${r.re_optimized ? seconds(r.solve_time) : "—"}</td>
        </tr>`,
      )
      .join("");
    document.getElementById("period-table")!.innerHTML = `<table>
      <thead><tr><th>Period start</th><th class="num">${esc(metric)}</th><th>Action</th><th class="num">Value</th><th class="num">Max drawdown</th><th class="num">Solve time</th></tr></thead>
      <tbody>${rows}</tbody></table>`;

    const select = document.getElementById("snapshot-date") as HTMLSelectElement;
    const keep = select.value;
    const reopt = new Set(s.periods.filter((r) => r.re_optimized).map((r) => day(r.date)));
    const dates = Object.keys(s.snapshots);
    select.replaceChildren(
      ...dates.map((d) => new Option(`${day(d)}${reopt.has(day(d)) ? " · re-optimized" : ""}`, d)),
    );
    select.value = dates.includes(keep) ? keep : (dates[dates.length - 1] ?? "");
    this.renderSnapshot();
  }

  private renderSnapshot(): void {
    const s = this.sides[this.resultsSide];
    const date = (document.getElementById("snapshot-date") as HTMLSelectElement).value;
    const weights = s.snapshots[date];
    if (!weights) return;
    const items = holdings(weights, this.previousDistinct(s.snapshots, date), this.displayName);
    this.snapshotMap.update(items, this.notional());
    const notional = this.notional();
    const kind = (h: Holding) => (h.key === "cash" ? "Cash" : h.weight < 0 ? "Short" : "Long");
    document.getElementById("snapshot-table")!.innerHTML = `<table>
      <thead><tr><th>Asset</th><th>Position</th><th class="num">Weight</th><th class="num">Value</th><th class="num">Since last rebalance</th></tr></thead>
      <tbody>${items
        .map(
          (h) => `<tr><td>${esc(h.name)}</td><td>${kind(h)}</td><td class="num">${pct(h.weight)}</td><td class="num">${money(
            h.weight * notional,
          )}</td><td class="num">${h.delta === null ? "—" : signedPct(h.delta)}</td></tr>`,
        )
        .join("")}</tbody></table>`;
  }

  /** The portfolio held before the one on `date` (the previous distinct snapshot). */
  private previousDistinct(snapshots: Record<string, Weights>, date: string): Weights | null {
    let current: Weights | null = null;
    let before: Weights | null = null;
    for (const [d, w] of Object.entries(snapshots)) {
      if (current && !sameWeights(current, w)) before = current;
      current = w;
      if (d === date) return before;
    }
    return null;
  }
}

function sameWeights(a: Weights, b: Weights): boolean {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  for (const k of keys) if (Math.abs((a[k] ?? 0) - (b[k] ?? 0)) > 1e-9) return false;
  return true;
}
