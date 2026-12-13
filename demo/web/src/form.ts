// The parameter form. Inputs are named after the server's RunRequest fields;
// their defaults and limits come from /api/config, so they live in one place.

import type { Config, DatasetInfo, RunRequest } from "./types";

const STRATEGY_NOTES: Record<string, string> = {
  pct_change: "Re-optimizes when a period's return falls below the threshold, or when losses since the last rebalance add up to it.",
  drift_from_optimal: "Re-optimizes when price moves push the weights too far from the target allocation.",
  max_drawdown: "Re-optimizes after a peak-to-trough decline larger than the threshold.",
  no_re_optimize: "Holds the first portfolio for the whole period: the baseline for the other triggers.",
};

const BANDWIDTH = {
  true: { value: 0.3, step: 0.05 },
  false: { value: 0.0025, step: 0.0005 },
};

const ADVANCED_FIELDS = ["return_type", "threshold", "drift_norm", "look_back_window", "look_forward_window", "transaction_cost", "turnover_limit", "cvar_limit"];

type Input = HTMLInputElement | HTMLSelectElement;

export class ParamForm {
  readonly el: HTMLFormElement;
  private config!: Config;
  private bandwidthByGenerator: Record<string, number> = { true: BANDWIDTH.true.value, false: BANDWIDTH.false.value };
  private defaults: Record<string, string> = {};
  /** Called when the dataset, dates or return type change. */
  onDataChange: () => void = () => {};

  constructor(el: HTMLFormElement, private mask: boolean) {
    this.el = el;
  }

  private input(name: string): Input {
    const el = this.el.elements.namedItem(name);
    if (!el) throw new Error(`No form field ${name}`);
    return el as Input;
  }

  init(config: Config): void {
    this.config = config;

    const datasetSelect = this.input("dataset") as HTMLSelectElement;
    datasetSelect.replaceChildren(
      ...config.datasets.map((d, i) => new Option(this.datasetLabel(d, i), d.name)),
    );
    const preferred = ["sp500", "dow30"].find((n) => config.datasets.some((d) => d.name === n));
    if (preferred) datasetSelect.value = preferred;

    (this.input("cpu_solver") as HTMLSelectElement).replaceChildren(
      ...config.cpu_solvers.map((s, i) => new Option(this.mask ? `CPU solver ${i + 1}` : s.label, s.key)),
    );

    // Limits and defaults from the server.
    for (const [name, limits] of Object.entries(config.fields)) {
      const el = this.el.elements.namedItem(name) as Input | null;
      if (!el || el instanceof HTMLSelectElement || el.type === "checkbox") continue;
      if (el.hasAttribute("data-local-limits")) continue;
      if (limits.min !== undefined) el.min = String(limits.min);
      if (limits.max !== undefined) el.max = String(limits.max);
      if (limits.default !== null && limits.default !== undefined && el.type !== "date") el.value = String(limits.default);
    }
    // Both thumbs of a dual slider share one scale.
    const range = (n: string) => this.input(n) as HTMLInputElement;
    range("w_max").min = range("w_min").min;
    range("c_max").min = range("c_min").min;
    (this.input("use_forecasts") as HTMLInputElement).checked = Boolean(config.fields.use_forecasts?.default);
    this.input("start_date").value = String(config.fields.start_date?.default ?? "");
    this.input("end_date").value = String(config.fields.end_date?.default ?? "");
    this.applyDatasetBounds();
    this.setThresholdDefault();
    this.input("kde_bandwidth").value = String(BANDWIDTH.true.value);

    this.el.addEventListener("input", (e) => this.handleChange(e.target as Input));
    this.el.addEventListener("change", (e) => this.handleChange(e.target as Input, true));

    for (const t of this.el.querySelectorAll<HTMLInputElement>("[data-toggle]")) this.applyToggle(t);
    for (const name of ADVANCED_FIELDS) this.defaults[name] = this.input(name).value;
    this.refresh();
  }

  datasetLabel(d: DatasetInfo, index: number): string {
    return this.mask ? `Dataset ${index + 1} (${d.num_assets} stocks)` : `${d.name} (${d.num_assets} stocks)`;
  }

  get dataset(): DatasetInfo | undefined {
    return this.config.datasets.find((d) => d.name === this.input("dataset").value);
  }

  get datasetIndex(): number {
    return this.config.datasets.findIndex((d) => d.name === this.input("dataset").value);
  }

  value(name: string): string {
    return this.input(name).value;
  }

  get notional(): number {
    const v = Number((document.getElementById("notional") as HTMLInputElement).value);
    return Number.isFinite(v) && v > 0 ? v : 100_000_000;
  }

  private handleChange(target: Input, committed = false): void {
    const name = target.name;
    if (target.matches("[data-toggle]")) this.applyToggle(target as HTMLInputElement);
    if (name === "w_min" || name === "w_max") this.clampPair("w_min", "w_max", name);
    if (name === "c_min" || name === "c_max") this.clampPair("c_min", "c_max", name);
    if (name === "whiten_kde") {
      const prev = target.value === "true" ? "false" : "true";
      this.bandwidthByGenerator[prev] = Number(this.input("kde_bandwidth").value);
      const bw = this.input("kde_bandwidth") as HTMLInputElement;
      bw.step = String(BANDWIDTH[target.value as "true" | "false"].step);
      bw.value = String(this.bandwidthByGenerator[target.value]);
    }
    if (name === "strategy") this.setThresholdDefault();
    if (name === "dataset") this.applyDatasetBounds();
    this.refresh();
    if (committed && ["dataset", "start_date", "end_date", "return_type"].includes(name)) this.onDataChange();
  }

  private applyDatasetBounds(): void {
    const d = this.dataset;
    const start = this.input("start_date") as HTMLInputElement;
    const end = this.input("end_date") as HTMLInputElement;
    if (!d) return;
    for (const el of [start, end]) {
      el.min = d.start;
      el.max = d.end;
    }
    if (!start.value || start.value < d.start || start.value > d.end) start.value = d.start;
    if (!end.value || end.value > d.end || end.value < d.start) end.value = d.end;
  }

  private setThresholdDefault(): void {
    const strategy = this.input("strategy").value;
    this.input("threshold").value = String(this.config.default_thresholds[strategy] ?? 0);
    this.defaults.threshold = this.input("threshold").value;
  }

  private clampPair(lowName: string, highName: string, moved: string): void {
    const low = this.input(lowName) as HTMLInputElement;
    const high = this.input(highName) as HTMLInputElement;
    if (Number(low.value) > Number(high.value)) {
      if (moved === lowName) high.value = low.value;
      else low.value = high.value;
    }
  }

  private applyToggle(toggle: HTMLInputElement): void {
    const name = toggle.dataset.toggle!;
    const field = this.input(name);
    field.disabled = !toggle.checked;
    for (const el of this.el.querySelectorAll<HTMLElement>(`[data-when="${name}"]`)) el.hidden = !toggle.checked;
  }

  /** Update readouts and everything that depends on other fields. */
  private refresh(): void {
    for (const out of this.el.querySelectorAll<HTMLOutputElement>("output[data-for]")) {
      const values = out.dataset.for!.split(",").map((n) => Number(this.input(n).value));
      const f = out.dataset.format;
      out.textContent =
        f === "pair2" ? `${values[0].toFixed(2)} to ${values[1].toFixed(2)}`
        : f === "x1" ? `${values[0].toFixed(1)}×`
        : f === "dec1" ? values[0].toFixed(1)
        : f === "dec2" ? values[0].toFixed(2)
        : values[0].toLocaleString("en-US");
    }
    for (const dual of this.el.querySelectorAll<HTMLElement>(".dual")) {
      const [a, b] = dual.querySelectorAll<HTMLInputElement>("input");
      const span = Number(a.max) - Number(a.min) || 1;
      dual.style.setProperty("--lo", `${((Number(a.value) - Number(a.min)) / span) * 100}%`);
      dual.style.setProperty("--hi", `${((Number(b.value) - Number(a.min)) / span) * 100}%`);
    }
    const strategy = this.input("strategy").value;
    document.getElementById("strategy-note")!.textContent = STRATEGY_NOTES[strategy] ?? "";
    for (const el of this.el.querySelectorAll<HTMLElement>("[data-when-strategy]")) {
      el.hidden = el.dataset.whenStrategy !== strategy;
    }
    this.input("threshold").disabled = strategy === "no_re_optimize";

    const warning = document.getElementById("forecast-warning")!;
    const d = this.dataset;
    const forecasts = (this.input("use_forecasts") as HTMLInputElement).checked;
    warning.hidden = !(forecasts && d && d.num_assets > this.config.forecast_asset_warning);
    if (!warning.hidden && d) {
      warning.textContent =
        `Forecast mode is meant for about 30 stocks; this dataset has ${d.num_assets}. ` +
        "Training time and memory grow faster than the number of stocks: expect minutes and several GB.";
    }

    const changed = ADVANCED_FIELDS.some((n) => {
      const el = this.input(n);
      return !el.disabled && this.defaults[n] !== undefined && el.value !== this.defaults[n];
    });
    document.getElementById("advanced-badge")!.hidden = !changed;
  }

  /** The request for POST /api/runs. Disabled optional fields are sent as null. */
  read(): RunRequest {
    const req: Record<string, unknown> = {};
    for (const el of Array.from(this.el.elements) as Input[]) {
      if (!el.name) continue;
      if (el.disabled) {
        req[el.name] = null;
      } else if (el instanceof HTMLInputElement && el.type === "checkbox") {
        req[el.name] = el.checked;
      } else if (el.name === "whiten_kde") {
        req[el.name] = el.value === "true";
      } else if (el instanceof HTMLInputElement && (el.type === "range" || el.type === "number")) {
        req[el.name] = el.value === "" ? null : Number(el.value);
      } else if (el.name === "drift_norm") {
        req[el.name] = Number(el.value);
      } else {
        req[el.name] = el.value;
      }
    }
    if (req.strategy === "no_re_optimize") req.threshold = null;
    return req as RunRequest;
  }

  /** Show the settings of a run started earlier (after a page reload). */
  apply(req: RunRequest): void {
    for (const [name, value] of Object.entries(req)) {
      const el = this.el.elements.namedItem(name) as Input | null;
      if (!el) continue;
      const toggle = this.el.querySelector<HTMLInputElement>(`[data-toggle="${name}"]`);
      if (toggle) {
        toggle.checked = value !== null;
        this.applyToggle(toggle);
      }
      if (value === null) continue;
      if (el instanceof HTMLInputElement && el.type === "checkbox") el.checked = Boolean(value);
      else el.value = String(value);
    }
    const bw = this.input("kde_bandwidth") as HTMLInputElement;
    bw.step = String(BANDWIDTH[String(req.whiten_kde) as "true" | "false"]?.step ?? 0.05);
    this.refresh();
  }

  setBusy(busy: boolean): void {
    (document.getElementById("run-button") as HTMLButtonElement).textContent = busy ? "Restart backtest" : "Run backtest";
    document.getElementById("cancel-button")!.hidden = !busy;
  }

  showError(message: string | null): void {
    const el = document.getElementById("form-error")!;
    el.hidden = !message;
    el.textContent = message ?? "";
  }
}
