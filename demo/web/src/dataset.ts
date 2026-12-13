// The Dataset tab: summary tiles and the price and return charts for the
// selected dataset and dates.

import { getPreview } from "./api";
import { PreviewChart } from "./charts";
import { esc } from "./format";
import type { ParamForm } from "./form";

export class DatasetView {
  private prices = new PreviewChart(document.getElementById("prices-chart")!);
  private returns = new PreviewChart(document.getElementById("returns-chart")!);
  private panel = document.getElementById("panel-dataset")!;
  private abort: AbortController | null = null;
  private loadedKey = "";

  constructor(private form: ParamForm) {}

  /** Load the preview if the selection changed since the last load. */
  async refresh(): Promise<void> {
    const d = this.form.dataset;
    const state = document.getElementById("dataset-state")!;
    if (!d) {
      this.showState("No price data found. Run the Download Stock Data step, then reload this page.");
      return;
    }
    const start = this.form.value("start_date");
    const end = this.form.value("end_date");
    const returnType = this.form.value("return_type");
    const key = [d.name, start, end, returnType].join("|");
    if (key === this.loadedKey) return;

    this.abort?.abort();
    this.abort = new AbortController();
    // Keep the previous charts, dimmed, while the new data loads.
    this.panel.classList.add("loading");
    try {
      const p = await getPreview(d.name, start, end, returnType, this.abort.signal);
      this.loadedKey = key;
      state.hidden = true;
      const label = this.form.datasetLabel(d, this.form.datasetIndex);
      document.getElementById("dataset-tiles")!.innerHTML = [
        ["Assets", String(p.tickers.length)],
        ["From", p.start],
        ["To", p.end],
        ["Trading days", String(p.prices.dates.length)],
      ]
        .map(([k, v]) => `<div class="tile"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`)
        .join("");
      document.getElementById("prices-title")!.textContent = `${label}: normalized closing prices`;
      document.getElementById("returns-title")!.textContent =
        `${label}: daily ${returnType === "LOG" ? "log" : "linear"} returns`;
      this.prices.update(p.prices.dates, p.prices.series, 3);
      this.returns.update(p.returns.dates, p.returns.series, 4);
    } catch (err) {
      if ((err as Error).name === "AbortError") return;
      this.showState(`Could not load the dataset preview: ${(err as Error).message}`);
    } finally {
      this.panel.classList.remove("loading");
    }
  }

  private showState(text: string): void {
    const state = document.getElementById("dataset-state")!;
    state.hidden = false;
    state.textContent = text;
  }
}
