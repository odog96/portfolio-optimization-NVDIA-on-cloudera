// ECharts wrappers: the backtest line chart, the holdings treemap and the
// dataset preview. Only the chart types used are bundled.
//
// Colors are validated for the dark surface (dataviz validator, all checks
// pass): strategy blue vs buy-and-hold orange; long blue / short orange /
// cash aqua in the treemap, where tiles also carry a "−" sign or the word
// "Cash" so color never carries identity alone.

import { LineChart, ScatterChart, TreemapChart } from "echarts/charts";
import { GridComponent, LegendComponent, TooltipComponent } from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { day, esc, money, moneyShort, pct, signedPct } from "./format";
import type { Weights } from "./types";

echarts.use([LineChart, ScatterChart, TreemapChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer]);

export const COLORS = {
  surface: "#191919",
  raised: "#242424",
  text: "#efefef",
  text2: "#9c9c9c",
  grid: "#303030",
  axis: "#474747",
  border: "rgba(255,255,255,0.10)",
  strategy: "#338ced",
  buyHold: "#e76624",
  long: "#338ced",
  short: "#e76624",
  cash: "#00a888",
  assetLine: "rgba(156,156,156,0.20)",
  band: "rgba(51,140,237,0.14)",
};

const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

const tooltipBase = {
  backgroundColor: COLORS.raised,
  borderColor: COLORS.border,
  borderWidth: 1,
  padding: [8, 10],
  textStyle: { color: COLORS.text, fontFamily: FONT, fontSize: 12 },
  extraCssText: "border-radius:8px;box-shadow:0 6px 20px rgba(0,0,0,.45);",
};

function mount(el: HTMLElement): echarts.ECharts {
  const chart = echarts.init(el, undefined, { renderer: "canvas" });
  new ResizeObserver(() => chart.resize()).observe(el);
  return chart;
}

// --------------------------------------------------------------- backtest

export interface BacktestData {
  cumDates: string[];
  cumValues: number[];
  bhDates: string[];
  bhValues: number[];
  rebalDates: string[];
  xRange?: [string, string];
  /** min, max and tick step */
  yRange?: [number, number, number];
}

export class BacktestChart {
  private chart: echarts.ECharts;

  constructor(el: HTMLElement) {
    this.chart = mount(el);
    this.chart.setOption({
      animation: false,
      textStyle: { fontFamily: FONT },
      grid: { left: 8, right: 16, top: 40, bottom: 8, containLabel: true },
      legend: {
        top: 4,
        left: 0,
        itemWidth: 16,
        itemHeight: 8,
        textStyle: { color: COLORS.text2, fontSize: 12 },
        data: [
          { name: "Rebalancing strategy", icon: "roundRect" },
          { name: "Buy and hold", icon: "roundRect" },
          { name: "Re-optimized", icon: "circle" },
        ],
      },
      tooltip: {
        ...tooltipBase,
        trigger: "axis",
        axisPointer: { type: "line", lineStyle: { color: COLORS.axis } },
        formatter: (params: any[]) => {
          if (!params.length) return "";
          const rows = params
            .filter((p) => p.seriesType === "line")
            .map((p) => `${p.marker} ${esc(p.seriesName)} <b>${Number(p.value[1]).toFixed(3)}</b>`);
          const reopt = params.some((p) => p.seriesType === "scatter") ? "<br/><i>Re-optimized here</i>" : "";
          return `${day(new Date(params[0].value[0]).toISOString())}<br/>${rows.join("<br/>")}${reopt}`;
        },
      },
      xAxis: {
        type: "time",
        axisLine: { lineStyle: { color: COLORS.axis } },
        axisTick: { show: false },
        axisLabel: { color: COLORS.text2, hideOverlap: true },
        splitLine: { show: false },
      },
      yAxis: {
        type: "value",
        scale: true,
        axisLabel: { color: COLORS.text2, formatter: (v: number) => v.toFixed(2) },
        splitLine: { lineStyle: { color: COLORS.grid } },
      },
      series: [
        lineSeries("Rebalancing strategy", COLORS.strategy, 3),
        lineSeries("Buy and hold", COLORS.buyHold, 2),
        {
          name: "Re-optimized",
          type: "scatter",
          z: 5,
          symbolSize: 9,
          itemStyle: { color: COLORS.strategy, borderColor: COLORS.surface, borderWidth: 2 },
          data: [],
        },
      ],
    });
  }

  update(d: BacktestData): void {
    const cum = d.cumDates.map((t, i) => [t, d.cumValues[i]]);
    // Buy and hold grows with the strategy line during the race. ISO dates
    // compare correctly as strings.
    const last = d.cumDates[d.cumDates.length - 1];
    const bh: [string, number][] = [];
    for (let i = 0; last && i < d.bhDates.length && d.bhDates[i] <= last; i++) {
      bh.push([d.bhDates[i], d.bhValues[i]]);
    }
    const byDate = new Map(cum.map(([t, v]) => [day(t as string), v as number]));
    const marks = d.rebalDates
      .map((t) => [t, byDate.get(day(t)) ?? nearest(cum as [string, number][], t)])
      .filter((p) => p[1] !== undefined);
    this.chart.setOption({
      xAxis: { min: d.xRange?.[0], max: d.xRange?.[1] },
      yAxis: { min: d.yRange?.[0], max: d.yRange?.[1], interval: d.yRange?.[2] },
      series: [{ data: cum }, { data: bh }, { data: marks }],
    });
  }

  clear(): void {
    this.update({ cumDates: [], cumValues: [], bhDates: [], bhValues: [], rebalDates: [] });
  }
}

function lineSeries(name: string, color: string, z: number) {
  return {
    name,
    type: "line",
    z,
    showSymbol: false,
    symbol: "circle",
    symbolSize: 6,
    lineStyle: { width: 2, color },
    itemStyle: { color },
    emphasis: { disabled: true },
    data: [] as unknown[],
  };
}

function nearest(series: [string, number][], t: string): number | undefined {
  if (!series.length) return undefined;
  let best = series[0];
  const target = Date.parse(t);
  for (const p of series) if (Math.abs(Date.parse(p[0]) - target) < Math.abs(Date.parse(best[0]) - target)) best = p;
  return best[1];
}

// ---------------------------------------------------------------- treemap

export interface Holding {
  key: string; // ticker or "cash"
  name: string; // as displayed (masked or real)
  weight: number;
  delta: number | null; // change since the previous rebalance, if known
}

/** Holdings above the cutoff, longs then shorts by size, then cash. */
export function holdings(
  weights: Weights,
  prev: Weights | null,
  displayName: (ticker: string) => string,
  cutoff = 1e-3,
): Holding[] {
  const entries = Object.entries(weights).filter(([k, w]) => k !== "cash" && Math.abs(w) > cutoff);
  entries.sort((a, b) => (Math.sign(b[1]) - Math.sign(a[1])) || Math.abs(b[1]) - Math.abs(a[1]));
  const delta = (k: string, w: number) => {
    if (!prev) return null;
    const d = w - (prev[k] ?? 0);
    return Math.abs(d) < 1e-4 ? null : d;
  };
  const out: Holding[] = entries.map(([k, w]) => ({ key: k, name: displayName(k), weight: w, delta: delta(k, w) }));
  const cash = weights.cash ?? 0;
  if (Math.abs(cash) > cutoff) out.push({ key: "cash", name: "Cash", weight: cash, delta: delta("cash", cash) });
  return out;
}

export class HoldingsMap {
  private chart: echarts.ECharts;

  constructor(el: HTMLElement) {
    this.chart = mount(el);
  }

  update(items: Holding[], notional: number): void {
    const total = items.reduce((sum, h) => sum + Math.abs(h.weight), 0) || 1;
    const color = (h: Holding) => (h.key === "cash" ? COLORS.cash : h.weight < 0 ? COLORS.short : COLORS.long);
    const data = items.map((h) => ({
      name: h.name,
      value: Math.abs(h.weight),
      holding: h,
      itemStyle: { color: color(h) },
    }));
    this.chart.setOption(
      {
        textStyle: { fontFamily: FONT },
        tooltip: {
          ...tooltipBase,
          formatter: (p: any) => {
            const h: Holding | undefined = p.data?.holding;
            if (!h) return "";
            const kind = h.key === "cash" ? "" : h.weight < 0 ? " (short)" : " (long)";
            const change = h.delta === null ? "" : `<br/>Since last rebalance: ${signedPct(h.delta)}`;
            return `<b>${esc(h.name)}</b>${kind}<br/>Weight ${pct(h.weight)}<br/>Value ${money(h.weight * notional)}${change}`;
          },
        },
        series: [
          {
            type: "treemap",
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
            roam: false,
            nodeClick: false,
            breadcrumb: { show: false },
            animationDurationUpdate: 400,
            itemStyle: { borderColor: COLORS.surface, borderWidth: 0, gapWidth: 2, borderRadius: 4 },
            label: {
              show: true,
              overflow: "truncate",
              color: "#ffffff",
              fontSize: 12,
              lineHeight: 16,
              formatter: (p: any) => {
                const h: Holding = p.data.holding;
                // Small tiles get no label (the tooltip and table have it).
                const share = Math.abs(h.weight) / total;
                if (share < 0.02) return "";
                if (share < 0.045) return `{name|${h.name}}`;
                const value = `${h.weight < 0 ? "−" : ""}${moneyShort(Math.abs(h.weight) * notional)}`;
                const change = h.delta === null ? "" : ` ${signedPct(h.delta)}`;
                return `{name|${h.name}}\n${value}${change}`;
              },
              rich: { name: { fontWeight: 600, fontSize: 12, color: "#ffffff" } },
            },
            upperLabel: { show: false },
            emphasis: { itemStyle: { borderColor: COLORS.text, borderWidth: 1 } },
            data,
          },
        ],
      },
      { replaceMerge: ["series"] },
    );
  }

  clear(): void {
    this.chart.clear();
  }
}

// ---------------------------------------------------------------- preview

export class PreviewChart {
  private chart: echarts.ECharts;

  constructor(el: HTMLElement) {
    this.chart = mount(el);
  }

  update(dates: string[], series: number[][], digits: number): void {
    const n = dates.length;
    const high = new Array<number>(n).fill(-Infinity);
    const low = new Array<number>(n).fill(Infinity);
    const mean = new Array<number>(n).fill(0);
    for (const s of series) {
      for (let i = 0; i < n; i++) {
        const v = s[i];
        if (v > high[i]) high[i] = v;
        if (v < low[i]) low[i] = v;
        mean[i] += v / series.length;
      }
    }
    const range = high.map((h, i) => h - low[i]);
    const fmt = (v: number) => v.toFixed(digits);

    const assetLines = series.map((s) => ({
      name: "Each asset",
      type: "line",
      data: s,
      showSymbol: false,
      silent: true,
      animation: false,
      lineStyle: { width: 1, color: COLORS.assetLine },
      itemStyle: { color: COLORS.text2 },
      emphasis: { disabled: true },
      tooltip: { show: false },
      z: 1,
    }));

    this.chart.setOption(
      {
        animation: false,
        textStyle: { fontFamily: FONT },
        grid: { left: 8, right: 16, top: 36, bottom: 8, containLabel: true },
        legend: {
          top: 4,
          left: 0,
          itemWidth: 16,
          itemHeight: 8,
          textStyle: { color: COLORS.text2, fontSize: 12 },
          data: [
            { name: "Average", icon: "roundRect" },
            { name: "Highest to lowest", icon: "roundRect" },
            { name: "Each asset", icon: "roundRect" },
          ],
        },
        tooltip: {
          ...tooltipBase,
          trigger: "axis",
          axisPointer: { type: "line", lineStyle: { color: COLORS.axis } },
          formatter: (params: any[]) => {
            const i = params[0]?.dataIndex;
            if (i === undefined) return "";
            return `${dates[i]}<br/>Highest <b>${fmt(high[i])}</b><br/>Average <b>${fmt(mean[i])}</b><br/>Lowest <b>${fmt(low[i])}</b>`;
          },
        },
        xAxis: {
          type: "category",
          data: dates,
          boundaryGap: false,
          axisLine: { lineStyle: { color: COLORS.axis } },
          axisTick: { show: false },
          axisLabel: { color: COLORS.text2, hideOverlap: true },
        },
        yAxis: {
          type: "value",
          scale: true,
          axisLabel: { color: COLORS.text2 },
          splitLine: { lineStyle: { color: COLORS.grid } },
        },
        series: [
          ...assetLines,
          {
            name: "Highest to lowest",
            type: "line",
            data: low,
            stack: "band",
            showSymbol: false,
            silent: true,
            lineStyle: { opacity: 0 },
            itemStyle: { color: COLORS.band },
            z: 2,
          },
          {
            name: "Highest to lowest",
            type: "line",
            data: range,
            stack: "band",
            showSymbol: false,
            silent: true,
            lineStyle: { opacity: 0 },
            areaStyle: { color: COLORS.band },
            itemStyle: { color: COLORS.band },
            z: 2,
          },
          {
            name: "Average",
            type: "line",
            data: mean,
            showSymbol: false,
            lineStyle: { width: 2, color: COLORS.strategy },
            itemStyle: { color: COLORS.strategy },
            emphasis: { disabled: true },
            z: 3,
          },
        ],
      },
      { notMerge: true },
    );
  }

  clear(): void {
    this.chart.clear();
  }
}
