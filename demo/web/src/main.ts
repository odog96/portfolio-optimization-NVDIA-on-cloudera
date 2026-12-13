import "./styles.css";
import { cancelRun, followRun, getConfig, latestRun, reportActivity, startRun } from "./api";
import { DatasetView } from "./dataset";
import { esc } from "./format";
import { ParamForm } from "./form";
import { RaceView } from "./race";
import type { RunSummary } from "./types";

// Dataset and ticker names are masked for presentations unless ?mask=false.
const mask = !["false", "0", "no"].includes(
  (new URLSearchParams(location.search).get("mask") ?? "true").toLowerCase(),
);

// ------------------------------------------------------------------- tabs

const tabs = Array.from(document.querySelectorAll<HTMLButtonElement>('[role="tab"]'));
let onTabShown: (id: string) => void = () => {};

function showTab(tab: HTMLButtonElement, focus = false): void {
  for (const t of tabs) {
    const selected = t === tab;
    t.setAttribute("aria-selected", String(selected));
    t.tabIndex = selected ? 0 : -1;
    document.getElementById(t.getAttribute("aria-controls")!)!.hidden = !selected;
  }
  if (focus) tab.focus();
  onTabShown(tab.id);
}

tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => showTab(tab));
  tab.addEventListener("keydown", (e) => {
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (step) showTab(tabs[(i + step + tabs.length) % tabs.length], true);
    if (e.key === "Home") showTab(tabs[0], true);
    if (e.key === "End") showTab(tabs[tabs.length - 1], true);
  });
});
const tab = (id: string) => document.getElementById(id) as HTMLButtonElement;

// ------------------------------------------------------------------- help

// Help text sits in data-tip; show it as a tooltip on hover and keyboard focus.
const tip = document.createElement("div");
tip.className = "tooltip";
tip.setAttribute("role", "tooltip");
tip.hidden = true;
document.body.append(tip);
function showTip(btn: HTMLElement): void {
  tip.textContent = btn.dataset.tip ?? "";
  tip.hidden = false;
  const r = btn.getBoundingClientRect();
  const w = tip.offsetWidth;
  tip.style.left = `${Math.max(8, Math.min(window.innerWidth - w - 8, r.left + r.width / 2 - w / 2))}px`;
  tip.style.top = `${r.bottom + 8}px`;
}
for (const btn of document.querySelectorAll<HTMLElement>(".help")) {
  btn.setAttribute("aria-label", btn.dataset.tip ?? "Help");
  btn.addEventListener("mouseenter", () => showTip(btn));
  btn.addEventListener("focus", () => showTip(btn));
  btn.addEventListener("mouseleave", () => (tip.hidden = true));
  btn.addEventListener("blur", () => (tip.hidden = true));
  btn.addEventListener("click", (e) => e.preventDefault());
}
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") tip.hidden = true;
});

// ----------------------------------------------------------- idle shutdown

// The launcher stops the Application after a period with no API calls; user
// input counts as activity, reported at most once a minute.
let lastActivity = 0;
for (const type of ["pointerdown", "keydown", "wheel"]) {
  window.addEventListener(
    type,
    () => {
      if (Date.now() - lastActivity > 60_000) {
        lastActivity = Date.now();
        reportActivity();
      }
    },
    { passive: true },
  );
}

// ------------------------------------------------------------------- boot

async function boot(): Promise<void> {
  const config = await getConfig();

  document.getElementById("simulated-banner")!.hidden = !config.simulated;
  const d = config.devices;
  document.getElementById("devices")!.innerHTML = [
    d.gpu ? `<span class="chip"><b>GPU</b> ${esc(d.gpu)}</span>` : `<span class="chip warn"><b>GPU</b> not detected</span>`,
    d.cpu ? `<span class="chip"><b>CPU</b> ${esc(d.cpu)}${d.cpu_count ? ` · ${d.cpu_count} cores` : ""}</span>` : "",
  ].join("");

  const form = new ParamForm(document.getElementById("run-form") as HTMLFormElement, mask);
  form.init(config);

  const dataset = new DatasetView(form);
  const race = new RaceView(config, mask, () => form.notional);
  race.onFinished = () => form.setBusy(false);

  onTabShown = (id) => {
    if (id === "tab-dataset") dataset.refresh();
  };
  form.onDataChange = () => {
    // Follow a dataset change to its preview, unless a race is on screen.
    if (form.value("dataset") && tab("tab-race").getAttribute("aria-selected") !== "true") {
      showTab(tab("tab-dataset"));
    } else if (tab("tab-dataset").getAttribute("aria-selected") === "true") {
      dataset.refresh();
    }
  };
  document.getElementById("notional")!.addEventListener("input", () => race.rerenderHoldings());

  let current: { id: string; abort: AbortController } | null = null;

  async function follow(run: RunSummary): Promise<void> {
    current?.abort.abort();
    const abort = new AbortController();
    current = { id: run.id, abort };
    race.reset(run.request);
    form.setBusy(!run.done);
    try {
      await followRun(run.id, (events, now) => race.handle(events, now), abort.signal);
    } catch (err) {
      race.lost(`Lost contact with the server: ${(err as Error).message}`);
    }
  }

  form.el.addEventListener("submit", async (e) => {
    e.preventDefault();
    form.showError(null);
    if (!config.datasets.length) {
      form.showError("No price data found. Run the Download Stock Data step first.");
      return;
    }
    const button = document.getElementById("run-button") as HTMLButtonElement;
    button.disabled = true;
    try {
      const run = await startRun(form.read());
      showTab(tab("tab-race"));
      void follow(run);
    } catch (err) {
      form.showError((err as Error).message);
    } finally {
      button.disabled = false;
    }
  });

  document.getElementById("cancel-button")!.addEventListener("click", async () => {
    if (current) await cancelRun(current.id).catch(() => undefined);
  });

  // Reattach to the latest run after a reload.
  const latest = await latestRun();
  if (latest) {
    form.apply(latest.request);
    if (!latest.done) showTab(tab("tab-race"));
    void follow(latest);
  }
}

boot().catch((err) => {
  document.querySelector("main")!.innerHTML = `<div class="state"><h2>Could not reach the server</h2><p>${esc(
    (err as Error).message,
  )}</p><p>Reload the page to try again.</p></div>`;
});
