import type { Config, Preview, RunEvent, RunRequest, RunSummary } from "./types";

// Relative URLs: the page may be served under a path prefix.
const API = "api";

export class ApiError extends Error {}

async function call<T>(path: string, init?: RequestInit, signal?: AbortSignal): Promise<T> {
  const res = await fetch(`${API}/${path}`, { ...init, signal });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      detail = formatDetail(body.detail) ?? detail;
    } catch {
      /* not JSON */
    }
    throw new ApiError(detail);
  }
  return (await res.json()) as T;
}

/** FastAPI validation errors arrive as a list; show their messages. */
function formatDetail(detail: unknown): string | undefined {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => {
        const msg = String(d?.msg ?? d).replace(/^Value error, /, "");
        // Cross-field checks (type value_error) already name the fields.
        const field = Array.isArray(d?.loc) ? d.loc.filter((x: unknown) => x !== "body").join(".") : "";
        return field && d?.type !== "value_error" ? `${field}: ${msg}` : msg;
      })
      .join("; ");
  }
  return undefined;
}

export const getConfig = () => call<Config>("config");

export const getPreview = (name: string, start: string, end: string, returnType: string, signal?: AbortSignal) =>
  call<Preview>(
    `datasets/${encodeURIComponent(name)}/preview?${new URLSearchParams({ start, end, return_type: returnType })}`,
    undefined,
    signal,
  );

export const startRun = (req: RunRequest) =>
  call<RunSummary>("runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });

export async function latestRun(): Promise<RunSummary | null> {
  try {
    return await call<RunSummary | null>("runs/latest");
  } catch {
    return null;
  }
}

export const cancelRun = (id: string) => call<{ ok: boolean }>(`runs/${id}/cancel`, { method: "POST" });

export const reportActivity = () => fetch(`${API}/activity`, { method: "POST" }).catch(() => undefined);

/**
 * Follow a run's events by long polling until it is done or `signal` aborts.
 * Each request waits up to 20 s on the server for new events.
 */
export async function followRun(
  id: string,
  onEvents: (events: RunEvent[], serverNow: number) => void,
  signal: AbortSignal,
): Promise<void> {
  let after = 0;
  let failures = 0;
  while (!signal.aborted) {
    try {
      const page = await call<{ events: RunEvent[]; done: boolean; now: number }>(
        `runs/${id}/events?after=${after}`,
        undefined,
        signal,
      );
      failures = 0;
      if (page.events.length) {
        after += page.events.length;
        onEvents(page.events, page.now);
      }
      if (page.done) return;
    } catch (err) {
      if (signal.aborted) return;
      if (err instanceof ApiError && /not found/i.test(err.message)) throw err;
      failures += 1;
      if (failures > 10) throw err;
      await new Promise((r) => setTimeout(r, Math.min(5000, 500 * failures)));
    }
  }
}
