export const pct = (x: number, digits = 2): string => `${(x * 100).toFixed(digits)}%`;

export const seconds = (x: number): string =>
  x >= 100 ? `${x.toFixed(0)} s` : x >= 10 ? `${x.toFixed(1)} s` : `${x.toFixed(2)} s`;

const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
export const money = (x: number): string => usd.format(x);

const compactUsd = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  notation: "compact",
  maximumFractionDigits: 1,
});
export const moneyShort = (x: number): string => compactUsd.format(x);

export const day = (iso: string): string => iso.slice(0, 10);

export const signedPct = (x: number, digits = 1): string =>
  `${x > 0 ? "▲" : "▼"} ${Math.abs(x * 100).toFixed(digits)}%`;

/** Escape text for insertion into HTML strings. */
export function esc(text: unknown): string {
  return String(text).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c] as string,
  );
}
