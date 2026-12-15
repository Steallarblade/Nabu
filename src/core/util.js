// Shared tiny helpers (no deps: used by main, core and renderer).
export function normalize(v) {
  if (!v) return '';
  const s = String(v).trim();
  return s ? s : '';
}
export function clamp(v, lo, hi) {
  const n = Number(v);
  if (!Number.isFinite(n)) return lo;
  return n < lo ? lo : (n > hi ? hi : n);
}
// Stable 32-bit string hash (FNV-1a) -> [0,1). Deterministic per token string.
export function hash01(str) {
  let h = 2166136261;
  const s = String(str);
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = (h * 16777619) >>> 0;
  }
  // avalanche so similar strings do not collide
  h ^= h >>> 13; h = (h * 1103515245) >>> 0; h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}
export function pct(v, digits = 1) {
  return Number.isFinite(v) ? (v * 100).toFixed(digits) : '0.0';
}
export function num(n, digits = 0) {
  if (!Number.isFinite(n)) return '—';
  return n.toLocaleString('en-US', { maximumFractionDigits: digits, minimumFractionDigits: digits });
}
export function bytes(n) {
  if (!Number.isFinite(n) || n <= 0) return '—';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let v = n, i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(v >= 100 || i === 0 ? 0 : 2)} ${units[i]}`;
}
