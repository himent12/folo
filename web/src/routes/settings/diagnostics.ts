/** Pure formatting, validation, and sanitization helpers for Settings › Diagnostics (secret-free bug reports). */
import { ApiError } from '$lib/api/client';
import type { Mode } from '$lib/api/index';
import type { CpuSimd, SystemInfo } from '$lib/api/types';
import type { ThemePref, Units } from '$lib/prefs';
import { deviceSummary, simdExtensions } from './capabilities';

export type GridDensity = 's' | 'm' | 'l';

export interface DiagnosticsSnapshot {
  studioVersion: string;
  serverVersion: string | null;
  mode: Mode;
  offline: boolean;
  serverMock: boolean | null;
  serverUrl: string;
  origin: string;
  deviceId: string;
  deviceSummary: string;
  cpuSimd?: { kernel: string; extensions: string[] } | null;
  features: readonly string[];
  pingMs: number | null;
  pingErrorSafe: string | null;
  themeMode: ThemePref;
  resolvedTheme: 'dark' | 'light';
  themeName: string;
  themeId: string;
  units: Units;
  gridDensity: GridDensity;
  gridBoxes: boolean;
  viewport: string | null;
}

const VALID_FEATURE = /^[a-z0-9][a-z0-9._-]{0,63}$/i;
const VALID_DEVICE_ID = /^(?:cpu|gpu:\d+|—)$/i;
const DENSITY_LABELS: Record<GridDensity, string> = { s: 'Compact (S)', m: 'Medium (M)', l: 'Large (L)' };

const isRecord = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
const isOptStr = (v: unknown) => v === null || typeof v === 'string';

/** Runtime shape check for `/api/system` JSON payloads (including optional `capabilities`, `features`, and `cpu_simd`). */
export function isSystemInfo(raw: unknown): raw is SystemInfo {
  if (!isRecord(raw) || !isRecord(raw.cpu) || typeof raw.cpu.name !== 'string' || !Array.isArray(raw.gpus)) return false;
  if (!raw.gpus.every((g) => isRecord(g) && typeof g.ordinal === 'number' && typeof g.name === 'string' && typeof g.backend === 'string')) return false;
  if (raw.capabilities !== undefined) {
    const c = raw.capabilities;
    if (!isRecord(c) || typeof c.device !== 'string' || typeof c.shader_f16 !== 'boolean') return false;
    if (!isRecord(c.tensor_cores) || typeof c.tensor_cores.available !== 'boolean' || typeof c.tensor_cores.enabled !== 'boolean' || !isOptStr(c.tensor_cores.reason)) return false;
    if (!isRecord(c.amp) || typeof c.amp.available !== 'boolean' || !isOptStr(c.amp.reason)) return false;
  }
  if (raw.features !== undefined && (!Array.isArray(raw.features) || !raw.features.every((f) => typeof f === 'string'))) return false;
  if (raw.cpu_simd !== undefined) {
    const s = raw.cpu_simd;
    if (
      !isRecord(s) ||
      typeof s.avx2 !== 'boolean' ||
      typeof s.avx_vnni !== 'boolean' ||
      typeof s.avx512_vnni !== 'boolean' ||
      typeof s.neon !== 'boolean' ||
      typeof s.int8_fast !== 'boolean' ||
      typeof s.int8_kernel !== 'string'
    ) return false;
  }
  return true;
}

/** Strips credentials/paths/query/hash and returns a validated `http:`/`https:` origin, `'same-origin'`, or `'(invalid URL)'`. */
export function sanitizeServerUrl(raw: string, fallbackOrigin = ''): string {
  if (raw.length > 0 && raw.trim().length > 0 && raw !== raw.trim()) return '(invalid URL)';
  const trimmed = raw.trim();
  const fallback = fallbackOrigin.trim();
  const input = trimmed || (fallback.toLowerCase() === 'null' ? '' : fallback);
  if (!input) return 'same-origin';
  if (/[\\\s\u0000-\u001f\u007f]/.test(input) || input.startsWith('/') || input.startsWith('.') || input.toLowerCase() === 'null') return '(invalid URL)';
  const explicitScheme = /^https?:\/\//i.test(input);
  if (!explicitScheme && (input.includes('://') || /^[a-z][a-z0-9+.-]*:(?!\d+(?:[/?#]|$))/i.test(input))) return '(invalid URL)';
  try {
    const parsed = new URL(explicitScheme ? input : `http://${input}`);
    if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || !parsed.hostname || parsed.origin === 'null') return '(invalid URL)';
    if (!explicitScheme) {
      const h = parsed.hostname.toLowerCase();
      if (!(h === 'localhost' || h.startsWith('[') || (h.includes('.') && !h.startsWith('.') && !h.endsWith('.')) || parsed.port !== '')) return '(invalid URL)';
    }
    return parsed.origin;
  } catch {
    return '(invalid URL)';
  }
}

/** Fixed-vocabulary failure classification for copied reports so raw server error prose is never leaked. */
export function safePingError(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 0) return 'Unreachable';
    return Number.isInteger(err.status) && err.status >= 100 && err.status <= 599 ? `HTTP ${err.status}` : 'Server error';
  }
  if (err instanceof DOMException && (err.name === 'TimeoutError' || err.name === 'AbortError')) return 'Timed out';
  if (err instanceof Error && err.message === 'Invalid /api/system response') return 'Invalid response';
  return 'Unreachable';
}

function scrubInline(text: string, maxLen = 96): string {
  const cleaned = text
    .replace(/https?:\/\/\S+/gi, '[redacted]')
    .replace(/\b(?:token|secret|password|passwd|pwd|api[_-]?key|auth|bearer)\s*[:=]\s*\S+/gi, '[redacted]')
    .replace(/(^|\s)(?:[a-zA-Z]:[\\/]|\/)[^\s,)]+/g, '$1[redacted]')
    .replace(/[\r\n\t\u0000-\u001f\u007f]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return !cleaned ? 'unknown' : cleaned.length > maxLen ? `${cleaned.slice(0, maxLen - 1)}…` : cleaned;
}

/** Deduplicated, sorted list of valid server feature identifiers from `/api/system` and `/api/health`. */
export function mergeFeatures(systemFeatures?: readonly string[], hubFeatures?: readonly string[] | null): string[] {
  const seen = new Set<string>();
  for (const list of [systemFeatures, hubFeatures]) {
    if (!Array.isArray(list)) continue;
    for (const item of list) {
      const clean = typeof item === 'string' ? item.trim() : '';
      if (clean && VALID_FEATURE.test(clean)) seen.add(clean);
    }
  }
  return [...seen].sort((a, b) => a.localeCompare(b));
}

/** Defensive, human-readable compute device id + summary from `/api/system`. */
export function resolveDeviceLabel(system?: SystemInfo): { id: string; summary: string } {
  if (!system || !isSystemInfo(system)) return { id: '—', summary: 'Not loaded' };
  if (system.capabilities) {
    if (!VALID_DEVICE_ID.test(system.capabilities.device)) return { id: '—', summary: 'Unavailable' };
    return { id: system.capabilities.device, summary: deviceSummary(system.capabilities, system.gpus, system.cpu.name) };
  }
  const g = system.gpus[0];
  return g
    ? { id: `gpu:${g.ordinal}`, summary: deviceSummary({ device: `gpu:${g.ordinal}` }, system.gpus, system.cpu.name) }
    : { id: 'cpu', summary: system.cpu.name || 'CPU' };
}

/** Formats `/api/system`'s optional `cpu_simd` into display + report metadata. */
export function resolveCpuSimd(simd?: CpuSimd): { kernel: string; extensions: string[]; detail: string } | null {
  if (!simd) return null;
  const kernel = simd.int8_kernel.trim() || 'portable';
  const extensions = simdExtensions(simd);
  const detail =
    kernel.toLowerCase() === 'portable' && extensions.length > 0
      ? `Portable scalar kernel (detected ISA: ${extensions.join(', ')})`
      : extensions.length > 0
        ? `ISA: ${extensions.join(', ')}`
        : 'Portable scalar fallback (no SIMD ISA detected)';
  return { kernel, extensions, detail };
}

/** Human-readable ping round-trip duration or failure note. */
export function formatPing(ms: number | null, error?: string | null): string {
  if (error) return `Failed (${error})`;
  if (ms === null || !Number.isFinite(ms) || ms < 0) return 'Not measured';
  return ms < 1 ? '<1 ms' : `${Math.round(ms)} ms`;
}

/** Human-readable thumbnail grid density label. */
export const densityLabel = (density: GridDensity): string => DENSITY_LABELS[density];

/** Concise one-line server version and connection mode label. */
export function serverSummary(mode: Mode, version: string | null, serverMock: boolean | null, offline: boolean): string {
  if (mode === 'connecting') return offline ? 'Connecting (offline)' : 'Connecting';
  const ver = version ? scrubInline(version, 40) : 'unknown';
  if (mode === 'mock') return `Built-in demo ${ver} (mock)`;
  const kind = serverMock ? 'mock server' : 'live';
  return `folo serve ${ver} (${offline ? `${kind}, offline` : kind})`;
}

/** Formats a sanitized plain-text diagnostics block suitable for issue reports. */
export function formatDiagnosticsReport(snap: DiagnosticsSnapshot): string {
  const safeId = VALID_DEVICE_ID.test(snap.deviceId) ? snap.deviceId : '—';
  const safeDev = scrubInline(snap.deviceSummary, 80);
  const feats = mergeFeatures(snap.features);
  const themeTag = snap.themeMode === 'system' ? `system → ${snap.resolvedTheme}` : snap.themeMode;
  const lines = [
    'FOLO Studio Diagnostics',
    `- Studio: ${scrubInline(snap.studioVersion, 40)}`,
    `- Server: ${serverSummary(snap.mode, snap.serverVersion, snap.serverMock, snap.offline)}`,
    `- Endpoint: ${sanitizeServerUrl(snap.serverUrl, snap.origin)}`,
    `- Ping (/api/system): ${formatPing(snap.pingMs, snap.pingErrorSafe)}`,
    `- Device: ${safeId === '—' ? safeDev : `${safeDev} (${safeId})`}`,
  ];
  if (snap.cpuSimd) {
    const k = scrubInline(snap.cpuSimd.kernel, 48);
    const exts = snap.cpuSimd.extensions.map((e) => scrubInline(e, 24)).filter(Boolean);
    lines.push(`- CPU int8 SIMD: ${exts.length ? `${k} (${exts.join(', ')})` : k}`);
  }
  lines.push(
    `- Features: ${feats.length ? feats.join(', ') : 'none reported'}`,
    `- Theme: ${scrubInline(snap.themeName, 64)} (${scrubInline(snap.themeId, 64)}, ${themeTag})`,
    `- Units: ${snap.units}`,
    `- Grid: ${densityLabel(snap.gridDensity)}, boxes ${snap.gridBoxes ? 'on' : 'off'}`,
  );
  if (snap.viewport) lines.push(`- Viewport: ${scrubInline(snap.viewport, 32)}`);
  return lines.join('\n');
}
