// Formats `/api/system` capabilities, `cpu_simd`, and secret-free Diagnostics snapshots/reports for Settings.
import { ApiError } from '$lib/api/client';
import type { Mode } from '$lib/api/index';
import type { Capabilities, CpuSimd, Gpu, SystemInfo } from '$lib/api/types';
import { sentence } from '$lib/format';
import type { ThemePref, Units } from '$lib/prefs';

/** Display badge state of a hardware capability row. */
export type CapState = 'on' | 'off' | 'none';
/** Copyable CLI remediation shown under a disabled or unsupported capability. */
export interface Fix { say: string; shell?: string; command: string; }
interface CapRow { id: 'f16' | 'tensor_cores' | 'amp' | 'cpu_simd'; label: string; state: CapState; word: string; note: string; fix: Fix | null; raw: string | null; }
type GridDensity = 's' | 'm' | 'l';
/** Input data for formatting a plain-text Diagnostics bug report. */
export interface DiagnosticsSnapshot {
  studioVersion: string; serverVersion: string | null; mode: Mode; offline: boolean; serverMock: boolean | null;
  serverUrl: string; origin: string; deviceId: string; deviceSummary: string;
  cpuSimd?: { kernel: string; extensions: string[] } | null; features: readonly string[]; pingMs: number | null;
  pingErrorSafe: string | null; themeMode: ThemePref; resolvedTheme: 'dark' | 'light'; themeName: string;
  themeId: string; units: Units; gridDensity: GridDensity; gridBoxes: boolean; viewport: string | null;
}

const BACKENDS: Record<string, string> = { vulkan: 'Vulkan', dx12: 'DirectX 12', metal: 'Metal' };
/** PowerShell command to start `folo serve` on the Vulkan backend. */
export const VULKAN = "$env:FOLO_GPU_BACKEND='vulkan'; folo serve";
const VULKAN_TC: Fix = { say: 'Restart the server on Vulkan to use them.', shell: 'PowerShell', command: `${VULKAN} --tensor-cores` };
const SERVE_TC: Fix = { say: 'Restart the server with them on:', command: 'folo serve --tensor-cores' };
const DOCTOR: Fix = { say: 'To see why, run:', command: 'folo doctor --tensor-cores' };
const VALID_FEATURE = /^[a-z0-9][a-z0-9._-]{0,63}$/i, VALID_DEVICE_ID = /^(?:cpu|gpu:\d+|—)$/i;
const DENSITY_LABELS: Record<GridDensity, string> = { s: 'Compact (S)', m: 'Medium (M)', l: 'Large (L)' };
const isRecord = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
const isOptStr = (v: unknown) => v === null || typeof v === 'string';
const gpuOf = (c: Pick<Capabilities, 'device'>, gpus: Gpu[]) => { const m = /^gpu:(\d+)$/.exec(c.device); return m ? gpus.find((x) => x.ordinal === Number(m[1])) : undefined; };
const simdExtensions = (s: CpuSimd) => [s.avx512_vnni && 'AVX-512 VNNI', s.avx_vnni && 'AVX-VNNI', s.avx2 && 'AVX2', s.neon && 'NEON'].filter((x): x is string => !!x);

/** Human-readable summary of the server's default device (`"RTX 4080 SUPER · Vulkan"`, CPU name, or device id). */
export function deviceSummary(c: Pick<Capabilities, 'device'>, gpus: Gpu[], cpuName: string): string {
  if (c.device === 'cpu') return cpuName || 'CPU';
  const g = gpuOf(c, gpus);
  return g ? `${g.name} · ${BACKENDS[g.backend] ?? g.backend}` : c.device;
}

function tensorRow(c: Capabilities, dx12: boolean): Pick<CapRow, 'note' | 'fix'> {
  const t = c.tensor_cores, r = (t.reason ?? '').toLowerCase();
  if (t.enabled) return { note: 'Convolutions and matrix products run on the tensor cores (f16 in, f32 out).', fix: null };
  if (c.device === 'cpu') return { note: 'Training and inference run on the CPU, which has none.', fix: null };
  if (r.includes('not requested')) return { note: 'This GPU has them, but the server did not turn them on.', fix: SERVE_TC };
  if (r.includes('self-test')) return { note: 'Their start-up self-test failed, so the standard kernels run.', fix: DOCTOR };
  if (!t.available || r.includes('cooperative matri'))
    return dx12 || r.includes('dx12') ? { note: 'Tensor cores need the Vulkan backend; this server runs DirectX 12.', fix: VULKAN_TC } : { note: 'This GPU has no tensor cores FOLO can use, so the standard kernels run.', fix: null };
  return { note: t.reason ? sentence(t.reason) : 'Off on this server.', fix: DOCTOR };
}

function ampRow(c: Capabilities, tensorFix: Fix | null): Pick<CapRow, 'note' | 'fix'> {
  if (c.amp.available) return { note: 'Runs can train in mixed precision (f16 compute, f32 weights): the Mixed precision switch in New run.', fix: null };
  if (c.device === 'cpu') return { note: 'Needs a GPU with tensor cores; this server trains on the CPU, in f32.', fix: null };
  if (!c.tensor_cores.enabled) {
    if (/self-test/i.test(`${c.tensor_cores.reason ?? ''} ${c.amp.reason ?? ''}`)) return { note: 'Needs the tensor cores, whose self-test failed on this server, so runs train in f32.', fix: DOCTOR };
    return c.tensor_cores.available ? { note: 'Needs the tensor cores, which are off on this server.', fix: SERVE_TC } : { note: 'Needs tensor cores this server can use, so runs train in f32.', fix: tensorFix };
  }
  return { note: c.amp.reason ? sentence(c.amp.reason) : 'Not available on this server.', fix: null };
}

function cpuSimdRow(s: CpuSimd): CapRow {
  const exts = simdExtensions(s), extSuffix = exts.length ? ` (${exts.join(', ')})` : '', kernel = s.int8_kernel.trim() || 'portable', isPortable = kernel.toLowerCase() === 'portable';
  const note = s.int8_fast ? `Hardware VNNI accelerates quantized int8 CPU inference${extSuffix}.`
    : !isPortable ? `SIMD accelerates quantized int8 CPU inference without hardware VNNI${extSuffix}.`
      : exts.length ? `Quantized int8 CPU inference runs on the portable scalar kernel (detected ISA: ${exts.join(', ')}).`
        : 'Quantized int8 CPU inference runs on the portable scalar kernel (no AVX2, VNNI, or NEON detected).';
  return { id: 'cpu_simd', label: 'CPU int8 SIMD', state: s.int8_fast || !isPortable ? 'on' : 'none', word: kernel, note, fix: null, raw: null };
}

/** Capability rows for Settings › System, deduplicating repeated CLI fix blocks into pointers. */
export function capabilityRows(c: Capabilities, gpus: Gpu[] = [], cpuSimd?: CpuSimd): CapRow[] {
  const t = c.tensor_cores, dx12 = gpuOf(c, gpus)?.backend === 'dx12', tensor = tensorRow(c, dx12);
  const f16 = c.shader_f16 ? { note: 'f16 models run in half precision on the GPU.', fix: null }
    : c.device === 'cpu' ? { note: 'The CPU computes in f32, so f16 inference runs in f32.', fix: null }
      : dx12 ? { note: 'DirectX 12 computes in f32 only, so f16 inference runs in f32.', fix: { say: 'Restart the server on Vulkan to compute in f16.', shell: 'PowerShell', command: VULKAN } }
        : { note: 'This GPU computes in f32 only, so f16 inference runs in f32.', fix: null };
  const rows: CapRow[] = [
    { id: 'f16', label: 'Half-precision shaders', state: c.shader_f16 ? 'on' : 'none', word: c.shader_f16 ? 'Available' : 'Not available', ...f16, raw: null },
    { id: 'tensor_cores', label: 'Tensor cores', state: t.enabled ? 'on' : t.available ? 'off' : 'none', word: t.enabled ? 'On' : t.available ? 'Off' : 'Not available', ...tensor, raw: t.enabled ? null : t.reason },
    { id: 'amp', label: 'Mixed precision training', state: c.amp.available ? 'on' : 'none', word: c.amp.available ? 'Available' : 'Not available', ...ampRow(c, tensor.fix), raw: c.amp.available ? null : c.amp.reason },
    ...(cpuSimd ? [cpuSimdRow(cpuSimd)] : []),
  ];
  const seen = new Map<string, string>();
  return rows.map((r) => {
    if (!r.fix) return r;
    const by = seen.get(r.fix.command);
    return by ? { ...r, note: `${r.note} See the command under ${by}.`, fix: null } : (seen.set(r.fix.command, r.label), r);
  });
}

/** Plain-text driver report listing raw server reasons per capability row. */
export const driverReport = (rows: CapRow[], device: string, summary: string): string =>
  [`device: ${device} (${summary})`, ...rows.filter((r) => r.raw).map((r) => `${r.label}: ${r.raw}`)].join('\n');

/** Runtime shape check for `/api/system` JSON payloads (including optional `capabilities`, `features`, and `cpu_simd`). */
export function isSystemInfo(raw: unknown): raw is SystemInfo {
  if (!isRecord(raw) || !isRecord(raw.cpu) || typeof raw.cpu.name !== 'string' || !Array.isArray(raw.gpus)) return false;
  if (!raw.gpus.every((g) => isRecord(g) && typeof g.ordinal === 'number' && typeof g.name === 'string' && typeof g.backend === 'string')) return false;
  if (raw.capabilities !== undefined) {
    const c = raw.capabilities;
    if (!isRecord(c) || typeof c.device !== 'string' || typeof c.shader_f16 !== 'boolean'
      || !isRecord(c.tensor_cores) || typeof c.tensor_cores.available !== 'boolean' || typeof c.tensor_cores.enabled !== 'boolean' || !isOptStr(c.tensor_cores.reason)
      || !isRecord(c.amp) || typeof c.amp.available !== 'boolean' || !isOptStr(c.amp.reason)) return false;
  }
  if (raw.features !== undefined && (!Array.isArray(raw.features) || !raw.features.every((f) => typeof f === 'string'))) return false;
  if (raw.cpu_simd !== undefined) {
    const s = raw.cpu_simd;
    if (!isRecord(s) || ['avx2', 'avx_vnni', 'avx512_vnni', 'neon', 'int8_fast'].some((k) => typeof s[k] !== 'boolean') || typeof s.int8_kernel !== 'string') return false;
  }
  return true;
}

/** Strips credentials/paths/query/hash and returns a validated `http:`/`https:` origin, `'same-origin'`, or `'(invalid URL)'`. */
export function sanitizeServerUrl(raw: string, fallbackOrigin = ''): string {
  if (raw.length > 0 && raw.trim().length > 0 && raw !== raw.trim()) return '(invalid URL)';
  const trimmed = raw.trim(), fallback = fallbackOrigin.trim(), input = trimmed || (fallback.toLowerCase() === 'null' ? '' : fallback);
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
  } catch { return '(invalid URL)'; }
}

/** Fixed-vocabulary failure classification for copied reports so raw server error prose is never leaked. */
export function safePingError(err: unknown): string {
  if (err instanceof ApiError) return err.status === 0 ? 'Unreachable' : Number.isInteger(err.status) && err.status >= 100 && err.status <= 599 ? `HTTP ${err.status}` : 'Server error';
  if (err instanceof DOMException && (err.name === 'TimeoutError' || err.name === 'AbortError')) return 'Timed out';
  return err instanceof Error && err.message === 'Invalid /api/system response' ? 'Invalid response' : 'Unreachable';
}

function scrubInline(text: string, maxLen = 96): string {
  const cleaned = text.replace(/https?:\/\/\S+/gi, '[redacted]').replace(/\b(?:token|secret|password|passwd|pwd|api[_-]?key|auth|bearer)\s*[:=]\s*\S+/gi, '[redacted]').replace(/(^|\s)(?:[a-zA-Z]:[\\/]|\/)[^\s,)]+/g, '$1[redacted]').replace(/[\r\n\t\u0000-\u001f\u007f]+/g, ' ').replace(/\s+/g, ' ').trim();
  return !cleaned ? 'unknown' : cleaned.length > maxLen ? `${cleaned.slice(0, maxLen - 1)}…` : cleaned;
}

/** Deduplicated, sorted list of valid server feature identifiers from `/api/system` and `/api/health`. */
export function mergeFeatures(systemFeatures?: readonly string[], hubFeatures?: readonly string[] | null): string[] {
  const seen = new Set<string>();
  for (const list of [systemFeatures, hubFeatures]) if (Array.isArray(list)) for (const item of list) { const clean = typeof item === 'string' ? item.trim() : ''; if (clean && VALID_FEATURE.test(clean)) seen.add(clean); }
  return [...seen].sort((a, b) => a.localeCompare(b));
}

/** Defensive, human-readable compute device id + summary from `/api/system`. */
export function resolveDeviceLabel(system?: SystemInfo): { id: string; summary: string } {
  if (!system || !isSystemInfo(system)) return { id: '—', summary: 'Not loaded' };
  if (system.capabilities) return VALID_DEVICE_ID.test(system.capabilities.device) ? { id: system.capabilities.device, summary: deviceSummary(system.capabilities, system.gpus, system.cpu.name) } : { id: '—', summary: 'Unavailable' };
  const g = system.gpus[0];
  return g ? { id: `gpu:${g.ordinal}`, summary: deviceSummary({ device: `gpu:${g.ordinal}` }, system.gpus, system.cpu.name) } : { id: 'cpu', summary: system.cpu.name || 'CPU' };
}

/** Formats `/api/system`'s optional `cpu_simd` into display + report metadata. */
export function resolveCpuSimd(simd?: CpuSimd): { kernel: string; extensions: string[]; detail: string } | null {
  if (!simd) return null;
  const kernel = simd.int8_kernel.trim() || 'portable', extensions = simdExtensions(simd);
  const detail = kernel.toLowerCase() === 'portable' && extensions.length > 0 ? `Portable scalar kernel (detected ISA: ${extensions.join(', ')})`
    : extensions.length > 0 ? `ISA: ${extensions.join(', ')}` : 'Portable scalar fallback (no SIMD ISA detected)';
  return { kernel, extensions, detail };
}

/** Human-readable ping round-trip duration or failure note. */
export const formatPing = (ms: number | null, error?: string | null): string =>
  error ? `Failed (${error})` : ms === null || !Number.isFinite(ms) || ms < 0 ? 'Not measured' : ms < 1 ? '<1 ms' : `${Math.round(ms)} ms`;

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
  const safeId = VALID_DEVICE_ID.test(snap.deviceId) ? snap.deviceId : '—', safeDev = scrubInline(snap.deviceSummary, 80);
  const feats = mergeFeatures(snap.features), themeTag = snap.themeMode === 'system' ? `system → ${snap.resolvedTheme}` : snap.themeMode;
  const simdLine = snap.cpuSimd ? (() => {
    const k = scrubInline(snap.cpuSimd.kernel, 48), exts = snap.cpuSimd.extensions.map((e) => scrubInline(e, 24)).filter(Boolean);
    return `- CPU int8 SIMD: ${exts.length ? `${k} (${exts.join(', ')})` : k}`;
  })() : null;
  return [
    'FOLO Studio Diagnostics', `- Studio: ${scrubInline(snap.studioVersion, 40)}`,
    `- Server: ${serverSummary(snap.mode, snap.serverVersion, snap.serverMock, snap.offline)}`,
    `- Endpoint: ${sanitizeServerUrl(snap.serverUrl, snap.origin)}`,
    `- Ping (/api/system): ${formatPing(snap.pingMs, snap.pingErrorSafe)}`,
    `- Device: ${safeId === '—' ? safeDev : `${safeDev} (${safeId})`}`,
    ...(simdLine ? [simdLine] : []),
    `- Features: ${feats.length ? feats.join(', ') : 'none reported'}`,
    `- Theme: ${scrubInline(snap.themeName, 64)} (${scrubInline(snap.themeId, 64)}, ${themeTag})`,
    `- Units: ${snap.units}`, `- Grid: ${densityLabel(snap.gridDensity)}, boxes ${snap.gridBoxes ? 'on' : 'off'}`,
    ...(snap.viewport ? [`- Viewport: ${scrubInline(snap.viewport, 32)}`] : []),
  ].join('\n');
}
