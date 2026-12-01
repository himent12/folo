// Formats `/api/system`'s `capabilities` and `cpu_simd` into plain Settings › System rows and a copyable driver report.
import type { Capabilities, CpuSimd, Gpu } from '$lib/api/types';
import { sentence } from '$lib/format';

/** `on`: usable now; `off`: supported by hardware but disabled; `none`: unavailable on this server. */
export type CapState = 'on' | 'off' | 'none';

export interface CapRow {
  id: 'f16' | 'tensor_cores' | 'amp' | 'cpu_simd';
  label: string;
  state: CapState;
  word: string;
  note: string;
  fix: Fix | null;
  raw: string | null;
}

/** Actionable CLI command for a capability row. */
export interface Fix {
  say: string;
  shell?: string;
  command: string;
}

const BACKENDS: Record<string, string> = { vulkan: 'Vulkan', dx12: 'DirectX 12', metal: 'Metal' };

/** PowerShell command to start `folo serve` on the Vulkan backend. */
export const VULKAN = "$env:FOLO_GPU_BACKEND='vulkan'; folo serve";
const VULKAN_TC: Fix = { say: 'Restart the server on Vulkan to use them.', shell: 'PowerShell', command: `${VULKAN} --tensor-cores` };
const SERVE_TC: Fix = { say: 'Restart the server with them on:', command: 'folo serve --tensor-cores' };
const DOCTOR: Fix = { say: 'To see why, run:', command: 'folo doctor --tensor-cores' };

function gpuOf(c: Pick<Capabilities, 'device'>, gpus: Gpu[]): Gpu | undefined {
  const m = /^gpu:(\d+)$/.exec(c.device);
  return m ? gpus.find((x) => x.ordinal === Number(m[1])) : undefined;
}

/** Human-readable summary of the server's default device (`"RTX 4080 SUPER · Vulkan"`, CPU name, or device id). */
export function deviceSummary(c: Pick<Capabilities, 'device'>, gpus: Gpu[], cpuName: string): string {
  if (c.device === 'cpu') return cpuName || 'CPU';
  const g = gpuOf(c, gpus);
  return g ? `${g.name} · ${BACKENDS[g.backend] ?? g.backend}` : c.device;
}

function tensorRow(c: Capabilities, dx12: boolean): Pick<CapRow, 'note' | 'fix'> {
  const t = c.tensor_cores;
  if (t.enabled) return { note: 'Convolutions and matrix products run on the tensor cores (f16 in, f32 out).', fix: null };
  const r = (t.reason ?? '').toLowerCase();
  if (c.device === 'cpu') return { note: 'Training and inference run on the CPU, which has none.', fix: null };
  if (r.includes('not requested')) return { note: 'This GPU has them, but the server did not turn them on.', fix: SERVE_TC };
  if (r.includes('self-test')) return { note: 'Their start-up self-test failed, so the standard kernels run.', fix: DOCTOR };
  if (!t.available || r.includes('cooperative matri')) {
    return dx12 || r.includes('dx12')
      ? { note: 'Tensor cores need the Vulkan backend; this server runs DirectX 12.', fix: VULKAN_TC }
      : { note: 'This GPU has no tensor cores FOLO can use, so the standard kernels run.', fix: null };
  }
  return { note: t.reason ? sentence(t.reason) : 'Off on this server.', fix: DOCTOR };
}

function ampRow(c: Capabilities, tensorFix: Fix | null): Pick<CapRow, 'note' | 'fix'> {
  if (c.amp.available) return { note: 'Runs can train in mixed precision (f16 compute, f32 weights): the Mixed precision switch in New run.', fix: null };
  if (c.device === 'cpu') return { note: 'Needs a GPU with tensor cores; this server trains on the CPU, in f32.', fix: null };
  if (!c.tensor_cores.enabled) {
    if (/self-test/i.test(`${c.tensor_cores.reason ?? ''} ${c.amp.reason ?? ''}`))
      return { note: 'Needs the tensor cores, whose self-test failed on this server, so runs train in f32.', fix: DOCTOR };
    return c.tensor_cores.available
      ? { note: 'Needs the tensor cores, which are off on this server.', fix: SERVE_TC }
      : { note: 'Needs tensor cores this server can use, so runs train in f32.', fix: tensorFix };
  }
  return { note: c.amp.reason ? sentence(c.amp.reason) : 'Not available on this server.', fix: null };
}

/** Detected CPU SIMD instruction sets, highest tier first. */
export function simdExtensions(s: CpuSimd): string[] {
  return [
    s.avx512_vnni && 'AVX-512 VNNI',
    s.avx_vnni && 'AVX-VNNI',
    s.avx2 && 'AVX2',
    s.neon && 'NEON',
  ].filter((x): x is string => !!x);
}

/** Formats `/api/system`'s `cpu_simd` as a Settings › System capability row. */
export function cpuSimdRow(s: CpuSimd): CapRow {
  const exts = simdExtensions(s);
  const extSuffix = exts.length ? ` (${exts.join(', ')})` : '';
  const kernel = s.int8_kernel.trim() || 'portable';
  const isPortable = kernel.toLowerCase() === 'portable';
  const note = s.int8_fast
    ? `Hardware VNNI accelerates quantized int8 CPU inference${extSuffix}.`
    : !isPortable
      ? `SIMD accelerates quantized int8 CPU inference without hardware VNNI${extSuffix}.`
      : exts.length
        ? `Quantized int8 CPU inference runs on the portable scalar kernel (detected ISA: ${exts.join(', ')}).`
        : 'Quantized int8 CPU inference runs on the portable scalar kernel (no AVX2, VNNI, or NEON detected).';
  return { id: 'cpu_simd', label: 'CPU int8 SIMD', state: s.int8_fast || !isPortable ? 'on' : 'none', word: kernel, note, fix: null, raw: null };
}

/** Capability rows for Settings › System, deduplicating repeated CLI fix blocks into pointers. */
export function capabilityRows(c: Capabilities, gpus: Gpu[] = [], cpuSimd?: CpuSimd): CapRow[] {
  const t = c.tensor_cores;
  const dx12 = gpuOf(c, gpus)?.backend === 'dx12';
  const tensor = tensorRow(c, dx12);
  const f16 = c.shader_f16
    ? { note: 'f16 models run in half precision on the GPU.', fix: null }
    : c.device === 'cpu'
      ? { note: 'The CPU computes in f32, so f16 inference runs in f32.', fix: null }
      : dx12
        ? { note: 'DirectX 12 computes in f32 only, so f16 inference runs in f32.', fix: { say: 'Restart the server on Vulkan to compute in f16.', shell: 'PowerShell', command: VULKAN } }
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
    if (!by) return (seen.set(r.fix.command, r.label), r);
    return { ...r, note: `${r.note} See the command under ${by}.`, fix: null };
  });
}

/** Plain-text driver report listing raw server reasons per capability row. */
export const driverReport = (rows: CapRow[], device: string, summary: string): string =>
  [`device: ${device} (${summary})`, ...rows.filter((r) => r.raw).map((r) => `${r.label}: ${r.raw}`)].join('\n');
