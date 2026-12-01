// System: health, host hardware, GPU pool, SIMD tiers, and capabilities (docs/API.md, System).

/** `GET /api/health` payload. */
export interface Health { status: 'ok'; version: string; api: string; mock: boolean; features?: string[]; }
/** GPU graphics API backend. */
export type GpuBackend = 'vulkan' | 'dx12' | 'metal';
/** Host GPU adapter summary. */
export interface Gpu { ordinal: number; name: string; backend: GpuBackend; memory_bytes: number; util: number | null; }
/** Host CPU SIMD ISA flags and active int8 micro-kernel tier. */
export interface CpuSimd { avx2: boolean; avx_vnni: boolean; avx512_vnni: boolean; neon: boolean; int8_fast: boolean; int8_kernel: string; }
/** GPU buffer pool memory telemetry. */
export interface GpuPool { device: string; live_bytes: number; cached_bytes: number; peak_live_bytes: number; }
/** Device capabilities (`reason` is null when usable). */
export interface Capabilities { device: string; shader_f16: boolean; tensor_cores: { available: boolean; enabled: boolean; reason: string | null }; amp: { available: boolean; reason: string | null }; }
/** `GET /api/system` payload. */
export interface SystemInfo { cpu: { name: string; threads: number; util: number }; memory: { used_bytes: number; total_bytes: number }; gpus: Gpu[]; data_dir?: string; features?: string[]; capabilities?: Capabilities; gpu_pool?: GpuPool; cpu_simd?: CpuSimd; }
