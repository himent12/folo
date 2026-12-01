import { describe, expect, it } from 'vitest';
import type { Capabilities, CpuSimd, Gpu } from '$lib/api/types';
import { capabilityRows, deviceSummary } from './capabilities';

const gpu: Gpu = { ordinal: 0, name: 'NVIDIA GeForce RTX 4080 SUPER', backend: 'vulkan', memory_bytes: 0, util: null };
const on: Capabilities = {
  device: 'gpu:0',
  shader_f16: true,
  tensor_cores: { available: true, enabled: true, reason: null },
  amp: { available: true, reason: null },
};
const offReason = 'off (not requested: FOLO_GPU_TENSOR_CORES=1 or --tensor-cores)';
const simd = (over: Partial<CpuSimd> = {}): CpuSimd => ({ avx2: false, avx_vnni: false, avx512_vnni: false, neon: false, int8_fast: false, int8_kernel: 'portable', ...over });

describe('capabilityRows', () => {
  it('everything on: three marks, no server reasons', () => {
    const rows = capabilityRows(on);
    expect(rows.map((r) => [r.id, r.state, r.word])).toEqual([['f16', 'on', 'Available'], ['tensor_cores', 'on', 'On'], ['amp', 'on', 'Available']]);
    expect(rows.every((r) => r.raw === null && r.fix === null)).toBe(true);
  });

  it('tensor cores available but not requested: one sentence, the command that turns them on, and why amp is out', () => {
    const [, tc, amp] = capabilityRows({
      ...on,
      tensor_cores: { available: true, enabled: false, reason: offReason },
      amp: { available: false, reason: `mixed-precision training (amp) needs ...: gpu:0 has tensor cores ${offReason}` },
    });
    expect(tc).toMatchObject({ state: 'off', word: 'Off', raw: offReason, fix: { say: 'Restart the server with them on:', command: 'folo serve --tensor-cores' } });
    expect(amp).toMatchObject({ state: 'none', word: 'Not available', fix: null });
    expect(amp!.note).toContain('See the command under Tensor cores.');
    expect(amp!.raw).toContain('mixed-precision');
  });

  it('no cooperative matrices: plain words, Vulkan fix only for DirectX 12, and fallback reasons', () => {
    const none = capabilityRows({ ...on, tensor_cores: { available: false, enabled: false, reason: 'off: RTX (Dx12) has no cooperative matrices in wgpu' }, amp: { available: false, reason: 'x' } });
    expect(none[1]).toMatchObject({ state: 'none', word: 'Not available', fix: { say: 'Restart the server on Vulkan to use them.', shell: 'PowerShell', command: "$env:FOLO_GPU_BACKEND='vulkan'; folo serve --tensor-cores" } });
    expect([none[2]!.note.includes('See the command under Tensor cores.'), none[2]!.fix]).toEqual([true, null]);

    const metal = capabilityRows({ ...on, tensor_cores: { available: false, enabled: false, reason: 'off: no cooperative matrices' }, amp: { available: false, reason: 'x' } }, [{ ...gpu, backend: 'metal' }]);
    expect([metal[1]!.fix, metal[2]!.fix, metal[2]!.note.includes('See the command')]).toEqual([null, null, false]);

    const dx = capabilityRows({ ...on, shader_f16: false }, [{ ...gpu, backend: 'dx12' }]);
    expect(dx[0]!.fix).toEqual({ say: 'Restart the server on Vulkan to compute in f16.', shell: 'PowerShell', command: "$env:FOLO_GPU_BACKEND='vulkan'; folo serve" });
    expect(capabilityRows({ ...on, tensor_cores: { available: true, enabled: false, reason: 'off: something new' } })[1]!.note).toBe('Off: something new.');
  });

  it('handles CPU servers, failed self-tests, deviceSummary, and CPU int8 SIMD tiers', () => {
    const cpuRows = capabilityRows({ device: 'cpu', shader_f16: false, tensor_cores: { available: false, enabled: false, reason: 'off: no GPU' }, amp: { available: false, reason: 'needs a GPU' } });
    expect(cpuRows[0]).toMatchObject({ state: 'none', fix: null });
    expect([cpuRows[1]!.note, cpuRows[2]!.note]).toEqual([expect.stringMatching(/CPU/), expect.stringMatching(/trains on the CPU/)]);

    expect([deviceSummary(on, [gpu], 'Ryzen'), deviceSummary({ device: 'cpu' }, [gpu], 'AMD Ryzen 9'), deviceSummary({ device: 'gpu:3' }, [gpu], '')]).toEqual([
      'NVIDIA GeForce RTX 4080 SUPER · Vulkan', 'AMD Ryzen 9', 'gpu:3',
    ]);

    const reason = 'off: the tensor-core self-test failed (results differ from the standard kernels)';
    const st = capabilityRows({ ...on, tensor_cores: { available: true, enabled: false, reason }, amp: { available: false, reason: `mixed-precision training (amp) needs a GPU with tensor cores: gpu:0 has tensor cores ${reason}` } });
    expect(st[1]!.fix).toEqual({ say: 'To see why, run:', command: 'folo doctor --tensor-cores' });
    expect(st[2]!.fix).toBeNull();
    expect(st[2]!.note).toContain('self-test failed');
    expect(st[2]!.note).toContain('See the command under Tensor cores.');

    const cases: [Partial<CpuSimd>, 'on' | 'none', string, string, boolean][] = [
      [{ avx2: true, avx_vnni: true, avx512_vnni: true, int8_fast: true, int8_kernel: 'AVX-512 VNNI (512-bit)' }, 'on', 'AVX-512 VNNI (512-bit)', 'AVX-512 VNNI, AVX-VNNI, AVX2', false],
      [{ avx2: true, int8_kernel: 'AVX2' }, 'on', 'AVX2', 'without hardware VNNI (AVX2)', false],
      [{}, 'none', 'portable', 'portable scalar kernel', false],
      [{ avx2: true }, 'none', 'portable', 'portable scalar kernel (detected ISA: AVX2)', true],
      [{ neon: true }, 'none', 'portable', 'portable scalar kernel (detected ISA: NEON)', true],
    ];
    for (const [over, state, word, noteSub, forbidSimd] of cases) {
      const row = capabilityRows(on, [gpu], simd(over))[3]!;
      expect(row).toMatchObject({ id: 'cpu_simd', label: 'CPU int8 SIMD', state, word });
      expect(row.note).toContain(noteSub);
      if (forbidSimd) expect(row.note).not.toMatch(/SIMD accelerates/i);
    }
  });
});
