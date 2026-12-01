import { describe, expect, it } from 'vitest';
import { MockApi } from '$lib/api/mock';
import type { RunEstimate } from '$lib/api/types';
import { basisLine, loadThroughput, measuredHere, measuredLatency, measuredRows, measuredTraining, timeRange } from './throughput';

describe('throughput', () => {
  it('formats time ranges in minutes, hours, mixed units, collapsed estimates, and sub-minute bounds', () => {
    expect([
      timeRange(18.4 * 60, 23.2 * 60), timeRange(4300, 5800), timeRange(50 * 60, 4300),
      timeRange(4300, 4310), timeRange(10, 50), timeRange(10, 70),
    ]).toEqual(['18–24 min', '1.2–1.6 h', '50 min – 1.2 h', '~1.2 h', 'under 1 min', '1–2 min']);
  });

  it('reads throughput tables only when supported and distinguishes rows measured on this adapter', async () => {
    expect(await loadThroughput(new MockApi('no-throughput', 0))).toBeNull();
    expect(await loadThroughput(new MockApi('error', 0))).toBeNull();
    const t = (await loadThroughput(new MockApi('normal', 0)))!;
    const m = measuredRows(t);
    expect(m.training.length).toBeGreaterThan(0);
    const other = m.inference.find((r) => r.measured_on !== t.device_name)!;
    expect([measuredHere(t, other), measuredLatency(t, 'folo-s'), measuredLatency(t, 'folo-n')?.latency_ms, measuredTraining(t, 'folo-n')?.imgs_per_s]).toEqual([
      false, undefined, 5.9, 212.4,
    ]);
    expect(t.training.some((r) => r.source === 'reference' && measuredHere(t, r))).toBe(false);
  });

  it('formats basisLine for measured, scaled, and reference estimates', () => {
    const est = (o: Partial<RunEstimate['basis']>, e: Partial<RunEstimate> = {}) =>
      ({
        device: 'gpu:0', device_name: 'NVIDIA GeForce RTX 4080 SUPER', confidence: 'high',
        basis: { source: 'measured', arch: 'folo-n', imgsz: 640, batch: 16, amp: false, measured_on: 'NVIDIA GeForce RTX 4080 SUPER', samples: 99, updated: null, exact: true, note: '', ...o },
        ...e,
      }) as RunEstimate;
    expect([
      basisLine(est({})),
      basisLine(est({ samples: 1 }, { device: 'cpu' })),
      basisLine(est({ exact: false, arch: 'folo-s' })),
      basisLine(est({ exact: false, arch: 'folo-s' }, { confidence: 'low' })),
      basisLine(est({ source: 'reference' })),
      basisLine(est({ source: 'reference', measured_on: 'Intel Core i7-14700KF' }, { device: 'cpu', device_name: 'AMD Ryzen 9' })),
    ]).toEqual([
      'Measured on this GPU · 99 samples',
      'Measured on this CPU · 1 sample',
      'Scaled from folo-s at 640 px on this GPU',
      'Wide range: scaled from folo-s at 640 px',
      'Reference benchmarks · not run here yet',
      'Wide range: not run on this CPU yet',
    ]);
  });
});
