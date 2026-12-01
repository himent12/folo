import { describe, expect, it } from 'vitest';
import type { CloudOffer, RunCloud, RunStatus } from './api/types';
import { article, beforeTraining, cloudGpu, defaultMaxHours, inHandover, isAlive, limitText, menuOrder, panelPhaseLabel, phaseIndex, phaseLabel, phaseStates, phaseTitle, pickOffer, providerName, transferShare, transferText, validHours, type PhaseRun } from './cloud';

const GiB = 2 ** 30;
const offer = (id: string, gpu: string, vram: number, price: number | null, availability: CloudOffer['availability'] = 'high'): CloudOffer => ({
  id, gpu, gpu_count: 1, vram_bytes: vram * GiB, price_per_hour: price, region: null, detail: 'Secure Cloud', availability,
});
const mkCloud = (phase: string, extra: Partial<RunCloud> = {}): RunCloud => ({
  connection_id: 'cc_1', provider: 'runpod', offer: offer('o', 'RTX 4090', 24, 0.69), instance_id: 'ci_1',
  phase, progress: null, max_hours: 12, deadline: null, cost_usd: null, synced: null, ...extra,
});

describe('cloud phases', () => {
  it('handles unknown phases, handover detection, titles, transfers, and GPU articles', () => {
    expect([phaseLabel('migrating'), phaseIndex('migrating'), beforeTraining('syncing'), beforeTraining('training'), beforeTraining('migrating')]).toEqual([
      'migrating', -1, true, false, false,
    ]);
    const run = (status: RunStatus, phase: string | null) => ({ status, cloud: phase === null ? undefined : ({ phase } as RunCloud) });
    expect([
      inHandover(run('queued', 'provisioning')), inHandover(run('queued', 'syncing')),
      inHandover(run('queued', 'training')), inHandover(run('queued', 'migrating')),
      inHandover(run('queued', null)), inHandover(run('stopped', 'booting')),
    ]).toEqual([true, true, false, false, false, false]);

    expect([
      phaseTitle(mkCloud('provisioning'), 'RunPod'),
      phaseTitle(mkCloud('booting', { instance_id: null }), 'Lab server'),
      phaseTitle(mkCloud('syncing', { progress: { done_bytes: 1.2 * GiB, total_bytes: 4.8 * GiB } }), 'RunPod'),
      phaseTitle(mkCloud('syncing', { progress: { done_bytes: 5, total_bytes: 0 } }), 'RunPod'),
    ]).toEqual(['Provisioning an RTX 4090 at RunPod', 'Connecting to Lab server', 'Uploading data · 25%', 'Uploading data']);

    expect([
      transferText({ done_bytes: 1.2 * GiB, total_bytes: 4.8 * GiB }),
      transferText({ done_bytes: 300 * 2 ** 20, total_bytes: 4.8 * GiB }),
      transferText({ done_bytes: 300 * 2 ** 20, total_bytes: 0 }),
      transferShare({ done_bytes: 1, total_bytes: 4 }),
      transferShare({ done_bytes: 1, total_bytes: 0 }),
      transferShare(null),
    ]).toEqual(['1.2 of 4.8 GiB', '300.0 MiB of 4.8 GiB', '300.0 MiB', 0.25, null, null]);

    expect(['RTX 4090', 'A100 PCIe', 'H100 SXM', 'L40S', 'GeForce GTX', 'Tesla T4'].map(article)).toEqual(['an', 'an', 'an', 'an', 'a', 'a']);
  });
});

describe('the Cloud panel’s phases', () => {
  const run = (status: RunStatus, error_code?: string): PhaseRun => ({ status, error_code });
  const marks = (list: { phase: string; state: string }[]) => list.map((p) => `${p.state} ${p.phase}`);
  const ended = (phase: string) => mkCloud('released', { ended_in: phase as RunCloud['phase'] });

  it('marks live, released/ended_in, remote, and unconfirmed termination phase states', () => {
    expect(marks(phaseStates(mkCloud('syncing'), run('queued'), true))).toEqual([
      'done provisioning', 'done booting', 'now syncing', 'next training', 'next collecting', 'next releasing', 'next released',
    ]);
    expect(marks(phaseStates(ended('syncing'), run('failed'), true))).toEqual([
      'done provisioning', 'done booting', 'failed syncing', 'skipped training', 'skipped collecting', 'done releasing', 'done released',
    ]);
    expect(marks(phaseStates(ended('provisioning'), run('failed'), true)).slice(0, 2)).toEqual(['failed provisioning', 'skipped booting']);

    const nonDone = (phase: string, r: PhaseRun) => marks(phaseStates(ended(phase), r, true)).filter((m) => !m.startsWith('done'));
    expect(nonDone('training', run('failed'))).toEqual(['failed training', 'skipped collecting']);
    expect(nonDone('collecting', run('failed', 'oom'))).toEqual(['failed training']);
    expect(nonDone('collecting', run('failed', 'cloud_sync_failed'))).toEqual(['failed collecting']);
    expect(nonDone('collecting', run('failed', 'cloud_instance_lost'))).toEqual(['failed collecting']);
    expect(nonDone('booting', run('stopped'))).toEqual(['skipped booting', 'skipped syncing', 'skipped training', 'skipped collecting']);
    expect(nonDone('training', run('stopped'))).toEqual(['skipped collecting']);
    expect(phaseStates(ended('collecting'), run('completed'), true).every((p) => p.state === 'done')).toBe(true);
    expect(phaseStates(mkCloud('released'), run('failed'), true).every((p) => p.state === 'done')).toBe(true);

    const remote = mkCloud('released', { provider: 'remote', instance_id: null, ended_in: 'booting' });
    expect(marks(phaseStates(remote, run('failed'), false))).toEqual(['failed booting', 'skipped syncing', 'skipped training', 'skipped collecting', 'done released']);
    expect(['booting', 'released', 'syncing'].map((p) => panelPhaseLabel(p as never, false))).toEqual(['Connecting', 'Done', 'Uploading data']);
    expect(panelPhaseLabel('booting', true)).toBe('Booting');
    expect(marks(phaseStates(ended('collecting'), run('completed'), true, true)).slice(-2)).toEqual(['now releasing', 'next released']);
  });
});

describe('names, offers, limits, and liveness', () => {
  const offers = [
    offer('a4000', 'RTX A4000', 16, 0.17),
    offer('3090', 'RTX 3090', 24, 0.22, 'low'),
    offer('4090', 'RTX 4090', 24, 0.69),
    offer('a100', 'A100 PCIe', 80, 1.64, 'none'),
    offer('h100', 'H100 SXM', 80, 2.99),
  ];

  it('names cloud GPUs and providers and validates hours', () => {
    const c = { offer: offer('o', 'NVIDIA GeForce RTX 4080 SUPER', 16, null) } as RunCloud;
    expect([
      cloudGpu({ device: 'NVIDIA GeForce RTX 4080 SUPER at Remote FOLO server', cloud: c }),
      cloudGpu({ device: '', cloud: c }),
      cloudGpu({ device: 'NVIDIA GeForce RTX 4080 SUPER (vulkan)', cloud: c }),
    ]).toEqual(['RTX 4080 SUPER', 'RTX 4080 SUPER', 'RTX 4080 SUPER']);
    expect([
      providerName('remote', undefined), providerName('runpod', undefined), providerName('lab', undefined),
      providerName('remote', [{ id: 'remote', name: 'Your server' } as never]),
    ]).toEqual(['Remote FOLO server', 'RunPod', 'lab', 'Your server']);
    expect([null, 0, -3, 0.01, 0.25, 72, 720, 1000].map(validHours)).toEqual([false, false, false, false, true, true, true, false]);
  });

  it('preselects and orders offers, computes default time limits, and checks instance liveness', () => {
    expect([
      pickOffer(offers, null), pickOffer(offers, 6 * GiB), pickOffer(offers, 20 * GiB),
      pickOffer(offers, 40 * GiB), pickOffer(offers.slice(0, 3), 100 * GiB),
      pickOffer([offers[3]!], null), pickOffer([offers[2]!, offer('own', 'RTX 3090', 24, null)], 8 * GiB),
    ]).toEqual(['a4000', 'a4000', '3090', 'h100', '3090', null, 'own']);

    const catalogue = [offer('a2000', 'RTX A2000', 6, 0.12, 'none'), ...offers];
    expect(menuOrder(catalogue).map((o) => o.id)).toEqual(['a4000', '3090', '4090', 'h100', 'a2000', 'a100']);
    expect(menuOrder(offers.slice(0, 3))).toEqual(offers.slice(0, 3));
    expect(menuOrder([])).toEqual([]);

    expect([defaultMaxHours(null), defaultMaxHours(10 * 60), defaultMaxHours(3600), defaultMaxHours(5 * 3600), defaultMaxHours(1000 * 3600)]).toEqual([12, 1, 2, 8, 720]);
    expect([limitText(0.69, 12), limitText(null, 12)]).toEqual(['$8.28 at 12 h', '12 h']);
    expect(['launching', 'starting', 'running', 'terminating'].every((s) => isAlive(s as never))).toBe(true);
    expect(isAlive('terminated') || isAlive('lost')).toBe(false);
  });
});
