import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import type { WorldRlExperiment } from '$lib/api/types';
import recorded from '../../../../../design/rl-example.json';
import { DEFAULT_RL, RlSession, sessionFor, validSeed } from './rlSession';

const run = (phase: WorldRlExperiment['phase']): WorldRlExperiment =>
  ({ id: 'trial-1', config: DEFAULT_RL, phase, progress: 0.4, world_losses: [], curve: [], report: null, error: null });
const api = () => ({
  startWorldRl: vi.fn(async (_c: WorldRlExperiment['config'], _id: string) => run('collecting')),
  worldRl: vi.fn(async (_id: string) => run('actor_training')),
  cancelWorldRl: vi.fn(async () => run('cancelling')),
});
function resumeSession() { vi.useFakeTimers(); const client = api(), session = new RlSession(client); session.resume(); return { client, session }; }

afterEach(() => vi.useRealTimers());

describe('RL Lab session', () => {
  it('validates u32 seeds, isolates sessions across connections/epochs, and guards cancellation/terminal polling', async () => {
    expect(['0', '42', '4294967295', '', ' 1', '-1', '1.5', '1e6', '4294967296'].map(validSeed)).toEqual([true, true, true, false, false, false, false, false, false]);
    vi.useFakeTimers();
    const client = api(), s = sessionFor(client, 1);
    s.resume(); s.environment.set('breakout'); s.seed.set('4294967295'); s.iterations.set(16);
    const config = { environment: 'breakout' as const, seed: 4294967295, iterations: 16 };
    client.startWorldRl.mockResolvedValueOnce({ ...run('collecting'), config });
    client.worldRl.mockResolvedValueOnce({ ...run('actor_training'), config });
    await Promise.all([s.start(), s.start()]);
    expect([client.startWorldRl.mock.calls.length, client.startWorldRl.mock.calls[0]?.[1]]).toEqual([1, expect.stringMatching(/^[0-9a-f]{32}$/)]);
    s.pause(); await vi.advanceTimersByTimeAsync(5000);
    expect([client.worldRl.mock.calls.length, sessionFor(client, 1) === s, sessionFor(client, 2).data.get(), sessionFor(api(), 1).data.get()]).toEqual([0, true, null, null]);
    s.resume(); await vi.advanceTimersByTimeAsync(0); expect(client.worldRl).toHaveBeenCalledTimes(1); s.pause();

    const { client: c2, session: s2 } = resumeSession();
    let resolve!: (v: WorldRlExperiment) => void;
    c2.worldRl.mockImplementationOnce(() => new Promise((done) => { resolve = done; }));
    await s2.start(); await vi.advanceTimersByTimeAsync(500); await s2.cancel();
    resolve(run('actor_training')); await vi.advanceTimersByTimeAsync(0);
    expect(s2.data.get()?.phase).toBe('cancelling');
    c2.worldRl.mockResolvedValueOnce(run('cancelled'));
    await vi.advanceTimersByTimeAsync(5000);
    expect([s2.running, c2.worldRl.mock.calls.length, c2.cancelWorldRl.mock.calls.length]).toEqual([false, 2, 1]);
    s2.pause();
  });

  it('rejects invalid/mismatched snapshots and recovers lost starts, outages, busy rejections, and 404 expiry', async () => {
    const { client, session: s } = resumeSession();
    await s.start();
    const earlyDone = Object.assign(structuredClone(recorded) as WorldRlExperiment, { id: 'trial-1', config: DEFAULT_RL });
    earlyDone.report!.replay[0]!.done = true;
    const short = structuredClone(earlyDone), broken = structuredClone(earlyDone);
    short.report!.replay = short.report!.replay.slice(1, -1);
    broken.report!.replay = [{ ...broken.report!.replay[0]!, png_base64: broken.report!.replay[0]!.png_base64.slice(0, 44) }];
    for (const invalid of [run('completed'), earlyDone, short, broken, { ...run('actor_training'), error: 'stale' }, { ...run('actor_training'), world_losses: [NaN] }, { ...run('evaluating'), progress: 2 }]) {
      client.worldRl.mockResolvedValueOnce(invalid); await s.refresh();
      expect([s.error.get(), s.data.get()?.phase]).toEqual([expect.stringContaining('invalid RL Lab experiment'), 'collecting']);
    }
    const unexpected = { ...run('actor_training'), config: { ...DEFAULT_RL, seed: 43 } };
    client.worldRl.mockResolvedValueOnce(unexpected); await s.refresh();
    expect([s.error.get(), s.data.get()?.phase]).toEqual([expect.stringContaining('different experiment settings'), 'collecting']);
    s.pause();

    const { client: c2, session: s2 } = resumeSession(), offline = new ApiError(0, 'network', 'Disconnected');
    c2.startWorldRl.mockRejectedValueOnce(offline);
    c2.worldRl.mockRejectedValueOnce(offline).mockImplementation(async (id) => ({ ...run('evaluating'), id }));
    await s2.start();
    const id = c2.startWorldRl.mock.calls[0]![1];
    await s2.start(); s2.pause(); s2.resume(); await vi.advanceTimersByTimeAsync(0);
    expect([c2.startWorldRl.mock.calls.length, c2.worldRl.mock.calls.map(([x]) => x), s2.data.peek()?.id, s2.recovery.peek(), s2.error.peek()]).toEqual([1, [id, id], id, null, null]);
    c2.worldRl.mockRejectedValueOnce(offline); await vi.advanceTimersByTimeAsync(500);
    expect(s2.error.get()).toContain('Retrying automatically');
    c2.cancelWorldRl.mockRejectedValueOnce(offline); await s2.cancel();
    c2.worldRl.mockResolvedValueOnce({ ...run('cancelled'), id }); await vi.advanceTimersByTimeAsync(3500);
    expect([s2.data.get()?.phase, c2.cancelWorldRl.mock.calls.length]).toEqual(['cancelled', 1]);
    s2.pause();

    const { client: c3, session: s3 } = resumeSession();
    s3.seed.set('91'); c3.startWorldRl.mockRejectedValueOnce(new ApiError(409, 'world_rl_busy', 'busy'));
    await s3.start(); expect([s3.error.get(), s3.seed.get()]).toEqual([expect.stringContaining('Another experiment'), '91']);
    c3.startWorldRl.mockResolvedValueOnce({ ...run('collecting'), config: { ...DEFAULT_RL, seed: 91 } }); await s3.start();
    c3.worldRl.mockRejectedValueOnce(new ApiError(404, 'world_rl_not_found', 'Expired')); await s3.refresh();
    expect([s3.running, s3.error.get(), s3.data.get()]).toEqual([false, 'Expired', null]);
    s3.pause();
  });
});
