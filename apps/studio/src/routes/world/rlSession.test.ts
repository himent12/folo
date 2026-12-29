import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import type { WorldRlExperiment } from '$lib/api/types';
import recorded from '../../../../../design/rl-example.json';
import { DEFAULT_RL, RlSession, sessionFor, validSeed } from './rlSession';

const run = (phase: WorldRlExperiment['phase']): WorldRlExperiment =>
  ({ id: 'trial-1', config: DEFAULT_RL, phase, progress: 0.4, world_losses: [], curve: [], report: null, error: null });
const api = () => ({
  startWorldRl: vi.fn(async (_config: WorldRlExperiment['config'], _id: string) => run('collecting')),
  worldRl: vi.fn(async (_id: string) => run('actor_training')),
  cancelWorldRl: vi.fn(async () => run('cancelling')),
});
function resumeSession() {
  vi.useFakeTimers();
  const client = api(), session = new RlSession(client);
  session.resume();
  return { client, session };
}

afterEach(() => vi.useRealTimers());

describe('RL Lab session', () => {
  it('allows the complete u32 range and refuses empty, fractional and oversized seeds', () => {
    expect(['0', '42', '4294967295', '', ' 1', '-1', '1.5', '1e6', '4294967296'].map(validSeed))
      .toEqual([true, true, true, false, false, false, false, false, false]);
  });

  it('keeps requests independent across connections and resumes just one read after a tab switch', async () => {
    vi.useFakeTimers();
    const client = api(), s = sessionFor(client, 1);
    s.resume(); s.environment.set('breakout'); s.seed.set('4294967295'); s.iterations.set(16);
    const config = { environment: 'breakout' as const, seed: 4294967295, iterations: 16 };
    client.startWorldRl.mockResolvedValueOnce({ ...run('collecting'), config });
    client.worldRl.mockResolvedValueOnce({ ...run('actor_training'), config });
    await Promise.all([s.start(), s.start()]);
    expect(client.startWorldRl).toHaveBeenCalledTimes(1);
    expect(client.startWorldRl).toHaveBeenCalledWith(config, expect.stringMatching(/^[0-9a-f]{32}$/));
    s.pause(); await vi.advanceTimersByTimeAsync(5000);
    expect([client.worldRl.mock.calls.length, sessionFor(client, 1) === s]).toEqual([0, true]);
    s.resume(); await vi.advanceTimersByTimeAsync(0);
    expect(client.worldRl).toHaveBeenCalledTimes(1);
    s.pause();
    expect([sessionFor(client, 2).data.get(), sessionFor(api(), 1).data.get()]).toEqual([null, null]);
  });

  it('ignores a late poll after cancellation and stops polling at the terminal snapshot', async () => {
    const { client, session: s } = resumeSession();
    let resolve!: (value: WorldRlExperiment) => void;
    client.worldRl.mockImplementationOnce(() => new Promise((done) => { resolve = done; }));
    await s.start(); await vi.advanceTimersByTimeAsync(500); await s.cancel();
    resolve(run('actor_training')); await vi.advanceTimersByTimeAsync(0);
    expect(s.data.get()?.phase).toBe('cancelling');
    client.worldRl.mockResolvedValueOnce(run('cancelled'));
    await vi.advanceTimersByTimeAsync(5000);
    expect([s.running, client.worldRl.mock.calls.length]).toEqual([false, 2]);
    expect(client.cancelWorldRl).toHaveBeenCalledExactlyOnceWith('trial-1');
    s.pause();
  });

  it('rejects incomplete reports and non-finite metrics without replacing the last usable snapshot', async () => {
    const { client, session: s } = resumeSession();
    await s.start();
    const earlyDone = Object.assign(structuredClone(recorded) as WorldRlExperiment, { id: 'trial-1', config: DEFAULT_RL });
    earlyDone.report!.replay[0]!.done = true;
    const short = structuredClone(earlyDone), broken = structuredClone(earlyDone);
    short.report!.replay = short.report!.replay.slice(1, -1);
    broken.report!.replay = [{ ...broken.report!.replay[0]!, png_base64: broken.report!.replay[0]!.png_base64.slice(0, 44) }];
    for (const invalid of [run('completed'), earlyDone, short, broken, { ...run('actor_training'), error: 'stale failure' },
      { ...run('actor_training'), world_losses: [NaN] }, { ...run('evaluating'), progress: 2 }]) {
      client.worldRl.mockResolvedValueOnce(invalid);
      await s.refresh();
      expect([s.error.get(), s.data.get()?.phase]).toEqual([expect.stringContaining('invalid RL Lab experiment'), 'collecting']);
    }
    await s.refresh();
    expect([s.data.get()?.phase, s.error.get()]).toEqual(['actor_training', null]);
    s.pause();
  });

  it('refuses an unrelated result even when its id matches the selected run', async () => {
    const { client, session } = resumeSession();
    const unexpected = { ...run('actor_training'), config: { ...DEFAULT_RL, seed: 43 } };
    client.startWorldRl.mockResolvedValueOnce(unexpected);
    await session.start();
    expect([session.error.get(), session.data.get()]).toEqual([expect.stringContaining('different experiment settings'), null]);
    await session.start();
    client.worldRl.mockResolvedValueOnce(unexpected);
    await session.refresh();
    expect([session.error.get(), session.data.get()?.phase]).toEqual([expect.stringContaining('different experiment settings'), 'collecting']);
    session.pause();
  });

  it('recovers an accepted start by ID after a lost reply and never repeats the POST', async () => {
    const { client, session: s } = resumeSession();
    const offline = new ApiError(0, 'network', 'Disconnected');
    client.startWorldRl.mockRejectedValueOnce(offline);
    client.worldRl.mockRejectedValueOnce(offline).mockImplementation(async (id) => ({ ...run('evaluating'), id }));
    await s.start();
    const id = client.startWorldRl.mock.calls[0]![1];
    expect([id, s.recovery.peek()?.id]).toEqual([expect.stringMatching(/^[a-f0-9]{32}$/), id]);
    await s.start(); s.pause(); s.resume(); await vi.advanceTimersByTimeAsync(0);
    expect([client.startWorldRl.mock.calls.length, client.worldRl.mock.calls.map(([x]) => x), s.data.peek()?.id, s.recovery.peek(), s.error.peek()])
      .toEqual([1, [id, id], id, null, null]);
    s.pause();
  });

  it('resumes reads after an outage without duplicating a start or a lost stop', async () => {
    const { client, session: s } = resumeSession();
    const offline = new ApiError(0, 'network', 'Disconnected');
    await s.start();
    client.worldRl.mockRejectedValueOnce(offline);
    await vi.advanceTimersByTimeAsync(500);
    expect(s.error.get()).toContain('Retrying automatically');
    s.pause(); await vi.advanceTimersByTimeAsync(10000);
    expect(client.worldRl).toHaveBeenCalledTimes(1);
    s.resume(); await vi.advanceTimersByTimeAsync(0);
    expect([s.data.get()?.phase, s.error.get()]).toEqual(['actor_training', null]);
    client.cancelWorldRl.mockRejectedValueOnce(offline);
    await s.cancel();
    client.worldRl.mockResolvedValueOnce(run('cancelled'));
    await vi.advanceTimersByTimeAsync(3500);
    expect([s.data.get()?.phase, s.error.get(), client.cancelWorldRl.mock.calls.length, client.startWorldRl.mock.calls.length, client.worldRl.mock.calls.length])
      .toEqual(['cancelled', null, 1, 1, 3]);
    s.pause();
  });

  it('retains input on rejection, retries a lost read and clears an expired run', async () => {
    const { client, session: s } = resumeSession();
    s.seed.set('91');
    client.startWorldRl.mockRejectedValueOnce(new ApiError(409, 'world_rl_busy', 'busy'));
    await s.start();
    expect([s.error.get(), s.seed.get()]).toEqual([expect.stringContaining('Another experiment'), '91']);
    client.startWorldRl.mockResolvedValueOnce({ ...run('collecting'), config: { ...DEFAULT_RL, seed: 91 } });
    await s.start();
    client.worldRl.mockRejectedValueOnce(new Error('Lost connection'));
    await vi.advanceTimersByTimeAsync(2000);
    expect([s.error.get(), s.running, client.worldRl.mock.calls.length]).toEqual(['Lost connection', true, 1]);
    client.worldRl.mockRejectedValueOnce(new ApiError(404, 'world_rl_not_found', 'Expired'));
    await s.refresh();
    expect([s.running, s.error.get(), s.data.get()]).toEqual([false, 'Expired', null]);
    s.pause();
  });
});
