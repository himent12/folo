import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import type { WorldRlExperiment } from '$lib/api/types';
import recorded from '../../../../design/rl-example.json';
import { DEFAULT_RL, RlSession, sessionFor, validSeed } from './rlSession';

function run(phase: WorldRlExperiment['phase']): WorldRlExperiment {
  return { id: 'trial-1', config: DEFAULT_RL, phase, progress: 0.4, world_losses: [], curve: [], report: null, error: null };
}

const api = () => ({
  startWorldRl: vi.fn(async (_config: WorldRlExperiment['config'], _id: string) => run('collecting')),
  worldRl: vi.fn(async (_id: string) => run('actor_training')),
  cancelWorldRl: vi.fn(async () => run('cancelling')),
});

afterEach(() => vi.useRealTimers());

describe('RL Lab session', () => {
  it('allows the complete u32 range and refuses empty, fractional and oversized seeds', () => {
    expect(['0', '42', '4294967295', '', ' 1', '-1', '1.5', '1e6', '4294967296'].map(validSeed))
      .toEqual([true, true, true, false, false, false, false, false, false]);
  });

  it('keeps requests independent across connections and resumes just one read after a tab switch', async () => {
    vi.useFakeTimers();
    const client = api(), s = sessionFor(client, 1);
    s.resume();
    s.environment.set('breakout');
    s.seed.set('4294967295');
    s.iterations.set(16);
    const config = { environment: 'breakout' as const, seed: 4294967295, iterations: 16 };
    client.startWorldRl.mockResolvedValueOnce({ ...run('collecting'), config });
    client.worldRl.mockResolvedValueOnce({ ...run('actor_training'), config });
    await Promise.all([s.start(), s.start()]);
    expect(client.startWorldRl).toHaveBeenCalledTimes(1);
    expect(client.startWorldRl).toHaveBeenCalledWith({ environment: 'breakout', seed: 4294967295, iterations: 16 }, expect.stringMatching(/^[0-9a-f]{32}$/));
    s.pause();
    await vi.advanceTimersByTimeAsync(5000);
    expect(client.worldRl).not.toHaveBeenCalled();
    expect(sessionFor(client, 1)).toBe(s);
    s.resume();
    await vi.advanceTimersByTimeAsync(0);
    expect(client.worldRl).toHaveBeenCalledTimes(1);
    s.pause();
    expect(sessionFor(client, 2).data.get()).toBeNull();
    expect(sessionFor(api(), 1).data.get()).toBeNull();
  });

  it('ignores a late poll after cancellation and stops polling at the terminal snapshot', async () => {
    vi.useFakeTimers();
    const client = api(), s = new RlSession(client);
    let resolve!: (value: WorldRlExperiment) => void;
    client.worldRl.mockImplementationOnce(() => new Promise((done) => { resolve = done; }));
    s.resume();
    await s.start();
    await vi.advanceTimersByTimeAsync(500);
    await s.cancel();
    resolve(run('actor_training'));
    await vi.advanceTimersByTimeAsync(0);
    expect(s.data.get()?.phase).toBe('cancelling');
    client.worldRl.mockResolvedValueOnce(run('cancelled'));
    await vi.advanceTimersByTimeAsync(5000);
    expect(s.running).toBe(false);
    expect(client.worldRl).toHaveBeenCalledTimes(2);
    expect(client.cancelWorldRl).toHaveBeenCalledExactlyOnceWith('trial-1');
    s.pause();
  });

  it('rejects incomplete reports and non-finite metrics without replacing the last usable snapshot', async () => {
    vi.useFakeTimers();
    const client = api(), s = new RlSession(client);
    s.resume();
    await s.start();
    const earlyDone = structuredClone(recorded) as WorldRlExperiment;
    earlyDone.id = 'trial-1';
    earlyDone.config = DEFAULT_RL;
    earlyDone.report!.replay[0]!.done = true;
    const short = structuredClone(earlyDone);
    short.report!.replay = short.report!.replay.slice(1, -1);
    const broken = structuredClone(earlyDone);
    const end = broken.report!.replay[0]!;
    end.png_base64 = end.png_base64.slice(0, 44);
    broken.report!.replay = [end];
    for (const invalid of [
      run('completed'), earlyDone, short, broken, { ...run('actor_training'), error: 'stale failure' },
      { ...run('actor_training'), world_losses: [NaN] }, { ...run('evaluating'), progress: 2 },
    ]) {
      client.worldRl.mockResolvedValueOnce(invalid);
      await s.refresh();
      expect(s.error.get()).toContain('invalid RL Lab experiment');
      expect(s.data.get()?.phase).toBe('collecting');
    }
    await s.refresh();
    expect(s.data.get()?.phase).toBe('actor_training');
    expect(s.error.get()).toBeNull();
    s.pause();
  });

  it('refuses an unrelated result even when its id matches the selected run', async () => {
    vi.useFakeTimers();
    const client = api(), session = new RlSession(client);
    session.resume();
    const unexpected = { ...run('actor_training'), config: { ...DEFAULT_RL, seed: 43 } };
    client.startWorldRl.mockResolvedValueOnce(unexpected);
    await session.start();
    expect(session.error.get()).toContain('different experiment settings');
    expect(session.data.get()).toBeNull();
    await session.start();
    client.worldRl.mockResolvedValueOnce(unexpected);
    await session.refresh();
    expect(session.error.get()).toContain('different experiment settings');
    expect(session.data.get()?.phase).toBe('collecting');
    session.pause();
  });

  it('recovers an accepted start by ID after a lost reply and never repeats the POST', async () => {
    vi.useFakeTimers();
    const client = api(), s = new RlSession(client);
    const offline = new ApiError(0, 'network', 'Disconnected');
    client.startWorldRl.mockRejectedValueOnce(offline);
    client.worldRl.mockRejectedValueOnce(offline).mockImplementation(async (id) => ({ ...run('evaluating'), id }));
    s.resume();
    await s.start();
    const id = client.startWorldRl.mock.calls[0]![1];
    expect(id).toMatch(/^[a-f0-9]{32}$/);
    expect(s.recovery.peek()?.id).toBe(id);
    await s.start();
    s.pause();
    s.resume();
    await vi.advanceTimersByTimeAsync(0);
    expect(client.startWorldRl).toHaveBeenCalledTimes(1);
    expect(client.worldRl.mock.calls.map(([x]) => x)).toEqual([id, id]);
    expect(s.data.peek()?.id).toBe(id);
    expect(s.recovery.peek()).toBeNull();
    expect(s.error.peek()).toBeNull();
    s.pause();
  });

  it('resumes reads after an outage without duplicating a start or a lost stop', async () => {
    vi.useFakeTimers();
    const client = api(), s = new RlSession(client);
    const offline = new ApiError(0, 'network', 'Disconnected');
    s.resume();
    await s.start();
    client.worldRl.mockRejectedValueOnce(offline);
    await vi.advanceTimersByTimeAsync(500);
    expect(s.error.get()).toContain('Retrying automatically');
    s.pause();
    await vi.advanceTimersByTimeAsync(10000);
    expect(client.worldRl).toHaveBeenCalledTimes(1);
    s.resume();
    await vi.advanceTimersByTimeAsync(0);
    expect(s.data.get()?.phase).toBe('actor_training');
    expect(s.error.get()).toBeNull();
    client.cancelWorldRl.mockRejectedValueOnce(offline);
    await s.cancel();
    client.worldRl.mockResolvedValueOnce(run('cancelled'));
    await vi.advanceTimersByTimeAsync(3500);
    expect(s.data.get()?.phase).toBe('cancelled');
    expect(s.error.get()).toBeNull();
    expect(client.cancelWorldRl).toHaveBeenCalledTimes(1);
    expect(client.startWorldRl).toHaveBeenCalledTimes(1);
    expect(client.worldRl).toHaveBeenCalledTimes(3);
    s.pause();
  });

  it('retains input on rejection, retries a lost read and clears an expired run', async () => {
    vi.useFakeTimers();
    const client = api(), s = new RlSession(client);
    s.resume();
    s.seed.set('91');
    client.startWorldRl.mockRejectedValueOnce(new ApiError(409, 'world_rl_busy', 'busy'));
    await s.start();
    expect(s.error.get()).toContain('Another experiment');
    expect(s.seed.get()).toBe('91');
    client.startWorldRl.mockResolvedValueOnce({ ...run('collecting'), config: { ...DEFAULT_RL, seed: 91 } });
    await s.start();
    client.worldRl.mockRejectedValueOnce(new Error('Lost connection'));
    await vi.advanceTimersByTimeAsync(2000);
    expect(s.error.get()).toBe('Lost connection');
    expect(s.running).toBe(true);
    expect(client.worldRl).toHaveBeenCalledTimes(1);
    client.worldRl.mockRejectedValueOnce(new ApiError(404, 'world_rl_not_found', 'Expired'));
    await s.refresh();
    expect(s.running).toBe(false);
    expect(s.error.get()).toBe('Expired');
    expect(s.data.get()).toBeNull();
    s.pause();
  });
});
