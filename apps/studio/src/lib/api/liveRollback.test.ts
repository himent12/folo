// @vitest-environment happy-dom
// A run that goes back to its checkpoint while the page still shows it as running (`LiveRun`), and what must not be taken for that.
import { afterEach, describe, expect, it } from 'vitest';
import { makeEpoch, makeStep as at, setupLiveRun, teardownApi, tick as settle } from './testHelpers.testing';
import type { Epoch, RunMetrics, RunStatus, Step } from './types';
afterEach(teardownApi);

/** Lets answers arrive and a display frame pass: a streamed step shows with the next frame. */
const tick = async () => { await settle(); await settle(300); };
/** An epoch of the second attempt, told apart by its mAP50. */
const redone = (n: number): Epoch => ({ ...makeEpoch(n), val: { ...makeEpoch(n).val, map50: 0.9 } });
const first: RunMetrics = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2)] };
const checkpoint: RunMetrics = { steps: first.steps.slice(0, 2), epochs: first.epochs.slice(0, 1) };
const second = [at(3, 2, 70), at(4, 2, 60), at(5, 3, 50), at(6, 3, 40)];
const AP = makeEpoch(1).val.map50;
const OLD = [[1, 3], [2, 3], [3, 3], [4, 3], [5, 3]], BACK = { steps: [[1, 3], [2, 3]], epochs: [[1, AP]], step: 2, status: 'running' };

/** A page that holds steps 1 to 5 of a running run. The checkpoint is after step 2. */
async function start() {
  const ctx = await setupLiveRun();
  const server = { status: 'running' as RunStatus, history: first, step: 5, asked: 0 };
  ctx.setFake({
    run: () => Promise.resolve({ ...ctx.snapshot, status: server.status, step: server.step, epoch: server.history.steps.at(-1)?.epoch ?? 0 }),
    runMetrics: () => { server.asked++; return Promise.resolve(server.history); },
  });
  const m = ctx.mount(), live = m.live, h = () => ctx.handlers;
  const serve = (history: RunMetrics, step = history.steps.at(-1)?.step ?? 0) => { server.history = history; server.step = step; };
  const t = {
    server, stop: m.stop, serve, live,
    /** The server is back at the checkpoint and has recorded `steps` of the new attempt. */
    back: (...steps: Step[]) => serve({ steps: [...checkpoint.steps, ...steps], epochs: checkpoint.epochs }),
    step: (...steps: Step[]) => { for (const s of steps) h().step?.(s); },
    epoch: (e: Epoch) => h().epoch?.(e),
    status: (status: RunStatus) => { server.status = status; h().status?.({ status, error: null }); },
    phase: (phase: string) => h().cloud?.({ ...(ctx.snapshot.cloud ?? {}), phase } as never),
    reconnect: () => { h().connection?.('reconnecting'); h().connection?.('open'); h().reconnect?.(); h().status?.({ status: server.status, error: null }); },
    seen: () => ({ steps: live.steps.map((s) => [s.step, s.loss.total]), epochs: live.epochs.map((e) => [e.epoch, e.val.map50]), step: live.run?.step, status: live.run?.status }),
  };
  h().connection?.('open'); h().status?.({ status: 'running', error: null }); await tick();
  expect(t.seen()).toEqual({ steps: OLD, epochs: [[1, AP], [2, AP]], step: 5, status: 'running' });
  return t;
}

describe('a run that goes back to its checkpoint', () => {
  it('shows the new attempt after a stop and resume, seen or missed while disconnected', async () => {
    const want = { steps: [[1, 3], [2, 3], [3, 70], [4, 60]], epochs: [[1, AP]], step: 4, status: 'running' };
    const seen = await start(); seen.step(at(5, 3)); seen.status('stopped'); await tick(); seen.back(); seen.status('queued'); await tick(); seen.status('running');
    // The resume has rewound already: its first steps are no second repeat.
    const asked = seen.server.asked; seen.back(...second.slice(0, 2)); seen.step(...second.slice(0, 2)); await tick();
    expect(seen.seen()).toEqual(want); expect(seen.server.asked).toBe(asked); seen.stop();
    const missed = await start(); missed.back(second[0]!); missed.reconnect(); await tick();
    missed.back(...second.slice(0, 2)); missed.step(second[1]!); await tick(); expect(missed.seen()).toEqual(want); missed.stop();
  });

  it('keeps a step of the new attempt that arrives before the answer', async () => {
    const t = await start(); t.back(); t.reconnect(); t.step(second[0]!); await tick();
    expect(t.seen()).toEqual({ ...BACK, steps: [[1, 3], [2, 3], [3, 70]], step: 3 }); t.stop();
  });

  it('follows a cloud run back to provisioning at once, loading once per lost worker', async () => {
    const t = await start(), asked = t.server.asked; t.step(at(5, 3)); t.back(); t.phase('provisioning'); await tick();
    expect(t.seen()).toEqual(BACK);
    t.phase('provisioning'); t.phase('provisioning'); await tick(); expect(t.server.asked - asked).toBe(1);
    t.phase('training'); t.back(...second.slice(0, 2)); t.step(second[1]!); await tick(); expect([t.seen().step, t.server.asked - asked]).toEqual([4, 1]);
    t.back(); t.phase('provisioning'); await tick(); expect(t.seen()).toEqual(BACK); t.stop();
  });

  it('rewinds once when steps, or only an epoch, repeat in the stream', async () => {
    const t = await start(); t.step(at(4, 2), at(5, 3)); await tick();
    const asked = t.server.asked; t.back(...second.slice(0, 2)); t.step(second[0]!, second[1]!); await tick();
    expect(t.seen()).toEqual({ steps: [[1, 3], [2, 3], [3, 70], [4, 60]], epochs: [[1, AP]], step: 4, status: 'running' }); expect(t.server.asked - asked).toBe(1); t.stop();
    // A cloud poll sends every new epoch but only the newest step, so the step need not repeat.
    const e = await start(); e.epoch(makeEpoch(2)); e.step(at(5, 3)); await tick();
    e.serve({ steps: [...checkpoint.steps, ...second], epochs: [makeEpoch(1), redone(2)] }); e.epoch(redone(2)); e.step(second[3]!); await tick();
    expect(e.seen()).toEqual({ steps: [[1, 3], [2, 3], [3, 70], [4, 60], [5, 50], [6, 40]], epochs: [[1, AP], [2, 0.9]], step: 6, status: 'running' }); e.stop();
  });

  it('drops the lost attempt when a second one is lost before the page has caught up', async () => {
    for (const how of ['provisioning', 'stream'] as const) {
      const t = await start(); t.status('stopped'); t.back(); t.status('running'); await tick(); t.step(second[0]!, second[1]!); await tick();
      expect(t.seen()).toEqual({ steps: [[1, 3], [2, 3], [3, 70], [4, 60]], epochs: [[1, AP]], step: 4, status: 'running' });
      if (how === 'provisioning') {
        t.back(); t.phase('provisioning'); await tick(); await settle(4000); expect(t.seen()).toEqual(BACK);
        t.back(at(3, 2, 80)); t.step(at(3, 2, 80)); await tick(); expect(t.seen()).toEqual({ ...BACK, steps: [[1, 3], [2, 3], [3, 80]], step: 3 });
      } else {
        // Only the newest step is streamed. Step 3 comes from the history, not from the first attempt's stream.
        t.back(at(3, 2, 80), at(4, 2, 81)); t.step(at(4, 2, 81)); await tick();
        expect(t.seen()).toEqual({ steps: [[1, 3], [2, 3], [3, 80], [4, 81]], epochs: [[1, AP]], step: 4, status: 'running' });
      }
      t.stop();
    }
  });
});

describe('not a rollback', () => {
  it('ignores late events that the history already holds', async () => {
    const t = await start(), asked = t.server.asked; t.step(at(4, 2)); t.epoch(makeEpoch(2)); t.step(at(5, 3), at(6, 3)); await tick();
    expect(t.seen()).toEqual({ steps: [...OLD, [6, 3]], epochs: [[1, AP], [2, AP]], step: 6, status: 'running' }); expect(t.server.asked).toBe(asked); t.stop();
  });

  it('keeps what it holds when only the history or only the step is behind after a reconnect', async () => {
    const behind = await start(); behind.step(at(6, 3), at(7, 3)); await tick(); behind.serve(first, 7); behind.reconnect(); await tick();
    expect(behind.seen()).toMatchObject({ steps: [...OLD, [6, 3], [7, 3]], step: 7 }); behind.step(at(8, 3)); await tick(); expect(behind.seen().step).toBe(8); behind.stop();
    // A restarted server knows the step up to 10 s late; its history is complete.
    const restarted = await start(); restarted.serve(first, 3); restarted.reconnect(); await tick(); expect(restarted.seen()).toMatchObject({ steps: OLD, step: 5 }); restarted.stop();
    const during = await start(); during.reconnect(); during.step(at(6, 3), at(7, 3)); await tick(); expect(during.seen()).toMatchObject({ steps: [...OLD, [6, 3], [7, 3]], step: 7 }); during.stop();
  });

  it('shows a run that stopped or finished while disconnected', async () => {
    const stopped = await start(); stopped.server.status = 'stopped'; stopped.reconnect(); await tick(); expect(stopped.seen()).toMatchObject({ steps: OLD, status: 'stopped' }); stopped.stop();
    const done = await start(); done.server.status = 'completed'; done.serve({ steps: [...first.steps, at(6, 3)], epochs: [...first.epochs, makeEpoch(3)] }); done.reconnect(); await tick();
    expect(done.seen()).toEqual({ steps: [...OLD, [6, 3]], epochs: [[1, AP], [2, AP], [3, AP]], step: 6, status: 'completed' }); done.stop();
  });
});
