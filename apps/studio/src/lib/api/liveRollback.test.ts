// @vitest-environment happy-dom
// A run that goes back to its checkpoint while the page still shows it as running (`LiveRun`), and what must not be taken for that.
import { afterEach, describe, expect, it } from 'vitest';
import { deferred, makeEpoch, makeStep as at, setupLiveRun, teardownApi, tick as settle } from './testHelpers.testing';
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
async function start(slow = false) {
  const ctx = await setupLiveRun();
  const server = { status: 'running' as RunStatus, history: first, step: 5, asked: 0, gate: null as Promise<RunMetrics> | null, phase: 'training', runGate: null as Promise<void> | null };
  ctx.setFake({
    run: async () => { await server.runGate; return { ...ctx.snapshot, cloud: { ...(ctx.snapshot.cloud ?? {}), phase: server.phase } as never, status: server.status, step: server.step, epoch: server.history.steps.at(-1)?.epoch ?? 0 }; },
    runMetrics: () => { server.asked++; const gate = server.gate; server.gate = null; return gate ?? Promise.resolve(server.history); },
  });
  const early = deferred<RunMetrics>(); if (slow) server.gate = early.promise;
  const m = ctx.mount(), live = m.live, h = () => ctx.handlers;
  const serve = (history: RunMetrics, step = history.steps.at(-1)?.step ?? 0) => { server.history = history; server.step = step; };
  const t = {
    server, stop: m.stop, serve, live, early,
    /** The next history request is answered only when this is resolved. */
    hold: () => { const d = deferred<RunMetrics>(); server.gate = d.promise; return d; },
    /** The server is back at the checkpoint and has recorded `steps` of the new attempt. */
    back: (...steps: Step[]) => serve({ steps: [...checkpoint.steps, ...steps], epochs: checkpoint.epochs }),
    step: (...steps: Step[]) => { for (const s of steps) h().step?.(s); },
    epoch: (e: Epoch) => h().epoch?.(e),
    status: (status: RunStatus) => { server.status = status; h().status?.({ status, error: null }); },
    phase: (phase: string) => { server.phase = phase; h().cloud?.({ ...(ctx.snapshot.cloud ?? {}), phase } as never); },
    open: () => { h().connection?.('open'); h().status?.({ status: 'running', error: null }); },
    reconnect: () => { h().connection?.('reconnecting'); h().connection?.('open'); h().reconnect?.(); h().status?.({ status: server.status, error: null }); },
    seen: () => ({ steps: live.steps.map((s) => [s.step, s.loss.total]), epochs: live.epochs.map((e) => [e.epoch, e.val.map50]), step: live.run?.step, status: live.run?.status }),
  };
  if (slow) return t;
  t.open(); await tick();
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

describe('catching up with the new attempt', () => {
  const sixth = { steps: [[1, 3], [2, 3], [3, 70], [4, 60], [5, 50], [6, 40]], step: 6, status: 'running' };

  it('shows a history that is ahead of the stream without waiting for another step', async () => {
    const t = await start(); t.step(at(5, 3)); await tick(); t.back(second[0]!); t.step(second[0]!); await tick(); expect(t.seen().step).toBe(3);
    t.back(...second); t.reconnect(); await tick(); expect(t.seen()).toMatchObject(sixth);
    const asked = t.server.asked; await settle(6000); expect(t.seen()).toMatchObject(sixth); expect(t.server.asked).toBe(asked); t.stop();
  });

  it('keeps every step of the history between two streamed ones', async () => {
    const t = await start(); t.step(at(6, 3), at(7, 3)); await tick();
    t.serve({ steps: [...checkpoint.steps, ...second.slice(0, 3)], epochs: [makeEpoch(1), redone(2)] });
    const answer = t.hold(); t.reconnect(); t.step(second[0]!); t.epoch(redone(2)); t.step(second[2]!); answer.resolve(t.server.history); await tick();
    expect(t.seen()).toEqual({ steps: sixth.steps.slice(0, 5), epochs: [[1, AP], [2, 0.9]], step: 5, status: 'running' }); t.stop();
    // The same after a rewind: here the answer to the repeat comes after the stream.
    const r = await start(); r.step(at(5, 3)); await tick(); r.back(...second.slice(0, 3)); const late = r.hold(); r.step(second[0]!, second[2]!); late.resolve(r.server.history); await tick();
    expect(r.seen()).toMatchObject({ steps: sixth.steps.slice(0, 5), step: 5 });
    // The history has reached the step held before, so the page has caught up and asks no more.
    const asked = r.server.asked; await settle(6000); expect(r.server.asked).toBe(asked); r.stop();
  });

  it('drops steps of the lost attempt that an answer from before the reconnect still brings', async () => {
    const t = await start(true); t.back(); t.reconnect(); t.early.resolve(first); await tick(); expect(t.seen()).toEqual(BACK);
    t.back(second[0]!); t.step(second[0]!); await tick(); expect(t.seen()).toMatchObject({ steps: [[1, 3], [2, 3], [3, 70]], step: 3 }); t.stop();
    // The same when a cloud worker is lost before the page has loaded.
    const c = await start(true); c.back(); c.phase('provisioning'); c.early.resolve(first); await tick(); expect(c.seen()).toEqual(BACK); c.stop();
    // And when the run is stopped and resumed before the page has loaded.
    const r = await start(true); r.step(at(5, 3)); r.status('stopped'); r.back(); r.status('queued'); r.status('running'); r.early.resolve(first); await tick(); expect(r.seen()).toEqual(BACK); r.stop();
    // The old answer arrives first, then the current one.
    const o = await start(true); o.back(); const now = o.hold(); o.reconnect(); o.early.resolve(first); await tick(); expect(o.seen().steps).toEqual(OLD);
    now.resolve(checkpoint); await tick(); expect(o.seen()).toEqual(BACK); o.stop();
    const w = await start(), old = w.hold(); w.serve({ steps: [...first.steps, at(6, 3), at(7, 3)], epochs: first.epochs }); const lost = w.server.history; w.reconnect(); await tick();
    w.back(...second.slice(0, 3)); const fresh = w.hold(); w.reconnect(); old.resolve(lost); await tick(); fresh.resolve(w.server.history); await tick();
    expect(w.seen()).toMatchObject({ steps: sixth.steps.slice(0, 5), step: 5 }); w.back(...second); w.step(second[3]!); await tick(); expect(w.seen()).toMatchObject(sixth); w.stop();
  });

  it('notices a rollback between the first load and the first connection', async () => {
    for (const answered of ['before', 'after'] as const) {
      const t = await start(true); if (answered === 'before') { t.early.resolve(first); await tick(); expect(t.seen().steps).toEqual(OLD); }
      t.back(); const now = t.hold(); t.open(); if (answered === 'after') { t.early.resolve(first); await tick(); }
      now.resolve(checkpoint); await tick(); expect(t.seen()).toEqual(BACK);
      t.back(second[0]!); t.step(second[0]!); await tick(); expect(t.seen()).toMatchObject({ steps: [[1, 3], [2, 3], [3, 70]], step: 3 }); t.stop();
    }
  });

  it('notices a lost worker when a loaded run names the phase before its event, and after a phase missed offline', async () => {
    // Both histories are from before the loss, both runs from after it.
    const t = await start(true), run = deferred<void>(); t.server.runGate = run.promise; t.open(); t.early.resolve(first); await tick();
    t.back(); t.server.phase = 'provisioning'; run.resolve(); await tick(); t.phase('provisioning'); await tick(); expect(t.seen()).toEqual(BACK); t.stop();
    // The stream last said provisioning. It trained again unheard, and then loses its worker once more.
    const o = await start(); o.back(); o.phase('provisioning'); await tick(); o.back(...second); o.reconnect(); await tick(); expect(o.seen().step).toBe(6);
    o.back(); o.phase('provisioning'); await tick(); expect(o.seen()).toEqual(BACK); o.stop();
    // A page opened while the worker is being replaced asks once more at the first cost update, not at each one.
    const p = await start(true); p.back(); p.server.phase = 'provisioning'; p.early.resolve(checkpoint); p.open(); await tick();
    const asked = p.server.asked; for (let i = 0; i < 3; i++) { p.phase('provisioning'); await tick(); } expect([p.server.asked - asked, p.seen()]).toEqual([1, BACK]); p.stop();
  });

  it('takes streamed steps and epochs of the lost attempt off the page at a second repeat', async () => {
    const t = await start(); t.step(at(5, 3)); t.back(); t.step(second[0]!); await tick(); t.epoch(redone(2)); await tick();
    t.step(second[2]!); await tick(); expect(t.seen().steps).toEqual([[1, 3], [2, 3], [3, 70], [5, 50]]);
    const want = { steps: [[1, 3], [2, 3], [4, 81]], epochs: [[1, AP]], step: 4 }, answer = t.hold();
    t.step(at(4, 2, 81)); await tick(); expect(t.seen()).toMatchObject(want); answer.resolve(checkpoint); await tick(); expect(t.seen()).toMatchObject(want); t.stop();
    // Missed while offline, and a restarted server still names the old step: the stream alone shows the repeat.
    const m = await start(); m.step(at(5, 3)); m.back(); m.step(second[0]!, second[1]!); await tick();
    m.serve(checkpoint, 5); m.reconnect(); m.step(at(3, 2, 80)); await tick(); expect(m.seen()).toMatchObject({ steps: [[1, 3], [2, 3], [3, 80]], step: 3 }); m.stop();
  });

  it('drops an epoch of the lost attempt when the new one is back at the same step without it', async () => {
    const t = await start(); t.back(...second.slice(0, 3)); t.reconnect(); await tick();
    expect(t.seen()).toEqual({ steps: sixth.steps.slice(0, 5), epochs: [[1, AP]], step: 5, status: 'running' });
    t.epoch(redone(2)); await tick(); expect(t.seen().epochs).toEqual([[1, AP], [2, 0.9]]); t.stop();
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

describe('random losses, disconnects and late answers', () => {
  it.each(['stopped and resumed', 'lost cloud worker'])('end with what the server holds (%s)', async (kind) => {
    for (let seed = 1; seed <= 200; seed++) {
      let x = seed * 7919; const rnd = (n: number) => (x = (x * 48271) % 2147483647) % n;
      const ctx = await setupLiveRun(), h = () => ctx.handlers, late: (() => void)[] = [], did: string[] = [];
      let steps: Step[] = [], epochs: Epoch[] = [], attempt = 1, online = false, opened = false, shown = true, phase = 'training';
      const cloud = () => ({ ...(ctx.snapshot.cloud ?? {}), phase }) as never;
      // Each answer holds what the server had when asked. A third of them arrive later, in any order.
      const answer = <T>(v: T) => (rnd(3) ? Promise.resolve(v) : new Promise<T>((r) => late.push(() => r(v))));
      ctx.setFake({
        run: () => answer({ ...ctx.snapshot, cloud: cloud(), status: 'running' as const, step: steps.at(-1)?.step ?? 0, epoch: steps.at(-1)?.epoch ?? 0, best: null }),
        runMetrics: () => answer({ steps: [...steps], epochs: [...epochs] }),
      });
      const status = (...all: RunStatus[]) => { for (const s of all) h().status?.({ status: s, error: null }); };
      const phaseIs = (p: string) => { phase = p; if (online && kind === 'lost cloud worker') h().cloud?.(cloud()); };
      const connect = () => { if (!online) { online = true; h().connection?.('open'); if (opened) h().reconnect?.(); opened = true; status('running'); } };
      // The first connection can fail too, and the next one then counts as a reconnect.
      const disconnect = () => { if (online || !opened) h().connection?.('reconnecting'); online = false; opened = true; };
      // Three steps per epoch. The stream sends every epoch but leaves out some steps, and each attempt has its own values.
      const train = () => {
        if (phase !== 'training') phaseIs('training');
        const n = (steps.at(-1)?.step ?? 0) + 1, s = at(n, Math.ceil(n / 3), attempt * 1000 + n); steps.push(s);
        shown = !online || rnd(3) > 0; if (online && shown) h().step?.(s);
        if (n % 3 === 0) { const e = { ...makeEpoch(n / 3), val: { ...makeEpoch(1).val, map50: attempt / 100 } }; epochs.push(e); if (online) h().epoch?.(e); }
      };
      const lose = () => {
        // Without training since the last loss, the checkpoint is still the same.
        const kept = Math.max(0, epochs.length - (phase === 'provisioning' ? 0 : rnd(2))); attempt++; shown = true; did.push(`back to ${kept * 3}`);
        steps = steps.slice(0, kept * 3); epochs = epochs.slice(0, kept);
        if (kind === 'lost cloud worker') phaseIs('provisioning'); else if (online) status('stopped', 'queued', 'running');
      };
      for (let i = 0; i < 4; i++) train();
      const { live, stop } = ctx.mount(); if (rnd(2)) connect();
      // Short runs too: a later reconnect repairs what an early fault left behind.
      for (let i = 0, n = 3 + rnd(23); i < n; i++) {
        const a = rnd(13);
        if (a < 6) { did.push('step'); train(); }
        else if (a === 6) lose();
        else if (a === 7) { did.push('offline'); disconnect(); }
        else if (a === 8) { did.push('online'); connect(); }
        else if (a === 9) { did.push('wait'); await settle(rnd(4000)); }
        else if (a === 10) { did.push('cost'); phaseIs(phase); }
        else { did.push('answer'); late.splice(rnd(late.length || 1), 1)[0]?.(); await settle(); }
      }
      connect(); if (!shown) h().step?.(steps.at(-1)!);
      for (let i = 0; i < 30; i++) { for (const f of late.splice(0)) f(); await settle(500); }
      // Steps left out of the stream may be missing until the next load. Nothing of a lost attempt may be left.
      const why = `seed ${seed}: ${did.join(', ')}`, real = new Map(steps.map((s) => [s.step, s.loss.total]));
      expect(live.steps.filter((s) => real.get(s.step) !== s.loss.total), why).toEqual([]);
      expect([live.steps.at(-1)?.step, live.run?.step, live.epochs.map((e) => [e.epoch, e.val.map50])], why).toEqual([steps.at(-1)?.step, steps.at(-1)?.step ?? 0, epochs.map((e) => [e.epoch, e.val.map50])]);
      stop(); teardownApi();
    }
  });
});
