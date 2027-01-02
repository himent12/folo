// @vitest-environment happy-dom
// Rollback detection and recovery in `LiveRun` (restarts, lost cloud workers, disconnects, and late answers).
import { afterEach, describe, expect, it } from 'vitest';
import { deferred, makeEpoch, makeStep as at, setupLiveRun, teardownApi, tick as settle } from './testHelpers.testing';
import type { Epoch, RunMetrics, RunStatus, Step } from './types';
afterEach(teardownApi);

const tick = async () => { await settle(); await settle(300); };
const redone = (n: number): Epoch => ({ ...makeEpoch(n), val: { ...makeEpoch(n).val, map50: 0.9 } });
const first: RunMetrics = { steps: [at(1, 1), at(2, 1), at(3, 2), at(4, 2), at(5, 3)], epochs: [makeEpoch(1), makeEpoch(2)] };
const checkpoint: RunMetrics = { steps: first.steps.slice(0, 2), epochs: first.epochs.slice(0, 1) };
const second = [at(3, 2, 70), at(4, 2, 60), at(5, 3, 50), at(6, 3, 40)], AP = makeEpoch(1).val.map50;
const OLD = [[1, 3], [2, 3], [3, 3], [4, 3], [5, 3]], BACK = { steps: [[1, 3], [2, 3]], epochs: [[1, AP]], step: 2, status: 'running' };
const SIXTH = { steps: [[1, 3], [2, 3], [3, 70], [4, 60], [5, 50], [6, 40]], step: 6, status: 'running' };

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
    hold: () => { const d = deferred<RunMetrics>(); server.gate = d.promise; return d; },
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
  it('follows stop/resume, disconnected rollback, pre-answer steps, cloud provisioning, stream repeats, and double losses', async () => {
    const want = { steps: [[1, 3], [2, 3], [3, 70], [4, 60]], epochs: [[1, AP]], step: 4, status: 'running' };
    const seen = await start(); seen.step(at(5, 3)); seen.status('stopped'); await tick(); seen.back(); seen.status('queued'); await tick(); seen.status('running');
    const asked = seen.server.asked; seen.back(...second.slice(0, 2)); seen.step(...second.slice(0, 2)); await tick();
    expect([seen.seen(), seen.server.asked]).toEqual([want, asked]); seen.stop();

    const missed = await start(); missed.back(second[0]!); missed.reconnect(); await tick();
    missed.back(...second.slice(0, 2)); missed.step(second[1]!); await tick(); expect(missed.seen()).toEqual(want); missed.stop();

    const pre = await start(); pre.back(); pre.reconnect(); pre.step(second[0]!); await tick();
    expect(pre.seen()).toEqual({ ...BACK, steps: [[1, 3], [2, 3], [3, 70]], step: 3 }); pre.stop();

    const c = await start(), ca = c.server.asked; c.step(at(5, 3)); c.back(); c.phase('provisioning'); await tick();
    expect(c.seen()).toEqual(BACK);
    c.phase('provisioning'); c.phase('provisioning'); await tick(); expect(c.server.asked - ca).toBe(1);
    c.phase('training'); c.back(...second.slice(0, 2)); c.step(second[1]!); await tick(); expect([c.seen().step, c.server.asked - ca]).toEqual([4, 1]);
    c.back(); c.phase('provisioning'); await tick(); expect(c.seen()).toEqual(BACK); c.stop();

    const sr = await start(); sr.step(at(4, 2), at(5, 3)); await tick();
    const sra = sr.server.asked; sr.back(...second.slice(0, 2)); sr.step(second[0]!, second[1]!); await tick();
    expect([sr.seen(), sr.server.asked - sra]).toEqual([want, 1]); sr.stop();

    const er = await start(); er.epoch(makeEpoch(2)); er.step(at(5, 3)); await tick();
    er.serve({ steps: [...checkpoint.steps, ...second], epochs: [makeEpoch(1), redone(2)] }); er.epoch(redone(2)); er.step(second[3]!); await tick();
    expect(er.seen()).toEqual({ ...SIXTH, epochs: [[1, AP], [2, 0.9]] }); er.stop();

    for (const how of ['provisioning', 'stream'] as const) {
      const t = await start(); t.status('stopped'); t.back(); t.status('running'); await tick(); t.step(second[0]!, second[1]!); await tick();
      expect(t.seen()).toEqual(want);
      if (how === 'provisioning') {
        t.back(); t.phase('provisioning'); await tick(); await settle(4000); expect(t.seen()).toEqual(BACK);
        t.back(at(3, 2, 80)); t.step(at(3, 2, 80)); await tick(); expect(t.seen()).toEqual({ ...BACK, steps: [[1, 3], [2, 3], [3, 80]], step: 3 });
      } else {
        t.back(at(3, 2, 80), at(4, 2, 81)); t.step(at(4, 2, 81)); await tick();
        expect(t.seen()).toEqual({ steps: [[1, 3], [2, 3], [3, 80], [4, 81]], epochs: [[1, AP]], step: 4, status: 'running' });
      }
      t.stop();
    }
  });

  it('catches up with ahead/gap histories, drops lost-attempt answers, notices early/offline rollbacks, and handles second repeats', async () => {
    const a = await start(); a.step(at(5, 3)); await tick(); a.back(second[0]!); a.step(second[0]!); await tick(); expect(a.seen().step).toBe(3);
    a.back(...second); a.reconnect(); await tick(); expect(a.seen()).toMatchObject(SIXTH);
    const aa = a.server.asked; await settle(6000); expect([a.seen(), a.server.asked]).toEqual([expect.objectContaining(SIXTH), aa]); a.stop();

    const g = await start(); g.step(at(6, 3), at(7, 3)); await tick();
    g.serve({ steps: [...checkpoint.steps, ...second.slice(0, 3)], epochs: [makeEpoch(1), redone(2)] });
    const ans = g.hold(); g.reconnect(); g.step(second[0]!); g.epoch(redone(2)); g.step(second[2]!); ans.resolve(g.server.history); await tick();
    expect(g.seen()).toEqual({ steps: SIXTH.steps.slice(0, 5), epochs: [[1, AP], [2, 0.9]], step: 5, status: 'running' }); g.stop();

    const r = await start(); r.step(at(5, 3)); await tick(); r.back(...second.slice(0, 3)); const late = r.hold(); r.step(second[0]!, second[2]!); late.resolve(r.server.history); await tick();
    expect(r.seen()).toMatchObject({ steps: SIXTH.steps.slice(0, 5), step: 5 });
    const ra = r.server.asked; await settle(6000); expect(r.server.asked).toBe(ra); r.stop();

    const t = await start(true); t.back(); t.reconnect(); t.early.resolve(first); await tick(); expect(t.seen()).toEqual(BACK);
    t.back(second[0]!); t.step(second[0]!); await tick(); expect(t.seen()).toMatchObject({ steps: [[1, 3], [2, 3], [3, 70]], step: 3 }); t.stop();
    const c = await start(true); c.back(); c.phase('provisioning'); c.early.resolve(first); await tick(); expect(c.seen()).toEqual(BACK); c.stop();
    const rs = await start(true); rs.step(at(5, 3)); rs.status('stopped'); rs.back(); rs.status('queued'); rs.status('running'); rs.early.resolve(first); await tick(); expect(rs.seen()).toEqual(BACK); rs.stop();
    const o = await start(true); o.back(); const now = o.hold(); o.reconnect(); o.early.resolve(first); await tick(); expect(o.seen().steps).toEqual(OLD);
    now.resolve(checkpoint); await tick(); expect(o.seen()).toEqual(BACK); o.stop();

    const w = await start(), old = w.hold(); w.serve({ steps: [...first.steps, at(6, 3), at(7, 3)], epochs: first.epochs }); const lost = w.server.history; w.reconnect(); await tick();
    w.back(...second.slice(0, 3)); const fresh = w.hold(); w.reconnect(); old.resolve(lost); await tick(); fresh.resolve(w.server.history); await tick();
    expect(w.seen()).toMatchObject({ steps: SIXTH.steps.slice(0, 5), step: 5 }); w.back(...second); w.step(second[3]!); await tick(); expect(w.seen()).toMatchObject(SIXTH); w.stop();

    for (const answered of ['before', 'after'] as const) {
      const e = await start(true); if (answered === 'before') { e.early.resolve(first); await tick(); expect(e.seen().steps).toEqual(OLD); }
      e.back(); const h = e.hold(); e.open(); if (answered === 'after') { e.early.resolve(first); await tick(); }
      h.resolve(checkpoint); await tick(); expect(e.seen()).toEqual(BACK);
      e.back(second[0]!); e.step(second[0]!); await tick(); expect(e.seen()).toMatchObject({ steps: [[1, 3], [2, 3], [3, 70]], step: 3 }); e.stop();
    }

    const lw = await start(true), run = deferred<void>(); lw.server.runGate = run.promise; lw.open(); lw.early.resolve(first); await tick();
    lw.back(); lw.server.phase = 'provisioning'; run.resolve(); await tick(); lw.phase('provisioning'); await tick(); expect(lw.seen()).toEqual(BACK); lw.stop();
    const of = await start(); of.back(); of.phase('provisioning'); await tick(); of.back(...second); of.reconnect(); await tick(); expect(of.seen().step).toBe(6);
    of.back(); of.phase('provisioning'); await tick(); expect(of.seen()).toEqual(BACK); of.stop();
    const pr = await start(true); pr.back(); pr.server.phase = 'provisioning'; pr.early.resolve(checkpoint); pr.open(); await tick();
    const pa = pr.server.asked; for (let i = 0; i < 3; i++) { pr.phase('provisioning'); await tick(); } expect([pr.server.asked - pa, pr.seen()]).toEqual([1, BACK]); pr.stop();

    const s2 = await start(); s2.step(at(5, 3)); s2.back(); s2.step(second[0]!); await tick(); s2.epoch(redone(2)); await tick();
    s2.step(second[2]!); await tick(); expect(s2.seen().steps).toEqual([[1, 3], [2, 3], [3, 70], [5, 50]]);
    const want = { steps: [[1, 3], [2, 3], [4, 81]], epochs: [[1, AP]], step: 4 }, h2 = s2.hold();
    s2.step(at(4, 2, 81)); await tick(); expect(s2.seen()).toMatchObject(want); h2.resolve(checkpoint); await tick(); expect(s2.seen()).toMatchObject(want); s2.stop();

    const m = await start(); m.step(at(5, 3)); m.back(); m.step(second[0]!, second[1]!); await tick();
    m.serve(checkpoint, 5); m.reconnect(); m.step(at(3, 2, 80)); await tick(); expect(m.seen()).toMatchObject({ steps: [[1, 3], [2, 3], [3, 80]], step: 3 }); m.stop();

    const d = await start(); d.back(...second.slice(0, 3)); d.reconnect(); await tick();
    expect(d.seen()).toEqual({ steps: SIXTH.steps.slice(0, 5), epochs: [[1, AP]], step: 5, status: 'running' });
    d.epoch(redone(2)); await tick(); expect(d.seen().epochs).toEqual([[1, AP], [2, 0.9]]); d.stop();
  });

  it('ignores non-rollbacks: late events, stale history/step after reconnect, and stopped/finished offline runs', async () => {
    const t = await start(), asked = t.server.asked; t.step(at(4, 2)); t.epoch(makeEpoch(2)); t.step(at(5, 3), at(6, 3)); await tick();
    expect([t.seen(), t.server.asked]).toEqual([{ steps: [...OLD, [6, 3]], epochs: [[1, AP], [2, AP]], step: 6, status: 'running' }, asked]); t.stop();

    const behind = await start(); behind.step(at(6, 3), at(7, 3)); await tick(); behind.serve(first, 7); behind.reconnect(); await tick();
    expect(behind.seen()).toMatchObject({ steps: [...OLD, [6, 3], [7, 3]], step: 7 }); behind.step(at(8, 3)); await tick(); expect(behind.seen().step).toBe(8); behind.stop();
    const restarted = await start(); restarted.serve(first, 3); restarted.reconnect(); await tick(); expect(restarted.seen()).toMatchObject({ steps: OLD, step: 5 }); restarted.stop();
    const during = await start(); during.reconnect(); during.step(at(6, 3), at(7, 3)); await tick(); expect(during.seen()).toMatchObject({ steps: [...OLD, [6, 3], [7, 3]], step: 7 }); during.stop();

    const stopped = await start(); stopped.server.status = 'stopped'; stopped.reconnect(); await tick(); expect(stopped.seen()).toMatchObject({ steps: OLD, status: 'stopped' }); stopped.stop();
    const done = await start(); done.server.status = 'completed'; done.serve({ steps: [...first.steps, at(6, 3)], epochs: [...first.epochs, makeEpoch(3)] }); done.reconnect(); await tick();
    expect(done.seen()).toEqual({ steps: [...OLD, [6, 3]], epochs: [[1, AP], [2, AP], [3, AP]], step: 6, status: 'completed' }); done.stop();
  });

  it.each(['stopped and resumed', 'lost cloud worker'])('random losses, disconnects and late answers end with what the server holds (%s)', async (kind) => {
    for (let seed = 1; seed <= 60; seed++) {
      let x = seed * 7919; const rnd = (n: number) => (x = (x * 48271) % 2147483647) % n;
      const ctx = await setupLiveRun(), h = () => ctx.handlers, late: (() => void)[] = [], did: string[] = [];
      let steps: Step[] = [], epochs: Epoch[] = [], attempt = 1, online = false, opened = false, shown = true, phase = 'training';
      const cloud = () => ({ ...(ctx.snapshot.cloud ?? {}), phase }) as never;
      const answer = <T>(v: T) => (rnd(3) ? Promise.resolve(v) : new Promise<T>((r) => late.push(() => r(v))));
      ctx.setFake({
        run: () => answer({ ...ctx.snapshot, cloud: cloud(), status: 'running' as const, step: steps.at(-1)?.step ?? 0, epoch: steps.at(-1)?.epoch ?? 0, best: null }),
        runMetrics: () => answer({ steps: [...steps], epochs: [...epochs] }),
      });
      const status = (...all: RunStatus[]) => { for (const s of all) h().status?.({ status: s, error: null }); };
      const phaseIs = (p: string) => { phase = p; if (online && kind === 'lost cloud worker') h().cloud?.(cloud()); };
      const connect = () => { if (!online) { online = true; h().connection?.('open'); if (opened) h().reconnect?.(); opened = true; status('running'); } };
      const disconnect = () => { if (online || !opened) h().connection?.('reconnecting'); online = false; opened = true; };
      const train = () => {
        if (phase !== 'training') phaseIs('training');
        const n = (steps.at(-1)?.step ?? 0) + 1, s = at(n, Math.ceil(n / 3), attempt * 1000 + n); steps.push(s);
        shown = !online || rnd(3) > 0; if (online && shown) h().step?.(s);
        if (n % 3 === 0) { const e = { ...makeEpoch(n / 3), val: { ...makeEpoch(1).val, map50: attempt / 100 } }; epochs.push(e); if (online) h().epoch?.(e); }
      };
      const lose = () => {
        const kept = Math.max(0, epochs.length - (phase === 'provisioning' ? 0 : rnd(2))); attempt++; shown = true; did.push(`back to ${kept * 3}`);
        steps = steps.slice(0, kept * 3); epochs = epochs.slice(0, kept);
        if (kind === 'lost cloud worker') phaseIs('provisioning'); else if (online) status('stopped', 'queued', 'running');
      };
      for (let i = 0; i < 4; i++) train();
      const { live, stop } = ctx.mount(); if (rnd(2)) connect();
      for (let i = 0, n = 3 + rnd(23); i < n; i++) {
        const a = rnd(13);
        if (a < 6) (did.push('step'), train());
        else if (a === 6) lose();
        else if (a === 7) (did.push('offline'), disconnect());
        else if (a === 8) (did.push('online'), connect());
        else if (a === 9) (did.push('wait'), await settle(rnd(4000)));
        else if (a === 10) (did.push('cost'), phaseIs(phase));
        else { did.push('answer'); late.splice(rnd(late.length || 1), 1)[0]?.(); await settle(); }
      }
      connect(); if (!shown) h().step?.(steps.at(-1)!);
      for (let i = 0; i < 30; i++) { for (const f of late.splice(0)) f(); await settle(500); }
      const why = `seed ${seed}: ${did.join(', ')}`, real = new Map(steps.map((s) => [s.step, s.loss.total]));
      expect(live.steps.filter((s) => real.get(s.step) !== s.loss.total), why).toEqual([]);
      expect([live.steps.at(-1)?.step, live.run?.step, live.epochs.map((e) => [e.epoch, e.val.map50])], why).toEqual([steps.at(-1)?.step, steps.at(-1)?.step ?? 0, epochs.map((e) => [e.epoch, e.val.map50])]);
      stop(); teardownApi();
    }
  });
});
