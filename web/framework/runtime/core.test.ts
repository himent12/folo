// Core runtime test suite: signals, computeds, effects, context, memo, tree-order flushing, batching, and owner disposal.
import { describe, expect, it, vi } from 'vitest';
import {
  batch, computed, createContext, createRoot, dispose, effect, flush, getContext, getOwner, memo,
  onCleanup, onMount, renderEffect, runWithOwner, setContext, signal, tick, untrack, watchedSignal, type Owner,
} from './core';
import { createComponent } from './component';
import { compareJobs, sortJobs, type TreeNode } from './graph';
import { useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();

describe('signal & computed', () => {
  it('reads, writes, skips equal writes, honours equals: false, and runs lazy glitch-free diamonds', () => {
    const s = signal(1);
    expect(s.get()).toBe(1);
    s.set(2);
    expect(s.peek()).toBe(2);
    s.set((v) => v + 1);
    expect(s.get()).toBe(3);

    const runs = vi.fn();
    env.root(() => effect(() => runs(s.get())));
    flush(); s.set(3); flush();
    expect(runs).toHaveBeenCalledTimes(1);

    const raw = signal({ n: 1 }, { equals: false });
    const rawRuns = vi.fn();
    env.root(() => effect(() => rawRuns(raw.get())));
    flush(); raw.set(raw.peek()); flush();
    expect(rawRuns).toHaveBeenCalledTimes(2);

    const s2 = signal(1), fn = vi.fn(() => s2.get() * 2), c = computed(fn);
    expect(fn).not.toHaveBeenCalled();
    expect([c.get(), c.get(), fn.mock.calls.length]).toEqual([2, 2, 1]);
    s2.set(2);
    expect(fn).toHaveBeenCalledTimes(1);
    expect([c.get(), fn.mock.calls.length]).toEqual([4, 2]);

    const a = signal(1), b = computed(() => a.get() + 1), m = computed(() => a.get() * 10);
    const d = vi.fn(() => `${b.get()}/${m.get()}`), dc = computed(d);
    const seen = env.watch(() => dc.get());
    a.set(2); a.set(3); flush();
    expect(seen).toEqual(['2/10', '4/30']);
    expect(d).toHaveBeenCalledTimes(2);

    const n = signal(1), parity = computed(() => n.get() % 2), parityRuns = vi.fn();
    env.root(() => effect(() => parityRuns(parity.get())));
    flush(); n.set(3); flush(); expect(parityRuns).toHaveBeenCalledTimes(1);
    n.set(4); flush(); expect(parityRuns).toHaveBeenCalledTimes(2);
  });

  it('drops unread deps, rethrows until source changes, detects cycles, and clears stale NOTIFIED on unsub', () => {
    const which = signal(true), a = signal(1), b = signal(2);
    const fn = vi.fn(() => (which.get() ? a.get() : b.get())), c = computed(fn);
    env.watch(() => c.get());
    which.set(false); flush();
    const count = fn.mock.calls.length;
    a.set(10); flush(); expect(fn.mock.calls.length).toBe(count);
    b.set(20); flush(); expect(c.peek()).toBe(20);

    const z = signal(0);
    const errC = computed(() => { if (z.get() === 0) throw new Error('zero'); return z.get(); });
    expect(() => errC.get()).toThrow('zero');
    expect(() => errC.get()).toThrow('zero');
    z.set(1); expect(errC.get()).toBe(1);

    const cyc: { get(): number } = computed((): number => cyc.get() + 1);
    expect(() => cyc.get()).toThrow();

    const s = signal(1), doubled = computed(() => s.get() * 2);
    const seen1 = env.watch(() => doubled.get());
    expect(seen1).toEqual([2]);
    s.set(2); seen1.dispose(); flush();
    const seen2 = env.watch(() => doubled.get());
    expect(seen2).toEqual([4]);
    s.set(3); flush(); expect(seen2).toEqual([4, 6]);
  });
});

describe('effects, batching & rollback', () => {
  it('runs microtask/flush/tick, render before user, children-first cleanup, chained writes, loop guard, untrack, and onMount', async () => {
    const s = signal(1), seen: number[] = [];
    env.root(() => effect(() => void seen.push(s.get())));
    expect(seen).toEqual([]);
    await Promise.resolve(); expect(seen).toEqual([1]);
    s.set(2); await tick(); expect(seen).toEqual([1, 2]);

    const s2 = signal(0), order: string[] = [];
    env.root(() => {
      effect(() => void order.push(`user ${s2.get()}`));
      effect.pre(() => void order.push(`pre ${s2.get()}`));
      renderEffect(() => void order.push(`render ${s2.get()}`));
    });
    expect(order).toEqual(['pre 0', 'render 0']);
    flush(); s2.set(1); flush();
    expect(order).toEqual(['pre 0', 'render 0', 'user 0', 'pre 1', 'render 1', 'user 1']);

    const sc = signal(0), log: string[] = [];
    const d1 = env.root(() => effect(() => {
      const v = sc.get();
      effect(() => () => log.push(`child ${v} cleanup`));
      return () => log.push(`cleanup ${v}`);
    }));
    flush(); sc.set(1); flush();
    expect(log).toEqual(['child 0 cleanup', 'cleanup 0']);
    d1();
    expect(log).toEqual(['child 0 cleanup', 'cleanup 0', 'child 1 cleanup', 'cleanup 1']);
    sc.set(2); flush(); expect(log).toHaveLength(4);

    const p = signal(0), pLog: string[] = [];
    env.root(() => effect(() => {
      const v = p.get();
      pLog.push(`parent ${v}`);
      effect(() => void pLog.push(`child ${v} sees ${p.get()}`));
    }));
    flush(); p.set(1); flush();
    expect(pLog).toEqual(['parent 0', 'child 0 sees 0', 'parent 1', 'child 1 sees 1']);

    const a = signal(1), b = signal(0);
    env.root(() => effect(() => b.set(a.get() * 2)));
    const bSeen = env.watch(() => b.get());
    a.set(2); flush(); expect(bSeen.at(-1)).toBe(4);

    const loop = signal(0);
    env.root(() => effect(() => loop.set(loop.get() + 1)));
    expect(() => flush()).toThrow(/1000/);

    const x = signal(1), y = signal(1), uRuns = vi.fn();
    env.root(() => effect(() => uRuns(x.get() + untrack(() => y.get()))));
    flush(); y.set(2); flush(); expect(uRuns).toHaveBeenCalledTimes(1);
    x.set(2); flush(); expect(uRuns).toHaveBeenLastCalledWith(4);

    const mSig = signal(0), mLog: string[] = [];
    const dMount = env.root(() => onMount(() => (mLog.push(`mount ${mSig.get()}`), () => mLog.push('unmount'))));
    flush(); mSig.set(1); flush(); dMount();
    expect(mLog).toEqual(['mount 0', 'unmount']);

    const fn = vi.fn();
    createRoot((d) => { onCleanup(fn); d(); });
    expect(fn).toHaveBeenCalledOnce();
  });

  it('defers flush() across nested batches, restores batchDepth on throw, and rolls back throwing effects', () => {
    const a = signal(1), b = signal(10), sum = computed(() => a.get() + b.get());
    const seen = env.watch(() => sum.get());
    expect(seen).toEqual([11]);
    batch(() => {
      a.set(2); expect(sum.get()).toBe(12); flush(); expect(seen).toEqual([11]);
      batch(() => { b.set(20); flush(); expect(seen).toEqual([11]); });
      expect(seen).toEqual([11]);
      a.set(3);
    });
    expect(seen).toEqual([11, 23]);

    const s = signal(0), seen2 = env.watch(() => s.get());
    expect(() => batch(() => { s.set(1); flush(); throw new Error('batch-boom'); })).toThrow('batch-boom');
    flush(); expect(seen2).toEqual([0, 1]);

    const fail = signal(true), childTick = signal(0), events: string[] = [];
    const stop = env.root(() => effect(() => {
      const shouldFail = fail.get();
      events.push(`outer:start:${shouldFail}`);
      onCleanup(() => events.push(`outer:cleanup:${shouldFail}`));
      effect(() => { events.push(`child:run:${shouldFail}:${childTick.get()}`); return () => events.push(`child:cleanup:${shouldFail}`); });
      if (shouldFail) throw new Error('outer boom');
      events.push('outer:done');
    }));
    expect(() => flush()).toThrow('outer boom');
    expect(events).toEqual(['outer:start:true', 'outer:cleanup:true']);
    childTick.set(1); flush();
    expect(events).toEqual(['outer:start:true', 'outer:cleanup:true']);
    fail.set(false); flush();
    expect(events).toEqual(['outer:start:true', 'outer:cleanup:true', 'outer:start:false', 'outer:done', 'child:run:false:1']);
    stop();
    expect(events).toEqual(['outer:start:true', 'outer:cleanup:true', 'outer:start:false', 'outer:done', 'child:run:false:1', 'child:cleanup:false', 'outer:cleanup:false']);
  });
});

describe('context, memo, steady-state links & tree-order flushing', () => {
  it('scopes context, owns memo cleanups, and reuses steady-state dependency links without allocation', () => {
    const KEY = Symbol();
    let inChild: unknown, inSibling: unknown;
    const Child = () => ((inChild = getContext(KEY)), null);
    const Parent = () => (setContext(KEY, 'parent'), createComponent(Child, {}), null);
    const Sibling = () => ((inSibling = getContext(KEY)), null);
    env.root(() => { createComponent(Parent, {}); createComponent(Sibling, {}); });
    expect([inChild, inSibling]).toEqual(['parent', undefined]);

    const Theme = createContext('dark');
    let seen = '';
    env.root(() => {
      seen = Theme.get();
      createComponent(() => { Theme.set('light'); createComponent(() => ((seen += ' ' + Theme.get()), null), {}); return null; }, {});
    });
    expect(seen).toBe('dark light');

    const s = signal(0), cleanups: number[] = [];
    let creations = 0, read!: () => number;
    env.root(() => { read = memo(() => { const v = s.get(); creations++; onCleanup(() => cleanups.push(v)); return v; }); });
    expect([read(), read(), creations]).toEqual([0, 0, 1]);
    s.set(1); expect([read(), cleanups]).toEqual([1, [0]]);

    const a = signal(1), b = signal(2);
    env.root(() => effect(() => void (a.get(), b.get())));
    flush();
    const link = (a as unknown as { _targets: unknown })._targets;
    for (let i = 0; i < 5; i++) { a.set(a.peek() + 1); flush(); }
    expect((a as unknown as { _targets: unknown })._targets).toBe(link);
  });

  it('matches lexicographic path order and flushes sibling, nested root, and owning-memo branches in tree order', () => {
    const refPath = (n: TreeNode): number[] => { const out: number[] = []; for (let o: TreeNode | null = n; o !== null; o = o._parent) out.push(o._id); return out.reverse(); };
    const refCompare = (a: TreeNode, b: TreeNode): number => {
      const pa = refPath(a), pb = refPath(b);
      for (let i = 0, len = Math.min(pa.length, pb.length); i < len; i++) if (pa[i] !== pb[i]) return pa[i]! - pb[i]!;
      return pa.length - pb.length;
    };
    const mk = (id: number, parent: TreeNode | null): TreeNode => ({ _id: id, _parent: parent, _depth: parent === null ? 0 : parent._depth + 1 });
    const r1 = mk(1, null), r2 = mk(2, null), topMemo = mk(12, null), topMemoRoot = mk(12, null), topMemoChild = mk(13, topMemoRoot);
    const a = mk(3, r1), b = mk(4, r1), m = mk(5, a), mRoot1 = mk(5, a), mRoot2 = mk(5, a);
    const mChild1 = mk(6, mRoot1), mChild2 = mk(7, mRoot2), mDeep = mk(8, mChild2);
    const bShared = mk(5, b), bSharedChild = mk(6, bShared), bChild = mk(9, b), r2Child = mk(10, r2), r2Grand = mk(11, r2Child);
    const nodes = [r1, r2, topMemo, topMemoRoot, topMemoChild, a, b, m, mRoot1, mRoot2, mChild1, mChild2, mDeep, bShared, bSharedChild, bChild, r2Child, r2Grand];

    for (const x of nodes) for (const y of nodes) expect(compareJobs(x, y)).toBe(refCompare(x, y));
    const p1 = [m, mDeep], p2 = [mDeep, m], rev = [...nodes].reverse();
    sortJobs(p1); sortJobs(p2); sortJobs(rev);
    expect([p1, p2, rev]).toEqual([[m, mDeep], [m, mDeep], [...nodes].sort(refCompare)]);
    const ord = [...rev]; sortJobs(ord); expect(ord).toEqual(rev);

    const s = signal(0), show = signal(true), log: string[] = [];
    env.root(() => {
      const branch = memo(() => (!show.get() ? null : (renderEffect(() => void log.push(`memo-branch ${s.get()}`)), 1)));
      renderEffect(() => void branch());
      env.root(() => renderEffect(() => void log.push(`nested-root ${s.get()}`)));
      renderEffect(() => void log.push(`tail-sibling ${s.get()}`));
    });
    flush(); show.set(false); flush(); show.set(true); flush(); log.length = 0;
    s.set(1); flush(); expect(log).toEqual(['memo-branch 1', 'nested-root 1', 'tail-sibling 1']);

    const cond = signal(false), clog: string[] = [];
    env.root(() => {
      const branch = memo(() => {
        const on = cond.get();
        clog.push(`memo ${on}`);
        if (on) renderEffect(() => void clog.push(`inner ${cond.get()}`));
        return on;
      });
      renderEffect(() => void branch());
    });
    flush(); cond.set(true); flush(); expect(clog).toEqual(['memo false', 'memo true', 'inner true']);
    clog.length = 0; cond.set(false); flush(); expect(clog).toEqual(['memo false']);
  });
});

describe('scheduler, deterministic disposal & memo cleanup recovery', () => {
  it('reuses flush buffers across burst (>256) flushes, defers component effects, and cleans up createRoot throws', () => {
    const sigs = Array.from({ length: 300 }, (_, i) => signal(i));
    let renderTotal = 0, userTotal = 0;
    env.root(() => { for (const s of sigs) { renderEffect(() => { renderTotal += s.get(); }); effect(() => { userTotal += s.get(); }); } });
    flush(); expect([renderTotal, userTotal]).toEqual([(299 * 300) / 2, (299 * 300) / 2]);
    renderTotal = userTotal = 0;
    for (let i = 0; i < sigs.length; i++) sigs[i]!.set(i + 1);
    flush(); expect([renderTotal, userTotal]).toEqual([(300 * 301) / 2, (300 * 301) / 2]);
    for (let step = 0; step < 50; step++) { renderTotal = userTotal = 0; sigs[0]!.set(step + 10); flush(); expect([renderTotal, userTotal]).toEqual([step + 10, step + 10]); }

    const log: string[] = [];
    const Leaf = (p: { id: string }) => (log.push(`render:${p.id}`), null);
    const WithEffect = (p: { id: string }) => (log.push(`render:${p.id}`), effect(() => void log.push(`effect:${p.id}`)), createComponent(Leaf, { id: `${p.id}-leaf` }), null);
    const Failing = () => { effect(() => void log.push('never')); throw new Error('boom'); };
    env.root(() => { createComponent(WithEffect, { id: 'a' }); expect(() => createComponent(Failing, {})).toThrow('boom'); createComponent(WithEffect, { id: 'b' }); });
    flush(); expect(log).toEqual(['render:a', 'render:a-leaf', 'render:b', 'render:b-leaf', 'effect:a', 'effect:b']);

    let subs = 0;
    const ws = watchedSignal(1, (on) => (subs += on ? 1 : -1)), cleaned = vi.fn(), runs = vi.fn();
    expect(() => createRoot(() => { onCleanup(cleaned); renderEffect(() => runs(ws.get())); effect(() => runs(ws.get())); throw new Error('root-init-boom'); })).toThrow('root-init-boom');
    expect([cleaned.mock.calls.length, runs.mock.calls.length, subs]).toEqual([1, 1, 0]);
    ws.set(2); flush(); expect([runs.mock.calls.length, subs]).toEqual([1, 0]);
  });

  it('handles self-disposal, disposed owners, DISPOSED propagation, ambient isolation, and throw rollbacks', () => {
    const subs = { a: 0, b: 0, c: 0 };
    const a = watchedSignal(1, (on) => (subs.a += on ? 1 : -1));
    const b = watchedSignal(2, (on) => (subs.b += on ? 1 : -1));
    const c = watchedSignal(3, (on) => (subs.c += on ? 1 : -1));
    const cleaned = vi.fn();
    const otherSeen = env.watch(() => a.get() + b.get() + c.get());
    env.root((stopSelf) => effect(() => {
      const av = a.get(), bv = b.get();
      if (av === 2) { stopSelf(); void c.get(); return cleaned; }
      return () => void bv;
    }));
    flush(); expect([subs, otherSeen]).toEqual([{ a: 1, b: 1, c: 1 }, [6]]);
    a.set(2); flush(); expect(cleaned).toHaveBeenCalledTimes(1);
    otherSeen.dispose(); expect(subs).toEqual({ a: 0, b: 0, c: 0 });
    const fresh = env.watch(() => a.get() + b.get() + c.get());
    b.set(20); c.set(30); flush(); expect(fresh).toEqual([7, 52]);
    fresh.dispose(); expect(subs).toEqual({ a: 0, b: 0, c: 0 });

    const s0 = signal(0), r0 = vi.fn();
    env.root((stop) => effect(() => (r0(s0.get()), () => stop())));
    flush(); s0.set(1); flush(); expect(r0).toHaveBeenCalledTimes(1);

    let deadOwner: Owner | null = null;
    env.root((d) => { deadOwner = getOwner(); d(); });
    const lateCleanup = vi.fn(), zombieEffect = vi.fn(), zombieRender = vi.fn(), s1 = signal(1);
    runWithOwner(deadOwner, () => { onCleanup(lateCleanup); effect(() => zombieEffect(s1.get())); renderEffect(() => zombieRender(s1.get())); });
    flush(); s1.set(2); flush();
    expect([lateCleanup.mock.calls.length, zombieEffect.mock.calls.length, zombieRender.mock.calls.length]).toEqual([1, 0, 0]);

    let wSubs = 0;
    const ws = watchedSignal(1, (on) => (wSubs += on ? 1 : -1));
    const dep = signal(0), childRuns = vi.fn(), childMounted = vi.fn();
    const Child = () => (renderEffect(() => childRuns(ws.get())), onMount(childMounted), null);
    let retained!: () => unknown;
    const stopMemo = env.root(() => { retained = memo(() => { const v = dep.get(); if (v > 0) createComponent(Child, {}); return v; }); });
    expect(retained()).toBe(0);
    stopMemo(); dep.set(1); expect(retained()).toBe(1);
    flush(); ws.set(2); flush();
    expect([wSubs, childRuns.mock.calls.length, childMounted.mock.calls.length]).toEqual([0, 0, 0]);

    const leaked = vi.fn();
    let innerOwner: Owner | null = null;
    env.root(() => {
      createRoot((dInner) => { innerOwner = getOwner(); onCleanup(() => { expect(getOwner()).toBeNull(); onCleanup(leaked); }); return dInner; }, null);
      dispose(innerOwner!);
    })();
    expect(leaked).not.toHaveBeenCalled();

    const compCleaned = vi.fn(), compRuns = vi.fn();
    const Failing = () => { onCleanup(compCleaned); renderEffect(() => compRuns(ws.get())); throw new Error('component-boom'); };
    env.root(() => expect(() => createComponent(Failing, {})).toThrow('component-boom'));
    expect([compCleaned.mock.calls.length, compRuns.mock.calls.length, wSubs]).toEqual([1, 1, 0]);
    ws.set(3); flush(); expect(compRuns).toHaveBeenCalledTimes(1);

    const memoCleaned = vi.fn(), memoRuns = vi.fn(), gate = signal(true);
    env.root(() => {
      const m = memo(() => { onCleanup(memoCleaned); renderEffect(() => memoRuns(ws.get())); if (gate.get()) throw new Error('memo-boom'); return 'ok'; });
      expect(() => m()).toThrow('memo-boom');
    });
    expect([memoCleaned.mock.calls.length, wSubs]).toEqual([1, 0]);
    ws.set(4); flush(); expect(memoRuns).toHaveBeenCalledTimes(1);
  });

  it('recovers when memo branch cleanup throws, writes a dependency, or skips a dirty upstream computed', () => {
    const branch = signal(1), cleanups: number[] = [];
    let throwOnce = true, read!: () => number;
    const stop = env.root(() => {
      read = memo(() => {
        const b = branch.get();
        onCleanup(() => { cleanups.push(b); if (b === 1 && throwOnce) { throwOnce = false; throw new Error('memo-cleanup-boom'); } });
        return b * 10;
      });
    });
    expect(read()).toBe(10);
    branch.set(2); expect(() => read()).toThrow('memo-cleanup-boom'); expect(cleanups).toEqual([1]);
    branch.set(3); expect(read()).toBe(30);
    stop(); expect(cleanups).toEqual([1, 3]);

    const makeWriteThrowMemo = (msg: string) => {
      const dep = signal(1);
      let armed = true, r!: () => number;
      env.root(() => { r = memo(() => { const v = dep.get(); onCleanup(() => { if (v === 1 && armed) { armed = false; dep.set(3); throw new Error(msg); } }); return v * 10; }); });
      return { dep, read: r };
    };
    const direct = makeWriteThrowMemo('cleanup-write-boom');
    expect(direct.read()).toBe(10);
    direct.dep.set(2); expect(() => direct.read()).toThrow('cleanup-write-boom'); expect(direct.read()).toBe(30);

    const nested = makeWriteThrowMemo('nested-cleanup-write-boom');
    const outer = computed(() => nested.read());
    expect(outer.get()).toBe(10); nested.dep.set(2); expect(outer.get()).toBe(30);

    for (const writeInCleanup of [false, true]) {
      env.subcase(() => {
        const s1 = signal(1), s2 = signal(1), d2 = computed(() => s2.get() * 10), seen: number[] = [];
        let armed = true;
        env.root(() => {
          const m = memo(() => {
            const a = s1.get(), b = d2.get();
            onCleanup(() => { if (armed) { armed = false; if (writeInCleanup) s2.set(3); throw new Error(writeInCleanup ? 'upstream-write-boom' : 'upstream-notified-boom'); } });
            return a + b;
          });
          effect(() => void seen.push(m()));
        });
        flush(); expect(seen).toEqual([11]);
        s1.set(2); s2.set(2);
        if (writeInCleanup) { flush(); expect(seen).toEqual([11, 32]); }
        else { expect(() => flush()).toThrow('upstream-notified-boom'); s2.set(3); flush(); expect(seen).toEqual([11, 32]); }
      });
    }
  });
});
