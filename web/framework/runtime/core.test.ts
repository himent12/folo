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
    s.set(2); s.set((v) => v + 1);
    expect([s.get(), s.peek()]).toEqual([3, 3]);

    const runs = vi.fn(), raw = signal({ n: 1 }, { equals: false }), rawRuns = vi.fn();
    env.root(() => { effect(() => runs(s.get())); effect(() => rawRuns(raw.get())); });
    flush(); s.set(3); raw.set(raw.peek()); flush();
    expect([runs.mock.calls.length, rawRuns.mock.calls.length]).toEqual([1, 2]);

    const a = signal(1), b = computed(() => a.get() + 1), m = computed(() => a.get() * 10);
    const d = vi.fn(() => `${b.get()}/${m.get()}`), dc = computed(d);
    expect(d).not.toHaveBeenCalled();
    const seen = env.watch(() => dc.get());
    a.set(2); a.set(3); flush();
    expect([seen, d.mock.calls.length]).toEqual([['2/10', '4/30'], 2]);

    const n = signal(1), parity = computed(() => n.get() % 2), pRuns = vi.fn();
    env.root(() => effect(() => pRuns(parity.get())));
    flush(); n.set(3); flush(); n.set(4); flush();
    expect(pRuns).toHaveBeenCalledTimes(2);
  });

  it('drops unread deps, rethrows until source changes, detects cycles, and clears stale NOTIFIED on unsub', () => {
    const which = signal(true), a = signal(1), b = signal(2);
    const fn = vi.fn(() => (which.get() ? a.get() : b.get())), c = computed(fn);
    env.watch(() => c.get());
    which.set(false); flush();
    const count = fn.mock.calls.length;
    a.set(10); flush(); expect(fn).toHaveBeenCalledTimes(count);
    b.set(20); flush(); expect(c.peek()).toBe(20);

    const z = signal(0), errC = computed(() => { if (z.get() === 0) throw new Error('zero'); return z.get(); });
    expect(() => errC.get()).toThrow('zero');
    z.set(1); expect(errC.get()).toBe(1);

    const cyc: { get(): number } = computed((): number => cyc.get() + 1);
    expect(() => cyc.get()).toThrow();

    const s = signal(1), doubled = computed(() => s.get() * 2);
    const s1 = env.watch(() => doubled.get());
    s.set(2); s1.dispose(); flush();
    const s2 = env.watch(() => doubled.get());
    s.set(3); flush(); expect(s2).toEqual([4, 6]);
  });
});

describe('effects, batching & rollback', () => {
  it('runs microtask/flush/tick, render before user, children-first cleanup, loop guard, untrack, and onMount', async () => {
    const s = signal(1), seen: number[] = [];
    env.root(() => effect(() => void seen.push(s.get())));
    expect(seen).toEqual([]);
    await Promise.resolve(); s.set(2); await tick(); expect(seen).toEqual([1, 2]);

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
      effect(() => () => log.push(`child ${v}`));
      return () => log.push(`cleanup ${v}`);
    }));
    flush(); sc.set(1); flush(); d1();
    expect(log).toEqual(['child 0', 'cleanup 0', 'child 1', 'cleanup 1']);

    const loop = signal(0);
    env.root(() => effect(() => loop.set(loop.get() + 1)));
    expect(() => flush()).toThrow(/1000/);

    const x = signal(1), y = signal(1), uRuns = vi.fn();
    env.root(() => effect(() => uRuns(x.get() + untrack(() => y.get()))));
    flush(); y.set(2); flush(); x.set(2); flush();
    expect([uRuns.mock.calls.length, uRuns.mock.lastCall]).toEqual([2, [4]]);

    const mSig = signal(0), mLog: string[] = [];
    const dMount = env.root(() => onMount(() => (mLog.push(`mount ${mSig.get()}`), () => mLog.push('unmount'))));
    flush(); mSig.set(1); flush(); dMount();
    expect(mLog).toEqual(['mount 0', 'unmount']);
  });

  it('defers flush() across nested batches, restores batchDepth on throw, and rolls back throwing effects', () => {
    const a = signal(1), b = signal(10), sum = computed(() => a.get() + b.get());
    const seen = env.watch(() => sum.get());
    batch(() => {
      a.set(2); expect(sum.get()).toBe(12); flush(); expect(seen).toEqual([11]);
      batch(() => { b.set(20); flush(); });
      expect(seen).toEqual([11]);
      a.set(3);
    });
    expect(seen).toEqual([11, 23]);

    const s = signal(0), seen2 = env.watch(() => s.get());
    expect(() => batch(() => { s.set(1); flush(); throw new Error('batch-boom'); })).toThrow('batch-boom');
    flush(); expect(seen2).toEqual([0, 1]);

    const fail = signal(true), childTick = signal(0), events: string[] = [];
    const stop = env.root(() => effect(() => {
      const f = fail.get();
      events.push(`outer:${f}`);
      onCleanup(() => events.push(`clean:${f}`));
      effect(() => void events.push(`child:${f}:${childTick.get()}`));
      if (f) throw new Error('outer boom');
    }));
    expect(() => flush()).toThrow('outer boom');
    childTick.set(1); flush();
    expect(events).toEqual(['outer:true', 'clean:true']);
    fail.set(false); flush(); stop();
    expect(events).toEqual(['outer:true', 'clean:true', 'outer:false', 'child:false:1', 'clean:false']);
  });
});

describe('context, memo, tree-order flushing & deterministic disposal', () => {
  it('scopes context, owns memo cleanups, reuses links, and sorts/flushes in tree order', () => {
    const KEY = Symbol(), Theme = createContext('dark');
    let inChild: unknown, inSibling: unknown, themeSeen = '';
    const Child = () => ((inChild = getContext(KEY)), (themeSeen = Theme.get()), null);
    const Parent = () => (setContext(KEY, 'parent'), Theme.set('light'), createComponent(Child, {}), null);
    env.root(() => { createComponent(Parent, {}); createComponent(() => ((inSibling = getContext(KEY)), null), {}); });
    expect([inChild, inSibling, themeSeen]).toEqual(['parent', undefined, 'light']);

    const s = signal(0), cleanups: number[] = [];
    let read!: () => number;
    env.root(() => { read = memo(() => { const v = s.get(); onCleanup(() => cleanups.push(v)); return v; }); });
    expect(read()).toBe(0); s.set(1); expect([read(), cleanups]).toEqual([1, [0]]);

    const a = signal(1), b = signal(2);
    env.root(() => effect(() => void (a.get(), b.get())));
    flush(); const link = (a as unknown as { _targets: unknown })._targets;
    a.set(2); flush(); expect((a as unknown as { _targets: unknown })._targets).toBe(link);

    const refPath = (n: TreeNode): number[] => { const out: number[] = []; for (let o: TreeNode | null = n; o !== null; o = o._parent) out.push(o._id); return out.reverse(); };
    const refCmp = (x: TreeNode, y: TreeNode) => { const px = refPath(x), py = refPath(y); for (let i = 0; i < Math.min(px.length, py.length); i++) if (px[i] !== py[i]) return px[i]! - py[i]!; return px.length - py.length; };
    const mk = (id: number, parent: TreeNode | null): TreeNode => ({ _id: id, _parent: parent, _depth: parent === null ? 0 : parent._depth + 1 });
    const r1 = mk(1, null), r2 = mk(2, null), c1 = mk(3, r1), c2 = mk(4, r1), m = mk(5, c1), mChild = mk(6, m), r2c = mk(7, r2);
    const nodes = [r1, r2, c1, c2, m, mChild, r2c];
    for (const x of nodes) for (const y of nodes) expect(compareJobs(x, y)).toBe(refCmp(x, y));
    const rev = [...nodes].reverse(); sortJobs(rev); expect(rev).toEqual([...nodes].sort(refCmp));

    const sig = signal(0), show = signal(true), log: string[] = [];
    env.root(() => {
      const branch = memo(() => (!show.get() ? null : (renderEffect(() => void log.push(`memo ${sig.get()}`)), 1)));
      renderEffect(() => void branch());
      env.root(() => renderEffect(() => void log.push(`nested ${sig.get()}`)));
      renderEffect(() => void log.push(`tail ${sig.get()}`));
    });
    flush(); show.set(false); flush(); show.set(true); flush(); log.length = 0;
    sig.set(1); flush(); expect(log).toEqual(['memo 1', 'nested 1', 'tail 1']);
  });

  it('handles burst flushes, self/dead-owner disposal, throw rollbacks, and memo cleanup throw recovery', () => {
    const sigs = Array.from({ length: 260 }, (_, i) => signal(i));
    let total = 0;
    env.root(() => { for (const s of sigs) renderEffect(() => { total += s.get(); }); });
    flush(); expect(total).toBe((259 * 260) / 2);

    let wSubs = 0;
    const ws = watchedSignal(1, (on) => (wSubs += on ? 1 : -1)), cleaned = vi.fn(), runs = vi.fn();
    expect(() => createRoot(() => { onCleanup(cleaned); renderEffect(() => runs(ws.get())); throw new Error('init-boom'); })).toThrow('init-boom');
    expect([cleaned.mock.calls.length, wSubs]).toEqual([1, 0]);

    let deadOwner: Owner | null = null;
    env.root((d) => { deadOwner = getOwner(); d(); });
    const lateClean = vi.fn(), zombie = vi.fn(), s1 = signal(1);
    runWithOwner(deadOwner, () => { onCleanup(lateClean); effect(() => zombie(s1.get())); });
    flush(); s1.set(2); flush(); expect([lateClean.mock.calls.length, zombie.mock.calls.length]).toEqual([1, 0]);

    const s0 = signal(0), r0 = vi.fn();
    env.root((stop) => effect(() => (r0(s0.get()), () => stop())));
    flush(); s0.set(1); flush(); expect(r0).toHaveBeenCalledTimes(1);

    let innerOwner: Owner | null = null;
    const leaked = vi.fn();
    env.root(() => {
      createRoot((d) => { innerOwner = getOwner(); onCleanup(() => { expect(getOwner()).toBeNull(); onCleanup(leaked); }); return d; }, null);
      dispose(innerOwner!);
    })();
    expect(leaked).not.toHaveBeenCalled();

    const dep = signal(1);
    let armed = true, read!: () => number;
    env.root(() => { read = memo(() => { const v = dep.get(); onCleanup(() => { if (v === 1 && armed) { armed = false; dep.set(3); throw new Error('memo-clean-boom'); } }); return v * 10; }); });
    expect(read()).toBe(10);
    dep.set(2); expect(() => read()).toThrow('memo-clean-boom'); expect(read()).toBe(30);
  });
});
