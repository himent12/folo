// @vitest-environment happy-dom
// Core runtime & reactivity suite: signals, computeds, effects, batching, context, memo, deep, ReactiveMap/Set, MediaQuery, Tween, and props helpers.
import { describe, expect, it, vi } from 'vitest';
import {
  batch, computed, createContext, createRoot, dispose, effect, flush, getContext, getOwner, memo,
  onCleanup, onMount, renderEffect, runWithOwner, setContext, signal, tick, untrack, watchedSignal, type Owner,
} from './core';
import { deep, MediaQuery, ReactiveMap, ReactiveSet, snapshot, Tween } from 'fw';
import { bindable, bound, createComponent, defaults, mergeProps, propMemo, PROXY, splitProps } from './component';
import { compareJobs, sortJobs, type TreeNode } from './graph';
import { useRuntimeTest } from '../testing';

const env = useRuntimeTest();
const isProxyObj = (o: object) => (o as Record<PropertyKey, unknown>)[PROXY];

describe('signal, computed, effects, batching & context', () => {
  it('handles signals, equals:false, lazy glitch-free diamonds, dropped deps, errors, cycles, and stale NOTIFIED', () => {
    const s = signal(1); s.set(2); s.set((v) => v + 1);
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
    const which = signal(true), x = signal(1), y = signal(2);
    const fn = vi.fn(() => (which.get() ? x.get() : y.get())), c = computed(fn);
    env.watch(() => c.get()); which.set(false); flush();
    const count = fn.mock.calls.length;
    x.set(10); flush(); expect(fn).toHaveBeenCalledTimes(count);
    y.set(20); flush(); expect(c.peek()).toBe(20);
    const z = signal(0), errC = computed(() => { if (z.get() === 0) throw new Error('zero'); return z.get(); });
    expect(() => errC.get()).toThrow('zero'); z.set(1); expect(errC.get()).toBe(1);
    const cyc: { get(): number } = computed((): number => cyc.get() + 1);
    expect(() => cyc.get()).toThrow();
    const s2 = signal(1), doubled = computed(() => s2.get() * 2);
    const s1 = env.watch(() => doubled.get()); s2.set(2); s1.dispose(); flush();
    const s3 = env.watch(() => doubled.get()); s2.set(3); flush(); expect(s3).toEqual([4, 6]);
  });

  it('runs microtask/flush/tick, render before user, children-first cleanup, loop guard, untrack, onMount, batching & rollback', async () => {
    const s = signal(1), seen: number[] = [];
    env.root(() => effect(() => void seen.push(s.get())));
    expect(seen).toEqual([]); await Promise.resolve(); s.set(2); await tick(); expect(seen).toEqual([1, 2]);
    const s2 = signal(0), order: string[] = [];
    env.root(() => { effect(() => void order.push(`user ${s2.get()}`)); effect.pre(() => void order.push(`pre ${s2.get()}`)); renderEffect(() => void order.push(`render ${s2.get()}`)); });
    expect(order).toEqual(['pre 0', 'render 0']); flush(); s2.set(1); flush();
    expect(order).toEqual(['pre 0', 'render 0', 'user 0', 'pre 1', 'render 1', 'user 1']);
    const sc = signal(0), log: string[] = [];
    const d1 = env.root(() => effect(() => { const v = sc.get(); effect(() => () => log.push(`child ${v}`)); return () => log.push(`cleanup ${v}`); }));
    flush(); sc.set(1); flush(); d1(); expect(log).toEqual(['child 0', 'cleanup 0', 'child 1', 'cleanup 1']);
    const loop = signal(0); env.root(() => effect(() => loop.set(loop.get() + 1))); expect(() => flush()).toThrow(/1000/);
    const x = signal(1), y = signal(1), uRuns = vi.fn();
    env.root(() => effect(() => uRuns(x.get() + untrack(() => y.get()))));
    flush(); y.set(2); flush(); x.set(2); flush(); expect([uRuns.mock.calls.length, uRuns.mock.lastCall]).toEqual([2, [4]]);
    const mSig = signal(0), mLog: string[] = [];
    const dMount = env.root(() => onMount(() => (mLog.push(`mount ${mSig.get()}`), () => mLog.push('unmount'))));
    flush(); mSig.set(1); flush(); dMount(); expect(mLog).toEqual(['mount 0', 'unmount']);
    const a = signal(1), b = signal(10), sum = computed(() => a.get() + b.get()), bSeen = env.watch(() => sum.get());
    batch(() => { a.set(2); expect(sum.get()).toBe(12); flush(); expect(bSeen).toEqual([11]); batch(() => { b.set(20); flush(); }); expect(bSeen).toEqual([11]); a.set(3); });
    expect(bSeen).toEqual([11, 23]);
    const sb = signal(0), sbSeen = env.watch(() => sb.get());
    expect(() => batch(() => { sb.set(1); flush(); throw new Error('batch-boom'); })).toThrow('batch-boom');
    flush(); expect(sbSeen).toEqual([0, 1]);
    const fail = signal(true), childTick = signal(0), events: string[] = [];
    const stop = env.root(() => effect(() => { const f = fail.get(); events.push(`outer:${f}`); onCleanup(() => events.push(`clean:${f}`)); effect(() => void events.push(`child:${f}:${childTick.get()}`)); if (f) throw new Error('outer boom'); }));
    expect(() => flush()).toThrow('outer boom'); childTick.set(1); flush(); expect(events).toEqual(['outer:true', 'clean:true']);
    fail.set(false); flush(); stop(); expect(events).toEqual(['outer:true', 'clean:true', 'outer:false', 'child:false:1', 'clean:false']);
  });

  it('scopes context, memo cleanups, link reuse, tree-order flushing, bursts, and deterministic disposal', () => {
    const KEY = Symbol(), Theme = createContext('dark');
    let inChild: unknown, inSibling: unknown, themeSeen = '';
    const Child = () => ((inChild = getContext(KEY)), (themeSeen = Theme.get()), null);
    const Parent = () => (setContext(KEY, 'parent'), Theme.set('light'), createComponent(Child, {}), null);
    env.root(() => { createComponent(Parent, {}); createComponent(() => ((inSibling = getContext(KEY)), null), {}); });
    expect([inChild, inSibling, themeSeen]).toEqual(['parent', undefined, 'light']);
    const s = signal(0), cleanups: number[] = []; let read!: () => number;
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
      renderEffect(() => void branch()); env.root(() => renderEffect(() => void log.push(`nested ${sig.get()}`))); renderEffect(() => void log.push(`tail ${sig.get()}`));
    });
    flush(); show.set(false); flush(); show.set(true); flush(); log.length = 0; sig.set(1); flush();
    expect(log).toEqual(['memo 1', 'nested 1', 'tail 1']);
    const sigs = Array.from({ length: 260 }, (_, i) => signal(i)); let total = 0;
    env.root(() => { for (const q of sigs) renderEffect(() => { total += q.get(); }); });
    flush(); expect(total).toBe((259 * 260) / 2);
    let wSubs = 0; const ws = watchedSignal(1, (on) => (wSubs += on ? 1 : -1)), cleaned = vi.fn(), runs = vi.fn();
    expect(() => createRoot(() => { onCleanup(cleaned); renderEffect(() => runs(ws.get())); throw new Error('init-boom'); })).toThrow('init-boom');
    expect([cleaned.mock.calls.length, wSubs]).toEqual([1, 0]);
    let deadOwner: Owner | null = null; env.root((d) => { deadOwner = getOwner(); d(); });
    const lateClean = vi.fn(), zombie = vi.fn(), s1 = signal(1);
    runWithOwner(deadOwner, () => { onCleanup(lateClean); effect(() => zombie(s1.get())); });
    flush(); s1.set(2); flush(); expect([lateClean.mock.calls.length, zombie.mock.calls.length]).toEqual([1, 0]);
    const s0 = signal(0), r0 = vi.fn(); env.root((stop) => effect(() => (r0(s0.get()), () => stop())));
    flush(); s0.set(1); flush(); expect(r0).toHaveBeenCalledTimes(1);
    let innerOwner: Owner | null = null; const leaked = vi.fn();
    env.root(() => { createRoot((d) => { innerOwner = getOwner(); onCleanup(() => { expect(getOwner()).toBeNull(); onCleanup(leaked); }); return d; }, null); dispose(innerOwner!); })();
    expect(leaked).not.toHaveBeenCalled();
    const dep = signal(1); let armed = true, read2!: () => number;
    env.root(() => { read2 = memo(() => { const v = dep.get(); onCleanup(() => { if (v === 1 && armed) { armed = false; dep.set(3); throw new Error('memo-clean-boom'); } }); return v * 10; }); });
    expect(read2()).toBe(10); dep.set(2); expect(() => read2()).toThrow('memo-clean-boom'); expect(read2()).toBe(30);
  });
});

describe('deep, ReactiveMap/Set, MediaQuery, Tween & props helpers', () => {
  it('tracks deep objects/arrays/deletes/string length, snapshot, and per-key ReactiveMap/ReactiveSet', () => {
    const s = deep({ user: { name: 'a' }, list: [1, 2] });
    const names = env.watch(() => s.user.name), sums = env.watch(() => s.list.reduce((a, b) => a + b, 0));
    s.user.name = 'b'; s.list.push(3); flush(); s.list.splice(0, 1); flush(); s.list[0] = 10; flush();
    expect([names, sums]).toEqual([['a', 'b'], [3, 6, 5, 13]]);
    const rec = deep<Record<string, number>>({ a: 1 });
    const keys = env.watch(() => Object.keys(rec).join(',')), hasB = env.watch(() => 'b' in rec);
    rec.b = 2; flush(); delete rec.a; flush(); Reflect.deleteProperty(rec, 'toString'); flush();
    expect([keys, hasB, snapshot(rec)]).toEqual([['a', 'a,b', 'b'], [false, true], { b: 2 }]);
    const arr = deep(['x', 'y', 'z']), second = env.watch(() => arr[1]);
    (arr as unknown as { length: unknown }).length = '1'; flush(); expect(second).toEqual(['y', undefined]);

    const objKey = { id: 1 }, m = new ReactiveMap<unknown, number>([['a', 1], [Number.NaN, 10], [0, 20], [objKey, 30]]), set = new ReactiveSet<string>(['x']);
    const deleteSpy = env.spyOn(Map.prototype, 'delete');
    const deleted = (pred: (k: unknown) => boolean) => deleteSpy.mock.calls.filter(([k]) => pred(k)).length;
    const a1 = env.watch(() => m.get('a')), a2 = env.watch(() => m.get('a')), hasX = env.watch(() => set.has('x')), size = env.watch(() => m.size);
    m.set('b', 2); flush(); m.set('a', 5); flush(); m.delete('b'); flush(); set.add('y'); set.clear(); flush();
    expect([a1, hasX, size]).toEqual([[1, 5], [true, false], [4, 5, 5, 4]]);
    deleteSpy.mockClear(); a1.dispose(); expect(deleted((k) => k === 'a')).toBe(0);
    a2.dispose(); hasX.dispose(); expect([deleted((k) => k === 'a'), deleted((k) => k === 'x')]).toEqual([1, 1]);
    const c = computed(() => m.get('a')); env.watch(() => c.get()).dispose();
    m.set('a', 9); expect(c.get()).toBe(9);
    const res = env.watch(() => c.get()); m.set('a', 12); flush(); expect(res).toEqual([9, 12]); res.dispose();
    const seenNan = env.watch(() => m.get(Number.NaN)), seenZero = env.watch(() => m.get(-0)), seenObj = env.watch(() => m.get(objKey));
    m.set(Number.NaN, 11); m.set(0, 21); m.set(objKey, 31); flush();
    expect([seenNan, seenZero, seenObj]).toEqual([[10, 11], [20, 21], [30, 31]]);
    let mounts = 0; env.root(() => { const r = memo(() => (mounts++, m.has('k') ? m.get('k') : null)); renderEffect(() => void r()); });
    expect(mounts).toBe(1); m.set('k', 1); flush(); expect(mounts).toBe(2); m.clear(); expect(m.size).toBe(0);
  });

  it('handles MediaQuery listening/invalidation, Tween easing/rAF/errors/NaN, and defaults/splitProps static & Proxy paths', async () => {
    expect(typeof new MediaQuery('min-width: 1px').current).toBe('boolean');
    const mq = env.stubMatchMedia(true), q = new MediaQuery('(max-width: 767px)');
    expect([q.current, mq.listeners.size]).toEqual([true, 0]);
    const label = computed(() => (q.current ? 'phone' : 'desktop')), s1 = env.watch(() => label.get());
    expect([s1, mq.listeners.size]).toEqual([['phone'], 1]);
    mq.set(false, true); flush(); expect(s1).toEqual(['phone', 'desktop']);
    s1.dispose(); expect(mq.listeners.size).toBe(0); mq.set(true); expect(env.watch(() => label.get())).toEqual(['phone']);

    const t = new Tween(0, { duration: 20 }), done = t.set(10); expect(t.target).toBe(10); await done; expect(t.current).toBe(10);
    await t.set(20, { duration: 0 }); expect(t.current).toBe(20);
    const raf = env.stubRaf(), src = signal(10), reads = vi.fn(() => src.get()); let tw!: Tween<number>;
    const d1 = env.root(() => { tw = Tween.of(reads, { duration: 100 }); });
    expect([reads.mock.calls.length, tw.current, raf.queue.size]).toEqual([1, 10, 0]);
    src.set(50); flush(); expect(raf.queue.size).toBe(1);
    const p1 = tw.set(50); expect(tw.set(50)).toBe(p1); d1(); expect(raf.queue.size).toBe(0);
    const std = new Tween(0, { duration: 100 }), stdDone = std.set(100);
    raf.step(50); expect(std.current).toBe(50); raf.step(50); await stdDone; expect([std.current, raf.queue.size]).toEqual([100, 0]);
    const throwing = new Tween(0, { duration: () => { throw new Error('boom'); } }), sibling = new Tween(0, { duration: 100 });
    void throwing.set(10); void sibling.set(100);
    expect(() => raf.step(50)).toThrow('boom'); expect(sibling.current).toBe(50); raf.step(50); expect(sibling.current).toBe(100);
    await new Tween(0, { duration: Number.NaN }).set(7);
    const custom = new Tween(0, { duration: 100 }), bump = custom.set(0, { interpolate: () => (x) => (x < 1 ? 42 : 0) });
    raf.step(50); expect(custom.current).toBe(42); raf.step(50); await bump; expect(custom.current).toBe(0);

    const raw: { variant?: string; size?: string; count?: number; flag?: boolean; empty?: string; nil?: null; explicitUndef?: string; class?: string } = { variant: 'primary', count: 0, flag: false, empty: '', nil: null, explicitUndef: undefined, class: 'btn' };
    const p = defaults(raw, { variant: 'default', size: 'md', count: 5, explicitUndef: 'fb' });
    expect([isProxyObj(p), p]).toEqual([undefined, { variant: 'primary', count: 0, flag: false, empty: '', nil: null, explicitUndef: 'fb', class: 'btn', size: 'md' }]);
    const [local, rest] = splitProps(p, ['variant', 'size', 'missing' as keyof typeof p]);
    expect([isProxyObj(rest), 'missing' in local, local, rest]).toEqual([undefined, true, { variant: 'primary', size: 'md', missing: undefined }, { count: 0, flag: false, empty: '', nil: null, explicitUndef: 'fb', class: 'btn' }]);
    const v = signal<string | undefined>(undefined), boundSig = signal<number | undefined>(undefined), memoFn = vi.fn(() => `${v.get() ?? 'none'}!`), getterReads = vi.fn(() => 'lazy');
    const proto = { get label() { return v.get(); }, get derived() { return propMemo(this, 'derived', memoFn); } };
    const raw2 = Object.defineProperties({ unused: 'present' }, { label: Object.getOwnPropertyDescriptor(proto, 'label')!, derived: Object.getOwnPropertyDescriptor(proto, 'derived')!, num: Object.getOwnPropertyDescriptor(bound('num', boundSig), 'num')! }) as { unused?: string; used?: string; label?: string; derived: string; num?: number };
    const p2 = defaults(raw2, { label: 'def', num: 10, get unused() { return getterReads(); }, get used() { return getterReads(); } });
    expect([memoFn.mock.calls.length, p2.unused, getterReads.mock.calls.length, p2.used, getterReads.mock.calls.length]).toEqual([0, 'present', 0, 'lazy', 1]);
    const [mine, rest2] = splitProps(p2, ['label', 'num']);
    expect([rest2.derived, raw2.derived, memoFn.mock.calls.length, Object.getOwnPropertySymbols(rest2)]).toEqual(['none!', 'none!', 1, []]);
    const b = bindable(mine, 'num', 99); expect(b.get()).toBe(10); b.set(42); expect([boundSig.get(), mine.num]).toEqual([42, 42]);
    const vSeen = env.watch(() => mine.label); v.set('hi'); flush(); v.set(undefined); flush(); expect(vSeen).toEqual(['def', 'hi', 'def']);
    const nullProto = Object.assign(Object.create(null), { a: 1, b: 2, c: 3 }) as { a: number; b: number; c: number };
    expect(splitProps(nullProto, ['a'], ['b'])).toEqual([{ a: 1 }, { b: 2 }, { c: 3 }]);
    const dyn = signal<Record<string, unknown>>({ a: 1, b: 2 });
    const [aPart, rDyn] = splitProps(defaults(mergeProps(() => dyn.get()), { c: 3 }), ['a']);
    const dynSeen = env.watch(() => `${aPart.a}:${Object.keys(rDyn).sort().join(',')}`);
    dyn.set({ a: 9, d: 4 }); flush(); expect(dynSeen).toEqual(['1:b,c', '9:c,d']);
    const dp = deep<{ x?: number; y: number }>({ y: 1 }), [xPart, yRest] = splitProps(defaults(dp, { x: 5 }), ['x']);
    const deepSeen = env.watch(() => `${xPart.x}:${yRest.y}`); dp.x = 7; dp.y = 2; flush(); expect(deepSeen).toEqual(['5:1', '7:2']);
  });
});
