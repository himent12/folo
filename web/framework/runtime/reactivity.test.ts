// @vitest-environment happy-dom
// Reactivity utilities & props helpers: deep, snapshot, ReactiveMap, ReactiveSet, MediaQuery, Tween, defaults/splitProps.
import { describe, expect, it, vi } from 'vitest';
import { computed, deep, effect, flush, MediaQuery, memo, onCleanup, ReactiveMap, ReactiveSet, renderEffect, signal, snapshot, Tween } from 'fw';
import { bindable, bound, defaults, mergeProps, propMemo, PROXY, splitProps } from './component';
import { useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();
const isProxyObj = (o: object) => (o as Record<PropertyKey, unknown>)[PROXY];

describe('deep, snapshot, ReactiveMap & ReactiveSet', () => {
  it('tracks deep objects/arrays/deletes/string length and snapshots plain values', () => {
    const s = deep({ user: { name: 'a' }, list: [1, 2] });
    const names = env.watch(() => s.user.name), sums = env.watch(() => s.list.reduce((a, b) => a + b, 0));
    s.user.name = 'b'; s.list.push(3); flush(); s.list.splice(0, 1); flush(); s.list[0] = 10; flush();
    expect([names, sums]).toEqual([['a', 'b'], [3, 6, 5, 13]]);

    const rec = deep<Record<string, number>>({ a: 1 });
    const keys = env.watch(() => Object.keys(rec).join(',')), hasB = env.watch(() => 'b' in rec);
    rec.b = 2; flush(); delete rec.a; flush(); Reflect.deleteProperty(rec, 'toString'); flush();
    expect([keys, hasB, snapshot(rec)]).toEqual([['a', 'a,b', 'b'], [false, true], { b: 2 }]);

    const arr = deep(['x', 'y', 'z']), second = env.watch(() => arr[1]);
    (arr as unknown as { length: unknown }).length = '1'; flush();
    expect(second).toEqual(['y', undefined]);
  });

  it('tracks ReactiveMap/ReactiveSet per-key granularity, prunes unwatched keys, stays fresh, and handles special keys', () => {
    const objKey = { id: 1 };
    const m = new ReactiveMap<unknown, number>([['a', 1], [Number.NaN, 10], [0, 20], [objKey, 30]]);
    const s = new ReactiveSet<string>(['x']);
    const deleteSpy = env.spyOn(Map.prototype, 'delete');
    const deleted = (pred: (k: unknown) => boolean) => deleteSpy.mock.calls.filter(([k]) => pred(k)).length;

    const a1 = env.watch(() => m.get('a')), a2 = env.watch(() => m.get('a')), hasX = env.watch(() => s.has('x')), size = env.watch(() => m.size);
    m.set('b', 2); flush(); m.set('a', 5); flush(); m.delete('b'); flush(); s.add('y'); s.clear(); flush();
    expect([a1, hasX, size]).toEqual([[1, 5], [true, false], [4, 5, 5, 4]]);
    deleteSpy.mockClear(); a1.dispose(); expect(deleted((k) => k === 'a')).toBe(0);
    a2.dispose(); hasX.dispose(); expect([deleted((k) => k === 'a'), deleted((k) => k === 'x')]).toEqual([1, 1]);

    // Unwatched computed stays fresh and re-subscribes cleanly.
    const c = computed(() => m.get('a'));
    env.watch(() => c.get()).dispose();
    m.set('a', 9); expect(c.get()).toBe(9);
    const res = env.watch(() => c.get());
    m.set('a', 12); flush(); expect(res).toEqual([9, 12]);
    res.dispose();

    // Special keys (NaN, -0/+0, object) and memo same-key read without double-mount.
    const seenNan = env.watch(() => m.get(Number.NaN)), seenZero = env.watch(() => m.get(-0)), seenObj = env.watch(() => m.get(objKey));
    m.set(Number.NaN, 11); m.set(0, 21); m.set(objKey, 31); flush();
    expect([seenNan, seenZero, seenObj]).toEqual([[10, 11], [20, 21], [30, 31]]);
    let mounts = 0;
    env.root(() => { const r = memo(() => (mounts++, m.has('k') ? m.get('k') : null)); renderEffect(() => void r()); });
    expect(mounts).toBe(1);
    m.set('k', 1); flush(); expect(mounts).toBe(2);
    m.clear(); expect(m.size).toBe(0);
  });
});

describe('MediaQuery & Tween', () => {
  it('MediaQuery wraps bare queries, listens only while tracked, and invalidates unwatched changes', () => {
    const q0 = new MediaQuery('min-width: 1px');
    expect(typeof q0.current).toBe('boolean');

    const mq = env.stubMatchMedia(true);
    const q = new MediaQuery('(max-width: 767px)');
    expect([q.current, mq.listeners.size]).toEqual([true, 0]);
    const label = computed(() => (q.current ? 'phone' : 'desktop'));
    const s1 = env.watch(() => label.get());
    expect([s1, mq.listeners.size]).toEqual([['phone'], 1]);
    mq.set(false, true); flush(); expect(s1).toEqual(['phone', 'desktop']);
    s1.dispose(); expect(mq.listeners.size).toBe(0);
    mq.set(true);
    expect(env.watch(() => label.get())).toEqual(['phone']);
  });

  it('Tween eases, deduplicates rAF, handles Tween.of/cleanup/throws/NaN/custom interpolators', async () => {
    const t = new Tween(0, { duration: 20 });
    const done = t.set(10); expect(t.target).toBe(10); await done; expect(t.current).toBe(10);
    await t.set(20, { duration: 0 }); expect(t.current).toBe(20);

    const raf = env.stubRaf();
    const src = signal(10), reads = vi.fn(() => src.get());
    let tw!: Tween<number>;
    const d1 = env.root(() => { tw = Tween.of(reads, { duration: 100 }); });
    expect([reads.mock.calls.length, tw.current, raf.queue.size]).toEqual([1, 10, 0]);
    src.set(50); flush(); expect(raf.queue.size).toBe(1);
    const p1 = tw.set(50); expect(tw.set(50)).toBe(p1);
    d1(); expect(raf.queue.size).toBe(0);

    const std = new Tween(0, { duration: 100 }), stdDone = std.set(100);
    raf.step(50); expect(std.current).toBe(50);
    raf.step(50); await stdDone; expect([std.current, raf.queue.size]).toEqual([100, 0]);

    const throwing = new Tween(0, { duration: () => { throw new Error('boom'); } }), sibling = new Tween(0, { duration: 100 });
    void throwing.set(10); void sibling.set(100);
    expect(() => raf.step(50)).toThrow('boom'); expect(sibling.current).toBe(50);
    raf.step(50); expect(sibling.current).toBe(100);

    const nanT = new Tween(0, { duration: Number.NaN }); await nanT.set(7); expect(nanT.current).toBe(7);
    const custom = new Tween(0, { duration: 100 }), bump = custom.set(0, { interpolate: () => (x) => (x < 1 ? 42 : 0) });
    raf.step(50); expect(custom.current).toBe(42);
    raf.step(50); await bump; expect(custom.current).toBe(0);
  });
});

describe('defaults & splitProps static and Proxy paths', () => {
  it('uses static fast path for plain/getter/bound/null-proto props and Proxy path for dynamic/deep props', () => {
    const raw: { variant?: string; size?: string; count?: number; flag?: boolean; empty?: string; nil?: null; explicitUndef?: string; class?: string } = { variant: 'primary', count: 0, flag: false, empty: '', nil: null, explicitUndef: undefined, class: 'btn' };
    const p = defaults(raw, { variant: 'default', size: 'md', count: 5, explicitUndef: 'fb' });
    expect(isProxyObj(p)).toBeUndefined();
    expect(p).toEqual({ variant: 'primary', count: 0, flag: false, empty: '', nil: null, explicitUndef: 'fb', class: 'btn', size: 'md' });
    const [local, rest] = splitProps(p, ['variant', 'size', 'missing' as keyof typeof p]);
    expect([isProxyObj(rest), 'missing' in local, local, rest]).toEqual([undefined, true, { variant: 'primary', size: 'md', missing: undefined }, { count: 0, flag: false, empty: '', nil: null, explicitUndef: 'fb', class: 'btn' }]);

    const v = signal<string | undefined>(undefined), boundSig = signal<number | undefined>(undefined);
    const memoFn = vi.fn(() => `${v.get() ?? 'none'}!`), getterReads = vi.fn(() => 'lazy');
    const proto = { get label() { return v.get(); }, get derived() { return propMemo(this, 'derived', memoFn); } };
    const raw2 = Object.defineProperties({ unused: 'present' }, {
      label: Object.getOwnPropertyDescriptor(proto, 'label')!,
      derived: Object.getOwnPropertyDescriptor(proto, 'derived')!,
      num: Object.getOwnPropertyDescriptor(bound('num', boundSig), 'num')!,
    }) as { unused?: string; used?: string; label?: string; derived: string; num?: number };

    const p2 = defaults(raw2, { label: 'def', num: 10, get unused() { return getterReads(); }, get used() { return getterReads(); } });
    expect([memoFn.mock.calls.length, p2.unused, getterReads.mock.calls.length, p2.used, getterReads.mock.calls.length]).toEqual([0, 'present', 0, 'lazy', 1]);
    const [mine, rest2] = splitProps(p2, ['label', 'num']);
    expect([rest2.derived, raw2.derived, memoFn.mock.calls.length, Object.getOwnPropertySymbols(rest2)]).toEqual(['none!', 'none!', 1, []]);
    const b = bindable(mine, 'num', 99);
    expect(b.get()).toBe(10); b.set(42); expect([boundSig.get(), mine.num]).toEqual([42, 42]);

    const seen = env.watch(() => mine.label);
    v.set('hi'); flush(); v.set(undefined); flush(); expect(seen).toEqual(['def', 'hi', 'def']);

    const nullProto = Object.assign(Object.create(null), { a: 1, b: 2, c: 3 }) as { a: number; b: number; c: number };
    expect(splitProps(nullProto, ['a'], ['b'])).toEqual([{ a: 1 }, { b: 2 }, { c: 3 }]);

    const dyn = signal<Record<string, unknown>>({ a: 1, b: 2 });
    const [aPart, rDyn] = splitProps(defaults(mergeProps(() => dyn.get()), { c: 3 }), ['a']);
    const dynSeen = env.watch(() => `${aPart.a}:${Object.keys(rDyn).sort().join(',')}`);
    dyn.set({ a: 9, d: 4 }); flush(); expect(dynSeen).toEqual(['1:b,c', '9:c,d']);

    const dp = deep<{ x?: number; y: number }>({ y: 1 });
    const [xPart, yRest] = splitProps(defaults(dp, { x: 5 }), ['x']);
    const deepSeen = env.watch(() => `${xPart.x}:${yRest.y}`);
    dp.x = 7; dp.y = 2; flush(); expect(deepSeen).toEqual(['5:1', '7:2']);
  });
});
