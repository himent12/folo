// @vitest-environment happy-dom
// Reactivity utilities & props helpers: deep, snapshot, ReactiveMap, ReactiveSet, MediaQuery, Tween, defaults/splitProps.
import { describe, expect, it, vi } from 'vitest';
import { computed, deep, effect, flush, MediaQuery, memo, onCleanup, ReactiveMap, ReactiveSet, renderEffect, signal, snapshot, Tween } from 'fw';
import { bindable, bound, defaults, mergeProps, propMemo, PROXY, splitProps } from './component';
import { useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();
const isProxyObj = (o: object) => (o as Record<PropertyKey, unknown>)[PROXY];

describe('deep & snapshot', () => {
  it('tracks nested objects, array mutations, key add/delete, ignores inherited deletes, handles string length, and snapshots', () => {
    const s = deep({ user: { name: 'a' }, list: [1, 2] });
    const names = env.watch(() => s.user.name);
    const sums = env.watch(() => s.list.reduce((a, b) => a + b, 0));
    const lens = env.watch(() => s.list.length);
    s.user.name = 'b'; s.list.push(3); flush();
    s.list.splice(0, 1); flush();
    s.list[0] = 10; flush();
    expect([names, sums, lens]).toEqual([['a', 'b'], [3, 6, 5, 13], [2, 3, 2]]);

    const rec = deep<Record<string, number>>({ a: 1 });
    const keys = env.watch(() => Object.keys(rec).join(','));
    const hasB = env.watch(() => 'b' in rec);
    rec.b = 2; flush(); delete rec.a; flush();
    expect([keys, hasB, snapshot(rec)]).toEqual([['a', 'a,b', 'b'], [false, true], { b: 2 }]);

    const obj = deep<{ a: number }>({ a: 1 });
    let objRuns = 0;
    env.root(() => effect(() => { Object.keys(obj); objRuns++; }));
    flush(); Reflect.deleteProperty(obj, 'toString'); flush();
    expect(objRuns).toBe(1);

    const arr = deep(['x', 'y', 'z']);
    const seenSecond = env.watch(() => arr[1]);
    (arr as unknown as { length: unknown }).length = '1'; flush();
    expect(seenSecond).toEqual(['y', undefined]);
  });
});

describe('ReactiveMap / ReactiveSet', () => {
  it('tracks per-key reads/size/iteration, prunes unsubscribed key signals, and keeps unwatched computeds fresh', () => {
    const m = new ReactiveMap<string, number>([['a', 1]]);
    const a = env.watch(() => m.get('a')), b = env.watch(() => m.has('b')), size = env.watch(() => m.size);
    m.set('b', 2); flush(); m.set('a', 5); flush(); m.delete('b'); flush();
    expect([a, b, size]).toEqual([[1, 5], [false, true, false], [1, 2, 2, 1]]);

    const s = new ReactiveSet<number>();
    const has1 = env.watch(() => s.has(1)), all = env.watch(() => [...s].join(','));
    s.add(1); flush(); s.add(2); flush(); s.clear(); flush();
    expect([has1, all]).toEqual([[false, true, false], ['', '1', '1,2', '']]);

    const deleteSpy = env.spyOn(Map.prototype, 'delete');
    const setSpy = env.spyOn(Map.prototype, 'set');
    const m2 = new ReactiveMap<string, number>([['a', 1]]), s2 = new ReactiveSet<string>(['x']);
    setSpy.mockClear();
    const looseMap = computed(() => m2.get('loose')), looseSet = computed(() => s2.has('loose'));
    expect([looseMap.get(), looseSet.get(), setSpy.mock.calls.filter(([k]) => k === 'loose').length]).toEqual([undefined, false, 0]);
    m2.set('loose', 7); s2.add('loose');
    expect([looseMap.get(), looseSet.get()]).toEqual([7, true]);

    const seenA1 = env.watch(() => m2.get('a')), seenX1 = env.watch(() => s2.has('x'));
    const seenA2 = env.watch(() => m2.get('a')), seenX2 = env.watch(() => s2.has('x'));
    deleteSpy.mockClear(); seenA1.dispose(); seenX1.dispose();
    expect(deleteSpy.mock.calls.filter(([k]) => k === 'a' || k === 'x')).toHaveLength(0);
    m2.set('a', 2); s2.delete('x'); flush();
    expect([seenA1, seenA2, seenX1, seenX2]).toEqual([[1], [1, 2], [true], [true, false]]);
    deleteSpy.mockClear(); seenA2.dispose(); seenX2.dispose();
    expect([deleteSpy.mock.calls.filter(([k]) => k === 'a').length, deleteSpy.mock.calls.filter(([k]) => k === 'x').length]).toEqual([1, 1]);
    const seenA3 = env.watch(() => m2.get('a')); m2.set('a', 3); flush(); expect(seenA3).toEqual([2, 3]);
  });

  it('keeps computeds/memos fresh across watch/unwatch cycles and preserves per-key granularity', () => {
    const deleteSpy = env.spyOn(Map.prototype, 'delete');
    const deleted = (k: unknown) => deleteSpy.mock.calls.filter(([x]) => x === k).length;
    const m = new ReactiveMap<string, number>([['a', 1]]);
    let cRuns = 0;
    const c = computed(() => (cRuns++, m.get('a')));
    const out1 = env.watch(() => c.get());
    expect([out1, cRuns]).toEqual([[1], 1]);
    m.set('b', 10); flush(); expect(cRuns).toBe(1);
    deleteSpy.mockClear(); out1.dispose(); expect(deleted('a')).toBe(1);
    m.set('a', 2); expect(c.get()).toBe(2); m.set('a', 3);
    const out2 = env.watch(() => m.get('a')), out3 = env.watch(() => c.get());
    expect([out2, out3]).toEqual([[3], [3]]);
    m.set('a', 4); flush(); expect([out2, out3]).toEqual([[3, 4], [3, 4]]);
    deleteSpy.mockClear(); out2.dispose(); expect(deleted('a')).toBe(0);
    m.set('a', 5); flush(); expect(out3).toEqual([3, 4, 5]);
    out3.dispose(); expect(deleted('a')).toBe(1);

    let branchRuns = 0;
    const outMemo: (number | undefined)[] = [];
    const dMemo = env.root(() => { const read = memo(() => (branchRuns++, m.get('target'))); effect(() => void outMemo.push(read())); });
    flush(); expect(branchRuns).toBe(1);
    m.set('unrelated', 99); flush(); expect(branchRuns).toBe(1);
    m.set('target', 42); flush(); expect([branchRuns, outMemo]).toEqual([2, [undefined, 42]]);
    deleteSpy.mockClear(); dMemo(); expect(deleted('target')).toBe(1);

    // Re-subscribe after unwatched mutation on Map and Set.
    const map = new ReactiveMap<string, number>([['a', 1]]);
    const positive = computed(() => (map.get('a') ?? 0) > 0);
    env.watch(() => positive.get()).dispose();
    map.set('a', 2);
    const mapSeen = env.watch(() => positive.get());
    expect(mapSeen).toEqual([true]);
    map.set('a', 0); flush(); expect(mapSeen).toEqual([true, false]);

    const set = new ReactiveSet<string>(['x']);
    const hasX = computed(() => set.has('x'));
    env.watch(() => hasX.get()).dispose();
    set.delete('x');
    const setSeen = env.watch(() => hasX.get());
    expect(setSeen).toEqual([false]);
    set.add('x'); flush(); expect(setSeen).toEqual([false, true]);
  });

  it('avoids double-mounting memos on same-key collisions and handles special keys, delete, and clear', () => {
    const deleteSpy = env.spyOn(Map.prototype, 'delete');
    const deleted = (pred: (k: unknown) => boolean) => deleteSpy.mock.calls.filter(([k]) => pred(k)).length;
    const objKey = { id: 1 };
    const m = new ReactiveMap<unknown, number>([['k', 1], [Number.NaN, 10], [0, 20], [objKey, 30]]);

    let singleMounts = 0, singleCleanups = 0, parentMounts = 0, parentCleanups = 0, sib1Mounts = 0, sib2Mounts = 0, sibCleanups = 0;
    const singleOut: (number | null)[] = [], childOut: (number | undefined)[] = [];
    const dSingle = env.root(() => { const r = memo(() => (singleMounts++, onCleanup(() => singleCleanups++), m.has('k') ? m.get('k')! : null)); renderEffect(() => void singleOut.push(r())); });
    const dParent = env.root(() => { const r = memo(() => (parentMounts++, onCleanup(() => parentCleanups++), renderEffect(() => void childOut.push(m.get('p'))), m.get('p'))); renderEffect(() => void r()); });
    const dSibs = env.root(() => {
      const r1 = memo(() => (sib1Mounts++, onCleanup(() => sibCleanups++), m.get('s')));
      const r2 = memo(() => (sib2Mounts++, onCleanup(() => sibCleanups++), m.get('s')));
      renderEffect(() => void (r1(), r2()));
    });
    expect([singleMounts, singleCleanups, parentMounts, parentCleanups, sib1Mounts, sib2Mounts, sibCleanups]).toEqual([1, 0, 1, 0, 1, 1, 0]);
    expect([singleOut, childOut]).toEqual([[1], [undefined]]);

    m.set('k', 2); m.set('p', 3); m.set('s', 4); flush();
    expect([singleOut, parentMounts, childOut.at(-1), sib1Mounts, sib2Mounts]).toEqual([[1, 2], 2, 3, 2, 2]);
    deleteSpy.mockClear(); dSingle(); dParent(); dSibs();
    for (const key of ['k', 'p', 's']) expect(deleted((k) => k === key)).toBe(1);

    let eagerMounts = 0, eagerCleanups = 0;
    const dEager = env.root(() => {
      const r = memo(() => (eagerMounts++, onCleanup(() => eagerCleanups++), m.set('other', 99), m.get('watched')));
      m.set('other2', 100); renderEffect(() => void r());
    });
    expect([eagerMounts, eagerCleanups]).toEqual([1, 0]);
    dEager();

    let unwatchedRuns = 0;
    const box = computed(() => (unwatchedRuns++, { v: m.get('watched') }));
    const firstBox = box.get();
    m.set('unrelated_key', 123);
    expect(box.get()).toBe(firstBox);
    expect(unwatchedRuns).toBe(1);
    m.set('watched', 77);
    expect([box.get(), unwatchedRuns]).toEqual([{ v: 77 }, 2]);

    let survRuns = 0;
    env.root(() => {
      const r1 = memo(() => m.get('coll2')), r2 = memo(() => (survRuns++, m.get('coll2')));
      const dA = env.root(() => renderEffect(() => void r1())), dB = env.root(() => renderEffect(() => void r2()));
      deleteSpy.mockClear(); dA(); expect(deleted((k) => k === 'coll2')).toBe(0);
      m.set('coll2', 55); flush(); expect(survRuns).toBe(2);
      deleteSpy.mockClear(); dB(); expect(deleted((k) => k === 'coll2')).toBe(1);
    });

    const seenNan = env.watch(() => m.get(Number.NaN)), seenZero = env.watch(() => m.get(-0)), seenObj = env.watch(() => m.get(objKey));
    m.set(Number.NaN, 11); flush(); expect([seenNan, seenZero, seenObj]).toEqual([[10, 11], [20], [30]]);
    m.set(0, 21); flush(); expect([seenZero, seenObj]).toEqual([[20, 21], [30]]);
    m.set(objKey, 31); flush(); expect(seenObj).toEqual([30, 31]);
    deleteSpy.mockClear(); seenNan.dispose(); seenZero.dispose(); seenObj.dispose();
    expect([deleted((k) => Number.isNaN(k as number)), deleted((k) => k === 0), deleted((k) => k === objKey)]).toEqual([1, 1, 1]);

    const looseMap = computed(() => m.get('k')), rs = new ReactiveSet<string>(['u', 'v']);
    const looseU = computed(() => rs.has('u')), looseV = computed(() => rs.has('v'));
    expect([looseMap.get(), looseU.get(), looseV.get()]).toEqual([2, true, true]);
    m.delete('k'); expect(looseMap.get()).toBeUndefined();
    m.set('k', 9); expect(looseMap.get()).toBe(9);
    m.clear(); expect(looseMap.get()).toBeUndefined();
    rs.delete('u'); expect([looseU.get(), looseV.get()]).toEqual([false, true]);
    rs.clear(); expect(looseV.get()).toBe(false);
  });
});

describe('MediaQuery & Tween', () => {
  it('MediaQuery wraps bare queries, listens only while tracked, and invalidates unwatched changes', () => {
    const q0 = new MediaQuery('min-width: 1px');
    expect([typeof q0.current, q0.current, computed(() => q0.current).get()]).toEqual(['boolean', matchMedia('(min-width: 1px)').matches, q0.current]);

    const mq = env.stubMatchMedia(true);
    const q = new MediaQuery('(max-width: 767px)');
    expect([q.current, mq.listeners.size]).toEqual([true, 0]);
    const seen = env.watch(() => q.current);
    expect(mq.listeners.size).toBe(1);
    mq.set(false, true); flush(); expect(seen).toEqual([true, false]);
    seen.dispose(); expect(mq.listeners.size).toBe(0);

    const loose = computed(() => (q.current ? 'phone' : 'wide'));
    expect([loose.get(), mq.listeners.size]).toEqual(['wide', 0]);
    for (let visit = 0; visit < 5; visit++) {
      const c = computed(() => (q.current ? 'phone' : 'wide')), s = env.watch(() => c.get());
      expect(mq.listeners.size).toBe(1);
      mq.set(!q.peek(), true); flush(); expect(s).toHaveLength(2);
      s.dispose(); expect(mq.listeners.size).toBe(0);
    }

    const q2 = new MediaQuery('(max-width: 600px)', false);
    const label = computed(() => (q2.current ? 'phone' : 'desktop'));
    mq.set(true);
    const s1 = env.watch(() => label.get()); expect([s1, mq.listeners.size]).toEqual([['phone'], 1]);
    s1.dispose(); expect(mq.listeners.size).toBe(0);
    mq.set(false);
    const s2 = env.watch(() => label.get()); expect(s2).toEqual(['desktop']);
    mq.set(true, true); flush(); expect(s2).toEqual(['desktop', 'phone']);
    mq.set(false); s2.dispose(); expect(mq.listeners.size).toBe(0);
    expect(env.watch(() => label.get())).toEqual(['desktop']);
  });

  it('Tween eases, skips no-ops/duplicate rAF, aborts on cleanup, handles Tween.of/re-entrancy/throws/NaN/custom interpolators', async () => {
    const t = new Tween(0, { duration: 30 });
    const done = t.set(10); expect(t.target).toBe(10); await done; expect(t.current).toBe(10);
    await t.set(20, { duration: 0 }); expect(t.current).toBe(20);

    const rafSpy = env.spyOn(globalThis, 'requestAnimationFrame');
    const cancelSpy = env.spyOn(globalThis, 'cancelAnimationFrame');
    const t2 = new Tween(5, { duration: 50 });
    rafSpy.mockClear(); await t2.set(5); expect(rafSpy).not.toHaveBeenCalled();
    const p1 = t2.set(20); expect(t2.set(20)).toBe(p1);
    await t2.set(20, { duration: 0 }); expect(t2.current).toBe(20); expect(cancelSpy).toHaveBeenCalled();
    rafSpy.mockClear(); await t2.set(20); expect(rafSpy).not.toHaveBeenCalled();
    const zeroDur = new Tween(1, { duration: () => 0 }); await zeroDur.set(9); expect(zeroDur.current).toBe(9);

    env.resetSubcase();
    const raf = env.stubRaf();
    const src = signal(10), reads = vi.fn(() => src.get());
    let tw!: Tween<number>;
    const d1 = env.root(() => { tw = Tween.of(reads, { duration: 100 }); });
    expect([reads.mock.calls.length, tw.current, raf.queue.size]).toEqual([1, 10, 0]);
    src.set(50); flush(); expect(raf.queue.size).toBe(1);
    void tw.set(100, { delay: 50, duration: 100 }); expect(raf.queue.size).toBe(1);
    d1(); expect(raf.queue.size).toBe(0);

    const interp = vi.fn(() => () => 0), other = new Tween(0, { duration: 100 });
    const zd = new Tween<number>(1, { interpolate: interp, duration: () => (void other.set(5), void other.set(5, { duration: 0 }), 0) });
    const zdDone = zd.set(9); raf.step(0); await zdDone;
    expect([zd.current, interp.mock.calls.length, raf.queue.size]).toEqual([9, 0, 0]);

    const std = new Tween(1, { duration: 50 }), stdDone = std.set(9);
    raf.step(50); await stdDone; expect(std.current).toBe(9);
    await std.set(9); expect(raf.queue.size).toBe(0);

    const interpStep = vi.fn((x: number) => x * 100);
    let twMid!: Tween<number>;
    env.root((d) => { twMid = new Tween(0, { duration: 100, interpolate: () => interpStep, easing: (x) => (d(), x) }); });
    void twMid.set(100); raf.step(50);
    expect([interpStep.mock.calls.length, twMid.current, raf.queue.size]).toEqual([0, 0, 0]);

    const s = signal(1);
    let bumped = false, reentrant!: Tween<number>;
    env.root(() => { reentrant = Tween.of(() => { const v = s.get(); if (!bumped) { bumped = true; s.set(2); flush(); } return v; }, { duration: 50 }); });
    expect([reentrant.current, raf.queue.size]).toEqual([2, 0]);

    const src3 = signal(1);
    let tw3!: Tween<number>;
    env.root((d) => { tw3 = Tween.of(() => { const v = src3.get(); if (v === 2) d(); return v; }, { duration: 50 }); });
    src3.set(2); flush(); expect([raf.queue.size, tw3.current]).toEqual([0, 1]);

    const throwing = new Tween(0, { duration: () => { throw new Error('boom'); } }), sibling = new Tween(0, { duration: 100 });
    void throwing.set(10); void sibling.set(100);
    expect(() => raf.step(50)).toThrow('boom'); expect(sibling.current).toBe(50);
    raf.step(50); expect([sibling.current, raf.queue.size]).toEqual([100, 0]);

    const nanStatic = new Tween(0, { duration: Number.NaN }); await nanStatic.set(7); expect(nanStatic.current).toBe(7);
    const nanDyn = new Tween(0, { duration: () => Number.NaN }), nanDone = nanDyn.set(8);
    raf.step(0); await nanDone; expect([nanDyn.current, raf.queue.size]).toEqual([8, 0]);

    const custom = new Tween(0, { duration: 100 });
    const bump = custom.set(0, { interpolate: () => (x) => (x < 1 ? 42 : 0) });
    raf.step(50); expect(custom.current).toBe(42);
    raf.step(50); await bump; expect([custom.current, raf.queue.size]).toEqual([0, 0]);
  });
});

describe('defaults & splitProps static and Proxy paths', () => {
  it('takes static fast path for plain/getter/bound/null-proto props and Proxy path for dynamic/deep props', () => {
    interface StaticProps { variant?: string; size?: string; count?: number; flag?: boolean; empty?: string; nil?: string | null; explicitUndef?: string; class?: string }
    const raw: StaticProps = { variant: 'primary', count: 0, flag: false, empty: '', nil: null, explicitUndef: undefined, class: 'btn' };
    const p = defaults(raw, { variant: 'default', size: 'md', count: 5, flag: true, empty: 'x', nil: 'y', explicitUndef: 'fb' });
    expect(isProxyObj(p)).toBeUndefined();
    expect(p).toEqual({ variant: 'primary', count: 0, flag: false, empty: '', nil: null, explicitUndef: 'fb', class: 'btn', size: 'md' });
    expect(Object.keys(p)).toEqual(['variant', 'count', 'flag', 'empty', 'nil', 'explicitUndef', 'class', 'size']);
    expect([Object.getOwnPropertyDescriptor(p, 'variant')?.get, Object.getOwnPropertyDescriptor(p, 'size')?.get]).toEqual([undefined, undefined]);

    const [local, rest] = splitProps(p, ['variant', 'size', 'missing' as keyof typeof p]);
    expect([isProxyObj(rest), 'missing' in local]).toEqual([undefined, true]);
    expect(local).toEqual({ variant: 'primary', size: 'md', missing: undefined });
    expect([Object.getOwnPropertyDescriptor(local, 'variant')?.get, Object.getOwnPropertyDescriptor(rest, 'class')?.get]).toEqual([undefined, undefined]);
    expect(rest).toEqual({ count: 0, flag: false, empty: '', nil: null, explicitUndef: 'fb', class: 'btn' });

    const v = signal<string | undefined>(undefined), boundSig = signal<number | undefined>(undefined);
    const memoFn = vi.fn(() => `${v.get() ?? 'none'}!`), getterReads = vi.fn(() => 'lazy-fallback');
    const props = { get label() { return v.get(); }, get derived() { return propMemo(this, 'derived', memoFn); } };
    const fallbacks = { label: 'default-label', num: 10, get unused() { return getterReads(); }, get used() { return getterReads(); } };
    const raw2 = Object.defineProperties({ staticKey: 'ok', unused: 'present' }, {
      label: Object.getOwnPropertyDescriptor(props, 'label')!,
      derived: Object.getOwnPropertyDescriptor(props, 'derived')!,
      num: Object.getOwnPropertyDescriptor(bound('num', boundSig), 'num')!,
    }) as { staticKey: string; unused?: string; used?: string; label?: string; derived: string; num?: number };

    const p2 = defaults(raw2, fallbacks);
    expect([memoFn.mock.calls.length, getterReads.mock.calls.length, isProxyObj(p2)]).toEqual([0, 0, undefined]);
    expect([p2.unused, getterReads.mock.calls.length, p2.used, getterReads.mock.calls.length]).toEqual(['present', 0, 'lazy-fallback', 1]);

    const [mine, rest2] = splitProps(p2, ['label', 'num']);
    expect([isProxyObj(rest2), mine.label, rest2.derived, raw2.derived, memoFn.mock.calls.length]).toEqual([undefined, 'default-label', 'none!', 'none!', 1]);
    expect([Object.getOwnPropertySymbols(raw2).length, Object.getOwnPropertySymbols(defaults(raw2, {})), Object.getOwnPropertySymbols(splitProps(raw2, ['staticKey'])[1])]).toEqual([1, [], []]);

    const b = bindable(mine, 'num', 99);
    expect(b.get()).toBe(10); b.set(42); expect([boundSig.get(), mine.num]).toEqual([42, 42]);

    const fbSig = signal(7);
    const localBind = bindable(defaults({} as { x?: number }, bound('x', fbSig) as { x: number }), 'x', 0);
    expect(localBind.get()).toBe(7); localBind.set(99); expect([localBind.get(), fbSig.get()]).toEqual([99, 7]);

    const nullProto = Object.assign(Object.create(null), { a: 1, b: 2, c: 3 }) as { a: number; b: number; c: number };
    const [pA, pB, pC] = splitProps(nullProto, ['a'], ['b']);
    expect([pA, pB, pC, isProxyObj(pC)]).toEqual([{ a: 1 }, { b: 2 }, { c: 3 }, undefined]);

    const seen = env.watch(() => mine.label);
    v.set('hi'); flush(); v.set(undefined); flush();
    expect(seen).toEqual(['default-label', 'hi', 'default-label']);

    const dyn = signal<Record<string, unknown>>({ a: 1, b: 2 });
    const [aPart, rDyn] = splitProps(defaults(mergeProps(() => dyn.get()), { c: 3 }), ['a']);
    const dynSeen = env.watch(() => `${aPart.a}:${Object.keys(rDyn).sort().join(',')}`);
    dyn.set({ a: 9, d: 4 }); flush(); expect(dynSeen).toEqual(['1:b,c', '9:c,d']);

    const dp = deep<{ x?: number; y: number }>({ y: 1 });
    const [xPart, yRest] = splitProps(defaults(dp, { x: 5 }), ['x']);
    const deepSeen = env.watch(() => `${xPart.x}:${yRest.y}`);
    dp.x = 7; dp.y = 2; flush(); expect(deepSeen).toEqual(['5:1', '7:2']);

    const fbDeep = deep({ a: 10 });
    const withDeepFb = defaults({ a: undefined as number | undefined }, fbDeep);
    const fbSeen = env.watch(() => withDeepFb.a);
    fbDeep.a = 20; flush(); expect(fbSeen).toEqual([10, 20]);
  });
});
