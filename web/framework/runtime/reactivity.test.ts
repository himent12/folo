// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest';
import { computed, deep, effect, flush, MediaQuery, memo, onCleanup, ReactiveMap, ReactiveSet, renderEffect, signal, snapshot, Tween } from 'fw';
import { useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();

describe('deep', () => {
  it('tracks nested properties, array mutations, added/deleted keys, and produces plain snapshots', () => {
    const s = deep({ user: { name: 'a' }, list: [1, 2] });
    const names = env.watch(() => s.user.name);
    const sums = env.watch(() => s.list.reduce((a, b) => a + b, 0));
    const lens = env.watch(() => s.list.length);
    s.user.name = 'b';
    s.list.push(3);
    flush();
    s.list.splice(0, 1);
    flush();
    s.list[0] = 10;
    flush();
    expect(names).toEqual(['a', 'b']);
    expect(sums).toEqual([3, 6, 5, 13]);
    expect(lens).toEqual([2, 3, 2]);

    const rec = deep<Record<string, number>>({ a: 1 });
    const keys = env.watch(() => Object.keys(rec).join(','));
    const hasB = env.watch(() => 'b' in rec);
    rec.b = 2;
    flush();
    delete rec.a;
    flush();
    expect(keys).toEqual(['a', 'a,b', 'b']);
    expect(hasB).toEqual([false, true]);
    expect(snapshot(rec)).toEqual({ b: 2 });
  });
});

describe('ReactiveMap / ReactiveSet', () => {
  it('tracks per-key reads, size, and iteration on Map and Set', () => {
    const m = new ReactiveMap<string, number>([['a', 1]]);
    const a = env.watch(() => m.get('a'));
    const b = env.watch(() => m.has('b'));
    const size = env.watch(() => m.size);
    m.set('b', 2);
    flush();
    m.set('a', 5);
    flush();
    m.delete('b');
    flush();
    expect(a).toEqual([1, 5]);
    expect(b).toEqual([false, true, false]);
    expect(size).toEqual([1, 2, 2, 1]);

    const s = new ReactiveSet<number>();
    const has1 = env.watch(() => s.has(1));
    const all = env.watch(() => [...s].join(','));
    s.add(1);
    flush();
    s.add(2);
    flush();
    s.clear();
    flush();
    expect(has1).toEqual([false, true, false]);
    expect(all).toEqual(['', '1', '1,2', '']);
  });

  it('prunes unsubscribed key signals on last dispose and keeps unwatched computeds fresh without retaining keys', () => {
    const deleteSpy = env.spyOn(Map.prototype, 'delete');
    const setSpy = env.spyOn(Map.prototype, 'set');
    const m = new ReactiveMap<string, number>([['a', 1]]);
    const s = new ReactiveSet<string>(['x']);

    setSpy.mockClear();
    const looseMap = computed(() => m.get('loose'));
    const looseSet = computed(() => s.has('loose'));
    expect(looseMap.get()).toBeUndefined();
    expect(looseSet.get()).toBe(false);
    expect(setSpy.mock.calls.filter(([k]) => k === 'loose')).toHaveLength(0);

    m.set('loose', 7);
    s.add('loose');
    expect(looseMap.get()).toBe(7);
    expect(looseSet.get()).toBe(true);

    const seenA1 = env.watch(() => m.get('a'));
    const seenX1 = env.watch(() => s.has('x'));
    const seenA2 = env.watch(() => m.get('a'));
    const seenX2 = env.watch(() => s.has('x'));

    deleteSpy.mockClear();
    seenA1.dispose();
    seenX1.dispose();
    expect(deleteSpy.mock.calls.filter(([k]) => k === 'a' || k === 'x')).toHaveLength(0);

    m.set('a', 2);
    s.delete('x');
    flush();
    expect(seenA1).toEqual([1]);
    expect(seenA2).toEqual([1, 2]);
    expect(seenX1).toEqual([true]);
    expect(seenX2).toEqual([true, false]);

    deleteSpy.mockClear();
    seenA2.dispose();
    seenX2.dispose();
    expect(deleteSpy.mock.calls.filter(([k]) => k === 'a')).toHaveLength(1);
    expect(deleteSpy.mock.calls.filter(([k]) => k === 'x')).toHaveLength(1);

    const seenA3 = env.watch(() => m.get('a'));
    m.set('a', 3);
    flush();
    expect(seenA3).toEqual([2, 3]);
  });

  it('keeps computeds and owning memos fresh across watch/unwatch cycles and preserves per-key granularity', () => {
    const deleteSpy = env.spyOn(Map.prototype, 'delete');
    const deleted = (k: unknown) => deleteSpy.mock.calls.filter(([x]) => x === k).length;
    const m = new ReactiveMap<string, number>([['a', 1]]);
    let cRuns = 0;
    const c = computed(() => (cRuns++, m.get('a')));

    const out1 = env.watch(() => c.get());
    expect(out1).toEqual([1]);
    expect(cRuns).toBe(1);
    m.set('b', 10);
    flush();
    expect(cRuns).toBe(1);

    deleteSpy.mockClear();
    out1.dispose();
    expect(deleted('a')).toBe(1);

    m.set('a', 2);
    expect(c.get()).toBe(2);
    m.set('a', 3);

    const out2 = env.watch(() => m.get('a'));
    const out3 = env.watch(() => c.get());
    expect(out2).toEqual([3]);
    expect(out3).toEqual([3]);
    m.set('a', 4);
    flush();
    expect(out2).toEqual([3, 4]);
    expect(out3).toEqual([3, 4]);

    deleteSpy.mockClear();
    out2.dispose();
    expect(deleted('a')).toBe(0);
    m.set('a', 5);
    flush();
    expect(out3).toEqual([3, 4, 5]);
    out3.dispose();
    expect(deleted('a')).toBe(1);

    // Owning memo keeps per-key granularity from mount and prunes on dispose.
    let branchRuns = 0;
    const outMemo: (number | undefined)[] = [];
    const dMemo = env.root(() => {
      const read = memo(() => (branchRuns++, m.get('target')));
      effect(() => void outMemo.push(read()));
    });
    flush();
    expect(branchRuns).toBe(1);
    m.set('unrelated', 99);
    flush();
    expect(branchRuns).toBe(1);
    m.set('target', 42);
    flush();
    expect(branchRuns).toBe(2);
    expect(outMemo).toEqual([undefined, 42]);
    deleteSpy.mockClear();
    dMemo();
    expect(deleted('target')).toBe(1);
  });

  it('keeps keySignals registered when re-subscribed after an unwatched mutation on Map and Set', () => {
    const map = new ReactiveMap<string, number>([['a', 1]]);
    const positive = computed(() => (map.get('a') ?? 0) > 0);
    env.watch(() => positive.get()).dispose();
    map.set('a', 2);
    const mapSeen = env.watch(() => positive.get());
    expect(mapSeen).toEqual([true]);
    map.set('a', 0);
    flush();
    expect(mapSeen).toEqual([true, false]);

    const set = new ReactiveSet<string>(['x']);
    const hasX = computed(() => set.has('x'));
    env.watch(() => hasX.get()).dispose();
    set.delete('x');
    const setSeen = env.watch(() => hasX.get());
    expect(setSeen).toEqual([false]);
    set.add('x');
    flush();
    expect(setSeen).toEqual([false, true]);
  });

  it('avoids double-mounting memos on same-key collisions and handles special keys, delete, and clear', () => {
    const deleteSpy = env.spyOn(Map.prototype, 'delete');
    const deleted = (pred: (k: unknown) => boolean) => deleteSpy.mock.calls.filter(([k]) => pred(k)).length;
    const objKey = { id: 1 };
    const m = new ReactiveMap<unknown, number>([['k', 1], [Number.NaN, 10], [0, 20], [objKey, 30]]);

    // 1. Single memo reading has(k) + get(k), 2. parent memo + inner renderEffect, 3. two sibling memos.
    let singleMounts = 0, singleCleanups = 0, parentMounts = 0, parentCleanups = 0, sib1Mounts = 0, sib2Mounts = 0, sibCleanups = 0;
    const singleOut: (number | null)[] = [];
    const childOut: (number | undefined)[] = [];
    const dSingle = env.root(() => {
      const r = memo(() => (singleMounts++, onCleanup(() => singleCleanups++), m.has('k') ? m.get('k')! : null));
      renderEffect(() => void singleOut.push(r()));
    });
    const dParent = env.root(() => {
      const r = memo(() => {
        parentMounts++;
        onCleanup(() => parentCleanups++);
        const v = m.get('p');
        renderEffect(() => void childOut.push(m.get('p')));
        return v;
      });
      renderEffect(() => void r());
    });
    const dSibs = env.root(() => {
      const r1 = memo(() => (sib1Mounts++, onCleanup(() => sibCleanups++), m.get('s')));
      const r2 = memo(() => (sib2Mounts++, onCleanup(() => sibCleanups++), m.get('s')));
      renderEffect(() => void (r1(), r2()));
    });
    expect([singleMounts, singleCleanups, parentMounts, parentCleanups, sib1Mounts, sib2Mounts, sibCleanups]).toEqual([1, 0, 1, 0, 1, 1, 0]);
    expect(singleOut).toEqual([1]);
    expect(childOut).toEqual([undefined]);

    m.set('k', 2);
    m.set('p', 3);
    m.set('s', 4);
    flush();
    expect(singleOut).toEqual([1, 2]);
    expect(parentMounts).toBe(2);
    expect(childOut.at(-1)).toBe(3);
    expect([sib1Mounts, sib2Mounts]).toEqual([2, 2]);

    deleteSpy.mockClear();
    dSingle();
    dParent();
    dSibs();
    for (const key of ['k', 'p', 's']) expect(deleted((k) => k === key)).toBe(1);

    // 4. Unrelated writes before first subscription + unwatched computed per-key memoization.
    let eagerMounts = 0, eagerCleanups = 0;
    const dEager = env.root(() => {
      const r = memo(() => {
        eagerMounts++;
        onCleanup(() => eagerCleanups++);
        const v = m.get('watched');
        m.set('other', 99);
        return v;
      });
      m.set('other2', 100);
      renderEffect(() => void r());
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
    expect(box.get()).toEqual({ v: 77 });
    expect(unwatchedRuns).toBe(2);

    // 5. Disposing one of two collided siblings keeps the survivor active and prunes on last dispose.
    let survRuns = 0;
    env.root(() => {
      const r1 = memo(() => m.get('coll2'));
      const r2 = memo(() => (survRuns++, m.get('coll2')));
      const dA = env.root(() => renderEffect(() => void r1()));
      const dB = env.root(() => renderEffect(() => void r2()));
      deleteSpy.mockClear();
      dA();
      expect(deleted((k) => k === 'coll2')).toBe(0);
      m.set('coll2', 55);
      flush();
      expect(survRuns).toBe(2);
      deleteSpy.mockClear();
      dB();
      expect(deleted((k) => k === 'coll2')).toBe(1);
    });

    // 6. Special keys (NaN, -0/+0, object) notify independently and prune cleanly.
    const seenNan = env.watch(() => m.get(Number.NaN));
    const seenZero = env.watch(() => m.get(-0));
    const seenObj = env.watch(() => m.get(objKey));
    m.set(Number.NaN, 11);
    flush();
    expect([seenNan, seenZero, seenObj]).toEqual([[10, 11], [20], [30]]);
    m.set(0, 21);
    flush();
    expect([seenZero, seenObj]).toEqual([[20, 21], [30]]);
    m.set(objKey, 31);
    flush();
    expect(seenObj).toEqual([30, 31]);
    deleteSpy.mockClear();
    seenNan.dispose();
    seenZero.dispose();
    seenObj.dispose();
    expect(deleted((k) => Number.isNaN(k as number))).toBe(1);
    expect(deleted((k) => k === 0)).toBe(1);
    expect(deleted((k) => k === objKey)).toBe(1);

    // 7. delete() and clear() invalidate unwatched computeds on Map and Set.
    const looseMap = computed(() => m.get('k'));
    const rs = new ReactiveSet<string>(['u', 'v']);
    const looseU = computed(() => rs.has('u'));
    const looseV = computed(() => rs.has('v'));
    expect([looseMap.get(), looseU.get(), looseV.get()]).toEqual([2, true, true]);
    m.delete('k');
    expect(looseMap.get()).toBeUndefined();
    m.set('k', 9);
    expect(looseMap.get()).toBe(9);
    m.clear();
    expect(looseMap.get()).toBeUndefined();
    rs.delete('u');
    expect([looseU.get(), looseV.get()]).toEqual([false, true]);
    rs.clear();
    expect(looseV.get()).toBe(false);
  });
});

describe('MediaQuery', () => {
  it('wraps bare queries, uses per-instance matchMedia, and listens only while tracked', () => {
    const q0 = new MediaQuery('min-width: 1px');
    expect(typeof q0.current).toBe('boolean');
    expect(q0.current).toBe(matchMedia('(min-width: 1px)').matches);
    expect(computed(() => q0.current).get()).toBe(q0.current);

    const mq = env.stubMatchMedia(true);
    const q = new MediaQuery('(max-width: 767px)');
    expect(q.current).toBe(true);
    expect(mq.listeners.size).toBe(0);
    const seen = env.watch(() => q.current);
    expect(mq.listeners.size).toBe(1);
    mq.set(false, true);
    flush();
    expect(seen).toEqual([true, false]);
    seen.dispose();
    expect(mq.listeners.size).toBe(0);

    // Across 5 mount/unmount visits via computed: zero leaked listeners.
    const loose = computed(() => (q.current ? 'phone' : 'wide'));
    expect(loose.get()).toBe('wide');
    expect(mq.listeners.size).toBe(0);
    for (let visit = 0; visit < 5; visit++) {
      const c = computed(() => (q.current ? 'phone' : 'wide'));
      const s = env.watch(() => c.get());
      expect(mq.listeners.size).toBe(1);
      mq.set(!q.peek(), true);
      flush();
      expect(s).toHaveLength(2);
      s.dispose();
      expect(mq.listeners.size).toBe(0);
    }
  });

  it('invalidates cached computed() when matchMedia changes while unwatched', () => {
    const mq = env.stubMatchMedia(false);
    const q = new MediaQuery('(max-width: 600px)', false);
    const label = computed(() => (q.current ? 'phone' : 'desktop'));

    mq.set(true);
    const seen1 = env.watch(() => label.get());
    expect(seen1).toEqual(['phone']);
    expect(mq.listeners.size).toBe(1);
    seen1.dispose();
    expect(mq.listeners.size).toBe(0);

    mq.set(false);
    const seen2 = env.watch(() => label.get());
    expect(seen2).toEqual(['desktop']);
    mq.set(true, true);
    flush();
    expect(seen2).toEqual(['desktop', 'phone']);

    // Sync change right before last subscriber unsubscribes (before change event fires).
    mq.set(false);
    seen2.dispose();
    expect(mq.listeners.size).toBe(0);
    expect(env.watch(() => label.get())).toEqual(['desktop']);
  });
});

describe('Tween', () => {
  it('eases to target, skips no-op/duplicate rAF, and handles zero dynamic duration', async () => {
    const t = new Tween(0, { duration: 30 });
    const done = t.set(10);
    expect(t.target).toBe(10);
    await done;
    expect(t.current).toBe(10);
    await t.set(20, { duration: 0 });
    expect(t.current).toBe(20);

    const rafSpy = env.spyOn(globalThis, 'requestAnimationFrame');
    const cancelSpy = env.spyOn(globalThis, 'cancelAnimationFrame');
    const t2 = new Tween(5, { duration: 50 });
    rafSpy.mockClear();
    await t2.set(5);
    expect(rafSpy).not.toHaveBeenCalled();

    const p1 = t2.set(20);
    expect(t2.set(20)).toBe(p1);
    await t2.set(20, { duration: 0 });
    expect(t2.current).toBe(20);
    expect(cancelSpy).toHaveBeenCalled();
    rafSpy.mockClear();
    await t2.set(20);
    expect(rafSpy).not.toHaveBeenCalled();

    const zeroDur = new Tween(1, { duration: () => 0 });
    await zeroDur.set(9);
    expect(zeroDur.current).toBe(9);
  });

  it('aborts tasks on cleanup, handles Tween.of/re-entrancy/throws/NaN, and runs custom interpolators', async () => {
    const raf = env.stubRaf();

    // 1. Tween.of skips initial mount rAF and aborts active + chained delayed tasks on owner cleanup.
    const src = signal(10);
    const reads = vi.fn(() => src.get());
    let tw!: Tween<number>;
    const dispose1 = env.root(() => { tw = Tween.of(reads, { duration: 100 }); });
    expect(reads).toHaveBeenCalledTimes(1);
    expect(tw.current).toBe(10);
    expect(raf.queue.size).toBe(0);
    src.set(50);
    flush();
    expect(raf.queue.size).toBe(1);
    void tw.set(100, { delay: 50, duration: 100 });
    expect(raf.queue.size).toBe(1);
    dispose1();
    expect(raf.queue.size).toBe(0);

    // 2. Dynamic duration 0 at elapsed 0 skips interpolator & nested snap leaves no extra rAF; natural completion no-ops subsequent same set.
    const interp = vi.fn(() => () => 0);
    const other = new Tween(0, { duration: 100 });
    const zeroDur = new Tween<number>(1, {
      interpolate: interp,
      duration: () => (void other.set(5), void other.set(5, { duration: 0 }), 0),
    });
    const done = zeroDur.set(9);
    raf.step(0);
    await done;
    expect(zeroDur.current).toBe(9);
    expect(interp).not.toHaveBeenCalled();
    expect(raf.queue.size).toBe(0);

    const std = new Tween(1, { duration: 50 });
    const stdDone = std.set(9);
    raf.step(50);
    await stdDone;
    expect(std.current).toBe(9);
    await std.set(9);
    expect(raf.queue.size).toBe(0);

    // 3. Easing callback synchronously disposing owner aborts before interpolator or write.
    const interpStep = vi.fn((t: number) => t * 100);
    let twMid!: Tween<number>;
    env.root((d) => {
      twMid = new Tween(0, { duration: 100, interpolate: () => interpStep, easing: (t) => (d(), t) });
    });
    void twMid.set(100);
    raf.step(50);
    expect(interpStep).not.toHaveBeenCalled();
    expect(twMid.current).toBe(0);
    expect(raf.queue.size).toBe(0);

    // 4. Tween.of survives re-entrant flush during init and skips animation when fn() self-disposes.
    const s = signal(1);
    let bumped = false;
    let reentrant!: Tween<number>;
    env.root(() => {
      reentrant = Tween.of(() => {
        const v = s.get();
        if (!bumped) { bumped = true; s.set(2); flush(); }
        return v;
      }, { duration: 50 });
    });
    expect(reentrant.current).toBe(2);
    expect(raf.queue.size).toBe(0);

    const src3 = signal(1);
    let tw3!: Tween<number>;
    env.root((d) => {
      tw3 = Tween.of(() => {
        const v = src3.get();
        if (v === 2) d();
        return v;
      }, { duration: 50 });
    });
    src3.set(2);
    flush();
    expect(raf.queue.size).toBe(0);
    expect(tw3.current).toBe(1);

    // 5. Throwing duration removes broken task while sibling advances.
    const throwing = new Tween(0, { duration: () => { throw new Error('boom'); } });
    const sibling = new Tween(0, { duration: 100 });
    void throwing.set(10);
    void sibling.set(100);
    expect(() => raf.step(50)).toThrow('boom');
    expect(sibling.current).toBe(50);
    raf.step(50);
    expect(sibling.current).toBe(100);
    expect(raf.queue.size).toBe(0);

    // 6. NaN duration (static & dynamic) snaps without infinite rAF; custom interpolator runs even when target === current.
    const nanStatic = new Tween(0, { duration: Number.NaN });
    await nanStatic.set(7);
    expect(nanStatic.current).toBe(7);
    const nanDyn = new Tween(0, { duration: () => Number.NaN });
    const nanDone = nanDyn.set(8);
    raf.step(0);
    await nanDone;
    expect(nanDyn.current).toBe(8);
    expect(raf.queue.size).toBe(0);

    const custom = new Tween(0, { duration: 100 });
    const bump = custom.set(0, { interpolate: () => (t) => (t < 1 ? 42 : 0) });
    raf.step(50);
    expect(custom.current).toBe(42);
    raf.step(50);
    await bump;
    expect(custom.current).toBe(0);
    expect(raf.queue.size).toBe(0);
  });
});
