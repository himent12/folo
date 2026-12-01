import { describe, expect, it, vi } from 'vitest';
import { deep, flush, signal } from 'fw';
import { bindable, bound, defaults, mergeProps, propMemo, PROXY, splitProps } from './component';
import { useRuntimeTest } from './testHelpers.testing';

const env = useRuntimeTest();
const isProxyObj = (o: object) => (o as Record<PropertyKey, unknown>)[PROXY];

describe('defaults & splitProps static fast path', () => {
  it('returns plain non-PROXY objects with plain data descriptors for static props', () => {
    interface StaticProps {
      variant?: string;
      size?: string;
      count?: number;
      flag?: boolean;
      empty?: string;
      nil?: string | null;
      explicitUndef?: string;
      class?: string;
    }
    const raw: StaticProps = { variant: 'primary', count: 0, flag: false, empty: '', nil: null, explicitUndef: undefined, class: 'btn' };
    const p = defaults(raw, { variant: 'default', size: 'md', count: 5, flag: true, empty: 'x', nil: 'y', explicitUndef: 'fb' });
    expect(isProxyObj(p)).toBeUndefined();
    expect(p).toEqual({ variant: 'primary', count: 0, flag: false, empty: '', nil: null, explicitUndef: 'fb', class: 'btn', size: 'md' });
    expect(Object.keys(p)).toEqual(['variant', 'count', 'flag', 'empty', 'nil', 'explicitUndef', 'class', 'size']);
    expect(Object.getOwnPropertyDescriptor(p, 'variant')?.get).toBeUndefined();
    expect(Object.getOwnPropertyDescriptor(p, 'size')?.get).toBeUndefined();

    const [local, rest] = splitProps(p, ['variant', 'size', 'missing' as keyof typeof p]);
    expect(isProxyObj(rest)).toBeUndefined();
    expect(local).toEqual({ variant: 'primary', size: 'md', missing: undefined });
    expect('missing' in local).toBe(true);
    expect(Object.getOwnPropertyDescriptor(local, 'variant')?.get).toBeUndefined();
    expect(Object.getOwnPropertyDescriptor(rest, 'class')?.get).toBeUndefined();
    expect(rest).toEqual({ count: 0, flag: false, empty: '', nil: null, explicitUndef: 'fb', class: 'btn' });
  });

  it('preserves reactive getters, propMemo sharing, and bind: setters without wrapping in a Proxy', () => {
    const v = signal<string | undefined>(undefined);
    const boundSig = signal<number | undefined>(undefined);
    const memoFn = vi.fn(() => `${v.get() ?? 'none'}!`);
    const props = {
      get label() { return v.get(); },
      get derived() { return propMemo(this, 'derived', memoFn); },
    };
    const getterReads = vi.fn(() => 'lazy-fallback');
    const fallbacks = {
      label: 'default-label',
      num: 10,
      get unused() { return getterReads(); },
      get used() { return getterReads(); },
    };
    const raw = Object.defineProperties(
      { staticKey: 'ok', unused: 'present' },
      {
        label: Object.getOwnPropertyDescriptor(props, 'label')!,
        derived: Object.getOwnPropertyDescriptor(props, 'derived')!,
        num: Object.getOwnPropertyDescriptor(bound('num', boundSig), 'num')!,
      },
    ) as { staticKey: string; unused?: string; used?: string; label?: string; derived: string; num?: number };

    const p = defaults(raw, fallbacks);
    expect(memoFn).not.toHaveBeenCalled();
    expect(getterReads).not.toHaveBeenCalled();
    expect(isProxyObj(p)).toBeUndefined();
    expect(p.unused).toBe('present');
    expect(getterReads).not.toHaveBeenCalled();
    expect(p.used).toBe('lazy-fallback');
    expect(getterReads).toHaveBeenCalledTimes(1);

    const [mine, rest] = splitProps(p, ['label', 'num']);
    expect(isProxyObj(rest)).toBeUndefined();
    expect(mine.label).toBe('default-label');
    expect(rest.derived).toBe('none!');
    expect(raw.derived).toBe('none!');
    expect(memoFn).toHaveBeenCalledTimes(1);

    // Primed MEMOS symbol on source is never leaked by defaults or splitProps.
    expect(Object.getOwnPropertySymbols(raw)).toHaveLength(1);
    expect(Object.getOwnPropertySymbols(defaults(raw, {}))).toEqual([]);
    expect(Object.getOwnPropertySymbols(splitProps(raw, ['staticKey'])[1])).toEqual([]);

    // Bound prop reads fallback and writes through; setter on fallbacks is NOT forwarded.
    const b = bindable(mine, 'num', 99);
    expect(b.get()).toBe(10);
    b.set(42);
    expect(boundSig.get()).toBe(42);
    expect(mine.num).toBe(42);

    const fbSig = signal(7);
    const localBind = bindable(defaults({} as { x?: number }, bound('x', fbSig) as { x: number }), 'x', 0);
    expect(localBind.get()).toBe(7);
    localBind.set(99);
    expect(localBind.get()).toBe(99);
    expect(fbSig.get()).toBe(7);

    // Multi-list splitProps and Object.create(null) take the static path cleanly.
    const nullProto = Object.assign(Object.create(null), { a: 1, b: 2, c: 3 }) as { a: number; b: number; c: number };
    const [pA, pB, pC] = splitProps(nullProto, ['a'], ['b']);
    expect([pA, pB, pC]).toEqual([{ a: 1 }, { b: 2 }, { c: 3 }]);
    expect(isProxyObj(pC)).toBeUndefined();

    // Reactive getter transitions undefined -> value -> undefined cleanly.
    const seen = env.watch(() => mine.label);
    v.set('hi');
    flush();
    v.set(undefined);
    flush();
    expect(seen).toEqual(['default-label', 'hi', 'default-label']);
  });

  it('keeps Proxy path for dynamic mergeProps, deep() proxies, and reactive fallbacks', () => {
    const dyn = signal<Record<string, unknown>>({ a: 1, b: 2 });
    const [aPart, rest] = splitProps(defaults(mergeProps(() => dyn.get()), { c: 3 }), ['a']);
    const seen = env.watch(() => `${aPart.a}:${Object.keys(rest).sort().join(',')}`);
    dyn.set({ a: 9, d: 4 });
    flush();
    expect(seen).toEqual(['1:b,c', '9:c,d']);

    const dp = deep<{ x?: number; y: number }>({ y: 1 });
    const [xPart, yRest] = splitProps(defaults(dp, { x: 5 }), ['x']);
    const deepSeen = env.watch(() => `${xPart.x}:${yRest.y}`);
    dp.x = 7;
    dp.y = 2;
    flush();
    expect(deepSeen).toEqual(['5:1', '7:2']);

    const fbDeep = deep({ a: 10 });
    const withDeepFb = defaults({ a: undefined as number | undefined }, fbDeep);
    const fbSeen = env.watch(() => withDeepFb.a);
    fbDeep.a = 20;
    flush();
    expect(fbSeen).toEqual([10, 20]);
  });
});
